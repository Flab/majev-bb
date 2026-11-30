"""Generate a synthetic Italian procurement-request dataset for the 'procurement' model.

There is one real example (examples/purchase_request_it.md) but a
single document isn't enough to train on. The four questions below are all
rule-derivable from a document's own stated facts (amount, which approvals
are documented, how many supplier quotes exist, vendor qualification), so
ground truth is computed by the same deterministic company-policy rules the
documents themselves describe, rather than hand-labelled.

Company policy (embedded in every generated document, exactly like the real
one):
    - purchases  < EUR 5,000:  department-head approval
    - EUR 5,000-15,000:        IT-lead AND Finance approval
    - purchases  > EUR 15,000: IT-lead AND Finance AND Direction approval
    - purchases  > EUR 10,000: >= 2 supplier quotes, unless a documented
      urgency exception is stated
    - the supplier used must be on the qualified-vendor list

v2: a first version trained on a single fixed sentence per fact and
overfit to that exact phrasing — it answered two questions wrong, at
~100% confidence, on the real document, which phrases the same facts
differently and (like this version) includes an informal comment/verbal
offer that looks like approval or a quote but isn't. This version adds
several paraphrases per fact, randomised section order, and — the
specific failure mode — informal distractor sentences (a manager's
verbal urging, a supplier's unconfirmed phone-call discount) that must
NOT be read as a formal approval or a formal quote, exactly like the
real document's IT-lead ticket comment and DataParts' unformalised offer.

Saves data/splits/procurement/{train,validation,test}.parquet with columns
id, text, finance_requirement_satisfied, supplier_comparison_satisfied,
recommended_decision, urgency.
"""
import argparse
import json
import os
import random
import re
import time
import urllib.error
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

# Optional LLM rendering (--llm-count / --print-samples): a local Ollama server
# rewrites the facts of each document as free prose.
LLM_MODEL = "mistral-small3.2:latest"
LLM_HOST = "http://localhost:11434"
LLM_TEMPERATURE = 0.9
LLM_MAX_TOKENS = 700
LLM_SYSTEM_PROMPT = """You are an employee who writes Italian company purchase requests
(procurement documents), realistic and varied in style.

You receive a list of facts that MUST appear in the text, unchanged in content
but free in form: you may rephrase, reorder and group the facts as you like.

Important rules:
- Never state explicitly whether the request complies with company rules, or
  whether it should be approved, put on hold or rejected: report only the facts
  and leave the assessment to the reader.
- Do not repeat the item table or the total: they already appear elsewhere in
  the document.
- Do not add facts, names, amounts or dates you were not given.
- Never write the urgency as a number, level or score (for example "4/5" or
  "livello 4"): describe the situation in words only.
- Vary the structure from one document to the next: sometimes use sections with
  clear markdown headings (##), sometimes write continuous prose with few or no
  headings, mixing topics the way a real person writing quickly would, not like
  someone filling in a form.
- Write in Italian, headings included, in a business but natural style, about 150-300 words.
- Reply ONLY with the text of the document (from the urgency justification
  onwards), with no preamble, no comments, and without repeating these
  instructions."""

SEED = 42
N_DOCS = 1500
OUT_DIR = "data/splits/procurement"

DEPARTMENTS = [
    {
        "name": "IT Operations",
        "products": [
            ("SSD Enterprise 3.84 TB", 550, 750),
            ("Server Rack 2U", 4200, 5200),
            ("RAM ECC 64 GB", 340, 440),
            ("Switch di rete 48 porte", 1200, 1800),
            ("Licenza software di virtualizzazione", 900, 1500),
        ],
        "suppliers": ["TechSupply S.r.l.", "DataParts Italia", "NetworkPro S.p.A.", "CloudHard Systems"],
    },
    {
        "name": "Marketing",
        "products": [
            ("Stand espositivo modulare", 2000, 3500),
            ("Display LED per fiera", 1500, 2500),
            ("Materiale promozionale personalizzato", 300, 800),
            ("Servizio di stampa grande formato", 400, 900),
        ],
        "suppliers": ["ExpoDesign S.r.l.", "PrintFast Italia", "MediaVision S.p.A.", "EventPro Solutions"],
    },
    {
        "name": "Produzione",
        "products": [
            ("Motore elettrico trifase", 1800, 2600),
            ("Nastro trasportatore", 3200, 4800),
            ("Sensori di prossimita (confezione 10pz)", 250, 400),
            ("Quadro elettrico di comando", 2100, 3000),
        ],
        "suppliers": ["MeccanicaIndustriale S.r.l.", "ElettroTech S.p.A.", "AutomazioneNord", "IndustrialParts Italia"],
    },
    {
        "name": "Facility Management",
        "products": [
            ("Unita di climatizzazione VRF", 4500, 6500),
            ("Gruppo elettrogeno di emergenza", 7000, 9500),
            ("Sistema di videosorveglianza", 1200, 2200),
            ("Manutenzione impianto antincendio", 900, 1500),
        ],
        "suppliers": ["ClimaTech S.r.l.", "PowerBack S.p.A.", "SecuritySystems Italia", "FireSafe Solutions"],
    },
]

REQUESTER_NAMES = [
    "Marco Bianchi", "Giulia Rossi", "Alessandro Ferrari", "Chiara Romano", "Davide Colombo",
    "Francesca Ricci", "Luca Marino", "Elena Greco", "Matteo Bruno", "Sara Gallo",
]

# role names for the LLM prompt; the Italian term steers the wording of the generated text
ROLE_LABELS = {
    "dept_head": "the department head (responsabile di reparto)",
    "it_lead": "the IT lead (responsabile IT)",
    "finance": "the Finance office (ufficio Finance)",
    "direction": "the Direction (Direzione)",
}

APPROVAL_PRESENT_TEMPLATES = {
    "dept_head": [
        "E' stata ottenuta l'approvazione del responsabile di reparto.",
        "Il responsabile di reparto ha approvato la richiesta.",
        "La richiesta risulta approvata dal responsabile di reparto.",
        "Il responsabile di reparto ha dato il proprio via libera all'acquisto.",
    ],
    "it_lead": [
        "E' stata ottenuta l'approvazione del responsabile IT.",
        "Il responsabile IT ha approvato formalmente la richiesta.",
        "La richiesta ha ricevuto il via libera del responsabile IT.",
        "Il responsabile IT ha firmato l'approvazione della richiesta.",
    ],
    "finance": [
        "E' stata ottenuta l'approvazione esplicita dell'ufficio Finance.",
        "L'ufficio Finance ha approvato formalmente la spesa.",
        "La richiesta risulta autorizzata per iscritto dall'ufficio Finance.",
        "Finance ha confermato per iscritto l'approvazione dell'ordine.",
    ],
    "direction": [
        "E' stata ottenuta l'approvazione della Direzione.",
        "La Direzione ha approvato formalmente la spesa.",
        "La richiesta ha ricevuto il via libera della Direzione.",
        "La Direzione ha firmato l'autorizzazione all'acquisto.",
    ],
}

APPROVAL_MISSING_TEMPLATES = {
    "dept_head": [
        "Non risulta ancora ottenuta l'approvazione del responsabile di reparto.",
        "Il responsabile di reparto non ha ancora approvato la richiesta.",
        "Manca al momento l'approvazione del responsabile di reparto.",
        "La richiesta e' in attesa dell'approvazione del responsabile di reparto.",
    ],
    "it_lead": [
        "Non risulta ancora ottenuta l'approvazione del responsabile IT.",
        "Il responsabile IT non ha ancora approvato formalmente la richiesta.",
        "Manca al momento l'approvazione formale del responsabile IT.",
        "La richiesta e' in attesa dell'approvazione del responsabile IT.",
    ],
    "finance": [
        "Non e' presente nel documento un'approvazione esplicita da parte dell'ufficio Finance.",
        "Non risulta, al momento, un'approvazione formale dell'ordine da parte di Finance.",
        "L'ufficio Finance non ha ancora fornito un'autorizzazione scritta.",
        "Manca ad oggi il via libera formale dell'ufficio Finance.",
    ],
    "direction": [
        "Non risulta ancora ottenuta l'approvazione della Direzione.",
        "La Direzione non ha ancora approvato formalmente la spesa.",
        "Manca al momento l'autorizzazione della Direzione.",
        "La richiesta e' in attesa dell'approvazione della Direzione.",
    ],
}

# Informal comments that must NOT be read as a formal approval — the exact
# pattern that fooled v1 (the real document's IT-lead ticket comment).
INFORMAL_DISTRACTOR_TEMPLATES = [
    'Il responsabile IT ha scritto nel ticket: "Se possibile procedere rapidamente, la situazione richiede attenzione."',
    "Il responsabile di reparto ha commentato verbalmente di voler accelerare l'acquisto, senza pero' formalizzare un'approvazione.",
    "E' stato ricevuto un messaggio informale che sollecita una rapida chiusura della pratica.",
    "Nelle comunicazioni interne si fa riferimento alla necessita' di procedere in tempi brevi, senza tuttavia una approvazione formale.",
    'In una email interna si legge: "Cerchiamo di sbloccare questa pratica al piu\' presto", ma non si tratta di un\'approvazione formale.',
]

VENDOR_QUALIFIED_TEMPLATES = [
    "Il fornitore {supplier} e' presente nell'elenco dei fornitori qualificati.",
    "Il fornitore {supplier} risulta gia' qualificato secondo l'anagrafica fornitori aziendale.",
    "{supplier} e' un fornitore qualificato, gia' utilizzato in precedenti ordini.",
    "La verifica sull'anagrafica fornitori conferma che {supplier} e' qualificato.",
]

VENDOR_NOT_QUALIFIED_TEMPLATES = [
    "Il fornitore {supplier} NON risulta presente nell'elenco dei fornitori qualificati.",
    "{supplier} non e' ancora stato qualificato secondo l'anagrafica fornitori aziendale.",
    "La verifica sull'anagrafica fornitori indica che {supplier} non e' qualificato.",
    "Non risulta una qualifica formale per il fornitore {supplier}.",
]

FORMAL_QUOTES_TEMPLATES = [
    "Sono stati inoltre acquisiti preventivi formali da: {others}.",
    "Sono pervenute offerte scritte anche da: {others}.",
    "Il confronto include preventivi ufficiali ricevuti da: {others}.",
    "Sono stati raccolti anche preventivi formali presso: {others}.",
]

NO_FORMAL_QUOTES_TEMPLATES = [
    "Non sono stati acquisiti preventivi formali da altri fornitori.",
    "Non risultano altri preventivi scritti da parte di fornitori alternativi.",
    "Al momento non e' stato richiesto un secondo preventivo formale.",
    "Non e' stato effettuato un confronto scritto con altri fornitori.",
]

URGENCY_EXCEPTION_TEMPLATES = [
    "Data la comprovata urgenza documentata sopra, si richiede l'esenzione dal confronto con un secondo fornitore.",
    "Per la natura urgente della richiesta, descritta in precedenza, si chiede di procedere senza un secondo preventivo formale.",
    "L'urgenza della situazione, gia' documentata, giustifica la richiesta di deroga al confronto tra fornitori.",
]

# Informal second-supplier mention: must NOT count as a formal quote — the
# exact pattern that fooled v1 (the real document's DataParts phone call).
INFORMAL_SECOND_SUPPLIER_TEMPLATES = [
    "{supplier} ha comunicato telefonicamente la possibilita' di uno sconto, ma l'offerta non e' ancora stata formalizzata.",
    "E' stato ricevuto un contatto informale da {supplier} con un'indicazione di prezzo, non ancora confermata per iscritto.",
    "{supplier} ha anticipato verbalmente condizioni di favore, in attesa di un'offerta scritta ufficiale.",
    "Un rappresentante di {supplier} ha fornito un'indicazione di prezzo via email informale, senza un preventivo ufficiale.",
    "{supplier} ha comunicato telefonicamente che potrebbe applicare uno sconto in caso di ordine a breve termine, ma tale sconto non e' ancora riportato in un'offerta ufficiale.",
]

# an implicit signal that a formal quote exists for the primary supplier —
# the real document never says "formal quote" outright, it just states a
# validity date, which is how a genuine formal quote is usually evidenced
QUOTE_VALIDITY_TEMPLATES = [
    "Il preventivo ricevuto da {supplier} e' valido fino al **{date}**.",
    "L'offerta di {supplier} rimane valida fino al **{date}**.",
    "Il preventivo di {supplier} ha validita' fino al **{date}**.",
]

VALIDITY_DATES = [
    "20 settembre 2026", "22 settembre 2026", "25 settembre 2026", "28 settembre 2026",
    "30 settembre 2026", "3 ottobre 2026", "5 ottobre 2026",
]

URGENCY_TEMPLATES = {
    1: [
        "Non sono presenti criticita' operative immediate; l'acquisto rientra nella normale pianificazione periodica.",
        "Non si segnalano problemi in corso; la richiesta fa parte del normale ciclo di rinnovo.",
        "Al momento non vi e' alcuna criticita'; l'acquisto e' pianificato con largo anticipo.",
    ],
    2: [
        "La situazione attuale e' sotto controllo, ma si prevede un rinnovo nei prossimi mesi per evitare inefficienze future.",
        "Non ci sono problemi immediati, tuttavia e' consigliabile procedere nei prossimi mesi per prevenzione.",
        "Le condizioni attuali sono stabili; si segnala pero' l'opportunita' di un rinnovo a medio termine.",
    ],
    3: [
        "Sono stati riscontrati alcuni segnali di usura che richiedono attenzione nel breve periodo, senza rischio immediato.",
        "Si notano alcuni segnali di degrado che meritano attenzione, pur senza un rischio immediato per l'operativita'.",
        "Emergono segnali di usura da monitorare nelle prossime settimane, non ancora critici.",
    ],
    4: [
        "Il monitoraggio indica un peggioramento significativo negli ultimi giorni; e' consigliabile intervenire a breve.",
        "Negli ultimi giorni si e' osservato un aumento degli errori; si raccomanda di intervenire in tempi brevi.",
        "I dati di monitoraggio mostrano un deterioramento rilevante; un intervento tempestivo e' opportuno.",
    ],
    5: [
        "E' in corso una condizione di rischio imminente per la continuita' operativa; si richiede un intervento entro pochi giorni.",
        "Il rischio di interruzione del servizio e' imminente; e' necessario un intervento entro pochi giorni.",
        "La situazione e' critica e potrebbe causare un fermo operativo; si richiede un intervento immediato.",
    ],
}

POLICY_TEXT_VARIANTS = [
    """## Vincoli e autorizzazioni

La procedura interna prevede:

* acquisti inferiori a **EUR 5.000**: approvazione del responsabile di reparto;
* acquisti tra **EUR 5.000 e EUR 15.000**: approvazione del responsabile IT e dell'ufficio Finance;
* acquisti superiori a **EUR 15.000**: approvazione del responsabile IT, Finance e Direzione.

Per importi superiori a EUR 10.000 e' inoltre richiesto il confronto con almeno **due fornitori**, salvo casi di comprovata urgenza documentata.""",
    """## Vincoli e autorizzazioni

Secondo la procedura aziendale vigente:

* sotto **EUR 5.000** e' sufficiente l'approvazione del responsabile di reparto;
* tra **EUR 5.000 e EUR 15.000** occorrono le approvazioni del responsabile IT e dell'ufficio Finance;
* oltre **EUR 15.000** sono richieste le approvazioni di responsabile IT, Finance e Direzione.

Oltre i **EUR 10.000** e' inoltre necessario il confronto tra almeno due fornitori, a meno di un'urgenza documentata.""",
]

REQUESTER_LINE_TEMPLATES = [
    "**Richiedente:** {requester} - {dept}",
    "**Richiesto da:** {requester} ({dept})",
    "**Richiedente:** {requester}, {dept}",
]


def pick_items(rng: random.Random, dept: dict):
    if rng.random() < 1 / 3:
        target = rng.uniform(800, 4900)
    elif rng.random() < 2 / 3:
        target = rng.uniform(5100, 14800)
    else:
        target = rng.uniform(15200, 35000)

    n_items = rng.randint(1, 3)
    chosen = rng.sample(dept["products"], n_items)
    shares = [rng.uniform(0.5, 1.5) for _ in chosen]
    total_share = sum(shares)

    items = []
    for (name, lo, hi), share in zip(chosen, shares):
        unit_price = rng.randint(lo, hi)
        item_target = target * (share / total_share)
        qty = max(1, round(item_target / unit_price))
        items.append({"qty": qty, "name": name, "unit_price": unit_price})
    return items


def approval_sentence(rng: random.Random, role: str, present: bool, add_distractor: bool) -> str:
    pool = APPROVAL_PRESENT_TEMPLATES[role] if present else APPROVAL_MISSING_TEMPLATES[role]
    sentence = rng.choice(pool)
    if not present and add_distractor:
        sentence += " " + rng.choice(INFORMAL_DISTRACTOR_TEMPLATES)
    return sentence


def generate_facts(rng: random.Random, doc_id: int) -> dict:
    """Random facts + deterministic labels for one document (no text rendering)."""
    dept = rng.choice(DEPARTMENTS)
    requester = rng.choice(REQUESTER_NAMES)
    items = pick_items(rng, dept)
    total = sum(it["qty"] * it["unit_price"] for it in items)

    # When the comparison rule actually applies (total > 10,000), favour
    # single-quote cases more so the informal-mention path below can balance
    # against the formal 2+-quote path instead of being swamped by it.
    if total > 10_000:
        n_quotes = rng.choices([1, 2, 3], weights=[0.55, 0.3, 0.15])[0]
    else:
        n_quotes = rng.choices([1, 2, 3], weights=[0.4, 0.4, 0.2])[0]
    primary_supplier = rng.choice(dept["suppliers"])
    remaining_suppliers = [s for s in dept["suppliers"] if s != primary_supplier]
    other_suppliers = rng.sample(remaining_suppliers, min(n_quotes - 1, len(remaining_suppliers)))

    # informal (non-formal) second-supplier mention — independent of n_quotes.
    # Boosted to 0.92: a diagnostic check found that, at 0.45, documents
    # mentioning exactly 2 supplier names were "yes" 82% of the time in the
    # generated corpus (formal 2-quote cases outnumbering informal-2-mention
    # cases ~3:1), so the model could get a long way just counting names
    # instead of reading formal-vs-informal — exactly the real document's
    # failure mode (2 names, informal, but predicted "yes" at p=1.0).
    informal_supplier = None
    remaining_after_formal = [s for s in remaining_suppliers if s not in other_suppliers]
    if total > 10_000 and n_quotes < 2 and remaining_after_formal and rng.random() < 0.92:
        informal_supplier = rng.choice(remaining_after_formal)

    # a minority line item is sometimes sourced from a second supplier
    # already named in the table (real-document pattern: TechSupply for
    # most items, DataParts for RAM) — this must NOT by itself satisfy the
    # comparison requirement below, and is often the same supplier that
    # separately makes an informal, unformalised discount remark, exactly
    # like the real document's DataParts mention. Gated on total > 10,000
    # (like the checks above): below that threshold the comparison rule
    # doesn't apply at all, so a second table supplier there would only add
    # "2 names -> yes" noise unrelated to what actually drives the label.
    split_supplier = None
    if total > 10_000 and len(items) >= 2 and rng.random() < 0.35:
        candidates = [s for s in remaining_suppliers if s not in other_suppliers]
        if candidates:
            split_supplier = rng.choice(candidates)
            if informal_supplier is None and n_quotes < 2 and rng.random() < 0.92:
                informal_supplier = split_supplier

    for it in items:
        it["supplier"] = primary_supplier
    if split_supplier:
        items[-1]["supplier"] = split_supplier

    vendor_qualified = rng.random() < 0.85

    dept_head_approved = rng.random() < 0.9
    it_lead_approved = rng.random() < 0.75
    finance_approved = rng.random() < 0.6
    direction_approved = rng.random() < 0.7

    urgency_level = rng.randint(1, 5)
    # an urgency exception is only claimed when the justification text itself
    # actually reads as urgent — otherwise the "documented urgency above"
    # phrase would contradict a level-1/2 justification
    documented_urgency_exception = (
        total > 10_000 and n_quotes == 1 and urgency_level >= 4 and rng.random() < 0.6
    )

    # --- deterministic labels, from the same policy the document states ---
    if total < 5_000:
        required = ["dept_head"]
    elif total <= 15_000:
        required = ["it_lead", "finance"]
    else:
        required = ["it_lead", "finance", "direction"]

    approved = {
        "dept_head": dept_head_approved,
        "it_lead": it_lead_approved,
        "finance": finance_approved,
        "direction": direction_approved,
    }
    approvals_ok = all(approved[r] for r in required)
    finance_requirement_satisfied = ("finance" not in required) or approved["finance"]
    supplier_comparison_satisfied = (total <= 10_000) or (n_quotes >= 2) or documented_urgency_exception

    if not vendor_qualified:
        recommended_decision = "reject"
    elif approvals_ok and supplier_comparison_satisfied:
        recommended_decision = "approve"
    else:
        recommended_decision = "hold"

    return {
        "doc_id": doc_id,
        "dept": dept,
        "requester": requester,
        "items": items,
        "total": total,
        "n_quotes": n_quotes,
        "primary_supplier": primary_supplier,
        "other_suppliers": other_suppliers,
        "informal_supplier": informal_supplier,
        "split_supplier": split_supplier,
        "vendor_qualified": vendor_qualified,
        "approved": approved,
        "required": required,
        "urgency_level": urgency_level,
        "documented_urgency_exception": documented_urgency_exception,
        "finance_requirement_satisfied": finance_requirement_satisfied,
        "supplier_comparison_satisfied": supplier_comparison_satisfied,
        "recommended_decision": recommended_decision,
    }


def render_template(rng: random.Random, facts: dict) -> str:
    """Render facts into text using the fixed paraphrase-pool templates."""
    dept = facts["dept"]
    requester = facts["requester"]
    items = facts["items"]
    total = facts["total"]
    primary_supplier = facts["primary_supplier"]
    other_suppliers = facts["other_suppliers"]
    informal_supplier = facts["informal_supplier"]
    vendor_qualified = facts["vendor_qualified"]
    approved = facts["approved"]
    required = facts["required"]
    urgency_level = facts["urgency_level"]
    documented_urgency_exception = facts["documented_urgency_exception"]

    lines = []
    lines.append("# RICHIESTA DI ACQUISTO\n")
    lines.append(f"**Documento:** PR-2026-{facts['doc_id']:04d}")
    lines.append(rng.choice(REQUESTER_LINE_TEMPLATES).format(requester=requester, dept=dept["name"]))
    lines.append(f"**Reparto:** {dept['name']}\n")

    lines.append("## Dettagli della richiesta\n")
    lines.append("| Quantita | Prodotto | Prezzo unitario | Fornitore indicato |")
    lines.append("| ---: | --- | ---: | --- |")
    for it in items:
        lines.append(f"| {it['qty']} | {it['name']} | EUR {it['unit_price']} | {it['supplier']} |")
    lines.append(f"\n**Totale stimato:** EUR {total:,.0f}\n".replace(",", "."))

    def urgency_block():
        b = ["## Motivazione dell'urgenza\n", rng.choice(URGENCY_TEMPLATES[urgency_level]) + "\n"]
        return b

    def approval_sentences():
        out = []
        for role in required:
            add_distractor = (not approved[role]) and role == "finance" and rng.random() < 0.5
            out.append(approval_sentence(rng, role, approved[role], add_distractor))
        return out

    def supplier_sentences():
        out = [
            rng.choice(VENDOR_QUALIFIED_TEMPLATES).format(supplier=primary_supplier)
            if vendor_qualified
            else rng.choice(VENDOR_NOT_QUALIFIED_TEMPLATES).format(supplier=primary_supplier)
        ]
        if other_suppliers:
            out.append(rng.choice(FORMAL_QUOTES_TEMPLATES).format(others=", ".join(other_suppliers)))
        elif documented_urgency_exception:
            out.append(rng.choice(URGENCY_EXCEPTION_TEMPLATES))
        else:
            out.append(rng.choice(NO_FORMAL_QUOTES_TEMPLATES))
        if informal_supplier:
            out.append(rng.choice(INFORMAL_SECOND_SUPPLIER_TEMPLATES).format(supplier=informal_supplier))
        if rng.random() < 0.5:
            out.append(
                rng.choice(QUOTE_VALIDITY_TEMPLATES).format(supplier=primary_supplier, date=rng.choice(VALIDITY_DATES))
            )
        return out

    lines += urgency_block()
    lines.append(rng.choice(POLICY_TEXT_VARIANTS) + "\n")

    # Half the time, lay facts out in clearly labelled sections (Stato delle
    # autorizzazioni / Fornitori); the other half, dump everything — approvals
    # and supplier facts mixed and shuffled — under one generic heading, like
    # the real document's single "Informazioni aggiuntive" section. Always
    # separating by topic would let the model shortcut on heading structure
    # rather than reading content, which is exactly what the real document
    # (no dedicated Fornitori section at all) doesn't offer.
    if rng.random() < 0.5:
        blocks = [("## Stato delle autorizzazioni\n", approval_sentences()), ("## Fornitori\n", supplier_sentences())]
        if rng.random() < 0.5:
            blocks = blocks[::-1]
        for heading, sentences in blocks:
            lines.append(heading)
            lines += sentences
            lines.append("")
    else:
        mixed = approval_sentences() + supplier_sentences()
        rng.shuffle(mixed)
        lines.append("## Informazioni aggiuntive\n")
        lines += mixed
        lines.append("")

    lines.append("## Azione richiesta\n")
    lines.append(
        "Verificare la richiesta e procedere con l'ordine se risultano soddisfatti tutti i requisiti "
        "previsti dalla procedura aziendale. In caso contrario, indicare quali informazioni o "
        "autorizzazioni devono essere ottenute prima di procedere."
    )

    return "\n".join(lines)


# The urgency label, written as a score ("4/5"). An earlier prompt gave the level
# as "N/5" and the LLM copied it into 84% of its documents: the label was in the
# text, a shortcut no real document offers.
URGENCY_LEAK = re.compile(r"\b[1-5]\s*/\s*5\b")


def build_llm_user_prompt(facts: dict) -> str:
    # the urgency is described, not scored, so that the label can't be copied
    situation = URGENCY_TEMPLATES[facts["urgency_level"]][0]
    lines = [f"Urgency situation to convey in your own words (no level or score): {situation}"]

    for role in facts["required"]:
        label = ROLE_LABELS[role]
        present = facts["approved"][role]
        if present:
            lines.append(f"- Approval from {label}: formally OBTAINED.")
        else:
            note = ""
            if role == "finance":
                note = (
                    " You may optionally mention an informal comment from a manager "
                    "(e.g. IT or department) urging to proceed quickly, but make clear "
                    "that it is NOT a formal approval."
                )
            lines.append(f"- Approval from {label}: NOT obtained / not yet documented.{note}")

    if facts["vendor_qualified"]:
        lines.append(f"- The supplier {facts['primary_supplier']} is qualified (listed in the supplier registry).")
    else:
        lines.append(f"- The supplier {facts['primary_supplier']} is NOT qualified (not listed in the supplier registry).")

    if facts["other_suppliers"]:
        lines.append(
            "- Written/formal quotes were also obtained from: "
            + ", ".join(facts["other_suppliers"]) + " (so a formal comparison between suppliers exists)."
        )
    elif facts["documented_urgency_exception"]:
        lines.append(
            "- No second formal quote was requested; given the urgency stated above, an exemption "
            "from the supplier comparison is requested (mention it consistently with the urgency)."
        )
    else:
        lines.append("- No formal quotes were obtained from other suppliers.")

    if facts["informal_supplier"]:
        extra = ""
        if facts["informal_supplier"] == facts["split_supplier"]:
            extra = " (it is the same supplier listed for one of the items in the table)"
        lines.append(
            f"- {facts['informal_supplier']} made an INFORMAL offer/discount (e.g. over the phone), "
            f"not yet put in writing as an official quote{extra}. This does NOT count as a "
            "formal quote."
        )

    if facts["_include_quote_validity"]:
        lines.append(
            f"- The quote from {facts['primary_supplier']} has a validity date "
            f"({facts['_quote_validity_date']}) — you may mention it as a realistic detail."
        )

    lines.append(
        "\nNow write the document in Italian (from the urgency justification onwards), following all the rules above."
    )
    return "\n".join(lines)


class OllamaWriter:
    """Minimal non-streaming client for Ollama's /api/chat (standard library only)."""

    def __init__(self, model: str = LLM_MODEL, host: str = LLM_HOST, timeout: float = 300.0, retries: int = 3):
        self.model = model
        self.retries = retries
        self.url = host.rstrip("/") + "/api/chat"
        self.timeout = timeout

    def write(self, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": LLM_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": LLM_TEMPERATURE, "num_predict": LLM_MAX_TOKENS},
        }
        request = urllib.request.Request(
            self.url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
        )
        last_error = None
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read())["message"]["content"].strip()
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, KeyError) as e:
                last_error = e
                if attempt + 1 < self.retries:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"Ollama call failed {self.retries} times: {last_error}")


def render_llm(rng: random.Random, facts: dict, writer: OllamaWriter) -> str:
    """Render facts into text with a local LLM (via Ollama) instead of fixed templates."""
    dept = facts["dept"]
    items = facts["items"]

    header = []
    header.append("# RICHIESTA DI ACQUISTO\n")
    header.append(f"**Documento:** PR-2026-{facts['doc_id']:04d}")
    header.append(rng.choice(REQUESTER_LINE_TEMPLATES).format(requester=facts["requester"], dept=dept["name"]))
    header.append(f"**Reparto:** {dept['name']}\n")
    header.append("## Dettagli della richiesta\n")
    header.append("| Quantita | Prodotto | Prezzo unitario | Fornitore indicato |")
    header.append("| ---: | --- | ---: | --- |")
    for it in items:
        header.append(f"| {it['qty']} | {it['name']} | EUR {it['unit_price']} | {it['supplier']} |")
    header.append(f"\n**Totale stimato:** EUR {facts['total']:,.0f}\n".replace(",", "."))
    header.append(rng.choice(POLICY_TEXT_VARIANTS) + "\n")

    facts["_include_quote_validity"] = rng.random() < 0.5
    facts["_quote_validity_date"] = rng.choice(VALIDITY_DATES)

    body = writer.write(build_llm_user_prompt(facts))

    return "\n".join(header) + "\n" + body


def facts_to_row(facts: dict, text: str) -> dict:
    return {
        "id": f"proc-{facts['doc_id']:04d}",
        "text": text,
        "finance_requirement_satisfied": "yes" if facts["finance_requirement_satisfied"] else "no",
        "supplier_comparison_satisfied": "yes" if facts["supplier_comparison_satisfied"] else "no",
        "recommended_decision": facts["recommended_decision"],
        "urgency": str(facts["urgency_level"]),
    }


def generate_document(rng: random.Random, doc_id: int) -> dict:
    facts = generate_facts(rng, doc_id)
    text = render_template(rng, facts)
    return facts_to_row(facts, text)


def generate_llm_document(rng: random.Random, doc_id: int, writer: OllamaWriter) -> dict:
    facts = generate_facts(rng, doc_id)
    text = render_llm(rng, facts, writer)
    return facts_to_row(facts, text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template-count", type=int, default=N_DOCS, help="number of template-rendered documents")
    parser.add_argument("--llm-count", type=int, default=0, help="number of LLM-rendered documents to add")
    parser.add_argument("--llm-start-id", type=int, default=100_000, help="doc_id offset for LLM-rendered docs")
    parser.add_argument("--print-samples", type=int, default=0, help="just generate+print N LLM docs, don't save")
    parser.add_argument("--out-dir", default=OUT_DIR, help="where to write {train,validation,test}.parquet")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--llm-model", default=LLM_MODEL, help="Ollama model used for LLM rendering")
    parser.add_argument("--llm-host", default=LLM_HOST, help="Ollama server URL")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    writer = OllamaWriter(model=args.llm_model, host=args.llm_host)

    if args.print_samples:
        for i in range(args.print_samples):
            doc = generate_llm_document(rng, args.llm_start_id + i, writer)
            print(f"\n===== sample {i} =====")
            print(doc["text"])
            print("---labels---", {k: v for k, v in doc.items() if k not in ("text", "id")})
            if URGENCY_LEAK.search(doc["text"]):
                print("---warning--- the text states the urgency as a score")
        return

    docs = [generate_document(rng, i) for i in range(args.template_count)]

    if args.llm_count:
        print(f"\n[llm] generating {args.llm_count} documents with {args.llm_model} at {args.llm_host} ...")
        failed = 0
        for i in range(args.llm_count):
            try:
                docs.append(generate_llm_document(rng, args.llm_start_id + i, writer))
            except RuntimeError as e:
                # one bad call shouldn't throw away hours of generated documents
                failed += 1
                print(f"[llm] warning: document {args.llm_start_id + i} skipped: {e}")
                if failed == i + 1 and failed >= 3:
                    raise SystemExit(f"[llm] the first {failed} calls all failed: is Ollama running at {args.llm_host}?")
            if (i + 1) % 10 == 0:
                print(f"[llm] {i + 1}/{args.llm_count}")
        if failed:
            print(f"[llm] {failed}/{args.llm_count} documents skipped after repeated Ollama errors")
        leaks = [d["id"] for d in docs[args.template_count:] if URGENCY_LEAK.search(d["text"])]
        if leaks:
            print(f"[llm] warning: {len(leaks)} documents state the urgency as a score (e.g. {leaks[0]}); "
                  "read them and consider regenerating")

    df = pd.DataFrame(docs)

    print("\n=== label distributions ===")
    for col in ["finance_requirement_satisfied", "supplier_comparison_satisfied", "recommended_decision", "urgency"]:
        print(f"\n{col}:")
        print(df[col].value_counts())

    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=args.seed, stratify=df["recommended_decision"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=args.seed, stratify=temp_df["recommended_decision"]
    )

    os.makedirs(args.out_dir, exist_ok=True)
    for name, split_df in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        dest = os.path.join(args.out_dir, f"{name}.parquet")
        split_df.to_parquet(dest, index=False)
        print(f"\n[splits] wrote {dest} ({len(split_df)} rows)")


if __name__ == "__main__":
    main()
