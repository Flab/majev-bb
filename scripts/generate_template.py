"""Minimal synthetic data generator: a starting point for your own.

It produces customer-support emails for the questions of configs/template.yaml
(category, refund_requested, frustration) in three steps:

    1. generate_facts  draw at random what an email is about
    2. compute_labels  derive every label from the facts, with rules kept in one place
    3. render          write the facts as text, with paraphrases and distractors

Copy this file, keep the structure and replace the facts, the rules and the
text with those of your domain. docs/synthetic.md explains each step;
scripts/prepare_procurement.py is a complete, larger example.

    python scripts/generate_template.py      # -> data/splits/emails/{train,validation,test}.parquet
"""
import argparse
import os
import random

import pandas as pd
from sklearn.model_selection import train_test_split

# --- vocabulary: what an email can be about --------------------------------
# issue -> (category, phrasings). The category is a rule of the domain: a
# wrong invoice is "billing" even when the email also talks about a parcel.
ISSUES = {
    "late_parcel": ("shipping", [
        "my parcel for order {order} still hasn't arrived",
        "order {order} was due last week and I have nothing yet",
        "the tracking for order {order} hasn't moved in days",
    ]),
    "damaged_parcel": ("shipping", [
        "the package for order {order} arrived damaged",
        "order {order} came with a broken item inside",
    ]),
    "wrong_item": ("shipping", [
        "I received the wrong item in order {order}",
        "order {order} contained something I never ordered",
    ]),
    "double_charge": ("billing", [
        "I was charged twice for order {order}",
        "my card shows two payments for order {order}",
    ]),
    "wrong_invoice": ("billing", [
        "the parcel for order {order} arrived fine, but the invoice shows the wrong amount",
        "the invoice for order {order} doesn't match the price on your website",
    ]),
    "login": ("account", [
        "I can't log into my account anymore",
        "my last order {order} went fine, but now I can't log in",  # distractor: an order number, not a shipping issue
    ]),
    "password_reset": ("account", [
        "I never receive the password reset email",
        "the reset link you send me has already expired when I open it",
    ]),
}
REFUNDABLE = {"late_parcel", "damaged_parcel", "wrong_item", "double_charge", "wrong_invoice"}

REFUND_REQUESTS = [
    "Please refund me.",
    "I want my money back.",
    "I'd like a full refund.",
    "Please reverse the charge.",
]
# Distractors: they mention a refund, but the customer is NOT asking for one.
REFUND_DISTRACTORS = [
    "I don't want a refund, just send me the right item.",
    "I read your refund policy, but I'd rather wait a few more days.",
    "A replacement is fine, no need to refund me.",
    "Before you ask: no, I'm not looking for a refund.",
]
# Only level 5 uses "!": a shortcut left in on purpose, so that a model can learn
# "!" -> 5 instead of reading the tone. docs/synthetic.md shows how to find it.
TONE = {
    1: ["No rush, whenever you have a moment.", "Thanks in advance for your help."],
    2: ["Could you please look into it?", "I'd appreciate an update."],
    3: ["This is getting a bit annoying.", "I expected better, honestly."],
    4: ["I'm really unhappy with how this is going.", "This is not acceptable."],
    5: ["This is absolutely ridiculous!", "I'm furious and I will not order from you again!"],
}
PREVIOUS_CONTACTS = {
    1: ["I already wrote to you about this once.", "This is my second email about it."],
    2: ["This is the third time I'm writing about this.", "I've contacted you twice already with no answer."],
    3: ["I've written four times now and nobody replies.", "Fourth email, still no answer."],
}
GREETINGS = ["Hello,", "Hi,", "Dear support team,", "Good morning,"]
NAMES = ["Anna", "Marco", "Giulia", "Tom", "Sara", "Luca", "Emma", "Paolo"]


# --- 1. facts ------------------------------------------------------------------
def generate_facts(rng: random.Random) -> dict:
    issue = rng.choice(list(ISSUES))
    return {
        "issue": issue,
        "order": f"#{rng.randint(10000, 99999)}",
        "wants_refund": issue in REFUNDABLE and rng.random() < 0.45,
        # a refund mentioned without asking for one: this is what keeps the
        # model from answering "yes" whenever it sees the word "refund"
        "refund_distractor": rng.random() < 0.35,
        "tone": rng.randint(1, 5),
        "previous_contacts": rng.choices([0, 1, 2, 3], weights=[0.55, 0.2, 0.15, 0.1])[0],
        "name": rng.choice(NAMES),
    }


# --- 2. labels: the rules, in one place ----------------------------------------
def compute_labels(facts: dict) -> dict:
    category = ISSUES[facts["issue"]][0]
    # writing again and again makes a customer more frustrated: +1, capped at 5
    frustration = min(5, facts["tone"] + (1 if facts["previous_contacts"] >= 2 else 0))
    return {
        "category": category,
        "refund_requested": "yes" if facts["wants_refund"] else "no",
        "frustration": str(frustration),  # score labels are strings of the config's levels
    }


# --- 3. text ---------------------------------------------------------------------
def render(rng: random.Random, facts: dict) -> str:
    issue = rng.choice(ISSUES[facts["issue"]][1]).format(order=facts["order"])
    body = [issue[0].upper() + issue[1:] + "."]
    if facts["wants_refund"]:
        body.append(rng.choice(REFUND_REQUESTS))
    elif facts["refund_distractor"]:
        body.append(rng.choice(REFUND_DISTRACTORS))
    if facts["previous_contacts"]:
        body.append(rng.choice(PREVIOUS_CONTACTS[facts["previous_contacts"]]))
    body.append(rng.choice(TONE[facts["tone"]]))
    rng.shuffle(body)  # no fixed order the model could rely on
    return "\n\n".join([rng.choice(GREETINGS), " ".join(body), facts["name"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=1000, help="number of emails")
    parser.add_argument("--out-dir", default="data/splits/emails")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = []
    for i in range(args.count):
        facts = generate_facts(rng)
        rows.append({"id": f"synth-{i:05d}", "text": render(rng, facts), **compute_labels(facts)})
    df = pd.DataFrame(rows).drop_duplicates(subset="text")

    print(f"{len(df)} emails ({args.count - len(df)} duplicate texts dropped)")
    for col in ["category", "refund_requested", "frustration"]:
        print(f"\n{col}:\n{df[col].value_counts().sort_index().rename_axis(None).to_string()}")

    train_df, rest = train_test_split(df, test_size=0.30, random_state=args.seed, stratify=df["category"])
    val_df, test_df = train_test_split(rest, test_size=0.50, random_state=args.seed, stratify=rest["category"])

    os.makedirs(args.out_dir, exist_ok=True)
    for name, split in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        split.to_parquet(os.path.join(args.out_dir, f"{name}.parquet"), index=False)
    print(f"\nwrote {args.out_dir}/{{train,validation,test}}.parquet")


if __name__ == "__main__":
    main()
