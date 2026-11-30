"""Sanity baseline: TF-IDF (word 1-2gram + char 2-5gram) + logistic regression, one per question.

Reference point only, not part of the Jev-style system. Evaluated on
validation (never on test unless --final is passed).
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, ".")
from src.data import build_question_specs, load_yaml_config, validate_labels
from src.metrics import full_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--final", action="store_true", help="evaluate on test instead of validation")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    text_column = config["dataset"]["text_column"]
    train_df = pd.read_parquet(config["dataset"]["train"])
    eval_split = "test" if args.final else "validation"
    eval_df = pd.read_parquet(config["dataset"][eval_split])

    specs = build_question_specs(config["questions"], train_df)
    validate_labels(train_df, "train", specs)
    validate_labels(eval_df, eval_split, specs)

    word_vec = TfidfVectorizer(ngram_range=(1, 2), analyzer="word")
    char_vec = TfidfVectorizer(ngram_range=(2, 5), analyzer="char")

    X_train_word = word_vec.fit_transform(train_df[text_column])
    X_train_char = char_vec.fit_transform(train_df[text_column])
    X_train = hstack([X_train_word, X_train_char]).tocsr()

    X_eval_word = word_vec.transform(eval_df[text_column])
    X_eval_char = char_vec.transform(eval_df[text_column])
    X_eval = hstack([X_eval_word, X_eval_char]).tocsr()

    run_name = args.config.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    results = {}
    for q in specs:
        class_to_id = {c: i for i, c in enumerate(q.classes)}
        # rows without a label for this question are skipped, as in the masked loss
        train_mask = train_df[q.label_column].notna().to_numpy()
        eval_mask = eval_df[q.label_column].notna().to_numpy()
        y_train = train_df[q.label_column][train_mask].astype(str).map(class_to_id).to_numpy()
        y_eval = eval_df[q.label_column][eval_mask].astype(str).map(class_to_id).to_numpy()

        if len(set(y_train.tolist())) < 2 or not eval_mask.any():
            print(f"{q.name:12s} skipped: needs at least 2 classes in train and one labelled {eval_split} example")
            continue

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train[train_mask], y_train)

        # align predict_proba columns (some classes may be absent from y_train) to q.classes order
        probs = np.zeros((int(eval_mask.sum()), len(q.classes)))
        probs[:, clf.classes_] = clf.predict_proba(X_eval[eval_mask])

        logits = np.log(np.clip(probs, 1e-12, 1.0))  # full_report expects logits; T=1 softmax(log p) = p
        report = full_report(logits, y_eval, q.classes, temperature=1.0)
        results[q.name] = report
        print(f"{q.name:12s} acc={report['accuracy']:.4f}  macro_f1={report['macro_f1']:.4f}  nll={report['nll']:.4f}")

    out_dir = f"results/{run_name}"
    import os

    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/baseline_metrics{'_final' if args.final else ''}.json"
    with open(out_path, "w") as f:
        json.dump({"split": eval_split, "results": results}, f, indent=2)
    print(f"Saved baseline metrics to {out_path}")


if __name__ == "__main__":
    main()
