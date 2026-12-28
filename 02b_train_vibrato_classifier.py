#!/usr/bin/env python3
"""
train_vibrato_classifier.py

Trains the vibrato / non-vibrato decision tree on the expert ratings of the
Wooding/Nix vibrato database and writes out the decision points.

The rating data itself is NOT written to any output, so the outputs can be
published without the database:

    vibrato_rules.txt         human-readable rules + cross-validated accuracy
    vibrato_classifier.json   tree structure and thresholds (no training data,
                              no per-node sample counts) for use in the pipeline
    vibrato_classifier.joblib the fitted scikit-learn model (optional, --save-model).
                              NOTE: a fitted tree stores weighted class totals per
                              node (aggregates of the ratings); share it only if
                              that is acceptable to the database authors.

Usage:
    python train_vibrato_classifier.py
        (uses RandiWoodingDatabase.csv next to this script; outputs go there too)
    python train_vibrato_classifier.py other.csv --out-dir classifier --save-model
    python train_vibrato_classifier.py --features extent
        (extent only; writes vibrato_classifier_extent.json / vibrato_rules_extent.txt,
         so the rate + extent outputs are not overwritten)
    python train_vibrato_classifier.py --features extent --max-depth 1
        (a single extent threshold)
    python train_vibrato_classifier.py --features extent --raters pro
        (extent only, majority vote of the pro/semi-pro singers only;
         writes vibrato_classifier_extent_pro.json)
"""

import os
import json
import argparse
from datetime import date

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score

FEATURE_SETS = {                                     # database column -> name used in the outputs
    "rate+extent": {"RATE (HZ)": "rate_hz", "EXTENT (CENTS)": "extent_cents"},
    "extent":      {"EXTENT (CENTS)": "extent_cents"},
    "rate":        {"RATE (HZ)": "rate_hz"},
}
FEATURES = list(FEATURE_SETS["rate+extent"])          # set in main() from --features
FEATURE_NAMES = list(FEATURE_SETS["rate+extent"].values())
RATER_SETS = {                                       # --raters
    "experts": ["PRO/SEMI-PRO", "VOICE INSTRUCTOR", "CHORAL DIRECTOR", "SPEECH PATH"],
    "pro": ["PRO/SEMI-PRO"],
    "all": ["STUDENT", "PRO/SEMI-PRO", "VOICE INSTRUCTOR", "CHORAL DIRECTOR", "SPEECH PATH"],
}
EXPERT_GROUPS = RATER_SETS["experts"]                 # set in main() from --raters
MAX_DEPTH = 2
N_SPLITS = 5
SEED = 42


def load_and_label(csv_path):
    df = pd.read_csv(csv_path)
    # Database extents are peak-to-peak; the pipeline uses mean-to-peak.
    df["EXTENT (CENTS)"] = df["EXTENT (CENTS)"] / 2
    df["EXPERT COUNT YES"] = sum(df[f"{g} COUNT YES"] for g in EXPERT_GROUPS)
    df["EXPERT COUNT NO"] = sum(df[f"{g} COUNT NO"] for g in EXPERT_GROUPS)
    df["EXPERT TOTAL"] = sum(df[f"{g} TOTAL"] for g in EXPERT_GROUPS)
    # Majority vote of expert listeners: 1 = vibrato, 0 = non-vibrato
    df["EXPERT VIBRATO LABEL"] = (df["EXPERT COUNT YES"] > df["EXPERT COUNT NO"]).astype(int)
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["EXPERT VIBRATO LABEL"].to_numpy()
    w = df["EXPERT TOTAL"].to_numpy(dtype=float)
    return X, y, w


def make_model():
    # random_state fixes tie-breaking between equally good splits
    return DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=0)


def cv_accuracy_all_sets(csv_path):
    """CV accuracy of every feature set (same folds), to compare what rate adds."""
    global FEATURES, FEATURE_NAMES
    keep = FEATURES, FEATURE_NAMES
    out = {}
    for name, cols in FEATURE_SETS.items():
        FEATURES, FEATURE_NAMES = list(cols), list(cols.values())
        X, y, w = load_and_label(csv_path)
        out[name] = cross_validate(X, y, w)[:2]
    FEATURES, FEATURE_NAMES = keep
    return out


def cross_validate(X, y, w):
    kf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    acc = []
    for tr, te in kf.split(X, y):
        m = make_model().fit(X[tr], y[tr], sample_weight=w[tr])
        acc.append(accuracy_score(y[te], m.predict(X[te])))
    return float(np.mean(acc)), float(np.std(acc)), acc


def tree_to_dict(model):
    """Tree structure with thresholds and leaf decisions only (no counts)."""
    t = model.tree_

    def node(i):
        if t.children_left[i] == -1:   # leaf
            label = int(model.classes_[np.argmax(t.value[i][0])])
            return {"leaf": True, "label": label,
                    "decision": "vibrato" if label == 1 else "non-vibrato"}
        return {"leaf": False,
                "feature": FEATURE_NAMES[t.feature[i]],
                "threshold": round(float(t.threshold[i]), 4),
                "if_less_or_equal": node(t.children_left[i]),
                "if_greater": node(t.children_right[i])}
    return node(0)


def decision_paths(d, conds=()):
    """List of (conditions, decision) for every leaf."""
    if d["leaf"]:
        return [(list(conds), d["decision"])]
    f, th = d["feature"], d["threshold"]
    return (decision_paths(d["if_less_or_equal"], conds + (f"{f} <= {th:g}",)) +
            decision_paths(d["if_greater"], conds + (f"{f} > {th:g}",)))


def predict_from_dict(d, values):
    """Pure-Python classifier from the JSON rules (what the pipeline would use).
    values: {"rate_hz": ..., "extent_cents": ...}; only the features in the tree are used."""
    while not d["leaf"]:
        d = d["if_less_or_equal"] if values[d["feature"]] <= d["threshold"] else d["if_greater"]
    return d["label"]


def main():
    global FEATURES, FEATURE_NAMES, MAX_DEPTH, EXPERT_GROUPS
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("csv", nargs="?", default=os.path.join(here, "RandiWoodingDatabase.csv"),
                    help="rating database (default: RandiWoodingDatabase.csv next to this script)")
    ap.add_argument("--out-dir", default=here, help="folder for the outputs (default: script folder)")
    ap.add_argument("--save-model", action="store_true",
                    help="also save the fitted sklearn model (contains per-node totals)")
    ap.add_argument("--features", choices=list(FEATURE_SETS), default="rate+extent",
                    help="predictors (default rate+extent)")
    ap.add_argument("--max-depth", type=int, default=MAX_DEPTH,
                    help=f"tree depth (default {MAX_DEPTH})")
    ap.add_argument("--raters", choices=list(RATER_SETS), default="experts",
                    help="listener groups whose majority vote is the label: experts (pro/semi-pro, "
                         "voice instructors, choral directors, speech pathologists; default), "
                         "pro (pro/semi-pro singers only), all (experts + students)")
    args = ap.parse_args()
    EXPERT_GROUPS = RATER_SETS[args.raters]
    os.makedirs(args.out_dir, exist_ok=True)

    MAX_DEPTH = args.max_depth
    comparison = cv_accuracy_all_sets(args.csv)          # same depth, every feature set
    FEATURES = list(FEATURE_SETS[args.features])
    FEATURE_NAMES = list(FEATURE_SETS[args.features].values())
    suffix = ("" if args.features == "rate+extent" else "_" + args.features.replace("+", "_")) \
        + ("" if MAX_DEPTH == 2 else f"_depth{MAX_DEPTH}") \
        + ("" if args.raters == "experts" else f"_{args.raters}")

    X, y, w = load_and_label(args.csv)
    mean_acc, std_acc, folds = cross_validate(X, y, w)
    model = make_model().fit(X, y, sample_weight=w)    # final model on all stimuli
    rules = tree_to_dict(model)

    # sanity check: JSON rules reproduce the sklearn model on the training stimuli
    rule_pred = np.array([predict_from_dict(rules, dict(zip(FEATURE_NAMES, row))) for row in X])
    assert np.array_equal(rule_pred, model.predict(X)), "JSON rules disagree with model"

    meta = {
        "description": "Vibrato/non-vibrato decision tree trained on perceptual ratings of the "
                       "Wooding/Nix vibrato database (majority vote of: "
                       + ", ".join(g.lower() for g in EXPERT_GROUPS)
                       + "; weighted by the number of their ratings).",
        "raters": EXPERT_GROUPS,
        "features": {k: v for k, v in {
                         "rate_hz": "vibrato rate (Hz)",
                         "extent_cents": "vibrato extent, mean-to-peak (cents) "
                                         "= database peak-to-peak / 2"}.items()
                     if k in FEATURE_NAMES},
        "max_depth": MAX_DEPTH,
        "n_stimuli": int(len(y)),
        "cv": {"folds": N_SPLITS, "seed": SEED,
               "accuracy_mean": round(mean_acc, 3), "accuracy_sd": round(std_acc, 3)},
        "sklearn_version": sklearn.__version__,
        "created": date.today().isoformat(),
        "tree": rules,
    }
    with open(os.path.join(args.out_dir, f"vibrato_classifier{suffix}.json"), "w") as f:
        json.dump(meta, f, indent=2)

    paths = decision_paths(rules)
    thresholds = sorted({(d["feature"], d["threshold"]) for d in _internal_nodes(rules)})
    lines = [
        "Vibrato classifier (decision tree, max_depth=%d, features: %s)"
        % (MAX_DEPTH, ", ".join(FEATURE_NAMES)),
        "Raters (majority vote): " + ", ".join(EXPERT_GROUPS),
        "Trained on %d stimuli; %d-fold stratified CV accuracy = %.3f (SD %.3f)"
        % (len(y), N_SPLITS, mean_acc, std_acc),
        "", "CV accuracy of each feature set at max_depth=%d (same folds):" % MAX_DEPTH,
        *[f"  {k:12s} {m:.3f} (SD {sd:.3f})" for k, (m, sd) in comparison.items()],
        "", "Decision points:",
        *[f"  {f} split at {th:g}" for f, th in thresholds],
        "", "Rules (one per leaf):",
        *[f"  IF {' AND '.join(c) if c else 'always'} -> {dec}" for c, dec in paths],
        "", "scikit-learn representation:",
        export_text(model, feature_names=FEATURE_NAMES, decimals=4),
    ]
    text = "\n".join(lines)
    with open(os.path.join(args.out_dir, f"vibrato_rules{suffix}.txt"), "w") as f:
        f.write(text + "\n")
    # print(text)
    # terminal: only the fitted rule (the full report is in the rules file)
    print(f"Vibrato classifier (max_depth={MAX_DEPTH}, features: {', '.join(FEATURE_NAMES)}; "
          f"raters: {', '.join(EXPERT_GROUPS)})")
    for c, dec in paths:
        print(f"  IF {' AND '.join(c) if c else 'always'} -> {dec}")
    print(#f"CV accuracy {mean_acc:.3f} (SD {std_acc:.3f}); "
          f"written: vibrato_classifier{suffix}.json, vibrato_rules{suffix}.txt")

    if args.save_model:
        import joblib
        joblib.dump(model, os.path.join(args.out_dir, f"vibrato_classifier{suffix}.joblib"))
        print("model saved (contains per-node weighted class totals)")


def _internal_nodes(d):
    if d["leaf"]:
        return []
    return [d] + _internal_nodes(d["if_less_or_equal"]) + _internal_nodes(d["if_greater"])


if __name__ == "__main__":
    main()
