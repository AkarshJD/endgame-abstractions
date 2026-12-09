"""
Are KBNK draw-boundary errors learnable by a stronger model class?

Method: 5-fold matched-pair CV comparing DecisionTreeClassifier vs
RandomForestClassifier on identical folds. Key metric: DRAW recall (fidelity).

If RF DRAW recall >> DT DRAW recall: errors were model-class artifacts.
If RF DRAW recall ≈ DT DRAW recall: boundary is genuinely hard (intrinsic).

Both models use min_samples_leaf=50. A third arm, a single tree with
min_samples_leaf=1, separates the leaf-size limit from the model class. The
script also reports how many of the baseline tree's DRAW errors each of the
other two models makes as well.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

FEATURES_CSV = "data/processed/kbnk/features.csv"
LABEL_COL = "wdl"
SKIP_COLS = {"fen", "wdl"}
N_SPLITS = 5
CLASSES = [-2, 0, 2]  # LOSS, DRAW, WIN


def per_class_recall(y_true, y_pred):
    r = recall_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    return {"LOSS": r[0], "DRAW": r[1], "WIN": r[2]}


def main():
    print("Loading features...")
    df = pd.read_csv(FEATURES_CSV)
    feature_cols = [c for c in df.columns if c not in SKIP_COLS]
    X = df[feature_cols].values
    y = df[LABEL_COL].values
    print(f"  {len(X):,} positions, {len(feature_cols)} features")
    print(f"  Class distribution: WIN={( y==2).sum():,}  DRAW={(y==0).sum():,}  LOSS={(y==-2).sum():,}\n")

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    dt_folds = []
    rf_folds = []
    dt1_folds = []
    shared = {"RF": [], "DT1": []}

    for fold, (tr, te) in enumerate(skf.split(X, y)):
        X_tr, X_te = X[tr], X[te]
        y_tr, y_te = y[tr], y[te]

        dt = DecisionTreeClassifier(min_samples_leaf=50, random_state=42)
        dt.fit(X_tr, y_tr)
        dt_pred = dt.predict(X_te)
        dt_rec = per_class_recall(y_te, dt_pred)
        dt_folds.append(dt_rec)

        dt1 = DecisionTreeClassifier(min_samples_leaf=1, random_state=42)
        dt1.fit(X_tr, y_tr)
        dt1_pred = dt1.predict(X_te)
        dt1_rec = per_class_recall(y_te, dt1_pred)
        dt1_folds.append(dt1_rec)

        rf = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=50,
            random_state=42, n_jobs=-1
        )
        rf.fit(X_tr, y_tr)
        rf_pred = rf.predict(X_te)
        rf_rec = per_class_recall(y_te, rf_pred)
        rf_folds.append(rf_rec)

        dt_draw_err = (y_te == 0) & (dt_pred != 0)
        for name, pred in (("RF", rf_pred), ("DT1", dt1_pred)):
            shared[name].append((dt_draw_err & (pred != 0)).sum() / dt_draw_err.sum())

        print(f"Fold {fold + 1}/{N_SPLITS}")
        print(f"  DT   WIN={dt_rec['WIN']:.4f}  DRAW={dt_rec['DRAW']:.4f}  LOSS={dt_rec['LOSS']:.4f}")
        print(f"  RF   WIN={rf_rec['WIN']:.4f}  DRAW={rf_rec['DRAW']:.4f}  LOSS={rf_rec['LOSS']:.4f}")
        print(f"  DT1  WIN={dt1_rec['WIN']:.4f}  DRAW={dt1_rec['DRAW']:.4f}  LOSS={dt1_rec['LOSS']:.4f}")

    print("\n=== SUMMARY (mean ± std over 5 folds) ===")
    for label, folds in [("DecisionTree", dt_folds), ("RandomForest", rf_folds),
                         ("DecisionTree, min_samples_leaf=1", dt1_folds)]:
        wins  = np.array([f["WIN"]  for f in folds])
        draws = np.array([f["DRAW"] for f in folds])
        losses= np.array([f["LOSS"] for f in folds])
        print(f"\n{label}:")
        print(f"  WIN  {wins.mean():.4f} ± {wins.std():.4f}")
        print(f"  DRAW {draws.mean():.4f} ± {draws.std():.4f}")
        print(f"  LOSS {losses.mean():.4f} ± {losses.std():.4f}")

    dt_draw = np.array([f["DRAW"] for f in dt_folds]).mean()
    rf_draw = np.array([f["DRAW"] for f in rf_folds]).mean()
    delta = rf_draw - dt_draw
    print(f"\n=== KEY NUMBER ===")
    print(f"DRAW recall delta (RF - DT): {delta:+.4f}")
    if abs(delta) < 0.003:
        verdict = "NEGLIGIBLE — boundary is intrinsically hard (not model-class artifact)"
    elif delta > 0.01:
        verdict = "RF WINS — errors were model-class artifacts (decision tree underfitting)"
    else:
        verdict = "MARGINAL — ambiguous, interpret carefully"
    print(f"Verdict: {verdict}")

    dt1_draw = np.array([f["DRAW"] for f in dt1_folds]).mean()
    print(f"\nDRAW recall delta (DT min_samples_leaf=1 - DT): {dt1_draw - dt_draw:+.4f}")
    for name in ("RF", "DT1"):
        a = np.array(shared[name])
        print(f"Baseline DT DRAW errors also made by {name}: {a.mean():.1%} ± {a.std():.1%}")


if __name__ == "__main__":
    main()
