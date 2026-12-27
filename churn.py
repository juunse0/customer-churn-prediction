"""Evaluate next-month cancellation risk at a fixed outreach budget."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["hours_watched", "age", "family_account", "email_click_rate"]
TARGET = "cancelled_next_month"


def demo():
    """Generate a separate fictional dataset to exercise the pipeline."""
    rng = np.random.default_rng(91)
    hours = rng.gamma(3, 12, 500)
    age = rng.integers(18, 81, 500)
    family = rng.binomial(1, .45, 500)
    clicks = rng.beta(2, 12, 500) * 100
    log_odds = .8 - hours / 35 - .5 * family - clicks / 40
    labels = rng.binomial(1, 1 / (1 + np.exp(-log_odds)))
    return pd.DataFrame(dict(zip(FEATURES + [TARGET], [hours, age, family, clicks, labels])))


def expected_hits(y, p, k):
    """At the cutoff, average over uniformly random selections from tied scores."""
    cutoff = np.sort(p)[-k]
    above = p > cutoff
    return y[above].sum() + (k - above.sum()) * y[p == cutoff].mean()


def evaluate(df):
    data = df[FEATURES + [TARGET]].apply(pd.to_numeric)
    if not np.isfinite(data).all().all() or data.duplicated().any():
        raise ValueError("Check missing, infinite or duplicate rows")
    if (not data.family_account.isin([0, 1]).all()
            or not data.email_click_rate.between(0, 100).all()
            or (data[["hours_watched", "age"]] < 0).any().any()
            or set(data[TARGET]) != {0, 1} or data[TARGET].value_counts().min() < 5):
        raise ValueError("Check input ranges and supply at least five rows per class")
    y = data[TARGET].to_numpy()
    models = {
        "Base rate": DummyClassifier(strategy="prior"),
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression()),
        "Tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=42)
    }
    rows = []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train, test) in enumerate(folds.split(data, y), 1):
        k = max(1, len(test) // 5)
        for name, model in models.items():
            x = data[FEATURES]
            model.fit(x.iloc[train], y[train])
            p = model.predict_proba(x.iloc[test])[:, 1]
            hits = expected_hits(y[test], p, k)
            rows.append(dict(model=name, fold=fold, contacts=k, hits=hits,
                             cancellations=y[test].sum(), precision=hits/k,
                             brier=brier_score_loss(y[test], p),
                             auc=roc_auc_score(y[test], p),
                             ap=average_precision_score(y[test], p)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, help="Omit to run the generated demo")
    parser.add_argument("--out", type=Path, help="Optional new CSV for fold metrics")
    args = parser.parse_args()
    print("Input CSV" if args.csv else "Generated demo only")
    results = evaluate(pd.read_csv(args.csv) if args.csv else demo())
    print(results.groupby("model").mean().drop(columns="fold").round(4).to_string())
    if args.out:
        results.to_csv(args.out, index=False, mode="x", float_format="%.8f")
