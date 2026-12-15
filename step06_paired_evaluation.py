import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from metrics import pr_auc

MODELS = ("LR", "RF", "XGBoost", "GradientBoosting", "LightGBM")
METHODS = ("G0", "G1", "G2", "G3")
PAIRS = (("G1", "G0"), ("G2", "G0"), ("G3", "G0"), ("G3", "G1"), ("G3", "G2"))
REGION = ("Top1_POD", "Top3_POD", "Top5_POD", "Top10_POD", "Top20_POD",
          "POD70_required_area_ratio", "POD80_required_area_ratio", "Spatial_AUC")


def metrics(y, p):
    predicted = p >= 0.5
    tp = np.sum((y == 1) & predicted)
    fp = np.sum((y == 0) & predicted)
    fn = np.sum((y == 1) & ~predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return np.array([roc_auc_score(y, p), pr_auc(y, p),
                     2.0 * precision * recall / (precision + recall) if precision + recall else 0.0,
                     tp / (tp + fp + fn) if tp + fp + fn else 0,
                     tp / (tp + fn), fp / (tp + fp) if tp + fp else 0,
                     np.mean((y - p) ** 2)])


def summarize(draws):
    n = len(draws)
    lower = (np.count_nonzero(draws <= 0) + 1) / (n + 1)
    upper = (np.count_nonzero(draws >= 0) + 1) / (n + 1)
    return dict(bootstrap_mean=np.mean(draws), bootstrap_median=np.median(draws),
                ci_low=np.quantile(draws, 0.025), ci_high=np.quantile(draws, 0.975),
                p_two_sided=min(1, 2 * min(lower, upper)), bootstrap_count=n)


def mcnemar_comparisons(samples):
    if samples.duplicated(["sample_id", "method", "model"]).any():
        raise ValueError("Duplicate sample predictions")
    rows = []
    for model in MODELS:
        part = samples.loc[(samples.model == model) & samples.method.isin(["G0", "G3"])]
        wide = part.pivot(index="sample_id", columns="method", values="probability")
        labels = part.groupby("sample_id").y_true
        if set(wide.columns) != {"G0", "G3"} or wide.isna().any().any() or labels.nunique().max() != 1:
            raise ValueError("G0 and G3 predictions or labels do not match")
        y = labels.first().reindex(wide.index).to_numpy()
        if not set(np.unique(y)) <= {0, 1}:
            raise ValueError("Labels must be binary")
        p = wide.to_numpy(float)
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError("Predictions must be finite probabilities")
        correct = (p >= 0.5) == y[:, None]
        loss = int(np.sum(correct[:, 0] & ~correct[:, 1]))
        gain = int(np.sum(~correct[:, 0] & correct[:, 1]))
        n = loss + gain
        rows.append(dict(model=model, reference="G0", method="G3", threshold=0.5,
                         g0_correct_g3_wrong=loss, g0_wrong_g3_correct=gain,
                         discordant=n, p_exact_two_sided=binomtest(gain, n, 0.5).pvalue if n else 1.0))
    return pd.DataFrame(rows)


def evaluate(samples, region, iterations, seed):
    if iterations < 1:
        raise ValueError("iterations must be positive")
    names = ("ROC_AUC", "PR_AUC", "F1", "CSI", "POD", "FAR", "MSE")
    if samples.duplicated(["sample_id", "method", "model"]).any():
        raise ValueError("Duplicate sample predictions")
    order = samples.loc[(samples.method == "G0") & (samples.model == "LR"), "sample_id"]
    if set(order) != set(samples.sample_id):
        raise ValueError("Sample IDs differ between methods")
    wide = samples.pivot(index="sample_id", columns=["method", "model"], values="probability").reindex(order)
    labels = samples.groupby("sample_id").y_true
    if labels.nunique().max() != 1 or wide.isna().any().any():
        raise ValueError("Samples or labels do not match")
    y = labels.first().reindex(wide.index).to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both classes are required")
    rng = np.random.default_rng(seed)
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    indices = np.concatenate([rng.choice(neg, (iterations, len(neg))),
                              rng.choice(pos, (iterations, len(pos)))], axis=1)
    cache = {}
    for method in METHODS:
        for model in MODELS:
            p = wide[(method, model)].to_numpy()
            if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
                raise ValueError("Predictions must be finite probabilities")
            cache[method, model] = np.array([metrics(y[idx], p[idx]) for idx in indices])
        cache[method, "FiveModelMean"] = np.mean([cache[method, model] for model in MODELS], axis=0)
    rows = []
    for method, reference in PAIRS:
        for model in (*MODELS, "FiveModelMean"):
            diff = cache[method, model] - cache[reference, model]
            for i, name in enumerate(names):
                sign = -1 if name in ("FAR", "MSE") else 1
                rows.append(dict(method=method, reference=reference, model=model, metric=name,
                                 **summarize(sign * diff[:, i])))
    sample_pairs = pd.DataFrame(rows)
    dates = sorted(region.event_date.unique())
    draw = np.random.default_rng(seed + 1).integers(0, len(dates), (iterations, len(dates)))
    cache = {}
    for method in METHODS:
        for model in MODELS:
            frame = region[(region.method == method) & (region.model == model)]
            if frame.event_date.duplicated().any() or set(frame.event_date) != set(dates):
                raise ValueError("Regional dates do not match")
            counts = frame.set_index("event_date").loc[dates, "n_slide_grids"].to_numpy()
            if method == "G0" and model == "LR":
                reference_counts = counts
            elif not np.array_equal(counts, reference_counts):
                raise ValueError("Regional observation counts do not match")
            matrix = frame.set_index("event_date").loc[dates, list(REGION)].to_numpy(float)
            cache[method, model] = np.nanmean(matrix[draw], axis=1)
        cache[method, "FiveModelMean"] = np.mean([cache[method, model] for model in MODELS], axis=0)
    rows = []
    for method, reference in PAIRS:
        for model in (*MODELS, "FiveModelMean"):
            diff = cache[method, model] - cache[reference, model]
            for i, name in enumerate(REGION):
                sign = -1 if "required_area" in name else 1
                rows.append(dict(method=method, reference=reference, model=model, metric=name,
                                 **summarize(sign * diff[:, i])))
    return sample_pairs, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, nargs="+", required=True)
    parser.add_argument("--region", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260927)
    args = parser.parse_args()
    samples = pd.concat([pd.read_csv(path, dtype={"sample_id": str}) for path in args.samples], ignore_index=True)
    region = pd.concat([pd.read_csv(path) for path in args.region], ignore_index=True)
    sample, regional = evaluate(samples, region, args.iterations, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    sample.to_csv(args.output_dir / "sample_pairs.csv", index=False)
    regional.to_csv(args.output_dir / "regional_pairs.csv", index=False)
    mcnemar_comparisons(samples).to_csv(args.output_dir / "mcnemar_G3_vs_G0.csv", index=False)


if __name__ == "__main__":
    main()
