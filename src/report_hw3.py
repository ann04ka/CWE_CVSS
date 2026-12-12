"""Recalculate metrics from published frozen predictions and text-group IDs."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from baselines.common import METRIC_CLASSES, METRICS, cvss31_score


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as source:
        writer = csv.DictWriter(source, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_vector(vector):
    fields = dict(part.split(":") for part in vector.split("/") if not part.startswith("CVSS:"))
    if set(fields) != set(METRICS):
        raise ValueError(f"Incomplete vector {vector}")
    if any(fields[m] not in METRIC_CLASSES[m] for m in METRICS):
        raise ValueError(f"Invalid vector {vector}")
    return fields


def bootstrap_values(values, groups):
    unique, indices = np.unique(groups, return_inverse=True)
    sums = np.zeros((len(unique), values.shape[1]))
    np.add.at(sums, indices, values)
    rng = np.random.default_rng(42)
    results = []
    for _ in range(1000):
        total = sums[rng.integers(0, len(unique), len(unique))].sum(axis=0)
        results.append(
            [
                total[0] / total[1],
                total[2] / total[1],
                total[3] / total[4] if total[4] else np.nan,
            ]
        )
    intervals = np.nanpercentile(results, [2.5, 97.5], axis=0)
    return intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("docs/modeling"))
    args = parser.parse_args()
    batches = defaultdict(list)
    with gzip.open(args.data_dir / "predictions.csv.gz", "rt", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            batches[row["model"], row["dataset"]].append(row)
    summaries, components, classes, confusion, errors = [], [], [], [], []
    arrays = {}
    for (model, dataset), rows in sorted(batches.items()):
        ids = [row["cve_id"] for row in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate IDs in {model}/{dataset}")
        truth = [parse_vector(row["true_vector"]) for row in rows]
        prediction = [parse_vector(row["pred_vector"]) for row in rows]
        true_scores = np.array([cvss31_score(row) for row in truth])
        pred_scores = np.array([cvss31_score(row) for row in prediction])
        exact = np.array([t == p for t, p in zip(truth, prediction)], dtype=float)
        absolute_error = np.abs(true_scores - pred_scores)
        critical = true_scores >= 9
        missed = critical & (pred_scores < 9)
        values = np.column_stack((exact, np.ones(len(rows)), absolute_error, missed, critical))
        groups = [row["text_group"] for row in rows]
        ci = bootstrap_values(values, groups)
        arrays[model, dataset] = (ids, groups, [row["true_vector"] for row in rows], values)
        macro_f1, accuracy = [], []
        for metric in METRICS:
            labels = METRIC_CLASSES[metric]
            yt = [row[metric] for row in truth]
            yp = [row[metric] for row in prediction]
            precision, recall, f1, support = precision_recall_fscore_support(
                yt, yp, labels=labels, zero_division=0
            )
            acc = float(np.mean(np.array(yt) == np.array(yp)))
            accuracy.append(acc)
            macro_f1.append(float(np.mean(f1)))
            components.append(
                dict(
                    model=model,
                    dataset=dataset,
                    metric=metric,
                    accuracy=acc,
                    macro_f1=float(np.mean(f1)),
                )
            )
            matrix = confusion_matrix(yt, yp, labels=labels)
            for idx, label in enumerate(labels):
                classes.append(
                    dict(
                        model=model,
                        dataset=dataset,
                        metric=metric,
                        label=label,
                        precision=precision[idx],
                        recall=recall[idx],
                        f1=f1[idx],
                        support=int(support[idx]),
                    )
                )
                for jdx, predicted in enumerate(labels):
                    confusion.append(
                        dict(
                            model=model,
                            dataset=dataset,
                            metric=metric,
                            truth=label,
                            prediction=predicted,
                            count=int(matrix[idx, jdx]),
                        )
                    )
        summaries.append(
            dict(
                model=model,
                dataset=dataset,
                n=len(rows),
                mean_accuracy=float(np.mean(accuracy)),
                mean_macro_f1=float(np.mean(macro_f1)),
                exact_match=float(exact.mean()),
                exact_match_ci_low=ci[0, 0],
                exact_match_ci_high=ci[1, 0],
                score_mae=float(absolute_error.mean()),
                score_mae_ci_low=ci[0, 1],
                score_mae_ci_high=ci[1, 1],
                critical_fn=int(missed.sum()),
                critical_n=int(critical.sum()),
                critical_fnr=float(missed.sum() / critical.sum()) if critical.any() else None,
                critical_fnr_ci_low=ci[0, 2],
                critical_fnr_ci_high=ci[1, 2],
            )
        )
        for idx in np.flatnonzero(missed)[:10]:
            errors.append(
                dict(
                    model=model,
                    dataset=dataset,
                    cve_id=ids[idx],
                    true_vector=rows[idx]["true_vector"],
                    pred_vector=rows[idx]["pred_vector"],
                    true_score=true_scores[idx],
                    pred_score=pred_scores[idx],
                )
            )
    deltas = []
    for dataset in sorted({dataset for _, dataset in arrays}):
        ids1, groups1, truth1, values1 = arrays["B1", dataset]
        ids2, groups2, truth2, values2 = arrays["B2", dataset]
        if ids1 != ids2 or groups1 != groups2 or truth1 != truth2:
            raise ValueError(f"Models evaluated on different cohorts: {dataset}")
        difference = values2.copy()
        difference[:, [0, 2, 3]] -= values1[:, [0, 2, 3]]
        ci = bootstrap_values(difference, groups1)
        total = difference.sum(axis=0)
        deltas.append(
            dict(
                dataset=dataset,
                exact_match_delta=total[0] / total[1],
                exact_match_ci_low=ci[0, 0],
                exact_match_ci_high=ci[1, 0],
                score_mae_delta=total[2] / total[1],
                score_mae_ci_low=ci[0, 1],
                score_mae_ci_high=ci[1, 1],
                critical_fnr_delta=total[3] / total[4] if total[4] else None,
                critical_fnr_ci_low=ci[0, 2],
                critical_fnr_ci_high=ci[1, 2],
            )
        )
    for name, rows in (
        ("metrics", summaries),
        ("components", components),
        ("classes", classes),
        ("confusion", confusion),
        ("critical_errors", errors),
        ("paired_deltas", deltas),
    ):
        write_csv(args.data_dir / f"{name}.csv", rows)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
