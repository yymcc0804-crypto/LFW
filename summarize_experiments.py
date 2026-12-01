"""Summarize completed test evaluations against predeclared research targets."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.metrics import paired_test

SEEDS = (42, 2024, 777)
GROUPS = ("A", "B", "C", "D", "E")
FIELDS = ("tar_at_far_roc_interpolated", "tar_at_calibrated_threshold", "eer", "accuracy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for group in GROUPS:
        for seed in SEEDS:
            path = args.runs / f"{group}_{seed}_test" / "metrics.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["split"] != "test" or record["snapshot"]["group"] != group or record["snapshot"]["seed"] != seed:
                raise ValueError(f"Run metadata does not match expected group and seed: {path}")
            results[group, seed] = {row["occlusion"]: row for row in record["metrics"]}
    ratios = sorted(results["A", 42])
    raw = [dict(group=group, seed=seed, **results[group, seed][ratio])
           for group in GROUPS for seed in SEEDS for ratio in ratios]
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "seed_metrics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(raw[0]))
        writer.writeheader()
        writer.writerows(raw)

    def values(group, ratio, field):
        return np.array([results[group, seed][ratio][field] for seed in SEEDS])

    comparisons = []
    for ratio in ratios:
        for field in FIELDS:
            baseline, improved = values("A", ratio, field), values("E", ratio, field)
            comparisons.append(dict(ratio=ratio, metric=field,
                A_mean=float(baseline.mean()), A_std=float(baseline.std(ddof=1)),
                E_mean=float(improved.mean()), E_std=float(improved.std(ddof=1)),
                **paired_test(baseline, improved)))
    tar_a = values("A", .5, FIELDS[0])
    tar_e = values("E", .5, FIELDS[0])
    eer_delta = values("A", .5, "eer") - values("E", .5, "eer")
    clean_a = values("A", 0, "accuracy")
    clean_e = values("E", 0, "accuracy")
    retention = float(clean_e.mean() / clean_a.mean()) if clean_a.mean() else None
    summary = dict(comparisons=comparisons, acceptance_at_50_percent=dict(
        tar_gain_percentage_points=float((tar_e-tar_a).mean()*100),
        eer_reduction_percentage_points=float(eer_delta.mean()*100),
        clean_retention_percent=100*retention if retention is not None else None,
        tar_target_met=bool((tar_e-tar_a).mean() >= .06),
        eer_target_met=bool(eer_delta.mean() >= .03),
        retention_target_met=retention >= .99 if retention is not None else None))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
