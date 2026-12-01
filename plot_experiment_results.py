"""Collect completed real runs for manuscript tables and figures."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "outputs/runs"
FIGURES = ROOT / "outputs/figures"
SEEDS = (42, 2024, 777)
GROUPS = ("A", "B", "C", "D", "E", "SE", "E_no_attention", "E_resnet50")
FIELDS = {"accuracy": "验证准确率", "tar_at_far_roc_interpolated": "TAR@FAR=0.001",
          "eer": "等错误率", "balanced_accuracy": "平衡准确率"}


def main():
    report = {}
    records = []
    for group in GROUPS:
        completed = []
        for seed in SEEDS:
            path = RUNS / f"{group}_{seed}_test" / "metrics.json"
            if path.exists():
                item = json.loads(path.read_text(encoding="utf-8"))
                records.extend(dict(group=group, seed=seed, **row) for row in item["metrics"])
                completed.append(item)
        if completed:
            report[group] = completed
    if not records:
        raise SystemExit("Formal test reports are not available")
    FIGURES.mkdir(parents=True, exist_ok=True)
    output = ROOT / "outputs/metrics"
    output.mkdir(parents=True, exist_ok=True)
    table = output / "all_completed_test_metrics.csv"
    with table.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    index = []
    for field, label in FIELDS.items():
        if any(field not in row for row in records):
            continue
        fig, ax = plt.subplots()
        for group, runs in report.items():
            values = np.array([[row[field] for row in run["metrics"]] for run in runs]) * 100
            levels = np.array([row["occlusion"] for row in runs[0]["metrics"]]) * 100
            deviation = values.std(axis=0, ddof=1) if len(runs)>1 else None
            ax.errorbar(levels, values.mean(axis=0), yerr=deviation, marker="o", capsize=3,
                        label=f"{group}（{len(runs)} 个种子）")
        ax.set(xlabel="遮挡面积（%）", ylabel=f"{label}（%）", title=f"遮挡面积与{label}")
        ax.legend(fontsize=8)
        filename = f"all_{field}.png"
        fig.savefig(FIGURES / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
        index.append([f"R{len(index)+1}",label,filename,str(table),__file__,"正式测试"])
    file_index = FIGURES/"figure_index.csv"
    with file_index.open(encoding="utf-8-sig",newline="") as file:
        prior = list(csv.reader(file))
    with file_index.open("w",encoding="utf-8-sig",newline="") as file:
        writer = csv.writer(file)
        writer.writerows([row for row in prior if not row[0].startswith("R")] + index)


if __name__ == "__main__":
    main()
