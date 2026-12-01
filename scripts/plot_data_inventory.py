"""Plot measured data counts and duplicate checks from the inventory CSV."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/data"
OUT = ROOT / "outputs/figures"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    source = DATA / "data_inventory.csv"
    with source.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    labels = [row["source_dataset"] for row in rows]
    for ax, field, title in zip(axes, ["images", "duplicate_extra"],
                                 ["已盘点的 JPG 图像", "同来源像素重复图像"], strict=True):
        bars = ax.barh(labels, [int(row[field]) for row in rows], color="#257887")
        ax.invert_yaxis()
        ax.bar_label(bars, padding=3)
        ax.margins(x=.2)
        ax.set(xlabel="图像数（张）", title=title)
    fig.savefig(OUT / "data_inventory.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    audit = json.loads((DATA / "audit_summary.json").read_text(encoding="utf-8"))
    names = {"train": "训练", "validation": "验证", "test": "测试"}
    with (OUT / "dataset_splits.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "images", "identities", "identities_with_multiple_images"])
        for name, counts in audit["splits"].items():
            writer.writerow([name, counts["images"], counts["identities"], counts["identities_with_multiple_images"]])
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, field, label in zip(axes, ["images", "identities"], ["图像数（张）", "身份数（个）"], strict=True):
        bars = ax.bar([names[name] for name in audit["splits"]],
                      [row[field] for row in audit["splits"].values()], color="#257887")
        ax.bar_label(bars, padding=3)
        ax.margins(y=.2)
        ax.set(ylabel=label)
    fig.suptitle("LFW 按身份划分后的数据规模")
    fig.savefig(OUT / "dataset_splits.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    with (OUT / "figure_index.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "title", "image", "data", "script", "experiment"])
        writer.writerow(["D1", "本地数据与重复图像", "data_inventory.png", str(source), __file__, "data_audit"])
        writer.writerow(["D2", "LFW 数据划分", "dataset_splits.png", "dataset_splits.csv", __file__, "data_audit"])


if __name__ == "__main__":
    main()
