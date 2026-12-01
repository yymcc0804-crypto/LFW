"""Draw observed verification errors from saved scores and calibration thresholds."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "outputs/runs"
OUT = ROOT / "outputs/figures"
CONDITIONS = (50, 80)


def main():
    manifest = ROOT / "outputs/paired/dataset_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        paths = {(row["pair_id"], round(float(row["occlusion_ratio_target"])*100)): row["image_path"]
                 for row in csv.DictReader(file) if row["split"]=="test" and row["quality_status"]=="area_pass"}
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    extracted = []
    for run in ("A_42_test", "E_42_test"):
        folder = RUNS / run
        if not (folder / "metrics.json").is_file():
            continue
        report = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
        threshold = float(report["threshold"])
        for condition in CONDITIONS:
            score_archive = folder / f"test_scores_{condition}.npz"
            with np.load(score_archive) as data:
                labels, scores = data["label"], data["score"]
                for category, indices in (("false_accept", np.flatnonzero((labels==0)&(scores>=threshold))),
                                          ("false_reject", np.flatnonzero((labels==1)&(scores<threshold)))):
                    if not len(indices):
                        continue
                    candidate_scores = scores[indices]
                    order = candidate_scores.argmax() if category=="false_accept" else candidate_scores.argmin()
                    position = indices[order]
                    left, right = data["keys"][[data["left"][position], data["right"][position]]]
                    reference, probe = paths[(left, 0)], paths[(right, condition)]
                    filename = f"{run}_{condition}_{category}.png"
                    extracted.append(dict(run=run, ratio=condition, category=category, score=float(scores[position]),
                                          threshold=threshold, reference=reference, probe=probe,
                                          prediction_source=str(score_archive), figure=filename))
                    fig, axes = plt.subplots(1, 2, figsize=(6, 3.5), layout="constrained")
                    for axis, path, title in zip(axes, (reference, probe),
                                                 ("无遮挡参考图", f"{condition}% 遮挡探测图"), strict=True):
                        with Image.open(path) as image:
                            axis.imshow(image)
                        axis.set_title(title)
                        axis.axis("off")
                    result = "误接受" if category=="false_accept" else "误拒绝"
                    fig.suptitle(f"{run} {result}样本\n相似度 {scores[position]:.6f}，校准阈值 {threshold:.6f}")
                    fig.savefig(OUT/filename, dpi=300)
                    plt.close(fig)
    if extracted:
        with (OUT/"verification_failures.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(extracted[0]))
            writer.writeheader()
            writer.writerows(extracted)
        index_path = OUT/"figure_index.csv"
        with index_path.open(encoding="utf-8-sig", newline="") as file:
            prior = [row for row in csv.reader(file) if not row[0].startswith("F")]
        with index_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerows(prior)
            for i,row in enumerate(extracted,1):
                writer.writerow([f"F{i}", row["category"], row["figure"],
                                 row["prediction_source"], __file__, row["run"]])


if __name__ == "__main__":
    main()
