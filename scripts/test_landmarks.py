"""Sample real LFW faces and plot all six occlusion levels and landmarks."""
import csv
import io
import json
import random
import sys
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.occlusion import LandmarkDetector, align, synthesize


def main():
    config = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text(encoding="utf-8-sig"))
    seed = config["seeds"][0]
    ratios = config["occlusion_ratios"]
    output = ROOT / "outputs/landmark_test"
    output.mkdir(parents=True, exist_ok=True)
    detector = LandmarkDetector(ROOT / "models/landmarks/shape_predictor_68_face_landmarks.dat")
    with (ROOT / "outputs/data/dataset_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        eligible = [row for row in csv.DictReader(file) if row["source_dataset"] == "LFW" and row["split"]]
    sample = random.Random(seed).sample(eligible, 24)
    records, successes = [], 0
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    with ZipFile(sample[0]["image_path"].split("!/", 1)[0]) as archive:
        for index, row in enumerate(sample):
            member = row["image_path"].split("!/", 1)[1]
            with Image.open(io.BytesIO(archive.read(member))) as opened:
                image = opened.convert("RGB")
            try:
                points = detector(image)
                clean, aligned_points = align(image, points)
            except (ValueError, RuntimeError) as exc:
                records.append(dict(sample=index, source=member, detected=False, error=str(exc)))
                continue
            successes += 1
            records.append(dict(sample=index, source=member, detected=True,
                                points=points.tolist(), aligned_points=aligned_points.tolist()))
            if successes > 6:
                continue
            fig, axes = plt.subplots(2, 4, figsize=(10, 5), layout="constrained")
            axes = axes.flatten()
            axes[0].imshow(image)
            axes[0].set_title("原图与 68 点")
            for start, end, color in [(0, 17, "cyan"), (17, 27, "orange"),
                                      (27, 36, "lime"), (36, 48, "yellow"), (48, 68, "magenta")]:
                axes[0].scatter(*points[start:end].T, color=color, s=6)
            axes[1].imshow(clean)
            axes[1].set_title("对齐与 68 点")
            axes[1].scatter(*aligned_points.T, color="cyan", s=5)
            template = ("surgical", "n95", "cloth")[(successes-1) % 3]
            for axis, ratio in zip(axes[2:], ratios, strict=True):
                image_view, actual, passed = synthesize(clean, aligned_points, ratio, template)
                records[-1].setdefault("coverage", []).append(
                    dict(target=ratio, actual=actual, passed=passed, template=template))
                axis.imshow(image_view)
                axis.set_title(f"目标 {ratio:.0%} / 实测 {actual:.1%}")
            for axis in axes:
                axis.axis("off")
            fig.savefig(output / f"sample_{index:02}.png", dpi=200, bbox_inches="tight")
            plt.close(fig)
    report = dict(seed=seed, sampled=len(sample), detected=successes, samples=records)
    (output / "landmarks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key:value for key,value in report.items() if key != "samples"}))
    if not successes or any(not view["passed"] for item in records for view in item.get("coverage", [])):
        raise SystemExit("Landmark or coverage pilot failed")


if __name__ == "__main__":
    main()
