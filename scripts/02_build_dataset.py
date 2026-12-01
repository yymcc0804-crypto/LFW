"""Build reproducible masked and clean pairs from the audited identity splits."""
import argparse
import csv
import hashlib
import io
import sys
from pathlib import Path
from zipfile import ZipFile

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.occlusion import LandmarkDetector, align, synthesize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "paired")
    parser.add_argument("--limit", type=int, help="Process only this many originals for a pilot.")
    args = parser.parse_args()
    detector = LandmarkDetector(args.weights)
    ratios = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text(encoding="utf-8-sig"))["occlusion_ratios"]
    with (ROOT / "outputs/data/dataset_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        originals = [row for row in csv.DictReader(file) if row["source_dataset"] == "LFW" and row["split"]]
    if not originals:
        raise ValueError("No eligible LFW images in audit manifest")
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        originals = originals[:args.limit]
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = args.output / "dataset_manifest.csv"
    names = [*originals[0], "input_image_path", "reason"]
    count = 0
    archive_path = originals[0]["image_path"].split("!/", 1)[0]
    with ZipFile(archive_path) as archive, manifest.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=names)
        writer.writeheader()
        for row in originals:
            source = row["image_path"]
            try:
                member = source.split("!/", 1)[1]
                with Image.open(io.BytesIO(archive.read(member))) as image:
                    clean, points = align(image.convert("RGB"), detector(image))
            except (OSError, ValueError, RuntimeError) as error:
                writer.writerow({**row, "input_image_path": source, "reason": str(error),
                                 "quality_status": "failed", "landmark_status": "failed"})
                continue
            templates = ("surgical", "n95", "cloth")
            key = hashlib.sha256(row["pair_id"].encode()).hexdigest()
            directory = args.output / "images" / row["split"]
            directory.mkdir(parents=True, exist_ok=True)
            for index, ratio in enumerate(ratios):
                mask_type = templates[(int(key[:8], 16) + index) % len(templates)]
                image, actual, passed = synthesize(clean, points, ratio, mask_type)
                filename = directory / f"{key}_{round(ratio * 100):02}.png"
                image.save(filename)
                writer.writerow({**row, "image_path": str(filename.resolve()), "input_image_path": source,
                                 "occlusion_ratio_target": ratio, "occlusion_ratio_actual": actual,
                                 "mask_type": mask_type if ratio else "", "reason": "",
                                 "mask_status": "procedural" if ratio else "clean", "landmark_status": "ok",
                                 "quality_status": "area_pass" if passed else "area_fail"})
                count += int(ratio > 0 and passed)
    print(f"Originals attempted: {len(originals)}. Masked pairs passing area tolerance: {count}.")


if __name__ == "__main__":
    main()
