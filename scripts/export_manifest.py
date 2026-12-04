"""Export the local course index after checking identity, origin and view uniqueness."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / "outputs/paired/dataset_manifest.csv"
    target = ROOT / "data/manifests/dataset_manifest.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(".tmp")
    identities, originals, images = {}, {}, set()
    with source.open(encoding="utf-8-sig", newline="") as src, pending.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(["image_id", "identity_id", "original_image_id", "mask_type", "occlusion_ratio",
                         "split", "random_seed", "image_path", "occlusion_ratio_actual"])
        for row in csv.DictReader(src):
            if row["quality_status"] != "area_pass":
                continue
            identity, origin, split = row["identity"], row["pair_id"], row["split"]
            if identities.setdefault(identity, split) != split or originals.setdefault(origin, (identity, split)) != (identity, split):
                raise ValueError("Cross-split or inconsistent identity assignment")
            path = Path(row["image_path"])
            if path.stem in images or not path.is_file():
                raise ValueError(f"Duplicate or missing image: {path}")
            images.add(path.stem)
            writer.writerow([path.stem, identity, origin, row["mask_type"] or "clean", row["occlusion_ratio_target"],
                             split, 42, path.relative_to(ROOT).as_posix(), row["occlusion_ratio_actual"]])
    pending.replace(target)
    print(f"{len(images)} views, {len(originals)} originals, {len(identities)} identities")


if __name__ == "__main__":
    main()
