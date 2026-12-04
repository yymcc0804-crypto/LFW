"""Verify generated files, six-view grouping, and measured occlusion errors."""
import csv
import hashlib
import json
import statistics
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = Path(sys.argv[1])
    folder = manifest.parent
    seen = defaultdict(set)
    errors = defaultdict(list)
    identities = defaultdict(set)
    attempts = set()
    failures = []
    masked = 0
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            pair_id = row["pair_id"]
            attempts.add(pair_id)
            if row["landmark_status"] != "ok":
                failures.append(row)
                continue
            ratio = float(row["occlusion_ratio_target"])
            actual = float(row["occlusion_ratio_actual"])
            error = abs(ratio-actual)
            errors[row["split"], ratio, row["mask_type"]].append(error)
            if row["quality_status"] != "area_pass":
                continue
            path = Path(row["image_path"])
            if not path.is_file():
                raise FileNotFoundError(path)
            if ratio in seen[pair_id]:
                raise ValueError(f"Duplicate condition for {pair_id}: {ratio}")
            seen[pair_id].add(ratio)
            identities[row["split"]].add(row["identity"])
            masked += ratio > 0
    if any(identities[a] & identities[b] for a,b in (("train","validation"),("train","test"),("validation","test"))):
        raise ValueError("Cross-split identity overlap")
    with manifest.open("rb") as file:
        manifest_sha = hashlib.file_digest(file, "sha256").hexdigest()
    summary = dict(attempted=len(attempts), failed_landmarks=len(failures), detected=len(attempts)-len(failures),
                   complete_six_view_originals=sum(len(ratios)==6 for ratios in seen.values()),
                   passed_masked_pairs=masked, manifest_sha256=manifest_sha,
                   max_area_error_percentage_points=max(max(values) for values in errors.values())*100)
    with (folder/"coverage_error.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split","target","template","images","mean_error_pp","max_error_pp","out_of_tolerance"])
        for (split,ratio,template), values in sorted(errors.items()):
            writer.writerow([split,ratio,template,len(values),statistics.mean(values)*100,
                             max(values)*100,sum(absolute>.03 for absolute in values)])
    if failures:
        with (folder/"landmark_failures.csv").open("w",encoding="utf-8-sig",newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(failures[0]))
            writer.writeheader()
            writer.writerows(failures)
    metadata = dict(source_audit=ROOT.joinpath("outputs/data/dataset_manifest.csv").as_posix(),
                    config=ROOT.joinpath("configs/experiments.yaml").read_text(encoding="utf-8-sig"),
                    mask_selection="sha256(pair_id) first 8 hex digits + condition index mod 3",
                    dlib_detector_upsample=1, seed_for_split_and_pilot=42, aligned_size=[112,112],
                    tolerance_percentage_points=3,
                    area="nonzero alpha in landmark polygon intersected with valid warped source pixels",
                    weights=json.loads(ROOT.joinpath("models/landmarks/integrity.json").read_text(encoding="utf-8")))
    (folder/"build_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    (folder/"coverage_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei","SimHei","DejaVu Sans"]
    fig, ax = plt.subplots()
    ax.hist([value*100 for values in errors.values() for value in values], bins=30)
    ax.axvline(3, color="red", linestyle="--")
    ax.set(title="实际遮挡面积绝对误差", xlabel="绝对误差（百分点）", ylabel="图像数")
    fig.savefig(folder/"coverage_error.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    if folder.resolve() != (ROOT / "outputs/paired").resolve():
        print(json.dumps(summary, indent=2))
        return
    figures = ROOT / "outputs/figures"
    figures.mkdir(parents=True, exist_ok=True)
    shutil.copy2(folder / "coverage_error.png", figures / "coverage_error.png")
    examples = sorted((ROOT / "outputs/landmark_test").glob("sample_*.png"))
    index = figures / "figure_index.csv"
    existing = [["id","title","figure","source","script","stage"]]
    if index.exists():
        with index.open(encoding="utf-8-sig", newline="") as file:
            existing = [row for row in csv.reader(file) if not row[0].startswith("P")]
    with index.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerows(existing)
        writer.writerow(["P1", "遮挡面积绝对误差", "coverage_error.png", str(manifest), __file__, "data_build"])
        for number, example in enumerate(examples, start=2):
            destination = figures / ("landmarks_" + example.name)
            shutil.copy2(example, destination)
            writer.writerow([f"P{number}", "关键点与六档遮挡", destination.name,
                             str(example.parent / "landmarks.json"),
                             "scripts/test_landmarks.py", "pilot"])
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
