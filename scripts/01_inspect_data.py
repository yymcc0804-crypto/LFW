"""Audit local images without modifying source datasets."""
import csv
import hashlib
import io
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/data"
LFW = ROOT / "9ebd6-main/9ebd6-main/lfw.zip"
SOURCES = {
    "LFW": LFW,
    "MLFW-origin": ROOT / "MLFW/origin",
    "MLFW-aligned": ROOT / "MLFW/aligned",
    "lfw_masked": ROOT / "lfw_masked/lfw_masked",
}
FER = ROOT / "LFW-emotion-dataset/LFW-emotion-dataset/data"
SOURCES.update({p.stem: p for p in sorted(FER.glob("*.zip"))})


def images(path):
    if path.is_dir():
        for image in sorted(path.glob("*.jpg")):
            yield image.name, image.read_bytes()
    else:
        with ZipFile(path) as archive:
            for info in archive.infolist():
                if info.filename.lower().endswith(".jpg") and "__MACOSX" not in info.filename:
                    yield info.filename, archive.read(info)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    rows, inventory = [], []
    known = {}
    hashes = defaultdict(set)
    for source, path in SOURCES.items():
        dimensions, observed = Counter(), Counter()
        source_rows = []
        if source != "LFW" and not path.exists():
            continue
        for name, payload in images(path):
            item = PurePosixPath(name)
            identity = item.parent.name if source == "LFW" else ""
            if identity:
                known[item.name] = identity
            match = re.fullmatch(r"(.+_\d{4})_\d{4}\.jpg", item.name)
            origin = match[1] + ".jpg" if match and source.startswith("MLFW") else item.name
            identity = identity or (known.get(origin, "") if source != "lfw_masked" else "")
            status, digest = "decoded", ""
            try:
                with Image.open(io.BytesIO(payload)) as image:
                    rgb = image.convert("RGB")
                    dimensions[f"{rgb.width}x{rgb.height}"] += 1
                    digest = hashlib.sha256(f"{rgb.size}".encode() + rgb.tobytes()).hexdigest()
            except (OSError, ValueError):
                status = "decode_failed"
            if digest:
                observed[digest] += 1
                hashes[digest].add(source)
            uri = str(path / name) if path.is_dir() else f"{path}!/{name}"
            source_rows.append(dict(image_path=uri, identity=identity, split="",
                source_dataset=source, pair_id=f"LFW/{origin}" if identity else "",
                occlusion_ratio_target="", occlusion_ratio_actual="", mask_type="",
                mask_status={"LFW":"unmasked_candidate", "LFW-FER":"unmasked_candidate",
                    "M-LFW-FER":"synthetic", "M-LFW-FER-face-cut":"synthetic"}.get(source,"unverified"),
                landmark_status="not_run", quality_status=status, pixel_sha256=digest,
                file_name=item.name, original_name=origin if identity else ""))
        rows.extend(source_rows)
        inventory.append(dict(source_dataset=source, path=str(path), images=len(source_rows),
            decoded=sum(r["quality_status"]=="decoded" for r in source_rows),
            decode_failed=sum(r["quality_status"]=="decode_failed" for r in source_rows),
            duplicate_extra=sum(n-1 for n in observed.values()),
            identities=len({r["identity"] for r in source_rows if r["identity"]}),
            mapped_images=sum(bool(r["identity"]) for r in source_rows),
            dimensions=json.dumps(dimensions, sort_keys=True)))
    base = [r for r in rows if r["source_dataset"] == "LFW"]
    by_hash = defaultdict(set)
    for row in base:
        if row["pixel_sha256"]:
            by_hash[row["pixel_sha256"]].add(row["identity"])
    conflicts = {digest for digest, identities in by_hash.items() if len(identities)>1}
    usable = [r for r in base if r["pixel_sha256"] and r["pixel_sha256"] not in conflicts]
    identities = sorted({r["identity"] for r in usable})
    random.Random(42).shuffle(identities)
    n = len(identities)
    assignment = {name: ("train" if i<int(.8*n) else "validation" if i<int(.9*n) else "test")
                  for i,name in enumerate(identities)}
    seen = set()
    for row in base:
        digest = row["pixel_sha256"]
        if digest in conflicts:
            row["quality_status"] = "cross_identity_duplicate"
        elif digest and digest not in seen:
            row["split"] = assignment[row["identity"]]
            seen.add(digest)
        elif digest:
            row["quality_status"] = "duplicate"
    split = {s: dict(images=sum(r["split"]==s for r in base),
                     identities=sum(value==s for value in assignment.values()),
                     identities_with_multiple_images=sum(v>=2 for v in
                         Counter(r["identity"] for r in base if r["split"]==s).values()))
             for s in ("train","validation","test")}
    for field in ("identity","pixel_sha256","pair_id"):
        groups = [{r[field] for r in base if r["split"]==s} for s in split]
        assert all(not a.intersection(b) for i,a in enumerate(groups) for b in groups[i+1:])
    mlfw = {s:{r["file_name"]:r for r in rows if r["source_dataset"]==s}
            for s in ("MLFW-origin","MLFW-aligned")}
    protocol = Counter()
    pairs_path = ROOT / "MLFW/pairs.txt"
    for line in (pairs_path.read_text(encoding="utf-8-sig").splitlines() if pairs_path.exists() else []):
        first, second, label = line.split()
        protocol[f"label_{label}"] += 1
        for source, mapping in mlfw.items():
            left, right = mapping.get(first), mapping.get(second)
            if not left or not right:
                protocol[f"{source}_missing_pairs"] += 1
            elif left["identity"] and right["identity"]:
                protocol[f"{source}_mapped_pairs"] += 1
                protocol[f"{source}_label_conflicts"] += (left["identity"] == right["identity"]) != (label=="1")
    result = dict(splits=split, cross_identity_duplicate_hashes=len(conflicts),
                  cross_source_pixel_hashes=sum(len(s)>1 for s in hashes.values()),
                  mlfw_protocol=dict(protocol),
                  mlfw_origin_aligned_shared_names=len(mlfw["MLFW-origin"].keys() & mlfw["MLFW-aligned"].keys()))
    write_csv(DATA / "data_inventory.csv", inventory)
    write_csv(DATA / "dataset_manifest.csv", rows)
    (DATA / "audit_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(dict(inventory=inventory, **result), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
