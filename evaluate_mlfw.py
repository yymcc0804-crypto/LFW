"""Evaluate only MLFW pairs whose two identities map to the held-out LFW split."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from evaluate_model import encode
from src.metrics import evaluate
from src.model import FaceEncoder

ROOT = Path(__file__).resolve().parent


def protocol():
    with (ROOT/"outputs/data/dataset_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    identity_split = {row["identity"]: row["split"] for row in rows
                      if row["source_dataset"]=="LFW" and row["split"]}
    external = {row["file_name"]: row for row in rows if row["source_dataset"]=="MLFW-aligned"}
    views, pairs, counts = {}, [], Counter()
    for line in (ROOT/"MLFW/pairs.txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        left, right, label = line.split()
        first, second = external[left], external[right]
        splits = tuple(identity_split.get(row["identity"], "unknown") for row in (first, second))
        counts[",".join((*splits, label))] += 1
        if splits == ("test", "test"):
            if (first["identity"]==second["identity"]) != bool(int(label)):
                raise ValueError(f"Identity label mismatch: {line}")
            pairs.append((left, right, int(label)))
            for row in (first, second):
                views[row["file_name"]] = {**row, "pair_id": row["file_name"]}
    return views, pairs, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    saved = state["snapshot"]
    report = json.loads(args.calibration.read_text(encoding="utf-8"))
    if report["split"]!="validation" or Path(report["checkpoint"])!=args.checkpoint.resolve():
        raise ValueError("Calibration JSON does not match this checkpoint")
    device = torch.device("cpu")
    model = FaceEncoder(saved["model"]["backbone"],saved["model"]["attention"],saved["config"]["embedding_dim"])
    model.load_state_dict(state["model"])
    model.eval()
    views, pairs, counts = protocol()
    features = encode(model, list(views.values()), device)
    scores = [float(features[left] @ features[right]) for left,right,_ in pairs]
    labels = [label for _,_,label in pairs]
    metrics = evaluate(scores, labels, float(report["threshold"]), saved["config"]["target_far"])
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["reference","probe","label","cosine_similarity"])
        writer.writerows([(*pair, score) for pair, score in zip(pairs, scores, strict=True)])
    summary = dict(dataset="MLFW verified subset", pair_count=len(pairs), genuine_count=int(np.sum(labels)),
                   impostor_count=len(pairs)-int(np.sum(labels)), threshold=report["threshold"],
                   checkpoint=str(args.checkpoint.resolve()), categories=dict(counts), metrics=metrics,
                   protocol_note="Both LFW identities mapped to the test split. Synthetic mask benchmark.")
    (args.output/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k!="categories"},indent=2))


if __name__ == "__main__":
    main()
