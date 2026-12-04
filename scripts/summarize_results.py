"""Export course results from completed best-checkpoint evaluations."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets import checksum
from src.train import course_config

DEST = ROOT / "experiments"
FIELDS = ["tar_at_far_roc_interpolated", "eer", "auc", "accuracy", "f1", "psnr_db", "ssim", "macro_f1"]


def export_seed(cfg, seed):
    run = ROOT / cfg["runs"] / "formal" / f"E_{seed}"
    evaluation = run / "evaluation"
    summary = json.loads((evaluation / "summary.json").read_text())
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    snapshot = best["snapshot"]
    if snapshot["seed"] != seed or summary["checkpoint_sha256"] != checksum(run / "best.pt"):
        raise ValueError("Seed or evaluation checkpoint mismatch")
    history = pd.read_json(run / "epochs.jsonl", lines=True)
    epoch = int(history.loc[history.validation_loss.idxmin(), "epoch"])
    if history.epoch.tolist() != list(range(1, cfg["epochs"] + 1)) or epoch != best["epoch"]:
        raise ValueError("Incomplete training or wrong selection")
    dest = DEST / f"seed_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "config.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")
    shutil.copyfile(run / "epochs.jsonl", dest / "train.log")
    history[["epoch", "train_images", "identity", "reconstruction", "consistency", "attribute",
             "total", "learning_rate", "seconds", "gpu_mib"]].to_csv(dest / "train_metrics.csv", index=False)
    history[["epoch", "val_images", "validation_loss", "validation_ssim", "validation_cos",
             "validation_attr_accuracy"]].to_csv(dest / "validation_metrics.csv", index=False)
    (dest / "best_model_epoch.txt").write_text(f"{epoch}\n", encoding="utf-8")
    verification = pd.read_csv(evaluation / "verification.csv")
    restoration = pd.read_csv(evaluation / "restoration.csv")
    row = verification.query("mode == 'restored' and ratio == 0.5").iloc[0].to_dict()
    quality = restoration.query("view == 'output' and ratio == 0.5").iloc[0]
    row.update(psnr_db=quality.psnr_db, ssim=quality.ssim, macro_f1=summary["attributes"]["macro_f1"])
    record = dict(status="complete", best_epoch=epoch, selection="minimum 50% validation 1-SSIM",
                  verification=verification.to_dict("records"), restoration=json.loads(restoration.to_json(orient="records", double_precision=15)), **summary)
    (dest / "final_metrics.json").write_text(json.dumps(record, allow_nan=False, indent=2), encoding="utf-8")
    return {"seed": seed, "best_epoch": epoch, **{key: row[key] for key in FIELDS}}


def aggregate(from_records=False):
    cfg = course_config()
    if not from_records:
        for seed in cfg["seeds"]:
            export_seed(cfg, seed)
    records = []
    for seed in cfg["seeds"]:
        record = json.loads((DEST / f"seed_{seed}/final_metrics.json").read_text())
        v = next(row for row in record["verification"] if row["mode"] == "restored" and row["ratio"] == 0.5)
        q = next(row for row in record["restoration"] if row["view"] == "output" and row["ratio"] == 0.5)
        merged = {**v, **q, "macro_f1": record["attributes"]["macro_f1"]}
        records.append({"seed": seed, "best_epoch": record["best_epoch"], **{k: merged[k] for k in FIELDS}})
    out = DEST / "summary"
    out.mkdir(exist_ok=True)
    frame = pd.DataFrame(records)
    frame.to_csv(out / "three_seed_summary.csv", index=False)
    frame[FIELDS].agg(["mean", "std"]).T.rename_axis("metric").to_csv(out / "three_seed_mean_std.csv")
    raw, restored = [], []
    for seed in cfg["seeds"]:
        record = json.loads((DEST / f"seed_{seed}/final_metrics.json").read_text())
        values = pd.DataFrame(record["verification"]).query("ratio == 0.5").set_index("mode")
        raw.append(values.loc["raw", FIELDS[0]])
        restored.append(values.loc["restored", FIELDS[0]])
    delta = np.subtract(restored, raw)
    p = float(ttest_rel(restored, raw).pvalue) if delta.std() else (1.0 if not delta.any() else None)
    test = dict(metric=FIELDS[0], ratio=0.5, contrast="restored minus raw, same E checkpoint",
                method="two-sided paired t-test", seeds=cfg["seeds"], n=len(records),
                differences=delta.tolist(), mean_difference=delta.mean(), p=p)
    (out / "statistical_tests.json").write_text(json.dumps(test, allow_nan=False, indent=2), encoding="utf-8")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 2024, 777))
    parser.add_argument("--from-records", action="store_true", help="Use the checked-in result records")
    args = parser.parse_args()
    if args.seed:
        print(export_seed(course_config(), args.seed))
    else:
        aggregate(args.from_records)
