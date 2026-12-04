"""Check release records against local checkpoints, test scores and per-image quality."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, roc_curve, confusion_matrix, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets import checksum
from src.train import course_config


def main():
    cfg = course_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=cfg["seeds"])
    args = parser.parse_args()
    hashes = set()
    for seed in ([args.seed] if args.seed else cfg["seeds"]):
        dest = ROOT / f"experiments/seed_{seed}"
        record = json.loads((dest / "final_metrics.json").read_text())
        run = ROOT / cfg["runs"] / "formal" / f"E_{seed}"
        ev = run / "evaluation"
        digest = checksum(run / "best.pt")
        assert digest == record["checkpoint_sha256"] and digest not in hashes
        hashes.add(digest)
        history = pd.read_csv(dest / "validation_metrics.csv")
        assert len(history) == cfg["epochs"]
        assert history.loc[history.validation_loss.idxmin(), "epoch"] == record["best_epoch"]
        for row in record["verification"]:
            level = cfg["ratios"].index(row["ratio"])
            with np.load(ev / f"test_{row['mode']}_{level}.npz") as data:
                score, target = data["score"], data["label"]
            decision = score >= row["threshold"]
            fpr, tpr, _ = roc_curve(target, score, drop_intermediate=False)
            actual = [np.interp(.001, fpr, tpr), roc_auc_score(target, score), accuracy_score(target, decision),
                      f1_score(target, decision), balanced_accuracy_score(target, decision)]
            gap = fpr + tpr - 1
            crossing = np.searchsorted(gap, 0)
            actual.extend([np.interp(0, gap[crossing-1:crossing+1], fpr[crossing-1:crossing+1]),
                           precision_score(target, decision, zero_division=0), recall_score(target, decision)])
            expected = [row[k] for k in ["tar_at_far_roc_interpolated", "auc", "accuracy", "f1", "balanced_accuracy", "eer", "precision", "recall"]]
            np.testing.assert_allclose(actual, expected, atol=1e-10)
        for row in record["restoration"]:
            level = cfg["ratios"].index(row["ratio"])
            details = pd.read_csv(ev / f"quality_{level}.csv")
            block = details[details.view == row["view"]]
            mse = block.mse.mean()
            if mse:
                np.testing.assert_allclose(-10*np.log10(mse), row["psnr_db"])
            else:
                assert row["psnr_db"] is None
            np.testing.assert_allclose(block.ssim.mean(), row["ssim"])
        cm = np.array(record["attributes"]["confusion"])
        with np.load(ev / "attribute_predictions.npz") as predictions:
            np.testing.assert_array_equal(cm, confusion_matrix(predictions["target"], predictions["predicted"], labels=range(4)))
        macro = (2*cm.diagonal() / (cm.sum(0)+cm.sum(1))).mean()
        np.testing.assert_allclose(macro, record["attributes"]["macro_f1"])
        print(f"Seed {seed}: verified epoch, checkpoint, 12 verification rows, 12 quality rows and Macro-F1", flush=True)


if __name__ == "__main__":
    main()
