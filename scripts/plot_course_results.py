"""Regenerate aggregate course figures and a local, traceable restoration example."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets import Views, prepare
from src.metrics import roc
from src.models import Joint
from src.train import course_config

OUT = ROOT / "experiments/summary/figures"


def save(name, data):
    data.to_csv(OUT / f"{name}.csv", index=False)
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=160)
    plt.close()


def main():
    cfg = course_config()
    OUT.mkdir(parents=True, exist_ok=True)
    curves, matrices, roc_points = [], [], []
    for seed in cfg["seeds"]:
        dest = ROOT / f"experiments/seed_{seed}"
        train = pd.read_csv(dest / "train_metrics.csv")
        val = pd.read_csv(dest / "validation_metrics.csv")
        curves.append(train.merge(val, on="epoch").assign(seed=seed))
        meta = json.loads((dest / "final_metrics.json").read_text())
        matrices.append(np.array(meta["attributes"]["confusion"]))
        ev = ROOT / cfg["runs"] / "formal" / f"E_{seed}" / "evaluation"
        with np.load(ev / "test_restored_3.npz") as preds:
            far, tar, _ = roc(preds["score"], preds["label"])
        # Draw exact coordinates at changes in TAR, retaining both ends of plateaus.
        indices = np.flatnonzero(np.diff(tar))
        keep = np.unique(np.r_[0, indices, indices+1, len(far)-1])
        roc_points.append(pd.DataFrame(dict(seed=seed, far=far[keep], tar=tar[keep])))
    curves = pd.concat(curves)
    for field in ("total", "validation_loss"):
        for seed, block in curves.groupby("seed"):
            plt.plot(block.epoch, block[field], label=str(seed))
        plt.xlabel("Epoch")
        plt.ylabel("Training joint loss" if field == "total" else "Validation structural loss (1 - SSIM)")
        plt.legend()
        save(field, curves[["seed", "epoch", field]])
    points = pd.concat(roc_points)
    for seed, block in points.groupby("seed"):
        plt.plot(block.far, block.tar, label=str(seed))
    plt.xlabel("FAR")
    plt.ylabel("TAR (50% occlusion)")
    plt.legend()
    save("roc", points)
    records = [json.loads((ROOT / f"experiments/seed_{s}/final_metrics.json").read_text()) for s in cfg["seeds"]]
    verification = pd.concat([pd.DataFrame(r["verification"]) for r in records]).query("mode == 'restored'")
    quality = pd.concat([pd.DataFrame(r["restoration"]).assign(seed=s) for s,r in zip(cfg["seeds"], records)]).query("view == 'output'")
    for field, table in [("tar_at_far_roc_interpolated", verification), ("eer", verification),
                         ("psnr_db", quality), ("ssim", quality)]:
        for seed, block in table.groupby("seed"):
            plt.plot(block.ratio, block[field], "o-", label=str(seed))
        plt.xlabel("Target occlusion fraction")
        plt.ylabel(field)
        plt.legend()
        save(field, table[["seed", "ratio", field]])
    labels = records[0]["attributes"]["classes"]
    cm = np.sum(matrices, axis=0)
    plt.imshow(cm, cmap="Blues")
    plt.xticks(range(4), labels)
    plt.yticks(range(4), labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual (summed over three runs)")
    for (i,j), value in np.ndenumerate(cm):
        plt.text(j,i,str(value),ha="center",va="center",color="white" if value>cm.max()/2 else "black")
    save("attribute_confusion", pd.DataFrame(cm, columns=labels).assign(actual=labels))
    summary = pd.read_csv(OUT.parent / "three_seed_summary.csv")
    fields = ["tar_at_far_roc_interpolated", "eer", "auc", "accuracy", "f1", "psnr_db", "ssim", "macro_f1"]
    labels = ["TAR @ FAR 0.001", "EER", "ROC-AUC", "Accuracy", "F1", "PSNR (dB)", "SSIM", "Attribute Macro-F1"]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, field, label in zip(axes.flat, fields, labels):
        ax.bar(summary.seed.astype(str), summary[field], color=["#38598b", "#57856b", "#ad7444"])
        ax.set_title(label)
        ax.set_xlabel("Seed")
    save("three_seed_comparison", summary)
    example(cfg)


@torch.inference_mode()
def example(cfg):
    seed = 42
    state = torch.load(ROOT / cfg["runs"] / "formal/E_42/best.pt", map_location="cpu", weights_only=True)
    model = Joint(cfg["groups"]["E"], cfg["embedding"]).eval()
    model.load_state_dict(state["network"])
    dataset = Views(cfg, prepare(cfg), "test")
    dataset.level = 3
    x,y,_,_ = dataset[0]
    pred = model(x[None].float()/255)[0][0].clamp(0,1)
    folder = ROOT / "outputs/course/example"
    folder.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1,3, figsize=(7,3))
    for ax,t,title in zip(axes,[x,pred,y],["Masked","Restored","Clean"]):
        ax.imshow(t.permute(1,2,0))
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(folder / "restoration.png", bbox_inches="tight")
    plt.close(fig)
    (folder / "source.json").write_text(json.dumps(dict(seed=seed, epoch=state["epoch"], level=0.5,
        original=dataset.rows[0][1]["key"], selection="first test original in sorted cache")), encoding="utf-8")


if __name__ == "__main__":
    main()
