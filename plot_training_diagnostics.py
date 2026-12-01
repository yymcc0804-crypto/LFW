"""Plot per-run training diagnostics and model response maps on audited images."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.transforms import ToTensor

from src.model import CBAM, ECA, SE, FaceEncoder

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "outputs/runs"


@torch.inference_mode()
def attention_example(checkpoint, folder, image_path):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    snapshot = state["snapshot"]
    config = snapshot["model"]
    if config["attention"] == "none":
        return
    model = FaceEncoder(config["backbone"], config["attention"], snapshot["config"]["embedding_dim"])
    model.load_state_dict(state["model"])
    model.eval()
    maps = {}

    def capture(name):
        def hook(module, inputs, output):
            response = output.sigmoid() if isinstance(module, torch.nn.Conv2d) else output.abs().mean(1, keepdim=True)
            maps[name] = response.squeeze().detach().numpy()
        return hook

    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (SE, ECA, CBAM)):
            hooks.append(module.register_forward_hook(capture(name)))
        if isinstance(module, CBAM):
            hooks.append(module.spatial.register_forward_hook(capture(name + ".spatial")))
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    model(ToTensor()(image).mul(2).sub(1).unsqueeze(0))
    for handle in hooks:
        handle.remove()
    last = next(reversed(maps))
    names = [last]
    spatial = next((name for name in reversed(maps) if name.endswith(".spatial")), None)
    if spatial:
        names.append(spatial)
    fig, axes = plt.subplots(1, 1+len(names), figsize=(3*(1+len(names)), 3), layout="constrained")
    axes[0].imshow(image)
    axes[0].set_title("遮挡输入")
    for ax, name in zip(axes[1:], names, strict=True):
        heat = Image.fromarray(maps[name]).resize(image.size, Image.Resampling.BILINEAR)
        ax.imshow(image)
        overlay = ax.imshow(heat, cmap="magma", alpha=.54)
        ax.set_title("空间注意力" if name.endswith(".spatial") else "特征响应")
        fig.colorbar(overlay, ax=ax, shrink=.62)
        np_path = folder / f"response_{name}.csv"
        with np_path.open("w", encoding="utf-8", newline="") as file:
            csv.writer(file).writerows(maps[name])
    for ax in axes:
        ax.axis("off")
    fig.savefig(folder/"attention.png", dpi=300)
    plt.close(fig)
    (folder/"attention_source.json").write_text(json.dumps(dict(checkpoint=str(checkpoint), image=image_path, layers=names), indent=2), encoding="utf-8")


def main():
    torch.set_num_threads(2)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    manifest = ROOT/"outputs/paired/dataset_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        example = next(row["image_path"] for row in csv.DictReader(file)
                       if row["split"]=="validation" and row["occlusion_ratio_target"]=="0.5" and row["quality_status"]=="area_pass")
    for source in sorted(RUNS.glob("*/epochs.jsonl")):
        checkpoint = source.parent/"checkpoint.pt"
        if not checkpoint.exists():
            continue
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        rows = state["history"]
        if state["epoch"] != state["snapshot"]["epochs"]:
            continue
        folder = ROOT/"outputs/figures/training"/source.parent.name
        folder.mkdir(parents=True, exist_ok=True)
        with (folder/"epochs.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
        charts = [("arcface_loss", "ArcFace 损失"), ("consistency_loss", "一致性损失"),
                  ("train_loss", "总损失"), ("elapsed_seconds", "单轮耗时（秒）")]
        for ax, (field, label) in zip(axes.flat, charts, strict=True):
            ax.plot([row["epoch"] for row in rows], [row[field] for row in rows], marker=".")
            ax.set(xlabel="训练轮次", ylabel=label)
        fig.suptitle(source.parent.name)
        fig.savefig(folder/"training.png", dpi=300)
        plt.close(fig)
        attention_example(checkpoint, folder, example)


if __name__ == "__main__":
    main()
