"""Evaluate identity-disjoint validation or test pairs at every occlusion level."""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import ToTensor

from src.metrics import calibration_threshold, evaluate, occlusion_knee, roc
from src.model import FaceEncoder
from src.protocol import verification_pairs


@torch.inference_mode()
def encode(model, views, device):
    embeddings = {}
    transform = ToTensor()
    for start in range(0, len(views), 32):
        batch = views[start:start+32]
        images = []
        for row in batch:
            with Image.open(row["image_path"]) as image:
                images.append(transform(image.convert("RGB")).mul(2).sub(1))
        results = model(torch.stack(images).to(device)).cpu().numpy()
        embeddings.update((row["pair_id"], result) for row, result in zip(batch, results, strict=True))
    return embeddings



@torch.inference_mode()
def benchmark(model, source, device):
    with Image.open(source) as image:
        sample = ToTensor()(image.convert("RGB")).mul(2).sub(1).unsqueeze(0).to(device)
    for _ in range(20):
        model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(100):
        model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    return dict(parameters_m=sum(p.numel() for p in model.parameters())/1e6,
                single_image_ms=(time.perf_counter()-start)*10, preprocessing=False,
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                warmup=20, iterations=100, input_shape=list(sample.shape))


def make_figures(output, result, metrics):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    fig, ax = plt.subplots()
    for ratio, scores, labels in result:
        far, tar, _ = roc(scores, labels)
        ax.plot(far, tar, label=f"{ratio:.0%}")
    ax.set(xlabel="错误接受率", ylabel="正确接受率", title="六档口罩遮挡验证 ROC")
    ax.legend(title="遮挡比例")
    fig.savefig(output / "roc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot([row["occlusion"]*100 for row in metrics], [row["accuracy"]*100 for row in metrics], "o-")
    ax.axhline(90, linestyle=":", color="gray")
    ax.axhline(80, linestyle=":", color="gray")
    ax.set(xlabel="遮挡比例（%）", ylabel="验证准确率（%）", title="遮挡比例与验证准确率")
    fig.savefig(output / "occlusion_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    snapshot = checkpoint["snapshot"]
    config = snapshot["config"]
    device = torch.device(args.device)
    selected = snapshot["model"]
    model = FaceEncoder(selected["backbone"], selected["attention"], config["embedding_dim"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    with Path(snapshot["manifest"]).open(encoding="utf-8-sig", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["quality_status"] == "area_pass"]
    args.output.mkdir(parents=True, exist_ok=False)
    result = []
    far = config["target_far"]
    ratios = config["occlusion_ratios"]
    for split in dict.fromkeys(("validation", args.split)):
        groups = {ratio: [row for row in rows if row["split"] == split and
                           float(row["occlusion_ratio_target"]) == ratio] for ratio in ratios}
        common = set.intersection(*({row["pair_id"] for row in group} for group in groups.values()))
        groups = {ratio: [row for row in group if row["pair_id"] in common] for ratio, group in groups.items()}
        reference = encode(model, groups[0], device)
        keys, left, right, labels = verification_pairs(groups[0], groups[0])
        reference_arrays = np.stack([reference[key] for key in keys])
        for ratio in (ratios if split == args.split else [0.5]):
            probes = encode(model, groups[ratio], device) if ratio else reference
            probe_arrays = np.stack([probes[key] for key in keys])
            scores = np.empty(len(left), dtype=np.float32)
            for start in range(0, len(left), 8192):
                block = slice(start, start+8192)
                scores[block] = np.einsum("ij,ij->i", reference_arrays[left[block]], probe_arrays[right[block]])
            if split == "validation" and ratio == 0.5:
                threshold = calibration_threshold(scores, labels, far)
            score_path = args.output / f"{split}_scores_{round(100*ratio):02}.npz"
            np.savez_compressed(score_path, keys=keys, left=left, right=right, label=labels, score=scores)
            if split == args.split:
                result.append((ratio, scores, labels))
    metrics = [dict(occlusion=ratio, **evaluate(scores, labels, threshold, far)) for ratio, scores, labels in result]
    knee = occlusion_knee(ratios, [item["accuracy"] for item in metrics])
    report = dict(split=args.split, checkpoint=str(args.checkpoint.resolve()), snapshot=snapshot,
                  threshold=threshold if np.isfinite(threshold) else "inf", calibration_occlusion=0.5, metrics=metrics, knee=knee)
    report["efficiency"] = benchmark(model, groups[0][0]["image_path"], device)
    make_figures(args.output, result, metrics)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
