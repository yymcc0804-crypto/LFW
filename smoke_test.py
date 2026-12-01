"""CPU integration check using actual, identity-labeled LFW archive members."""
import argparse
import csv
import time
import io
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from PIL import Image
from torchvision.transforms import ToTensor

from src.losses import ArcFace
from src.metrics import calibration_threshold, evaluate, roc
from src.model import FaceEncoder

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "outputs/data"


def sample(rows, split, archive, identity_count):
    people = defaultdict(list)
    for row in rows:
        if row["split"] == split:
            people[row["identity"]].append(row["image_path"].split("!/", 1)[1])
    selected = [(identity, items[:2]) for identity, items in sorted(people.items()) if len(items) >= 2][:identity_count]
    images, ids, paths = [], [], []
    for index, (_, items) in enumerate(selected):
        for item in items:
            with Image.open(io.BytesIO(archive.read(item))) as image:
                images.append(ToTensor()(image.convert("RGB")).mul(2).sub(1))
            ids.append(index)
            paths.append(item)
    return torch.stack(images), torch.tensor(ids), paths


@torch.inference_mode()
def score(model, sample_data):
    images, ids, paths = sample_data
    embeddings = model(images.to(next(model.parameters()).device)).cpu()
    return [{"left": paths[a], "right": paths[b], "label": int(ids[a] == ids[b]),
             "score": float(embeddings[a] @ embeddings[b])}
            for a, b in combinations(range(len(ids)), 2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    output = ROOT / ("outputs/smoke_cuda" if args.device == "cuda" else "outputs/smoke")
    torch.set_num_threads(2)
    config = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text(encoding="utf-8-sig"))
    torch.manual_seed(config["seeds"][0])
    output.mkdir(parents=True, exist_ok=True)
    with (DATA / "dataset_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    archive_path = next(row["image_path"].split("!/", 1)[0] for row in rows if row["source_dataset"] == "LFW")
    with ZipFile(archive_path) as archive:
        train_identities = config["effective_batch_size"] // 2 if args.device == "cuda" else 2
        train = sample(rows, "train", archive, train_identities)
        validation = sample(rows, "validation", archive, 2)
        test = sample(rows, "test", archive, 2)
    model = FaceEncoder("resnet18", "none", config["embedding_dim"]).to(device)
    head = ArcFace(config["embedding_dim"], train_identities, **config["arcface"]).to(device)
    optimizer = torch.optim.SGD([*model.parameters(), *head.parameters()], lr=.01)
    cuda = args.device == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    with torch.autocast(device_type=args.device, enabled=cuda):
        loss = head(model(train[0].to(device)), train[1].to(device))
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    if cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    checkpoint = output / "checkpoint.pt"
    torch.save(dict(model=model.state_dict(), head=head.state_dict(), optimizer=optimizer.state_dict()), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    model.eval()
    for split, samples in (("validation", validation), ("test", test)):
        records = score(model, samples)
        with (output / f"{split}_pairs.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        scores = [r["score"] for r in records]
        labels = [r["label"] for r in records]
        if split == "validation":
            threshold = calibration_threshold(scores, labels, config["target_far"])
    metrics = evaluate(scores, labels, threshold, config["target_far"])
    metrics.update(status="diagnostic_only", device=args.device, train_images=len(train[0]), train_loss=float(loss.detach()),
                   elapsed_seconds=elapsed, torch_version=str(torch.__version__),
                   gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else None)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    far, tar, _ = roc(scores, labels)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    fig, ax = plt.subplots()
    ax.plot(far, tar, marker="o")
    ax.set(xlabel="错误接受率", ylabel="正确接受率", title=f"真实图像 {args.device.upper()} 冒烟测试 ROC")
    fig.savefig(output / "roc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
