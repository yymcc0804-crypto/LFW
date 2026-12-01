"""Train a configured model on the identity-isolated paired dataset."""
import argparse
import csv
import json
import random
import time
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import PILToTensor

from src.losses import ArcFace, contrastive
from src.model import FaceEncoder


class PairedDataset(Dataset):
    def __init__(self, rows, split, identities, mode):
        originals = defaultdict(dict)
        for row in rows:
            if row["split"] == split and row["quality_status"] == "area_pass":
                originals[row["pair_id"]][float(row["occlusion_ratio_target"])] = row
        self.records = []
        self.mode = mode
        for views in originals.values():
            if 0 not in views:
                continue
            clean = views[0]
            label = identities[clean["identity"]]
            candidates = [clean] if mode == "clean" else [view for ratio, view in views.items() if ratio > 0]
            self.records.extend((clean["image_path"], masked["image_path"], label) for masked in candidates)
        if not self.records:
            raise ValueError(f"No valid {split} records for {mode}")
        self.tensor = PILToTensor()

    def load(self, path):
        with Image.open(path) as image:
            return self.tensor(image.convert("RGB"))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        clean, probe, label = self.records[index]
        image = self.load(probe)
        return (self.load(clean) if self.mode == "paired" else image), image, label


def train(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    config = yaml.safe_load(Path("configs/experiments.yaml").read_text(encoding="utf-8-sig"))
    if args.seed not in config["seeds"]:
        raise ValueError("Seed must be one of the configured experiment seeds")
    group = dict(config["groups"][args.group])
    if args.group == "E":
        if args.attention is None or args.weight not in config["consistency"]["lambdas"]:
            raise ValueError("Group E needs an explicit attention candidate and allowed lambda")
        group["attention"] = args.attention
    if args.backbone:
        group["backbone"] = args.backbone
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(device).total_memory > 12 * 2**30:
        raise RuntimeError("Select a CUDA device with at most 12 GiB")
    with args.manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    train_ids = sorted({row["identity"] for row in rows if row["split"] == "train" and row["quality_status"] == "area_pass"})
    identities = {name: i for i, name in enumerate(train_ids)}
    datasets = PairedDataset(rows, "train", identities, group["training"])
    batch = config["effective_batch_size"]
    loader = DataLoader(datasets, batch_size=batch, shuffle=True, drop_last=True, pin_memory=True,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    if not len(loader):
        raise ValueError(f"Training requires at least {batch} eligible records")
    model = FaceEncoder(group["backbone"], group["attention"], config["embedding_dim"]).to(device)
    head = ArcFace(config["embedding_dim"], len(identities), **config["arcface"]).to(device)
    hyper = config["training"]
    optimizer = torch.optim.SGD([*model.parameters(), *head.parameters()], lr=hyper["learning_rate"],
                                momentum=hyper["momentum"], weight_decay=hyper["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    epochs = args.epochs or hyper["epochs"]
    snapshot = dict(seed=args.seed, group=args.group, model=group, lambda_weight=args.weight,
                    config=config, epochs=epochs, manifest=str(args.manifest.resolve()),
                    torch_version=str(torch.__version__), device=torch.cuda.get_device_name(device))
    snapshot["deterministic_algorithms"] = True
    snapshot["workers"] = args.workers
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_file = args.output / "checkpoint.pt"
    log_file = args.output / "epochs.jsonl"
    first_epoch = 1
    history = []
    if checkpoint_file.exists():
        checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
        if checkpoint["snapshot"] != snapshot:
            raise ValueError(f"Existing checkpoint used a different configuration: {checkpoint_file}")
        model.load_state_dict(checkpoint["model"])
        head.load_state_dict(checkpoint["head"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        history = checkpoint["history"]
        first_epoch = checkpoint["epoch"] + 1
    (args.output / "config.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    with log_file.open("w", encoding="utf-8") as log:
        for previous in history:
            log.write(json.dumps(previous) + "\n")
        log.flush()
        for epoch in range(first_epoch, epochs + 1):
            torch.manual_seed(args.seed * 100_000 + epoch)
            start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            totals = torch.zeros(3, device=device)
            for clean, probe, labels in loader:
                clean, probe, labels = [item.to(device, non_blocking=True) for item in (clean, probe, labels)]
                probe = probe.float().mul_(2 / 255).sub_(1)
                if group["training"] == "paired":
                    clean = clean.float().mul_(2 / 255).sub_(1)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda"):
                    embedding = model(probe)
                    main_loss = head(embedding, labels)
                    auxiliary = main_loss.new_zeros(())
                    if group["training"] == "paired":
                        clean_embedding = model(clean)
                if group["training"] == "paired":
                    auxiliary, _, _ = contrastive(clean_embedding, embedding, labels, labels, config["consistency"]["margin"])
                total = main_loss + args.weight * auxiliary
                scaler.scale(total).backward()
                scaler.step(optimizer)
                scaler.update()
                totals += torch.stack((main_loss.detach(), auxiliary.detach(), total.detach()))
            values = (totals / len(loader)).tolist()
            report = dict(epoch=epoch, arcface_loss=values[0], consistency_loss=values[1], train_loss=values[2],
                          elapsed_seconds=time.perf_counter()-start, gpu_peak_mib=torch.cuda.max_memory_allocated(device)/2**20,
                          learning_rate=optimizer.param_groups[0]["lr"])
            history.append(report)
            log.write(json.dumps(report) + "\n")
            log.flush()
            pending = args.output / "checkpoint.tmp"
            torch.save(dict(model=model.state_dict(), head=head.state_dict(), optimizer=optimizer.state_dict(),
                            scaler=scaler.state_dict(), epoch=epoch, snapshot=snapshot, history=history), pending)
            pending.replace(args.output / "checkpoint.pt")
            print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--group", required=True, choices=("A", "B", "C", "D", "E", "SE"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--attention", choices=("eca", "cbam", "se", "none"))
    parser.add_argument("--weight", type=float, default=0.0)
    parser.add_argument("--backbone", choices=("resnet18", "resnet50"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--workers", type=int, default=2)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
