"""Evaluate the validation-selected course checkpoints."""
import argparse
import torch
from scripts.evaluate_all import run
from src.datasets import ROOT, prepare
from src.train import course_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 2024, 777))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cfg = course_config()
    index = prepare(cfg)
    for seed in ([args.seed] if args.seed else cfg["seeds"]):
        folder = ROOT / cfg["runs"] / ("smoke" if args.smoke else "formal") / f"E_{seed}"
        run(cfg, index, folder / "best.pt", args.smoke)
