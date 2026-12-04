"""Train the course E model and keep the earliest minimum validation structural loss."""
import argparse
from scripts.train_all import train
from src.datasets import settings, prepare


def course_config():
    cfg = settings()
    cfg["runs"] = "outputs/course/runs"
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=(42, 2024, 777))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = course_config()
    train(cfg, prepare(cfg), "E", args.seed, args.smoke, select_best=True)
