"""Schedule core candidates using validation scores before any test evaluation."""
import argparse
from datetime import datetime
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def run(script, *arguments):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, arguments)], cwd=ROOT, check=True)


def validation_score(directory):
    record = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    if record["split"] != "validation":
        raise ValueError(f"Selection requires a validation report: {directory}")
    return next(row["tar_at_far_roc_interpolated"] for row in record["metrics"] if row["occlusion"] == .5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=ROOT / "outputs/runs")
    args = parser.parse_args()
    manifest, runs = args.manifest.resolve(), args.runs.resolve()
    if not manifest.is_file():
        parser.error(f"Build the paired dataset first: {manifest}")
    config = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text(encoding="utf-8-sig"))
    seeds = config["seeds"]
    weights = config["consistency"]["lambdas"]

    def evaluate_once(output, destination, split):
        if not (destination/"metrics.json").exists():
            if destination.exists():
                destination.rename(destination.with_name(f"{destination.name}_partial_{datetime.now():%Y%m%d%H%M%S}"))
            run("evaluate_model.py", "--checkpoint", output/"checkpoint.pt",
                "--output", destination, "--split", split)

    def fit(name, group, seed, *extra):
        output = runs / name
        run("train_model.py", "--manifest", manifest, "--output", output, "--group", group, "--seed", seed, *extra)
        evaluate_once(output, runs/f"{name}_validation", "validation")
        return output

    for seed in seeds:
        for group in ("A", "B", "C", "D", "SE"):
            fit(f"{group}_{seed}", group, seed)
    attention_groups = {"eca": "C", "cbam": "D", "se": "SE"}
    attention_scores = {name: sum(validation_score(runs/f"{group}_{seed}_validation") for seed in seeds)/len(seeds)
                        for name, group in attention_groups.items()}
    selected = max(attention_scores, key=attention_scores.get)
    for seed in seeds:
        for weight in weights:
            fit(f"E_lambda{weight}_{seed}", "E", seed, "--attention", selected, "--weight", weight)
    weight_scores = {weight: sum(validation_score(runs/f"E_lambda{weight}_{seed}_validation") for seed in seeds)/len(seeds)
                     for weight in weights}
    selected_weight = max(weight_scores, key=weight_scores.get)
    decision = dict(attention=selected, lambda_weight=selected_weight,
                    attention_validation=attention_scores, lambda_validation=weight_scores)
    (runs/"validation_selection.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    for seed in seeds:
        outputs = {group: runs/f"{group}_{seed}" for group in ("A", "B", "C", "D", "SE")}
        outputs["E"] = runs/f"E_lambda{selected_weight}_{seed}"
        for name, output in outputs.items():
            evaluate_once(output, runs/f"{name}_{seed}_test", "test")
    if not (ROOT/"outputs/metrics/summary.json").exists():
        run("summarize_experiments.py", "--runs", runs, "--output", ROOT/"outputs/metrics")
    for seed in seeds:
        no_attention = fit(f"E_no_attention_{seed}", "E", seed, "--attention", "none", "--weight", selected_weight)
        resnet50 = fit(f"E_resnet50_{seed}", "E", seed, "--attention", selected,
                       "--weight", selected_weight, "--backbone", "resnet50")
        for name, output in (("E_no_attention", no_attention), ("E_resnet50", resnet50)):
            evaluate_once(output, runs/f"{name}_{seed}_test", "test")



if __name__ == "__main__":
    main()
