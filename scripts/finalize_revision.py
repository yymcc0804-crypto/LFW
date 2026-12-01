"""Finalize a full matrix after its training process exits; fail explicitly on incomplete evidence."""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets import settings,checksum

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--document-python",type=Path,required=True)
    args=p.parse_args()
    cfg=settings();formal=ROOT/cfg["runs"]/"formal";out=ROOT/"reports/rectified_final"
    for group in cfg["groups"]:
        for seed in cfg["seeds"]:
            checkpoint=formal/f"{group}_{seed}/checkpoint.pt"
            log=checkpoint.with_name("epochs.jsonl")
            lines=[json.loads(x) for x in log.read_text().splitlines()]
            assert checkpoint.is_file() and len(lines)==cfg["epochs"] and lines[-1]["epoch"]==cfg["epochs"],str(checkpoint)
    jobs=[
        (sys.executable,"evaluate_all"),(sys.executable,"summarize_revision"),
        (sys.executable,"visualize_revision"),(sys.executable,"external_revision"),
        (args.document_python,"generate_report"),(args.document_python,"generate_defense")]
    out.mkdir(exist_ok=True,parents=True)
    with (out/"生成日志.txt").open("a",encoding="utf-8",buffering=1) as log:
        for python,job in jobs:
            cmd=[str(python),"-X","utf8","-u",str(ROOT/f"scripts/{job}.py")]
            print(" ".join(cmd),file=log,flush=True)
            subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    analysis=ROOT/"outputs/rectified/analysis"
    result=json.loads((out/"report_checks.json").read_text())
    record=[]
    for path in sorted(formal.glob("*/evaluation/summary.json")):
        meta=json.loads(path.read_text());run=path.parents[1]
        assert meta["evaluation_code"]==checksum(ROOT/"scripts/evaluate_all.py")
        assert meta["checkpoint_sha256"]==checksum(run/"checkpoint.pt")
        record.append({"run":run.name,"checkpoint_sha256":meta["checkpoint_sha256"],"metrics_sha256":checksum(path.with_name("verification.csv"))})
    assert len(record)==33
    with (out/"checkpoint核验.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(record[0]));w.writeheader();w.writerows(record)
    for ext in ("*.docx","*.md","*.pdf","*.pptx"):
        assert any(p.stat().st_size>0 for p in out.glob(ext))
    subprocess.run([str(args.document_python),"-X","utf8",str(ROOT/"scripts/acceptance_revision.py")],cwd=ROOT,check=True)
    print("Report files generated and hashes audited:",result)
if __name__=="__main__":main()
