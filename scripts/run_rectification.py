"""Launch all formal phases serially and retain subprocess output and error traces."""
import argparse
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets import settings

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--section",choices=("all","core","ablation"),default="all")
    args=p.parse_args()
    cfg=settings()
    out=ROOT/cfg["runs"]
    out.mkdir(parents=True,exist_ok=True)
    core=["A","B","C","D","E"]
    groups=[g for g in cfg["groups"] if args.section=="all" or (g in core)==(args.section=="core")]
    with (out/"execution.log").open("a",encoding="utf-8",buffering=1) as log:
        for g in groups:
            for seed in cfg["seeds"]:
                for script in ("train_all","evaluate_all"):
                    cmd=[sys.executable,"-X","utf8","-u",str(ROOT/f"scripts/{script}.py"),"--groups",g,"--seeds",str(seed)]
                    print(" ".join(cmd),file=log,flush=True)
                    subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
if __name__=="__main__":main()
