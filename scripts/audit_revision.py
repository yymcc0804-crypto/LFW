"""Recompute historical metrics from archived scores, independently of the legacy evaluator."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audit"
OUT.mkdir(exist_ok=True)
def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def main():
    path = ROOT / "outputs/paired/dataset_manifest.csv"
    identities, sources, hashes, views = (defaultdict(set) for _ in range(4))
    area_errors = []
    for row in csv.DictReader(path.open(encoding="utf-8-sig")):
        if row["quality_status"] != "area_pass":
            continue
        for mapping, key in ((identities,"identity"),(sources,"pair_id"),(hashes,"pixel_sha256")):
            mapping[row[key]].add(row["split"])
        views[row["pair_id"]].add(float(row["occlusion_ratio_target"]))
        area_errors.append(abs(float(row["occlusion_ratio_actual"])-float(row["occlusion_ratio_target"])))
    overlap = [sum(len(x)>1 for x in m.values()) for m in (identities,sources,hashes)]
    assert overlap == [0,0,0] and all(len(v)==6 for v in views.values())
    summary = dict(manifest_sha256=sha(path), cross_split_violations=overlap, originals=len(views),
                   max_error_pp=100*max(area_errors), records=[])
    metrics = {}
    for report in sorted((ROOT/"outputs/runs").glob("*_test/metrics.json")):
        folder = report.parent
        run = json.loads(report.read_text())
        with np.load(folder/"validation_scores_50.npz") as d:
            f, t, thresholds = roc_curve(d["label"],d["score"],drop_intermediate=False)
            threshold=float(thresholds[np.flatnonzero(f<=.001)[-1]])
        assert threshold == run["threshold"]
        for row in run["metrics"]:
            ratio=row["occlusion"]
            raw = folder/f"test_scores_{round(100*ratio):02}.npz"
            with np.load(raw) as d:
                y,s=d["label"],d["score"]
                left,right,keys=d["left"],d["right"],d["keys"]
                assert (left<right).all() and len(y)==len(keys)*(len(keys)-1)//2
                ident=np.array([str(k).split("/")[-1].rsplit("_",1)[0] for k in keys])
                assert np.array_equal(y,ident[left]==ident[right])
            f,t,_=roc_curve(y,s,drop_intermediate=False)
            upper=np.r_[f[1:]!=f[:-1],True]
            accepted=s>=threshold
            values=dict(tar_at_calibrated_threshold=accepted[y].mean(),far_at_calibrated_threshold=accepted[~y].mean(),
                        tar_at_far_roc_interpolated=np.interp(.001,f[upper],t[upper]),
                        eer=np.interp(0,f+t-1,f),auc=roc_auc_score(y,s))
            assert all(abs(row[k]-v)<1e-7 for k,v in values.items()), (folder.name,ratio)
            summary["records"].append(dict(run=folder.name,ratio=ratio,threshold=threshold,source_sha256=sha(raw),**values))
            if ratio==.5:
                group,seed=folder.name[:-5].rsplit("_",1)
                metrics[group,int(seed)]=values
    diffs={}
    for key in metrics["A",42]:
        a,e=[np.array([metrics[g,s][key] for s in (42,2024,777)]) for g in ("A","E")]
        diffs[key]=dict(A_percent=100*a.mean(),E_percent=100*e.mean(),delta_pp=100*(e-a).mean(),
                        sample_sd_pp=100*(e-a).std(ddof=1),p=ttest_rel(e,a).pvalue)
    summary["50_percent"]=diffs
    (OUT/"legacy_recalculation.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(diffs,indent=2))

if __name__ == "__main__":
    main()
