"""Calibrate on validation only. Evaluate raw/restored probes on all test pairs."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets import Views,settings,prepare,checksum
from src.models import Joint
from src.metrics import evaluate,calibration_threshold,occlusion_knee,roc,cosine_rows
from src.reconstruction import ssim

def dump_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def pairs(ref,probe,left,right):
    # Near-collinear embeddings can have thousands of float32 ties at a low FAR.
    ref=ref.astype(np.float64);probe=probe.astype(np.float64)
    ref/=np.linalg.norm(ref,axis=1,keepdims=True)
    probe/=np.linalg.norm(probe,axis=1,keepdims=True)
    out=np.empty(len(left),np.float64)
    for start in range(0,len(out),4096):
        block=slice(start,start+4096)
        out[block]=np.einsum("ij,ij->i",ref[left[block]],probe[right[block]])
    return np.clip(out,-1,1)
def efficiency(model):
    x=torch.ones((1,3,112,112),device="cuda")
    macs=[]
    hooks=[]
    def count(m,args,y):
        if isinstance(m,torch.nn.Linear):macs.append(y.numel()*m.in_features)
        else:macs.append(y.numel()*int(np.prod(m.kernel_size))*m.in_channels//m.groups)
    for m in model.modules():
        if isinstance(m,(torch.nn.Conv2d,torch.nn.Conv1d,torch.nn.Linear)):hooks.append(m.register_forward_hook(count))
    model(x)
    for h in hooks:h.remove()
    for _ in range(20):model(x)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for _ in range(100):model(x);torch.cuda.synchronize()
    return dict(parameters=sum(p.numel() for p in model.parameters()),flops_conv_linear=2*sum(macs),
                inference_ms=(time.perf_counter()-start)*10,inference_peak_mib=torch.cuda.max_memory_allocated()/2**20)
@torch.inference_mode()
def run(cfg,index,checkpoint,smoke):
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    snap=state["snapshot"];group=snap["group"]
    if checkpoint.name=="best.pt":
        history=[json.loads(line) for line in (checkpoint.parent/"epochs.jsonl").read_text().splitlines()]
        selected=min(history,key=lambda row:row["validation_loss"])
        assert selected["epoch"]==state["epoch"] and selected["validation_loss"]==state["validation_loss"]
        state["history"]=history
    assert snap["smoke"]==smoke and len(state["history"])==(1 if smoke else cfg["epochs"])
    out=checkpoint.parent/"evaluation"
    out.mkdir(exist_ok=True)
    fingerprint=checksum(checkpoint)
    marker=out/"summary.json"
    evaluation_code=checksum(Path(__file__))
    if marker.exists():
        saved=json.loads(marker.read_text())
        if saved["checkpoint_sha256"]==fingerprint and saved.get("evaluation_code")==evaluation_code:return
    model=Joint(cfg["groups"][group],cfg["embedding"])
    model.load_state_dict(state["network"]);model.cuda().eval()
    hardware=efficiency(model)
    hardware["training_seconds"]=sum(r["seconds"] for r in state["history"])
    hardware["training_peak_mib"]=max(r["gpu_mib"] for r in state["history"])
    del state
    metrics=[];attributes=[];quality=[];thresholds={}
    modes=["raw","restored"] if model.restorer is not None else ["raw"]
    for split in ["validation","test"]:
        ds=Views(cfg,index,split)
        if smoke:
            # Include multiple images of two identities, plus distinct impostors.
            from collections import Counter
            counts=Counter(r["identity"] for _,r in ds.rows)
            names=[k for k,v in counts.items() if v>=2][:8]
            ds.rows=[r for r in ds.rows if r[1]["identity"] in names][:120]
        ident=np.array([r["identity"] for _,r in ds.rows])
        keys=[r["key"] for _,r in ds.rows]
        left,right=np.triu_indices(len(keys),1)
        labels=ident[left]==ident[right]
        for j in ([3] if split=="validation" else range(6)):
            ds.level=j
            embeddings={k:[] for k in ["ref","raw","restored"]}
            expected=[];predicted=[];details=[]
            for images,clean,_,attr in DataLoader(ds,batch_size=32):
                x,y=images.cuda().float()/255,clean.cuda().float()/255
                pred,_,z,logits=model(x)
                ref=model.encode(y);raw=model.encode(x) if model.restorer is not None else z
                for key,t in (("ref",ref),("raw",raw),("restored",z)):
                    embeddings[key].append(t.cpu().numpy())
                if split=="test" and model.restorer is not None:
                    for label,t,f in (("input",x,raw),("output",pred,z)):
                        mse=(t-y).square().mean((1,2,3))
                        vals=np.column_stack([mse.cpu().numpy(),ssim(t,y).cpu().numpy(),
                                              cosine_rows(ref.cpu().numpy(),f.cpu().numpy()),
                                              cosine_rows(raw.cpu().numpy(),f.cpu().numpy())])
                        start=len(embeddings["ref"][:-1])*32
                        for k,(err,sim,cos,rawcos) in enumerate(vals):
                            details.append(dict(key=keys[start+k],view=label,mse=float(err),ssim=float(sim),cos_clean=float(cos),cos_raw=float(rawcos)))
                if logits is not None:
                    expected.extend(attr.tolist());predicted.extend(logits.argmax(1).tolist())
            emb={k:np.concatenate(v) for k,v in embeddings.items()}
            if split=="test" and model.attribute is not None:
                attributes.extend(zip(expected,predicted,strict=True))
            if details:
                dump_csv(out/f"quality_{j}.csv",details)
                for view in ("input","output"):
                    subset=[r for r in details if r["view"]==view]
                    mse=np.mean([r["mse"] for r in subset])
                    quality.append(dict(ratio=cfg["ratios"][j],view=view,psnr_db=float(-10*np.log10(mse)) if mse else "inf",**{k:float(np.mean([r[k] for r in subset])) for k in ("ssim","cos_clean","cos_raw")}))
            for mode in modes:
                score=pairs(emb["ref"],emb[mode],left,right)
                if split=="validation":
                    thresholds[mode]=calibration_threshold(score,labels,.001)
                else:
                    threshold=thresholds[mode];acc=score>=threshold
                    prec,rec,f1,_=precision_recall_fscore_support(labels,acc,average="binary",zero_division=0)
                    measured=evaluate(score,labels,threshold,.001)
                    f,t,_=roc(score,labels)
                    # Keep vertical ROC segments, including the lower end at the next FAR.
                    measured["tar_at_far_roc_interpolated"]=float(np.interp(.001,f,t))
                    metrics.append(dict(group=group,seed=snap["seed"],mode=mode,ratio=cfg["ratios"][j],threshold=threshold,precision=prec,recall=rec,f1=f1,**measured))
                np.savez_compressed(out/f"{split}_{mode}_{j}.npz",keys=keys,score=score,label=labels)
    dump_csv(out/"verification.csv",metrics)
    if quality:dump_csv(out/"restoration.csv",quality)
    attr_summary=None
    if attributes:
        target,pred=zip(*attributes)
        if checkpoint.name=="best.pt":
            np.savez_compressed(out/"attribute_predictions.npz",target=np.asarray(target,dtype=np.uint8),
                                predicted=np.asarray(pred,dtype=np.uint8))
        cm=confusion_matrix(target,pred,labels=range(4))
        precision,recall,f1,support=precision_recall_fscore_support(target,pred,labels=range(4),zero_division=0)
        attr_summary=dict(classes=["clean","surgical","n95","cloth"],confusion=cm.tolist(),precision=precision.tolist(),recall=recall.tolist(),class_accuracy=recall.tolist(),macro_f1=f1.mean(),support=support.tolist())
    knee={m:occlusion_knee(cfg["ratios"],[r["accuracy"] for r in metrics if r["mode"]==m]) for m in modes}
    marker.write_text(json.dumps(dict(checkpoint_sha256=fingerprint,evaluation_code=evaluation_code,score_dtype="float64",thresholds=thresholds,efficiency=hardware,attributes=attr_summary,knee=knee),indent=2),encoding="utf-8")
    print("Verified",out,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true");p.add_argument("--groups",nargs="+");p.add_argument("--seeds",type=int,nargs="+");a=p.parse_args()
    cfg=settings();index=prepare(cfg);torch.set_num_threads(2)
    for g in a.groups or (["E"] if a.smoke else list(cfg["groups"])):
        for seed in a.seeds or ([42] if a.smoke else cfg["seeds"]):
            run(cfg,index,ROOT/cfg["runs"]/("smoke" if a.smoke else "formal")/f"{g}_{seed}"/"checkpoint.pt",a.smoke)
