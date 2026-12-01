"""Evaluate the identity-isolated MLFW subset and a diagnostic texture intervention."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_mlfw import protocol
from src.datasets import Views,prepare,settings
from src.models import Joint
from src.metrics import evaluate
from sklearn.metrics import f1_score

@torch.no_grad()
def main():
    cfg=settings();idx=prepare(cfg)
    out=ROOT/"outputs/rectified/analysis";out.mkdir(exist_ok=True,parents=True)
    views,pairs,_=protocol();rows=[];features=[]
    ids=list(views)
    ds=Views(cfg,idx,"test");ds.level=3
    for group in ("A","E"):
        for seed in cfg["seeds"]:
            run=ROOT/cfg["runs"]/f"formal/{group}_{seed}"
            ck=torch.load(run/"checkpoint.pt",weights_only=True,map_location="cpu")
            assert len(ck["history"])==cfg["epochs"]
            net=Joint(cfg["groups"][group],512).eval().cuda();net.load_state_dict(ck["network"])
            meta=json.loads((run/"evaluation/summary.json").read_text())
            side={k:[] for k in ("reference","raw","restored")}
            for i in range(0,len(ids),32):
                batch=[]
                for key in ids[i:i+32]:
                    with Image.open(views[key]["image_path"]) as im:batch.append(to_tensor(im.convert("RGB").resize((112,112),Image.Resampling.BILINEAR)))
                x=torch.stack(batch).cuda();z=net.encode(x).cpu().numpy();rz=net(x)[2].cpu().numpy()
                for name,val in (("reference",z),("raw",z),("restored",rz)):side[name].extend(val)
            loc={s:i for i,s in enumerate(ids)}
            for mode,th in meta["thresholds"].items():
                ref=np.asarray(side["reference"],dtype=np.float64);probe=np.asarray(side[mode],dtype=np.float64)
                ref/=np.linalg.norm(ref,axis=1,keepdims=True);probe/=np.linalg.norm(probe,axis=1,keepdims=True)
                score=np.clip([ref[loc[a]]@probe[loc[b]] for a,b,c in pairs],-1,1)
                lab=np.array([c for a,b,c in pairs])
                rows.append(dict(group=group,seed=seed,mode=mode,threshold=th,**evaluate(score,lab,th,.001)))
                for (a,b,c),s in zip(pairs,score):features.append(dict(group=group,seed=seed,mode=mode,left=a,right=b,label=c,score=s))
            if group=="E":
                # Use clean target only to localize synthetic texture for this diagnostic.
                labels=[];raw=[];flat=[]
                for images,clean,_,attr in DataLoader(ds,batch_size=32):
                    x,y=images.cuda().float()/255,clean.cuda().float()/255
                    mask=(x!=y).any(1,keepdim=True)
                    avg=(x*mask).sum((2,3),keepdim=True)/mask.sum((2,3),keepdim=True).clamp_min(1)
                    neutral=torch.where(mask,avg,x)
                    for inp,pred in ((x,raw),(neutral,flat)):
                        cls=net.attribute(net.encode(inp)).argmax(1).tolist();pred.extend(cls)
                    labels.extend(attr.tolist())
                f=out/"texture_diagnostic.csv"
                current=pd.DataFrame([dict(seed=seed,original_macro_f1=f1_score(labels,raw,labels=[1,2,3],average="macro"),flat_macro_f1=f1_score(labels,flat,labels=[1,2,3],average="macro"),changed=np.mean(np.array(raw)!=flat),images=len(labels))])
                if f.exists():
                    prev=pd.read_csv(f);current=pd.concat([prev[prev.seed!=seed],current])
                current.to_csv(f,index=False)
    pd.DataFrame(rows).to_csv(out/"mlfw.csv",index=False);pd.DataFrame(features).to_csv(out/"mlfw_scores.csv",index=False)
    print("MLFW held-out genuine/impostor pairs:",sum(c for _,_,c in pairs),sum(1-c for _,_,c in pairs))
if __name__=="__main__":main()
