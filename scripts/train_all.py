"""Fresh or resumable training. Each epoch uses every training original once."""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets import Views,settings,prepare,checksum
from src.models import Joint
from src.losses import ArcFace,contrastive
from src.reconstruction import reconstruction,ssim

def train(cfg,index,group,seed,smoke,select_best=False):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    device=torch.device("cuda")
    spec=cfg["groups"][group]
    out=ROOT/cfg["runs"]/("smoke" if smoke else "formal")/f"{group}_{seed}"
    out.mkdir(parents=True,exist_ok=True)
    data=Views(cfg,index,"train")
    data.seed=seed
    if spec.get("clean_only"):data.level=0
    network=Joint(spec,cfg["embedding"]).to(device)
    head=ArcFace(cfg["embedding"],data.classes,**cfg["arcface"]).to(device)
    opt=torch.optim.SGD([*network.parameters(),*head.parameters()],lr=cfg["learning_rate"],momentum=cfg["momentum"],weight_decay=cfg["weight_decay"])
    scaler=torch.amp.GradScaler("cuda")
    epochs=1 if smoke else cfg["epochs"]
    path=out/"checkpoint.pt"
    snapshot=dict(group=group,seed=seed,smoke=smoke,cfg=cfg,manifest=index["manifest_sha256"],gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  code={p:checksum(ROOT/p) for p in ("src/models.py","src/datasets.py","src/losses.py","src/reconstruction.py","scripts/train_all.py")})
    history=[]
    if path.exists():
        state=torch.load(path,map_location="cpu",weights_only=True)
        previous=state["snapshot"]
        if not select_best and previous["code"]["scripts/train_all.py"]=="4b61a0affcccee2ec7b0de08e717a0dcf64e81b30a4025d1410384d6d099bc77":
            # Historical fixed-budget runs used the original, equivalent training loop.
            snapshot["code"]["scripts/train_all.py"]=previous["code"]["scripts/train_all.py"]
        assert previous==snapshot, "Existing checkpoint protocol mismatch"
        network.load_state_dict(state["network"]);head.load_state_dict(state["head"])
        opt.load_state_dict(state["optimizer"]);scaler.load_state_dict(state["scaler"])
        history=state["history"]
        del state
    valid=Views(cfg,index,"validation");valid.level=3
    (out/"protocol.json").write_text(json.dumps(snapshot,indent=2),encoding="utf-8")
    for epoch in range(len(history),epochs):
        start=time.perf_counter()
        data.epoch=epoch
        generator=torch.Generator().manual_seed(seed*100000+epoch)
        # Keep all originals; append a deterministic prefix to complete the last physical batch.
        order=torch.randperm(len(data),generator=generator).tolist()
        order+=order[:(-len(order))%cfg["batch"]]
        if smoke:order=order[:cfg["batch"]*2]
        loader=DataLoader(data,batch_size=cfg["batch"],sampler=order,num_workers=0,pin_memory=True)
        totals=torch.zeros(5,device=device)
        torch.cuda.reset_peak_memory_stats()
        network.train()
        for images,clean,ids,attr in loader:
            x,y=images.to(device).float()/255,clean.to(device).float()/255
            ids,attr=ids.to(device),attr.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                restored,mask,emb,logits=network(x)
                identity=head(emb,ids)
                if spec.get("cons"):target_embedding=network.encode(y)
            rec=con=att=identity.new_zeros(())
            if spec.get("restore"):rec=reconstruction(restored,y,x,mask,not spec.get("omit_ssim"))
            if spec.get("cons"):con=contrastive(target_embedding,emb,ids,ids,1.)[0]
            if logits is not None:att=F.cross_entropy(logits.float(),attr)
            w=cfg["weights"]
            loss=identity+w["rec"]*rec+w["cons"]*con+w["attr"]*att
            if not torch.isfinite(loss):raise FloatingPointError(f"{out} epoch {epoch+1}")
            scaler.scale(loss).backward()
            if smoke and opt.state=={}:
                for module in [network.encoder,network.restorer,network.attribute,head]:
                    if module is not None:assert any(p.grad is not None and p.grad.abs().max()>0 for p in module.parameters())
            scaler.step(opt);scaler.update()
            totals+=torch.stack([identity,rec,con,att,loss]).detach()
        network.eval()
        val=torch.zeros(3,device=device);n=0
        with torch.inference_mode():
            for images,clean,_,attr in DataLoader(valid,batch_size=32):
                x,y=images.to(device).float()/255,clean.to(device).float()/255
                restored,_,z,logits=network(x)
                val[0]+=ssim(restored,y).sum();val[1]+=(z*network.encode(y)).sum()
                if logits is not None:val[2]+=(logits.argmax(1)==attr.to(device)).sum()
                n+=len(x)
                if smoke:break
        row=dict(epoch=epoch+1,train_images=len(order),val_images=n,seconds=time.perf_counter()-start,
                 gpu_mib=torch.cuda.max_memory_allocated()/2**20,**dict(zip(("identity","reconstruction","consistency","attribute","total"),(totals/len(loader)).tolist(),strict=True)),
                 validation_ssim=val[0].item()/n,validation_cos=val[1].item()/n,validation_attr_accuracy=val[2].item()/n if logits is not None else None)
        if select_best:
            row["validation_loss"]=1-row["validation_ssim"]
            row["learning_rate"]=opt.param_groups[0]["lr"]
            if not history or row["validation_loss"] < min(r["validation_loss"] for r in history):
                best=out/"best.pt"
                tmp=best.with_suffix(".pending")
                torch.save(dict(network=network.state_dict(),snapshot=snapshot,epoch=epoch+1,
                                validation_loss=row["validation_loss"]),tmp)
                tmp.replace(best)
        history.append(row)
        pending=path.with_suffix(".tmp")
        torch.save(dict(network=network.state_dict(),head=head.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),history=history,snapshot=snapshot),pending)
        pending.replace(path)
        (out/"epochs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in history),encoding="utf-8")
        print(group,seed,json.dumps(row),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--groups",nargs="+")
    parser.add_argument("--seeds",nargs="+",type=int)
    args=parser.parse_args()
    cfg=settings();index=prepare(cfg)
    for group in args.groups or (["E"] if args.smoke else list(cfg["groups"])):
        for seed in args.seeds or ([42] if args.smoke else cfg["seeds"]):
            assert seed in cfg["seeds"]
            train(cfg,index,group,seed,args.smoke)
