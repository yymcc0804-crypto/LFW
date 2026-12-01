"""Render examples from a formal model. Pick the worst identity drift by a fixed rule."""
import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets import Views,prepare,settings
from src.models import Joint
from src.reconstruction import ssim
from src.losses import ArcFace,contrastive
from torch.nn import functional as F
from src.reconstruction import reconstruction

@torch.enable_grad()
def gradient_diagnostic(model,ck,ds,out):
    # Diagnose a trained model on a fixed training batch; no optimizer updates.
    from torch.utils.data import DataLoader
    ds.level=3
    x,y,labels,attr=next(iter(DataLoader(ds,batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(42))))
    x,y,labels,attr=x.float().cuda()/255,y.float().cuda()/255,labels.cuda(),attr.cuda()
    head=ArcFace(512,ds.classes,.5,64).cuda();head.load_state_dict(ck["head"])
    pred,gate,emb,logits=model(x)
    losses={"identity":head(emb,labels),"consistency":contrastive(model.encode(y),emb,labels,labels,1.)[0],
            "attribute":F.cross_entropy(logits,attr),"reconstruction":reconstruction(pred,y,x,gate,True)}
    evidence=[]
    for part,module in (("encoder",model.encoder.backbone.fc),("decoder",model.restorer.out)):
        vector={}
        for name,loss in losses.items():
            grads=torch.autograd.grad(loss,list(module.parameters()),retain_graph=True,allow_unused=True)
            if all(g is not None for g in grads):vector[name]=torch.cat([g.detach().flatten() for g in grads])
        for i,(first,a) in enumerate(vector.items()):
            for second,b in list(vector.items())[i+1:]:
                evidence.append(dict(module=part,first=first,second=second,cos=float(F.cosine_similarity(a[None],b[None]).item())))
    pd.DataFrame(evidence).to_csv(out/"gradient_cosine.csv",index=False)
@torch.no_grad()
def main():
    plt.rcParams["font.sans-serif"]=["Microsoft YaHei"]
    cfg=settings();idx=prepare(cfg);ds=Views(cfg,idx,"test")
    formal=ROOT/cfg["runs"]/"formal/E_42";out=ROOT/"outputs/rectified/analysis/figures";out.mkdir(parents=True,exist_ok=True)
    ck=torch.load(formal/"checkpoint.pt",weights_only=True,map_location="cpu")
    assert len(ck["history"])==cfg["epochs"]
    model=Joint(cfg["groups"]["E"],512).cuda().eval()
    model.load_state_dict(ck["network"])
    positions={r["key"]:i for i,(_,r) in enumerate(ds.rows)}
    with (ROOT/cfg["manifest"]).open(encoding="utf-8-sig") as f:
        paths={r["pair_id"]:r["input_image_path"] for r in csv.DictReader(f) if r["split"]=="test" and r["quality_status"]=="area_pass"}
    records=[]
    fig,axes=plt.subplots(3,5,figsize=(10,6.4),layout="constrained")
    for ax,title in zip(axes[0],["原始裁剪","遮挡输入","恢复推断","对齐目标","绝对残差"],strict=True):ax.set_title(title)
    for row,j in enumerate((1,3,5)):
        q=pd.read_csv(formal/f"evaluation/quality_{j}.csv").pivot(index="key",columns="view",values="cos_clean")
        delta=q.output-q.input
        key=delta.idxmin();ds.level=j
        x,y,_,_=ds[positions[key]]
        pred=model(x[None].float().cuda()/255)[0][0].cpu().permute(1,2,0).numpy()
        target=y.permute(1,2,0).numpy()/255
        arc,member=paths[key].split("!/")
        with ZipFile(arc) as f:raw=Image.open(io.BytesIO(f.read(member))).convert("RGB")
        res=np.abs(target-pred).mean(2)
        for col,item in enumerate([raw,x.permute(1,2,0),pred,target,res]):
            a=axes[row,col];a.imshow(item,cmap="inferno",vmin=0,vmax=1) if col==4 else a.imshow(item)
            a.set(xticks=[],yticks=[])
            if col==0:a.set_ylabel(f"{cfg['ratios'][j]:.0%}")
        records.append(dict(key=key,ratio=cfg["ratios"][j],cos_before=q.loc[key,"input"],cos_after=q.loc[key,"output"],difference=delta[key],selection="minimum per-level cosine change; E seed 42"))
    fig.savefig(out/"恢复与身份偏移.png",dpi=220,bbox_inches="tight");plt.close(fig)
    pd.DataFrame(records).to_csv(out/"恢复与身份偏移.csv",index=False)
    # Choose a test original once, without reference to prediction quality.
    pos=int(np.random.default_rng(42).integers(len(ds)))
    key=ds.rows[pos][1]["key"]
    archive,member=paths[key].split("!/")
    with ZipFile(archive) as z:
        original=Image.open(io.BytesIO(z.read(member))).convert("RGB")
    fig,axes=plt.subplots(4,6,figsize=(10.5,6.9),layout="constrained")
    sample_values=[]
    for j,ratio in enumerate(cfg["ratios"]):
        ds.level=j
        x,y,_,_=ds[pos]
        inp=x[None].cuda().float()/255
        target=y[None].cuda().float()/255
        restored=model(inp)[0]
        for i,item in enumerate([original,x.permute(1,2,0),restored[0].permute(1,2,0).cpu(),y.permute(1,2,0)]):
            axes[i,j].imshow(item);axes[i,j].set(xticks=[],yticks=[])
        axes[0,j].set_title(f"{ratio:.0%}")
        sample_values.append(dict(key=key,ratio=ratio,ssim_in=ssim(inp,target).item(),ssim_out=ssim(restored,target).item()))
    for ax,title in zip(axes[:,0],["原始裁剪","遮挡输入","恢复推断","对齐目标"],strict=True):ax.set_ylabel(title)
    fig.savefig(out/"六档恢复示例.png",dpi=220,bbox_inches="tight");plt.close(fig)
    pd.DataFrame(sample_values).to_csv(out/"六档恢复示例.csv",index=False)
    gradient_diagnostic(model,ck,Views(cfg,idx,"train"),out)
    # Fixed same- and different-identity score histograms.
    fig,ax=plt.subplots(figsize=(6.3,3.6));hist=[]
    for mode in ("raw","restored"):
        with np.load(formal/f"evaluation/test_{mode}_3.npz") as f:
            for genuine in (False,True):
                density,edges=np.histogram(f["score"][f["label"]==genuine],bins=np.linspace(-1,1,81),density=True)
                centers=(edges[:-1]+edges[1:])/2
                ax.plot(centers,density,label=mode+(" 同身份" if genuine else " 异身份"))
                hist.extend(dict(mode=mode,genuine=genuine,score=x,density=y) for x,y in zip(centers,density))
    ax.set(xlabel="余弦分数",ylabel="概率密度");ax.legend()
    fig.savefig(out/"身份分数分布.png",dpi=220,bbox_inches="tight");plt.close(fig)
    pd.DataFrame(hist).to_csv(out/"身份分数分布.csv",index=False)
    # Display graph describes the actual Joint.forward and the available supervision.
    fig,ax=plt.subplots(figsize=(9,3.6));ax.axis("off")
    nodes={"遮挡RGB":(.09,.65),"轻量U-Net":(.31,.85),"恢复RGB":(.53,.85),"共享ResNet-18":(.54,.43),"ArcFace 身份损失":(.86,.63),"口罩四类":(.86,.25),"干净目标RGB":(.10,.16),"重建与一致性监督":(.33,.10)}
    edges=[("遮挡RGB","轻量U-Net"),("轻量U-Net","恢复RGB"),("恢复RGB","共享ResNet-18"),("遮挡RGB","共享ResNet-18"),("共享ResNet-18","ArcFace 身份损失"),("共享ResNet-18","口罩四类"),("干净目标RGB","重建与一致性监督")]
    for n,xy in nodes.items():ax.text(*xy,n,ha="center",va="center",bbox=dict(boxstyle="round,pad=.55",fc="#edf5fa",ec="#2e607a"))
    for a,b in edges:ax.annotate("",xy=nodes[b],xytext=nodes[a],arrowprops=dict(arrowstyle="->",shrinkA=37,shrinkB=40))
    fig.savefig(out/"联合结构.png",dpi=220,bbox_inches="tight");plt.close(fig)
    (out/"联合结构.json").write_text(json.dumps(dict(nodes=nodes,edges=edges),ensure_ascii=False),encoding="utf-8")
    fig,axes=plt.subplots(1,4,figsize=(9.7,2.8),layout="constrained")
    ds.level=3
    x=ds[pos][0].unsqueeze(0).cuda().float()/255
    axes[0].imshow(x[0].permute(1,2,0).cpu());axes[0].set_title("同一探测输入")
    captured=[];metadata=[]
    for name in ("SE","C","CBAM"):
        path=ROOT/cfg["runs"]/f"formal/{name}_42/checkpoint.pt"
        state=torch.load(path,weights_only=True,map_location="cpu")
        assert len(state["history"])==cfg["epochs"]
        attention=Joint(cfg["groups"][name],512).cuda().eval()
        attention.load_state_dict(state["network"])
        layer="encoder.backbone.layer4.1.bn2.1"
        handle=attention.get_submodule(layer).register_forward_hook(lambda m,i,o:captured.append(o[0].abs().mean(0).cpu().numpy()))
        attention(x);handle.remove()
        metadata.append(dict(group=name,layer=layer,checkpoint=str(path),key=key,ratio=.5))
        np.savetxt(out/f"attention_{name}.csv",captured[-1],delimiter=",")
    max_value=max(a.max() for a in captured)
    for ax,response,label in zip(axes[1:],captured,("SE","ECA","CBAM"),strict=True):
        im=ax.imshow(response,cmap="magma",vmin=0,vmax=max_value,interpolation="nearest")
        peak_y,peak_x=np.unravel_index(response.argmax(),response.shape)
        ax.plot(peak_x,peak_y,"+",color="cyan");ax.set_title(label)
        ax.set_xlabel(f"峰值 {response.max():.3f}")
    for ax in axes:ax.set(xticks=[],yticks=[])
    fig.colorbar(im,ax=axes[1:].tolist(),shrink=.72,label="通道平均绝对响应")
    fig.savefig(out/"整改注意力响应.png",dpi=220,bbox_inches="tight");plt.close(fig)
    (out/"整改注意力响应.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
if __name__=="__main__":main()
