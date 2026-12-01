"""Redraw four annotated figures from the exact inputs and trained checkpoints."""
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
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.occlusion import align, make_template, synthesize
from src.model import FaceEncoder

OUT = ROOT/"reports/review_revision/figures"
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei"],"font.size":11,"axes.unicode_minus":False})

def save(fig,num):
    fig.savefig(OUT/f"{num}.png",dpi=230,bbox_inches="tight",pad_inches=.08)
    plt.close(fig)

def draw():
    torch.set_num_threads(2)
    samples=json.loads((ROOT/"outputs/landmark_test/landmarks.json").read_text())["samples"]
    with (ROOT/"outputs/paired/dataset_manifest.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    sources={r["input_image_path"].split("!/")[-1]:r for r in rows if r["quality_status"]=="area_pass" and float(r["occlusion_ratio_target"])==0}
    sample=next(s for s in samples if s["detected"] and np.min(s["points"])>=0 and s["source"] in sources)
    row=sources[sample["source"]]
    archive,member=row["input_image_path"].split("!/")
    with ZipFile(archive) as z:
        original=Image.open(io.BytesIO(z.read(member))).convert("RGB")
    pts=np.array(sample["points"])
    aligned,q=align(original,pts)
    fig,axes=plt.subplots(1,2,figsize=(8,3.8),layout="constrained")
    bands=[(0,17,"下颌","#ffbd2e"),(17,27,"眉","#75fdff"),(27,36,"鼻","#ff8dcc"),(36,48,"眼","#65ff67"),(48,68,"唇","#fdfdfd")]
    for ax,img,points,title in zip(axes,[original,aligned],[pts,q],["原图坐标","对齐后坐标"],strict=True):
        ax.imshow(img)
        for lo,hi,label,color in bands:
            ax.scatter(*points[lo:hi].T,s=11,color=color,edgecolors="#202020",linewidths=.35,label=label)
        for idx in (8,30,36,45,48):
            ax.annotate(str(idx+1),points[idx],xytext=(3,4),textcoords="offset points",color="white",fontsize=9,
                        bbox=dict(facecolor="black",alpha=.65,pad=.5,edgecolor="none"))
        ax.set(title=title,xlabel="x（像素）",ylabel="y（像素）")
    axes[1].legend(loc="upper center",bbox_to_anchor=(-.04,-.20),ncol=5,frameon=False)
    save(fig,"3-3")
    np.savetxt(OUT/"3-3.csv",np.column_stack((np.arange(1,69),pts,q)),delimiter=",",header="point,x_raw,y_raw,x_aligned,y_aligned",comments="")
    fig,axes=plt.subplots(3,3,figsize=(8,6.6),layout="constrained")
    texture=[]
    for col,(code,label) in enumerate([("surgical","外科"),("n95","N95"),("cloth","布口罩")]):
        masked,actual,_=synthesize(aligned,q,.5,code)
        axes[0,col].imshow(masked)
        t=np.array(make_template(code))
        axes[1,col].imshow(t[40:88,40:88],interpolation="nearest")
        axes[0,col].set_title(f"{label} · {actual:.1%}")
        axes[1,col].set_title("模板中心 48 × 48 像素",fontsize=10)
        red=t[40:88,40:88,0].astype(float)
        deviation=red-red.mean()
        heat=axes[2,col].imshow(deviation,cmap="RdBu_r",vmin=-10,vmax=10,interpolation="nearest")
        axes[2,col].set_title(f"红通道极差 {int(np.ptp(red))} 灰度级",fontsize=10)
        np.savetxt(OUT/f"3-4_{code}.csv",red,delimiter=",",fmt="%.0f")
        texture.append(dict(type=code,actual=actual,min_red=int(t[:,:,0].min()),max_red=int(t[:,:,0].max())))
    for ax in axes.flat: ax.axis("off")
    fig.colorbar(heat,ax=axes[2].tolist(),orientation="horizontal",shrink=.68,pad=.05,
                 label="相对各局部均值的偏差（灰度级）")
    save(fig,"3-4")
    fig,axes=plt.subplots(2,3,figsize=(7.4,4.6),layout="constrained")
    levels=sorted([r for r in rows if r["pair_id"]==row["pair_id"]],key=lambda r:float(r["occlusion_ratio_target"]))
    for ax,r in zip(axes.flat,levels,strict=True):
        ax.imshow(Image.open(r["image_path"]))
        ax.set_title(f"目标 {float(r['occlusion_ratio_target']):.0%}　实测 {float(r['occlusion_ratio_actual']):.2%}",fontsize=10)
        ax.axis("off")
    save(fig,"3-5")
    layer="backbone.layer4.1.bn2.1"
    responses=[]
    meta=[]
    for group,name in (("SE","SE"),("C","ECA"),("D","CBAM")):
        cfg=json.loads((ROOT/f"outputs/figures/training/{group}_42/attention_source.json").read_text())
        image=Image.open(cfg["image"]).convert("RGB")
        ck=torch.load(cfg["checkpoint"],map_location="cpu",weights_only=True)
        model=FaceEncoder("resnet18",name.lower(),512)
        model.load_state_dict(ck["model"])
        model.eval()
        with torch.inference_mode():
            hook=model.get_submodule(layer).register_forward_hook(lambda m,x,y:responses.append(y.abs().mean(1)[0].numpy()))
            model(to_tensor(image)[None]*2-1)
            hook.remove()
        a=responses[-1]
        np.savetxt(OUT/f"3-6_{name}.csv",a,delimiter=",")
        meta.append(dict(group=group,name=name,layer=layer,source=cfg["image"],checkpoint=cfg["checkpoint"],maximum=float(a.max()),mean=float(a.mean()),peak_yx=np.unravel_index(a.argmax(),a.shape)))
    assert len({r["source"] for r in meta})==1
    fig,axes=plt.subplots(1,4,figsize=(10,2.9),layout="constrained")
    axes[0].imshow(image)
    axes[0].set_title("共同输入 · 50%")
    axes[0].axis("off")
    for ax,a,m in zip(axes[1:],responses,meta,strict=True):
        im=ax.imshow(a,cmap="magma",vmin=0,vmax=max(r["maximum"] for r in meta),interpolation="nearest")
        y,x=m["peak_yx"]
        ax.plot(x,y,"+",color="cyan",ms=13,mew=1.6)
        ax.set(title=m["name"],xlabel=f"峰值 {a.max():.3f}",xticks=[],yticks=[])
    fig.colorbar(im,ax=axes[1:].tolist(),shrink=.7,label="通道平均绝对响应")
    save(fig,"3-6")
    evidence=dict(sample=sample["source"],landmark_axis="origin upper left; points 1..68",
                  template=texture,levels=[{k:r[k] for k in ("image_path","occlusion_ratio_target","occlusion_ratio_actual")} for r in levels],attention=meta)
    (OUT/"sources.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=2,default=int),encoding="utf-8")

if __name__=="__main__":
    draw()
