"""Aggregate completed independent runs and generate figures with their source tables."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t,ttest_rel

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets import settings
from src.metrics import roc
OUT=ROOT/"outputs/rectified/analysis"
FIG=OUT/"figures"
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei"],"axes.unicode_minus":False,"font.size":10})
def save(fig,name,source):
    source.to_csv(FIG/(name+".csv"),index=False,encoding="utf-8-sig")
    fig.savefig(FIG/(name+".png"),dpi=220,bbox_inches="tight")
    plt.close(fig)
def aggregate():
    cfg=settings();runs=ROOT/cfg["runs"]/"formal";FIG.mkdir(exist_ok=True,parents=True)
    manifest=pd.read_csv(ROOT/cfg["manifest"],encoding="utf-8-sig",usecols=["quality_status","occlusion_ratio_actual","occlusion_ratio_target","split","identity"])
    eligible=manifest[manifest.quality_status=="area_pass"]
    data=eligible[eligible.occlusion_ratio_target>0].copy()
    data["error_pp"]=100*(data.occlusion_ratio_actual-data.occlusion_ratio_target)
    fig,ax=plt.subplots(figsize=(5.8,3.1))
    ax.hist(data.error_pp,bins=50,color="#38678c")
    ax.set(xlabel="实测减目标面积（百分点）",ylabel="遮挡图数")
    save(fig,"面积误差",data[["occlusion_ratio_target","occlusion_ratio_actual","error_pp"]])
    splits=eligible[eligible.occlusion_ratio_target==0].groupby("split").agg(identities=("identity","nunique"),originals=("identity","size"))
    fig,ax=plt.subplots(figsize=(5.8,3.1))
    splits.plot.bar(ax=ax,rot=0);ax.set(xlabel="身份划分",ylabel="身份或底图数")
    save(fig,"划分规模",splits.reset_index())
    metrics=[];quality=[];attr=[];eff=[];history=[]
    for group,spec in cfg["groups"].items():
        for seed in cfg["seeds"]:
            run=runs/f"{group}_{seed}";ev=run/"evaluation"
            meta=json.loads((ev/"summary.json").read_text())
            main=pd.read_csv(ev/"verification.csv")
            assert len(main)==(12 if spec.get("restore") else 6)
            metrics.append(main)
            if spec.get("restore"):
                quality.append(pd.read_csv(ev/"restoration.csv").assign(group=group,seed=seed))
            if meta["attributes"]:
                a=meta["attributes"]
                for i,c in enumerate(a["classes"]):
                    attr.append(dict(group=group,seed=seed,category=c,support=a["support"][i],precision=a["precision"][i],recall=a["recall"][i],class_accuracy=a["class_accuracy"][i],macro_f1=a["macro_f1"],**dict(zip(a["classes"],a["confusion"][i],strict=True))))
            eff.append(dict(group=group,seed=seed,**meta["efficiency"]))
            history.append(pd.read_json(run/"epochs.jsonl",lines=True).assign(group=group,seed=seed))
    v=pd.concat(metrics);q=pd.concat(quality);at=pd.DataFrame(attr);ef=pd.DataFrame(eff);h=pd.concat(history)
    active=v[v.apply(lambda r:r["mode"]==("restored" if cfg["groups"][r["group"]].get("restore") else "raw"),axis=1)]
    for df,name in ((v,"verification"),(q,"restoration"),(at,"attributes"),(ef,"efficiency"),(h,"training")):
        df.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")
    task_intervals=[]
    for frame,keys,fields_extra in [
        (q,["group","ratio","view"],["psnr_db","ssim","cos_clean","cos_raw"]),
        (at,["group","category"],["precision","recall","class_accuracy","macro_f1"]),
        (ef,["group"],["parameters","flops_conv_linear","inference_ms","inference_peak_mib","training_peak_mib","training_seconds"])]:
        for labels,block in frame.groupby(keys):
            labels=labels if isinstance(labels,tuple) else (labels,)
            for field in fields_extra:
                arr=block[field].to_numpy(dtype=float)
                assert len(arr)==3
                if np.isposinf(arr).all():
                    av,sd,lo,hi=np.inf,np.nan,np.nan,np.nan
                else:
                    av,sd=arr.mean(),arr.std(ddof=1)
                    margin=t.ppf(.975,2)*sd/np.sqrt(3);lo,hi=av-margin,av+margin
                task_intervals.append(dict(**dict(zip(keys,labels)),metric=field,n=3,mean=av,sd=sd,ci_low=lo,ci_high=hi))
    pd.DataFrame(task_intervals).to_csv(OUT/"task_intervals.csv",index=False)
    fields=["tar_at_calibrated_threshold","far_at_calibrated_threshold","tar_at_far_roc_interpolated","eer","auc","accuracy","balanced_accuracy","precision","recall","f1"]
    stats=active.groupby(["group","ratio"])[fields].agg(["mean","std"])
    stats.to_csv(OUT/"mean_sd.csv",encoding="utf-8-sig")
    ci=[];paired=[]
    for (group,level),block in active.groupby(["group","ratio"]):
        baseline=active[(active.group=="A")&(active.ratio==level)].set_index("seed")
        block=block.set_index("seed").sort_index()
        for f in fields:
            a=block[f];b=baseline.loc[a.index,f];delta=a-b
            margin=t.ppf(.975,2)*a.std()/np.sqrt(3)
            ci.append(dict(group=group,ratio=level,metric=f,n=3,mean=a.mean(),sd=a.std(),ci_low=a.mean()-margin,ci_high=a.mean()+margin))
            if group=="A":continue
            margin=t.ppf(.975,2)*delta.std()/np.sqrt(3)
            p=ttest_rel(a,b).pvalue if delta.std()>0 else (1. if (delta==0).all() else np.nan)
            paired.append(dict(group=group,reference="A",ratio=level,metric=f,difference_pp=100*delta.mean(),sd_pp=100*delta.std(),ci_low_pp=100*(delta.mean()-margin),ci_high_pp=100*(delta.mean()+margin),p=p,n=3))
    for group in ("D","no_attention","no_restore","no_cons","no_ssim"):
        for f in fields:
            a=active.query("group=='E' and ratio==.5").set_index("seed")[f].sort_index()
            b=active[(active.group==group)&(active.ratio==.5)].set_index("seed").loc[a.index,f]
            d=a-b;margin=t.ppf(.975,2)*d.std()/np.sqrt(3)
            paired.append(dict(group="E",reference=group,ratio=.5,metric=f,difference_pp=100*d.mean(),sd_pp=100*d.std(),ci_low_pp=100*(d.mean()-margin),ci_high_pp=100*(d.mean()+margin),p=ttest_rel(a,b).pvalue if d.std()>0 else (1. if (d==0).all() else np.nan),n=3))
    pd.DataFrame(ci).to_csv(OUT/"intervals.csv",index=False);pd.DataFrame(paired).to_csv(OUT/"paired.csv",index=False)
    subset=active[active.group.isin(list("ABCDE"))]
    for f,name in (("accuracy","验证准确率"),("tar_at_far_roc_interpolated","ROC插值TAR"),("eer","EER")):
        fig,ax=plt.subplots(figsize=(6.4,3.6))
        for group,block in subset.groupby("group"):
            s=block.groupby("ratio")[f].agg(["mean","std"]);ax.errorbar(s.index*100,s["mean"]*100,yerr=s["std"]*100,marker="o",label=group)
        ax.set(xlabel="遮挡比例（%）",ylabel=name+"（%）");ax.legend(ncol=5);save(fig,name,subset[["group","seed","ratio",f]])
    fig,axes=plt.subplots(1,2,figsize=(8,3.5),layout="constrained")
    base=q[q.group=="E"]
    for ax,f,label in zip(axes,["psnr_db","ssim"],["PSNR（dB）","SSIM"],strict=True):
        for name,block in base.groupby("view"):
            b=block.groupby("ratio")[f].mean().replace(np.inf,np.nan);ax.plot(b.index*100,b,"o-",label=name)
        ax.set(xlabel="遮挡比例（%）",ylabel=label);ax.legend()
    save(fig,"恢复质量",base)
    fig,axes=plt.subplots(1,2,figsize=(8,3.4),layout="constrained")
    for group,block in h[h.group.isin(["A","D","E"])].groupby("group"):
        s=block.groupby("epoch").total.mean();axes[0].plot(s.index,s,label=group)
    e=h[h.group=="E"].groupby("epoch")
    for f in ("reconstruction","consistency","attribute"):
        s=e[f].mean();axes[1].plot(s.index,s,label=f)
    for ax in axes:ax.set(xlabel="轮次",ylabel="损失");ax.legend()
    save(fig,"训练损失",h)
    fig,axes=plt.subplots(1,3,figsize=(9,3),layout="constrained")
    for ax,f,label in zip(axes,["validation_ssim","validation_cos","validation_attr_accuracy"],["SSIM","身份余弦","属性准确率"],strict=True):
        for seed,sub in h[h.group=="E"].groupby("seed"):ax.plot(sub.epoch,sub[f],label=seed)
        ax.set(xlabel="轮次",ylabel=label)
    axes[0].legend();save(fig,"验证任务曲线",h[h.group=="E"])
    fig,ax=plt.subplots(figsize=(5,3.7));rr=[]
    for g in "ABCDE":
        mode="restored" if cfg["groups"][g].get("restore") else "raw"
        raw=runs/f"{g}_42/evaluation/test_{mode}_3.npz"
        with np.load(raw) as ar:f,tpr,_=roc(ar["score"],ar["label"])
        ax.plot(np.maximum(f,1e-6),tpr,label=g)
        grid=np.geomspace(1e-6,1,500);rr.extend(dict(group=g,far=x,tar=y) for x,y in zip(grid,np.interp(grid,f,tpr)))
    ax.set(xscale="log",xlabel="FAR",ylabel="TAR");ax.legend();save(fig,"低误报ROC",pd.DataFrame(rr))
    fig,ax=plt.subplots(figsize=(6.6,3.5));b=active[active.group.isin(["E","D","no_attention","no_restore","no_cons","no_ssim"])&(active.ratio==.5)]
    for i,(g,sub) in enumerate(b.groupby("group",sort=False)):
        ax.scatter([i]*len(sub),100*sub["eer"]);ax.plot(i,100*sub["eer"].mean(),"k_")
    ax.set(xticks=list(range(b.group.nunique())),xticklabels=b.group.unique(),ylabel="EER（%）");ax.tick_params(axis="x",rotation=20);save(fig,"消融与种子",b)
    fig,axes=plt.subplots(1,2,figsize=(8,4.1),layout="constrained",sharey=True)
    means=ef.groupby("group")[["parameters","inference_ms"]].mean()
    axes[0].barh(means.index,means.parameters/1e6,color="#4378a1")
    axes[1].barh(means.index,means.inference_ms,color="#487d72")
    axes[0].set_xlabel("参数量（百万）");axes[1].set_xlabel("单图前向（ms）")
    save(fig,"效率",ef)
    fig,ax=plt.subplots(figsize=(4.8,3.7))
    names=["clean","surgical","n95","cloth"];cm=at[at.group=="E"].groupby("category")[names].sum().loc[names]
    im=ax.imshow(cm.div(cm.sum(axis=1),axis=0),vmin=0,vmax=1,cmap="Blues")
    ax.set(xticks=range(4),xticklabels=names,yticks=range(4),yticklabels=names,xlabel="预测类别",ylabel="真实类别")
    for i in range(4):
        for j in range(4):ax.text(j,i,str(cm.iloc[i,j]),ha="center",va="center",color="white" if cm.iloc[i,j]>.5*cm.iloc[i].sum() else "black")
    fig.colorbar(im,ax=ax);save(fig,"属性混淆矩阵",at)
    print("Verified formal runs:",len(eff))
if __name__=="__main__":aggregate()
