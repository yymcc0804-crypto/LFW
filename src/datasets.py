"""Read paired views from a disk-backed array in stable original-image order."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import yaml
from torch.utils.data import Dataset

ROOT=Path(__file__).resolve().parents[1]
def settings():
    return yaml.safe_load((ROOT/"configs/experiment.yaml").read_text(encoding="utf-8"))
def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def prepare(cfg):
    folder=ROOT/cfg["cache"]
    folder.mkdir(exist_ok=True,parents=True)
    manifest=ROOT/cfg["manifest"]
    fingerprint=checksum(manifest)
    stamp=folder/"index.json"
    if stamp.exists():
        index=json.loads(stamp.read_text(encoding="utf-8"))
        if index["manifest_sha256"]!=fingerprint:raise ValueError("Manifest changed; select a new cache")
        return index
    groups={}
    with manifest.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["quality_status"]=="area_pass":
                groups.setdefault(r["pair_id"],{})[float(r["occlusion_ratio_target"])]=r
    tmp=folder/"views.pending.npy"
    data=np.lib.format.open_memmap(tmp,mode="w+",dtype="uint8",shape=(len(groups),6,112,112,3))
    classes=["","surgical","n95","cloth"]
    records=[]
    for i,(key,g) in enumerate(sorted(groups.items())):
        assert set(g)==set(cfg["ratios"])
        records.append(dict(key=key,identity=g[0]["identity"],split=g[0]["split"],
                            labels=[classes.index(g[r]["mask_type"]) for r in cfg["ratios"]]))
        for j,r in enumerate(cfg["ratios"]):
            assert g[r]["identity"]==g[0]["identity"] and g[r]["split"]==g[0]["split"]
            with Image.open(g[r]["image_path"]) as im:data[i,j]=np.asarray(im.convert("RGB"))
        if i%2000==0:print("Cached originals:",i,flush=True)
    data.flush()
    del data
    tmp.replace(folder/"views.npy")
    result=dict(manifest_sha256=fingerprint,records=records)
    tmp=stamp.with_suffix(".tmp")
    tmp.write_text(json.dumps(result),encoding="utf-8")
    tmp.replace(stamp)
    return result
class Views(Dataset):
    def __init__(self,cfg,index,split):
        self.images=np.load(ROOT/cfg["cache"]/"views.npy",mmap_mode="r")
        self.rows=[(i,r) for i,r in enumerate(index["records"]) if r["split"]==split]
        ids={name:i for i,name in enumerate(sorted({r["identity"] for _,r in self.rows}))}
        self.targets=[ids[r["identity"]] for _,r in self.rows]
        self.classes=len(ids)
        self.epoch=0
        self.seed=0
        self.level=None
    def __len__(self):return len(self.rows)
    def __getitem__(self,j):
        i,r=self.rows[j]
        level=self.level if self.level is not None else (i+self.seed+self.epoch)%6
        x=torch.from_numpy(self.images[i,level].copy()).permute(2,0,1)
        y=torch.from_numpy(self.images[i,0].copy()).permute(2,0,1)
        return x,y,self.targets[j],r["labels"][level]
