"""RGB-only inference with a light U-Net, shared identity encoder and attribute head."""
import torch
from torch import nn
from torch.nn import functional as F
from src.model import FaceEncoder

def block(n,m):
    return nn.Sequential(nn.Conv2d(n,m,3,padding=1),nn.GroupNorm(4,m),nn.SiLU(),
                         nn.Conv2d(m,m,3,padding=1),nn.GroupNorm(4,m),nn.SiLU())
class Restorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1=block(3,12)
        self.enc2=block(12,24)
        self.center=block(24,32)
        self.dec2=block(56,24)
        self.dec1=block(36,12)
        self.out=nn.Conv2d(12,4,1)
    def forward(self,x):
        a=self.enc1(x)
        b=self.enc2(F.avg_pool2d(a,2))
        c=self.center(F.avg_pool2d(b,2))
        c=self.dec2(torch.cat([F.interpolate(c,size=b.shape[-2:],mode="nearest"),b],1))
        c=self.dec1(torch.cat([F.interpolate(c,size=a.shape[-2:],mode="nearest"),a],1))
        out=self.out(c).float()
        mask=out[:,3:]
        return torch.lerp(x,out[:,:3].sigmoid(),mask.sigmoid()),mask
class Joint(nn.Module):
    def __init__(self,spec,dim):
        super().__init__()
        self.encoder=FaceEncoder("resnet18",spec["attention"],dim)
        self.restorer=Restorer() if spec.get("restore") else None
        self.attribute=nn.Linear(dim,4) if spec.get("attr") else None
    def encode(self,x):
        return self.encoder(x*2-1)
    def forward(self,x):
        restored,mask=self.restorer(x) if self.restorer is not None else (x,None)
        emb=self.encode(restored)
        raw=self.encode(x) if self.attribute is not None and self.restorer is not None else emb
        attr=self.attribute(raw) if self.attribute is not None else None
        return restored,mask,emb,attr
