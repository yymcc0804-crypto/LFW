"""Windowed SSIM, foreground-weighted L1 and mask supervision on paired PNGs."""
import torch
from torch.nn import functional as F

def ssim(x,y):
    # Valid 7x7 uniform window, data range 1, population covariance.
    avg=lambda t:F.avg_pool2d(t,7,1)
    mx,my=avg(x),avg(y)
    vx=(avg(x*x)-mx.square()).clamp_min(0)
    vy=(avg(y*y)-my.square()).clamp_min(0)
    cov=avg(x*y)-mx*my
    return (((2*mx*my+.01**2)*(2*cov+.03**2))/((mx.square()+my.square()+.01**2)*(vx+vy+.03**2))).mean((1,2,3))

def reconstruction(pred,target,masked,mask_logits,use_ssim):
    # PNG pair difference is a supervised proxy for the composited support.
    support=masked.ne(target).any(1,keepdim=True).float()
    weights=1+3*support
    l1=((pred-target).abs()*weights).mean((1,2,3))/weights.mean((1,2,3))
    structural=(1-ssim(pred,target)).mean() if use_ssim else pred.new_zeros(())
    gate=F.binary_cross_entropy_with_logits(mask_logits,support)
    return l1.mean()+structural+.1*gate
