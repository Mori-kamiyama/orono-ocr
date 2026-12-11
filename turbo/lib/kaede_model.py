"""Kaede: RepViT + RSEFPN256 + layout-enhanced multi-kernel head.

LEM is a PyTorch-only adaptation of SegHist (Apache-2.0), copyright 2024
Xingjian Hu, Peking University. Upstream 37ca1bd18d292420c5387bf4a43f86027a13032b.
See turbo/LICENSE.SegHist. Changed: native attention/FFN modules,
explicit padding masks and six PSE logits; not weight-compatible with upstream.
"""

import math

import torch

from torch import nn

def conv_bn(cin, cout, k=1, groups=1, activation=True):
    layers = [nn.Conv2d(cin, cout, k, padding=k//2, groups=groups), nn.BatchNorm2d(cout)]
    if activation: layers.append(nn.ReLU())
    return nn.Sequential(*layers)

class FFN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.net = nn.Sequential(nn.Linear(c,c//2),nn.GELU(),nn.Linear(c//2,c),nn.Dropout(.1))
    def forward(self,x): return x+self.net(self.norm(x))

class SpatialDyReLU(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(d,d//4),nn.GELU(),nn.Dropout(.1),
            nn.Linear(d//4,4*c),nn.GELU(),nn.Dropout(.1),nn.LayerNorm(4*c))
        self.register_buffer('coef',torch.tensor([1.,1.,.5,.5]))
        self.register_buffer('const',torch.tensor([1.,0.,0.,0.]))
    def forward(self,x,z,attn):
        b,c,h,w=x.shape
        p=(attn.mean(1) @ self.project(z)).reshape(b,h*w,c,4)
        p=p*self.coef+self.const
        f=x.flatten(2).transpose(1,2).unsqueeze(-1)
        return (f*p[...,:2]+p[...,2:]).max(-1).values.transpose(1,2).reshape(b,c,h,w)

class LayoutBlock(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c,self.cb,self.heads=c,c//4,4
        self.znorm=nn.LayerNorm(c)
        self.zquery=nn.Linear(c,c)
        self.zffn=FFN(c)
        self.selfnorm=nn.LayerNorm(c)
        self.selfattn=nn.MultiheadAttention(c,8,dropout=.1,batch_first=True)
        self.selfffn=FFN(c)
        self.reduce=conv_bn(c,c//4,activation=False)
        self.spatial=conv_bn(c//4,c//4,7,groups=c//16,activation=False)
        self.key=nn.Linear(c,c//4); self.value=nn.Linear(c,c//4)
        self.act1=SpatialDyReLU(c//4,c); self.act2=SpatialDyReLU(c//4,c)
        self.localffn=FFN(c//4)
        self.expand=conv_bn(c//4,c)
    def split(self,x):
        return x.reshape(x.shape[0],x.shape[1],self.heads,-1).transpose(1,2)
    def forward(self,x,z,valid):
        # The learned attention logits and dynamic affine coefficients can
        # exceed FP16's finite range on the trained Kaede checkpoint. Keep
        # this numerically sensitive block in FP32 while the surrounding
        # backbone, neck and head remain eligible for autocast.
        with torch.autocast(device_type=x.device.type,enabled=False):
            return self._forward_fp32(x.float(),z.float(),valid)
    def _forward_fp32(self,x,z,valid):
        b,c,h,w=x.shape
        # Exclude padding before max pooling, not only after attention.
        masked=x.masked_fill(~valid[:,None],float('-inf'))
        pooled=torch.cat([masked.amax(3).transpose(1,2),masked.amax(2).transpose(1,2)],1)
        keep=torch.cat([valid.any(2),valid.any(1)],1)
        pooled=pooled.masked_fill(~keep[:,:,None],0)
        q=self.split(self.zquery(self.znorm(z))); kv=self.split(pooled)
        a=((q @ kv.transpose(-1,-2))/math.sqrt(c//self.heads)).masked_fill(~keep[:,None,None],float('-inf')).softmax(-1)
        z=self.zffn(z+(a @ kv).transpose(1,2).reshape(b,z.shape[1],c))
        zn=self.selfnorm(z)
        z=self.selfffn(z+self.selfattn(zn,zn,zn,need_weights=False)[0])
        local=self.reduce(x)
        q=self.split(local.flatten(2).transpose(1,2))
        k,v=self.split(self.key(z)),self.split(self.value(z))
        a=((q @ k.transpose(-1,-2))/math.sqrt(self.cb//self.heads)).softmax(-1)
        feedback=(a @ v).transpose(1,2).reshape(b,h*w,self.cb)
        local=self.act2(self.spatial(self.act1(local,z,a)),z,a)
        local=self.localffn(local.flatten(2).transpose(1,2)+feedback).transpose(1,2).reshape(b,self.cb,h,w)
        return (x+self.expand(local))*valid[:,None],z
