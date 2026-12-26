"""Phase conditioned value function. Reference frames are shared across queries."""
import torch
from torch import nn
from .networks import RunningNorm,run_mlp

class ValueFlow(nn.Module):
    def __init__(self,n,mode):
        super().__init__()
        assert mode in ('align','mean','fixed')
        self.mode=mode
        self.state=nn.Linear(n-730,256)
        self.frames=nn.Linear(73,64)
        self.t=nn.Parameter(torch.randn(10,64)*.02)
        self.read=nn.Sequential(nn.Linear(512,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,1))
    def forward(self,x):
        s=torch.nn.functional.elu(self.state(x[...,:-730]))
        v=self.frames(x[...,-730:].unflatten(-1,(10,73)))
        k=torch.nn.functional.elu(v+self.t.to(v.dtype))
        q=s.unflatten(-1,(4,64))
        if self.mode=="mean":
            m=k.mean(-2,keepdim=True).expand_as(q)
        else:
            key=k if self.mode=="align" else self.t.to(k.dtype)
            prob=((q@key.transpose(-2,-1))*.125).softmax(-1)
            m=prob@k
        return self.read(torch.cat((s,m.flatten(-2)),-1))

class Value3(nn.Module):
    def __init__(self,n,mode):
        super().__init__()
        assert n==914
        self.norm=RunningNorm(n)
        self.net=ValueFlow(n,mode)
    def forward(self,x):
        return run_mlp(self.net,self.norm(x)).squeeze(-1)
