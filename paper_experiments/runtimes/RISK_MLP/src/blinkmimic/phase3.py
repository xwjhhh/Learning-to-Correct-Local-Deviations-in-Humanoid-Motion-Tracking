"""A short-window biped controller. Leg queries see disjoint local measurements.
Each attended value goes directly to the corresponding leg's action head.
"""
import torch
from torch import nn

class PhaseDecoder(nn.Module):
    def __init__(self,mode):
        super().__init__()
        assert mode in ('shared','local','swap','no_vel','global')
        self.mode=mode
        self.query=nn.Linear(10*18,96)
        self.key=nn.Linear(12,96)
        self.value=nn.Linear(12,96)
        self.bias=nn.Parameter(torch.linspace(0.,-1.,10))
        self.global_state=nn.Sequential(nn.Linear(1720,1024),nn.ELU(),nn.Linear(1024,512),nn.ELU())
        self.leg=nn.Sequential(nn.Linear(96*2+512,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),nn.Linear(256,6))
        self.upper=nn.Sequential(nn.Linear(512,512),nn.ELU(),nn.Linear(512,17))
        with torch.no_grad():
            for mod in (self.upper,self.leg):
                mod[-1].weight.mul_(.01)
                mod[-1].bias.zero_()

    @staticmethod
    def legs(x):
        return x.unflatten(-1,(2,6)).transpose(-3,-2)

    def attend(self,x):
        g=x[...,:730].unflatten(-1,(10,73))
        h=x[...,730:].unflatten(-1,(10,99))
        obs=torch.cat([self.legs(h[...,i:i+12]) for i in (0,29,64)],-1)
        ref=torch.cat([self.legs(g[...,i:i+12]) for i in (15,44)],-1)
        q=self.query(obs.flatten(-2))
        k=self.key(ref)
        if self.mode=='no_vel':
            k=self.key(torch.cat([ref[...,:6],torch.zeros_like(ref[...,6:])],-1))
        logits=(q.unsqueeze(-2)*k).sum(-1)*(96**-.5)
        if self.mode=='shared':
            logits=logits.mean(-2,keepdim=True).expand_as(logits)
        if self.mode=='swap':
            logits=logits.flip(-2)
        if self.mode=='global':
            logits=logits*0
        w=torch.softmax(logits+self.bias.to(logits.dtype),-1)
        value=(w.unsqueeze(-1)*self.value(ref)).sum(-2)
        return q,value,w

    def forward(self,x):
        q,v,_=self.attend(x)
        trunk=self.global_state(x)
        z=torch.cat([q,v,trunk.unsqueeze(-2).expand(*q.shape[:-1],512)],-1)
        return torch.cat([self.leg(z).flatten(-2),self.upper(trunk)],-1)

def build_actor(mode,goal_dim,obs_dim,hist,act_dim):
    assert (goal_dim,obs_dim,hist,act_dim)==(730,99,10,29)
    return nn.Identity(), PhaseDecoder(mode), 'linear'
