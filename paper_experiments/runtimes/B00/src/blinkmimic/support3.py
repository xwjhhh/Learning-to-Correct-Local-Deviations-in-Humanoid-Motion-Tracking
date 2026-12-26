"""Support-conditioned dynamics. Original WorldModel kinematics and normalization."""
import torch
from torch import nn
from .networks import WorldModel

class Branches(nn.Module):
    def __init__(self, head, mode):
        super().__init__()
        self.head = head
        self.mode = mode

    def forward(self,x):
        y=self.head(x)
        if self.mode=="equal":
            # Exactly equal mixing. Keep every expert active.
            return torch.cat((y[..., :-2], y[..., -2:]*0.),-1)
        if self.mode=="stop":
            return torch.cat((y[..., :-2],y[..., -2:].detach()),-1)
        return y

def build(mode,robot,layout,**options):
    assert mode in ("equal","free","stop","supervised","aux")
    # Don't shift the initialization of the actor/critic when increasing the output width.
    raw=WorldModel(robot.num_joints, layout.dim, **options)
    with torch.random.fork_rng(devices=[]):
        if mode=="aux":
            class Aux(WorldModel):
                def step_c(self,S,a,a_prev,xi_n):
                    from .networks import run_mlp
                    y=run_mlp(self.net,self.in_norm(self.inputs(S,a,a_prev,xi_n)))
                    return self.integrate(S, y[..., :-2]*self.out_norm.std()+self.out_norm.mean), y[..., -2:]
            wm=Aux(robot.num_joints, layout.dim, **options)
            head=nn.Linear(wm.net[-1].in_features,wm.out_dim+2)
        else:
            wm=WorldModel(robot.num_joints,layout.dim,contact_modes=True,**options)
            head=wm.net[-1]
        wm.net[:-1].load_state_dict(raw.net[:-1].state_dict())
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()
            # A small asymmetry is required for the free gate to learn.
            if mode!="aux":
                w=head.weight[:-2].view(4,wm.out_dim,-1)
                w.normal_(std=0.0005)
                w.sub_(w.mean(0,keepdim=True))
            else:
                # Draw identically for the auxiliary label control.
                torch.empty(4,wm.out_dim,head.in_features).normal_(std=0.0005)
        wm.net[-1]=Branches(head,mode)
    return wm

def support_loss(kin,S,feet,logits,mask):
    # Proxy labels come only from real, masked simulator successors.
    # No reference action, evaluation failures or future contacts enter the net.
    with torch.no_grad():
        pos=kin.forward(*S)[0][...,feet,2]
        labels=(pos<.045).float()
    loss=nn.functional.binary_cross_entropy_with_logits(logits,labels,reduction='none').mean(-1)
    return .05*(loss*mask).sum()/mask.shape[0]
