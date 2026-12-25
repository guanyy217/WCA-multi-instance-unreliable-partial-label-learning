"""80-epoch candidate-supervised encoder used by the WCA study."""
import hashlib
import math
import os
import random

import numpy as np
import torch
from torch import nn
from digest import sha256_array


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_seed(seed):
    if seed != 0:
        raise ValueError("The frozen WCA experiments use initialization seed zero")
    return seed


def seed_everything(seed: int, deterministic: bool = True) -> None:
    seed = validate_seed(seed)
    random.seed(validate_seed(seed))
    np.random.seed(validate_seed(seed))
    torch.manual_seed(validate_seed(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(validate_seed(seed))
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)


class InstanceScores(nn.Module):
    def __init__(self,d,c):
        super().__init__()
        self.image = d==784
        if self.image:
            self.encoder=nn.Sequential(
                nn.Conv2d(1,20,5),nn.ReLU(),nn.MaxPool2d(2),
                nn.Conv2d(20,50,5),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),
                nn.Linear(800,192),nn.ReLU(),nn.Dropout(.45),nn.Linear(192,c))
        else:
            self.encoder=nn.Sequential(nn.Linear(d,192),nn.BatchNorm1d(192),nn.GELU(),
                                       nn.Dropout(.25),nn.Linear(192,128),nn.BatchNorm1d(128),
                                       nn.GELU(),nn.Dropout(.25),nn.Linear(128,c))

    def forward(self,x):
        b,n,d=x.shape
        z=x.reshape(-1,1,28,28) if self.image else x.flatten(0,1)
        return 5*torch.tanh(self.encoder(z).reshape(b,n,-1)/5)


def normalized(p):
    sd,mu=torch.std_mean(p,dim=0,correction=0,keepdim=True)
    return (p-mu)/sd.clamp_min(.001),mu,sd.clamp_min(.001)


def objective(z,s):
    # A fixed weak contrast protects against candidate likelihood saturation.
    y=s/s.sum(1,keepdim=True)
    marginal=torch.logsumexp(z,1)-torch.logsumexp(z.masked_fill(s==0,-torch.inf),1)
    return (.5*marginal-(z*y).sum(1)).mean()


def pool(values, log_mass):
    log_prior = log_mass.log_softmax(dim=1)
    return torch.logsumexp(values + log_prior[..., None], dim=1)


def fit(x,m,test,tm,s,train_ids,T,epochs,base_lr=.001):
    seed_everything(0)
    net=InstanceScores(x.size(-1),s.shape[-1]).to(x.device)
    initial=hashlib.sha256()
    for name,p in net.state_dict().items():
        initial.update(name.encode())
        initial.update(p.detach().cpu().numpy().tobytes())
    lm=torch.zeros_like(m,dtype=x.dtype).masked_fill(~m,-torch.inf)
    qm=torch.zeros_like(tm,dtype=x.dtype).masked_fill(~tm,-torch.inf)
    optim=torch.optim.AdamW(net.parameters(),lr=base_lr,weight_decay=.0001,fused=True)
    b=128 if x.size(-1)==784 else 512
    def aggregate(xx,prior):
        h=net(xx)
        return pool(h,prior) if T==1. else T*pool(h/T,prior)
    def scores(xx,prior):
        return torch.cat([aggregate(xx1,pr1) for xx1,pr1 in zip(xx.split(b),prior.split(b))])
    order=[]
    output={}
    for i in range(max(epochs)):
        ids=torch.randperm(len(x),device=x.device)
        order.append(ids)
        optim.param_groups[0]["lr"]=base_lr*(.2+.4*(1+math.cos(math.pi*i/80)))
        for rows in ids.split(b):
            optim.zero_grad(set_to_none=True)
            z=normalized(aggregate(x[rows],lm[rows]))[0]
            loss=objective(z,s[rows])
            loss.backward()
            optim.step()
        if i+1 in epochs:
            net.eval()
            with torch.no_grad():
                _,mu,sd=normalized(scores(x,lm))
                pred=(scores(test,qm)-mu)/sd
                require(torch.isfinite(pred).all(),"nonfinite prediction")
                output[i+1]=pred
            net.train()
    ids=torch.stack(order).cpu().numpy()
    require(np.all(np.sort(ids,axis=1)==np.arange(len(train_ids))),"shuffle error")
    return output,dict(initial=initial.hexdigest(),order=sha256_array(train_ids[ids]),epochs=max(epochs),batch=b,prefixes={str(e):sha256_array(train_ids[ids[:e]]) for e in (10,20,40,80) if e<=len(ids)})
