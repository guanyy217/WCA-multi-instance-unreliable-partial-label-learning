import math
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
import scipy.io as sio
def require(ok,reason):
    if not ok:raise ValueError(reason)

def rank_bank(x,m,q,qm,ks,train):
    n,l=m.shape
    require(max(ks)*4<n-int(train) and min(ks)>0,"neighborhood size")
    b=descriptor(x.flatten(0,1))
    norms=b.square().sum(1).masked_fill(~m.flatten(),torch.inf)
    order={k:torch.empty((int(qm.sum()),4*k),device=x.device,dtype=torch.int32) for k in ks}
    if train:
        require(q is x and qm is m,"self-edge convention")
        owner=torch.arange(n,device=x.device).repeat_interleave(m.sum(1))
    left=0
    for part in q[qm].split(768):
        raw=torch.addmm(norms[None],descriptor(part),b.T,alpha=-2.)
        dist=raw.view(len(part),n,l).amin(2)
        del raw
        right=left+len(part)
        if train:
            dist.scatter_(1,owner[left:right,None],torch.inf)
        # Separate topk calls preserve the tie handling of the default.
        for k in ks:
            order[k][left:right]=dist.topk(4*k,largest=False,sorted=True).indices
        left=right
    return order

def weights(ranks,mask,n,k,train):
    b=n-int(train)
    ids=mask.flatten().nonzero(as_tuple=True)[0]
    dense=torch.zeros((mask.numel(),n),device=mask.device)
    for lo in range(0,len(ranks),4096):
        ref=ranks[lo:lo+4096].long()
        w=dense.new_zeros(len(ref),n)
        for j in (k,k*2,k*4):
            inc=1./(3*math.sqrt(j*(b-j)/(b-1)))
            w.scatter_add_(1,ref[:,:j],w.new_full((len(w),j),inc))
        dense.index_copy_(0,ids[lo:lo+len(w)],w)
    return dense.view(*mask.shape,n)

def compute(w,m,z,T,first=False):
    # Independent columns for every condition and class. Pool within a bag only.
    a=z.double().masked_fill(~m[...,None],-torch.inf)
    if T==1.:
        v=a.logsumexp(1)
    else:
        v=T*(a/T).logsumexp(1)
    if first:
        return v
    return F.softplus(v-T*m.sum(1,keepdim=True).double().log())-math.log(2.)

def multi(w,v,m,tm,s,T,steps):
    a,n,c=s.shape
    state=s.transpose(0,1).reshape(n,-1).contiguous()
    bank=w.sum(-1,keepdim=True)
    def scores(z):
        return z.reshape(len(z),a,c).transpose(0,1)
    for d in range(steps):
        centered=state-state.mean(0)
        delta=centered/(n-1)
        var=(centered.square().sum(0)-centered.square())/(n-1)-delta.square()
        hx=(w@centered+bank*delta[:,None])/var.clamp_min(1.e-10).sqrt()[:,None]
        hq=v@(centered/centered.square().mean(0).clamp_min(1.e-10).sqrt())
        ref=compute(w,m,hx,T)
        query=compute(v,tm,hq,T)
        yield scores(calibrate(ref[None],query[None])[0][0])
        if d+1==steps:
            return
        if d==0:
            sd,mu=torch.std_mean(state,0,correction=0)
            ref=compute(w,m,w@((state-mu)/sd.clamp_min(1.e-6)),T,True)
        state=ref.reshape(n,a,c).softmax(2).float().reshape(n,-1)

def agreements(pred,s):
    # Shape is cases x models x held-out training bags. Within each case,
    # the chance agreement is estimated from other bags of equal width.
    out=torch.zeros_like(pred,dtype=torch.double)
    for j in range(len(s)):
        width=s[j].sum(1)
        for k in width.unique():
            mask=width==k
            marks=s[j,mask].double()
            size=len(marks)
            if size<2:
                continue
            centered=(marks-marks.mean(0))*(size/(size-1))
            out[j,:,mask]=centered.gather(1,pred[j,:,mask].T).T
    return out

def descriptor(x):
    if x.size(-1) != 784:
        return x
    # Same fixed image feature map in every neighborhood-based head.
    image = x.view(-1, 1, 28, 28)
    dx = F.pad(image[:, :, :, 2:] - image[:, :, :, :-2], (1, 1, 0, 0))
    dy = F.pad(image[:, :, 2:, :] - image[:, :, :-2, :], (0, 0, 1, 1))
    theta = torch.arange(8, device=x.device).view(1, -1, 1, 1) * (math.pi/4)
    projected = dx * torch.cos(theta) + dy * torch.sin(theta)
    hist = F.avg_pool2d(projected.relu().pow(2), 6, stride=3, padding=1).sqrt()
    return torch.cat([F.normalize(x - x.mean(-1, keepdim=True)),
                      F.normalize(hist.flatten(1))], dim=1)

def calibrate(reference,query):
    sd, mu = torch.std_mean(reference,dim=1,correction=0,keepdim=True)
    # Subtract only nonnegative offsets. Never enlarge a path.
    return (query-mu.clamp_min(0))/sd.clamp_min(1), mu, sd

def load_mipl_data(data_path):

    raw = sio.loadmat(data_path, variable_names=["data"])
    data = raw["data"]

    bags = []

    for i in range(len(data)):

        # 第一列为每个包包含的实例特征
        bag = np.asarray(data[i, 0], dtype=np.float32)

        # 检查数据有效性
        if bag.ndim != 2 or len(bag) == 0:
            raise ValueError("Invalid bag data")

        if not np.isfinite(bag).all():
            raise ValueError("Invalid feature values")

        bags.append(np.ascontiguousarray(bag))

    return bags

def preprocess_data(bags, train_ids, normalize=False):

    # 统一数据类型
    bags = [
        np.ascontiguousarray(bag, dtype=np.float32)
        for bag in bags
    ]

    # 可选：Z-score标准化
    if normalize:

        # 仅使用训练集实例计算均值和标准差
        train_features = np.concatenate(
            [bags[i] for i in train_ids],
            axis=0
        )

        mean = train_features.mean(
            axis=0, dtype=np.float64
        )

        std = train_features.std(
            axis=0, dtype=np.float64
        )

        std = np.where(std == 0, 1.0, std)

        # 对全部数据应用相同的标准化参数
        bags = [
            ((bag - mean) / std).astype(np.float32)
            for bag in bags
        ]

    # 转换为PyTorch张量
    bags = [
        torch.from_numpy(bag)
        for bag in bags
    ]

    return bags

def pad_bags(bags):

    # 获取每个包的真实实例数量
    lengths = torch.tensor(
        [len(bag) for bag in bags],
        dtype=torch.long
    )

    # 对不同长度的包进行零填充
    padded_bags = pad_sequence(
        bags,
        batch_first=True,
        padding_value=0.0
    )

    # 创建有效实例掩码
    max_len = padded_bags.shape[1]

    mask = (
        torch.arange(max_len).unsqueeze(0)
        < lengths.unsqueeze(1)
    )

    return padded_bags, mask
