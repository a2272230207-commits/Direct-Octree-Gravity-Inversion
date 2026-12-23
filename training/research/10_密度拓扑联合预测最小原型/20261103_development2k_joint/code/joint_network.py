"""Sparse node decoder with a mass-preserving sibling density head."""
from common import RHO_SCALE
from tree_data import TreePlan
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def gpu_index(ids,device):
    return torch.as_tensor(ids,dtype=torch.long,device=device)

class JointNet(nn.Module):
    def __init__(self, geometry):
        super().__init__()
        self.geometry=geometry
        self.encoder1=nn.Sequential(nn.Conv2d(1,16,3,2,1),nn.GELU())
        self.encoder2=nn.Sequential(nn.Conv2d(16,24,3,2,1),nn.GELU(),
                                    nn.Conv2d(24,32,3,2,1),nn.GELU(),nn.AdaptiveAvgPool2d(4))
        self.global_context=nn.Sequential(nn.Linear(512,96),nn.GELU())
        self.roots=nn.Linear(96,512*16)
        self.seed_project=nn.Linear(16,32)
        self.node=nn.Sequential(nn.Linear(60,48),nn.GELU(),nn.Linear(48,32),nn.GELU())
        self.density=nn.Linear(32,1)
        self.split=nn.Sequential(nn.Linear(37,32),nn.GELU(),nn.Linear(32,1))

    def encode(self,gz):
        assert gz.ndim==4 and gz.shape[1:]==(1,50,50)
        local=self.encoder1(gz)
        context=self.global_context(self.encoder2(local).flatten(1))
        seed=self.seed_project(self.roots(context).reshape(-1,512,16))
        return gz,local,seed

    def geometry_features(self, ids, level, device, dtype):
        xyz=torch.as_tensor(self.geometry.norm_coords[level][ids],device=device,dtype=dtype)
        octant=torch.zeros_like(xyz) if level==3 else torch.as_tensor(self.geometry.octants[level][ids],device=device,dtype=dtype)
        scalars=xyz.new_tensor([(level-3)/3,2.**(-level),2.**(-level),.5*2.**(-level)]).expand(len(ids),-1)
        return xyz,torch.cat([xyz,octant,scalars],dim=-1)

    def update(self, context, ids, level, prior, parent_rho):
        gz,local,_=context
        xyz,meta=self.geometry_features(ids,level,prior.device,prior.dtype)
        xy=xyz[None,None,:,:2].expand(len(gz),-1,-1,-1)
        obs=F.grid_sample(gz,2*xy-1,padding_mode='border',align_corners=False)[:,:,0].transpose(1,2)
        # The stride-2 feature map is centered at observation indices 0,2,...,48.
        feature_xy=2*(xy+.01)-1
        feat=F.grid_sample(local,feature_xy,padding_mode='border',align_corners=False)[:,:,0].transpose(1,2)
        return self.node(torch.cat([prior,obs,feat,meta[None].expand(len(gz),-1,-1),
                                   (parent_rho/RHO_SCALE).unsqueeze(-1)],dim=-1))

    def root(self,context):
        seed=context[2]
        ids=np.arange(512)
        latent=self.update(context,ids,3,seed,seed.new_zeros(seed.shape[:2]))
        rho=RHO_SCALE*F.softplus(self.density(latent).squeeze(-1)-.7)
        return latent,rho

    def spawn(self,context,level,parent_ids,parent_state,parent_rho):
        child_ids=self.geometry.children[level][parent_ids].ravel()
        prior=parent_state.repeat_interleave(8,dim=1)
        rr=parent_rho.repeat_interleave(8,dim=1)
        state=self.update(context,child_ids,level+1,prior,rr)
        logits=self.density(state).squeeze(-1).reshape(len(state),-1,8)
        density=(8*parent_rho[...,None]*F.softmax(logits,dim=-1)).flatten(1)
        return state,density

    def split_features(self,state,density,ids,level):
        xyz=torch.as_tensor(self.geometry.norm_coords[level][ids],device=state.device,dtype=state.dtype)
        aux=torch.cat([xyz,xyz.new_full((len(ids),1),(level-3)/2)],dim=-1)
        return torch.cat([state,(density/RHO_SCALE).unsqueeze(-1),aux[None].expand(len(state),-1,-1)],dim=-1)

    def split_logits(self,state,density,ids,level):
        return self.split(self.split_features(state,density,ids,level)).squeeze(-1)

    def decode(self,gz,plan,return_nodes=False):
        context=self.encode(gz)
        nodes={3:self.root(context)}
        leaves=[]
        for l in (3,4,5,6):
            latent,rho=nodes[l]
            leaves.append(rho[:,gpu_index(plan.leaf_positions[l],rho.device)])
            if l<6:
                pos=gpu_index(plan.expand[l],rho.device)
                parents=plan.ids[l][plan.expand[l]]
                if len(parents):
                    nodes[l+1]=self.spawn(context,l,parents,latent[:,pos],rho[:,pos])
                else:
                    nodes[l+1]=(latent[:,:0],rho[:,:0])
        leaf=torch.cat(leaves,dim=1)[:,gpu_index(plan.leaf_order,gz.device)]
        return (leaf,context,nodes) if return_nodes else leaf

class LiveNodes:
    """Keep compact arrays of generated nodes. Grow only requested sibling groups."""
    def __init__(self,model,gz):
        self.model=model
        self.context=model.encode(gz)
        self.nodes={3:model.root(self.context)}
        self.positions={l:np.full(8**l,-1,int) for l in (3,4,5,6)}
        self.positions[3][:]=np.arange(512)
        self.generated=512

    def fetch(self,level,ids):
        if level>3:
            missing=ids[self.positions[level][ids]<0]
            if len(missing):
                parents=np.unique(self.model.geometry.parents[level][missing])
                state,rho=self.fetch(level-1,parents)
                z,r=self.model.spawn(self.context,level-1,parents,state,rho)
                child_ids=self.model.geometry.children[level-1][parents].ravel()
                offset=0 if level not in self.nodes else self.nodes[level][1].shape[1]
                self.positions[level][child_ids]=offset+np.arange(len(child_ids))
                self.nodes[level]=(z,r) if not offset else (torch.cat([self.nodes[level][0],z],1),
                                                              torch.cat([self.nodes[level][1],r],1))
                self.generated+=len(child_ids)
        index=gpu_index(self.positions[level][ids],self.context[0].device)
        state,rho=self.nodes[level]
        return state[:,index],rho[:,index]

@torch.no_grad()
def adaptive(model,gz,planner,cap,policy,norm=None,trace=False,check=False,max_parent=5):
    assert len(gz)==1
    start=time.perf_counter()
    live=LiveNodes(model,gz)
    torch.cuda.synchronize()
    net_seconds=time.perf_counter()-start
    def priorities(levels,ids):
        nonlocal net_seconds
        start=time.perf_counter()
        values=np.zeros(len(ids))
        eligible=levels<=max_parent
        for l in range(3,max_parent+1):
            mask=levels==l
            if not mask.any():
                continue
            q=ids[mask]
            state,rho=live.fetch(l,q)
            if policy=='structure':
                children=model.geometry.children[l][q].ravel()
                _,child=live.fetch(l+1,children)
                score=child.reshape(-1,8).var(dim=-1,correction=0)/8**l
            else:
                z=model.split_logits(state,rho,q,l)[0]
                mean,std=norm[str(l)]
                score=(z*std+mean)*(RHO_SCALE**2/8**l)
            values[mask]=score.cpu().numpy()
        active=np.flatnonzero(eligible)
        order=active[np.argsort(values[active],kind='stable')]
        ranks=np.zeros(len(ids))
        ranks[order]=(np.arange(len(order))+1)/(len(order)+1)
        net_seconds+=time.perf_counter()-start
        return ranks
    tree=planner.plan(cap,'adaptive',priorities,trace=trace,check=check)
    start=time.perf_counter()
    parts=[]
    order=[]
    for l in (3,4,5,6):
        mask=np.flatnonzero(tree['levels']==l)
        if len(mask):
            _,rho=live.fetch(l,tree['ids'][mask])
            parts.append(rho)
            order.extend(mask.tolist())
    leaf=torch.cat(parts,1)[:,gpu_index(np.argsort(order),gz.device)]
    torch.cuda.synchronize()
    net_seconds+=time.perf_counter()-start
    return tree,leaf,dict(network_seconds=net_seconds,decoded_nodes=live.generated)
