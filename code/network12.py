"""Small, explicit changes to the accepted C0 network; no dense density path."""
from common import ROOT,RHO_SCALE,writejson
from density_model import DensityNet11
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE_SPECS={
    'S0':dict(feature='single',message='none',layers=0,l3_weight=0.),
    'S1':dict(feature='single',message='none',layers=0,l3_weight=.1),
    'S2':dict(feature='single',message='none',layers=0,l3_weight=.3),
    'F1':dict(feature='multi',message='none',layers=0,l3_weight=0.),
    'F2':dict(feature='depth',message='none',layers=0,l3_weight=0.),
    'G1':dict(feature='single',message='graph',layers=1,l3_weight=0.),
    'G3':dict(feature='single',message='mlp',layers=1,l3_weight=0.)}

def specs():
    path=ROOT/'protocol/variants.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(BASE_SPECS)

def add_spec(name,value):
    values=specs()
    if name in values:
        assert values[name]==value
    values[name]=value
    writejson(ROOT/'protocol/variants.json',values)

def neighbours6(geometry):
    index=np.rint(geometry.norm_coords[3]*8-.5).astype(int)
    lookup={tuple(x):i for i,x in enumerate(index)}
    neighbours=np.zeros((512,6),int)
    mask=np.zeros((512,6),np.float32)
    offsets=np.concatenate([np.eye(3,dtype=int),-np.eye(3,dtype=int)])
    for i,xyz in enumerate(index):
        for side,offset in enumerate(offsets):
            key=tuple(xyz+offset)
            if key in lookup:
                neighbours[i,side]=lookup[key]
                mask[i,side]=1
    assert int(mask.sum())==2688
    for i in range(512):
        for j in neighbours[i][mask[i].astype(bool)]:
            assert i in neighbours[j][mask[j].astype(bool)]
    return neighbours,mask

class DensityNet12(DensityNet11):
    def __init__(self,geometry,spec):
        super().__init__(geometry,'C0')
        self.spec=dict(spec)
        if spec['feature']!='single':
            self.multiscale=nn.Linear(24+32,16)
        if spec['feature']=='depth':
            self.depth_condition=nn.Sequential(nn.Linear(4,16),nn.GELU(),nn.Linear(16,16))
        if spec['layers']:
            ids,mask=neighbours6(geometry)
            self.register_buffer('root_neighbours',torch.as_tensor(ids,dtype=torch.long))
            self.register_buffer('root_mask',torch.as_tensor(mask))
            self.messages=nn.ModuleList([nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Linear(32,32))
                                         for _ in range(spec['layers'])])

    def encode(self,gz):
        if self.spec['feature']=='single':
            return super().encode(gz)
        assert gz.shape[1:]==(1,50,50)
        first=self.encoder1(gz)
        second=self.encoder2[1](self.encoder2[0](first))
        third=self.encoder2[3](self.encoder2[2](second))
        global_context=self.global_context(self.encoder2[4](third).flatten(1))
        seed=self.seed_project(self.roots(global_context).reshape(-1,512,16))
        return gz,(first,second,third),seed

    @staticmethod
    def sample_feature(feature,xy,stride):
        # Conv centers at input indices 0,stride,...; observations at x=(j+.5)/50.
        indices=(50*xy-.5)/stride
        size=feature.new_tensor([feature.shape[-1],feature.shape[-2]])
        grid=2*(indices+.5)/size-1
        return F.grid_sample(feature,grid,padding_mode='border',align_corners=False)[:,:,0].transpose(1,2)

    def update(self,context,ids,level,prior,parent_rho):
        if self.spec['feature']=='single':
            return super().update(context,ids,level,prior,parent_rho)
        gz,maps,_=context
        xyz,meta=self.geometry_features(ids,level,prior.device,prior.dtype)
        xy=xyz[None,None,:,:2].expand(len(gz),-1,-1,-1)
        obs=F.grid_sample(gz,2*xy-1,padding_mode='border',align_corners=False)[:,:,0].transpose(1,2)
        first=self.sample_feature(maps[0],xy,2)
        extra=self.multiscale(torch.cat([self.sample_feature(maps[1],xy,4),
                                        self.sample_feature(maps[2],xy,8)],-1))
        if self.spec['feature']=='depth':
            # Physical depth / 500 m and physical dimensions divided by domain dimensions.
            depth_size=torch.cat([xyz[:,2:3],meta[:,-3:]/meta.new_tensor([1.,1.,.5])],-1)
            extra=extra*(1+.1*torch.tanh(self.depth_condition(depth_size))[None])
        feature=first+extra
        return self.node(torch.cat([prior,obs,feature,meta[None].expand(len(gz),-1,-1),
                                   (parent_rho/RHO_SCALE).unsqueeze(-1)],-1))

    def root(self,context):
        if not self.spec['layers']:
            return super().root(context)
        seed=context[2]
        state=self.update(context,np.arange(512),3,seed,seed.new_zeros(seed.shape[:2]))
        state=self.communicate(state)
        rho=RHO_SCALE*F.softplus(self.density(state).squeeze(-1)-.7)
        return state,rho

    def communicate(self,state):
        for layer in self.messages:
            if self.spec['message']=='graph':
                neighbours=state[:,self.root_neighbours]
                pooled=(neighbours*self.root_mask[None,:,:,None]).sum(2)/self.root_mask.sum(1)[None,:,None]
            else:
                pooled=state
            state=state+.1*layer(torch.cat([state,pooled],-1))
        return state

def load_model(path,geometry,device='cuda'):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    model=DensityNet12(geometry,checkpoint.get('spec',BASE_SPECS['S0'])).to(device)
    model.load_state_dict(checkpoint['model'])
    return model,checkpoint
