"""Minimal controlled child-density parameterizations on the Stage 10 network."""
from common import RHO_SCALE
from joint_network import JointNet
import torch
from torch.nn import functional as F

class DensityNet11(JointNet):
    def __init__(self,geometry,parameterization='C0'):
        super().__init__(geometry)
        if parameterization not in ('C0','C1','C2'):
            raise ValueError(parameterization)
        self.parameterization=parameterization

    def spawn(self,context,level,parent_ids,parent_state,parent_rho):
        if self.parameterization=='C0':
            return super().spawn(context,level,parent_ids,parent_state,parent_rho)
        child_ids=self.geometry.children[level][parent_ids].ravel()
        prior=parent_state.repeat_interleave(8,dim=1)
        parent=parent_rho.repeat_interleave(8,dim=1)
        state=self.update(context,child_ids,level+1,prior,parent)
        logits=self.density(state).squeeze(-1)
        scaled=(parent/RHO_SCALE).clamp_min(1e-8)
        inverse_softplus=scaled+torch.log(-torch.expm1(-scaled))
        density=RHO_SCALE*F.softplus(inverse_softplus+logits)
        return state,density

def consistency_loss(nodes,plan):
    numerator=nodes[3][1].new_zeros(())
    denominator=0.
    for level in (3,4,5):
        positions=plan.expand[level]
        if not len(positions):
            continue
        parent=nodes[level][1][:,positions]
        child_mean=nodes[level+1][1].reshape(len(parent),-1,8).mean(-1)
        weight=8.**(-level)
        numerator+=((child_mean-parent)/RHO_SCALE).square().sum()*weight
        denominator+=parent.numel()*weight
    return numerator/max(denominator,1e-20)

def load_model(path,geometry):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    mode=checkpoint.get('parameterization','C0')
    model=DensityNet11(geometry,mode).cuda()
    model.load_state_dict(checkpoint['model'])
    return model,checkpoint
