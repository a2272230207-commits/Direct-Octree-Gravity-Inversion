"""The same GT-free member features for labels, cached decisions and live deployment."""
from common import FEATURES
import torch
import numpy as np

@torch.no_grad()
def member_features(model,live,level,ids):
    state,rho=live.fetch(level,ids)
    child_ids=model.geometry.children[level][ids].ravel()
    child_state,child_rho=live.fetch(level+1,child_ids)
    child=child_rho.reshape(1,-1,8)
    change=(child_state.reshape(1,-1,8,32)-state[:,:,None]).square().mean((2,3)).sqrt()
    features=torch.cat([model.split_features(state,rho,ids,level),
        (child-rho[...,None])/.1,change[...,None],child.std(-1,correction=0)[...,None]/.1],-1)[0]
    assert features.shape==(len(ids),FEATURES)
    return features,state,rho,child
