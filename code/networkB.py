"""Small shared member MLP trained by complete-closure signed gain."""
from common import FEATURES
import torch
from torch import nn

class ClosureHead(nn.Module):
    def __init__(self,mean,std,scale):
        super().__init__()
        self.register_buffer('feature_mean',torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer('feature_std',torch.as_tensor(std,dtype=torch.float32))
        self.register_buffer('target_scale',torch.tensor(float(scale),dtype=torch.float32))
        self.layers=nn.Sequential(nn.Linear(FEATURES,64),nn.GELU(),
                                  nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.layers[-1].weight);nn.init.zeros_(self.layers[-1].bias)

    def forward(self,features):
        return self.layers((features-self.feature_mean)/self.feature_std).squeeze(-1)

    def closure(self,features,weights):
        return (self(features)*weights).sum(-1)

def load_head(path,device='cuda'):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    model=ClosureHead(ck['feature_mean'],ck['feature_std'],ck['target_scale']).to(device)
    model.load_state_dict(ck['model']);model.eval()
    return model,ck
