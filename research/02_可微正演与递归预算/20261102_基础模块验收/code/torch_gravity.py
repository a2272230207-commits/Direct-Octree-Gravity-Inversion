"""Density-differentiable gravity with fixed, dimensioned prism coefficients.

G maps g/cm^3 density contrast to SimPEG gz in mGal (z positive upward).
Tree geometry and discrete refinement decisions are not differentiable here.
"""
import torch
from torch import nn


class LinearGravity(nn.Module):
    def __init__(self, sensitivity, block_cells=None):
        super().__init__()
        G=torch.as_tensor(sensitivity)
        if G.ndim!=2 or G.dtype not in (torch.float32,torch.float64):
            raise ValueError('sensitivity must be a 2-D float32/float64 tensor')
        self.register_buffer('G',G)
        self.block_cells=block_cells

    def forward(self,density):
        if density.shape[-1]!=self.G.shape[1]:
            raise ValueError('last density dimension must match sensitivity columns')
        # Encoder AMP must not silently reduce physical accumulation to float16.
        with torch.autocast(device_type=density.device.type,enabled=False):
            density=density.to(dtype=self.G.dtype)
            if self.block_cells is None:
                return density@self.G.T
            result=None
            for start in range(0,self.G.shape[1],self.block_cells):
                stop=min(start+self.block_cells,self.G.shape[1])
                part=density[...,start:stop]@self.G[:,start:stop].T
                result=part if result is None else result+part
            return result

    def data_loss(self,density,observed,sigma):
        return .5*torch.mean(((self(density)-observed)/sigma)**2)


class LeafGravity(nn.Module):
    """Lift constant leaf densities to fine cells; gather backward sums gradients.

This preserves autograd to leaf densities without a dense projection matrix.
"""
    def __init__(self,fine_operator,fine_to_leaf,n_leaf):
        super().__init__()
        self.operator=fine_operator
        self.register_buffer('fine_to_leaf',torch.as_tensor(fine_to_leaf,dtype=torch.long))
        self.n_leaf=int(n_leaf)

    def forward(self,density):
        if density.shape[-1]!=self.n_leaf:raise ValueError('leaf count mismatch')
        return self.operator(density[...,self.fine_to_leaf])

    def data_loss(self,density,observed,sigma):
        return .5*torch.mean(((self(density)-observed)/sigma)**2)
