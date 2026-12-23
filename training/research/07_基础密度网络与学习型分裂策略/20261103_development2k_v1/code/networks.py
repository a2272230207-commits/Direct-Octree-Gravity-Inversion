import torch
from torch import nn

class DensityNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(1,16,3,2,1),nn.GELU(),
            nn.Conv2d(16,32,3,2,1),nn.GELU(),nn.Conv2d(32,48,3,2,1),nn.GELU(),nn.AdaptiveAvgPool2d((4,4)))
        self.bridge=nn.Linear(48*4*4,32*4*4*4)
        self.decoder=nn.Sequential(nn.ConvTranspose3d(32,24,4,2,1),nn.GELU(),
            nn.ConvTranspose3d(24,16,4,2,1),nn.GELU(),nn.ConvTranspose3d(16,8,4,2,1),nn.GELU(),
            nn.ConvTranspose3d(8,4,4,2,1),nn.GELU())
        self.output=nn.Conv3d(4,1,3,padding=1)
        nn.init.constant_(self.output.bias,-3.)

    def forward(self,x):
        a=self.bridge(self.encoder(x).flatten(1)).reshape(-1,32,4,4,4)
        return torch.nn.functional.softplus(self.output(self.decoder(a))[:,0])

class SplitHead(nn.Module):
    def __init__(self,features=18):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(features,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,x):return self.layers(x).squeeze(-1)
