import json,time
import numpy as np
import torch
from common import ROOT
from validation import validate_tree
class Runtime:
    LAYOUT = ('ids','levels','active_ids','active_levels')
    validate_tree = staticmethod(validate_tree)
    def __init__(self,device): self.device=device
    def sync(self):
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
        return time.perf_counter()
    def features(self,raw,sigma):
        n=json.loads((ROOT/'configs/normalization_train7000_only.json').read_text())['channels']['gz']
        x=torch.from_numpy(((raw-n['mean'])/n['std']).astype(np.float32))[None,None].to(self.device)
        return x,torch.tensor([sigma],device=self.device)
