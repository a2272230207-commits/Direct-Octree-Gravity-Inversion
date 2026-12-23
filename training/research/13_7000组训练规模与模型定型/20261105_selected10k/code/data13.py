"""Read original NPZ once into host RAM; GPU sees only current batches."""
from common import ROOT,V10,CAPS,selected_view,readcsv
from tree_data import Geometry,TreePlan,load_tree
from physics import gravity_operator,original_leaf,weights_for
import numpy as np
import torch

FIELDS=('features','density_L6','observed_gz_mGal','sigma_mGal')

class HostData:
    def __init__(self,view,indices=None):
        self.view=view
        indices=list(range(len(view))) if indices is None else list(indices)
        self.rows=[view.rows[i] for i in indices]
        self.arrays=[np.empty((len(indices),*shape),np.float32)
                     for shape in ((1,50,50),(262144,),(50,50),())]
        for j,i in enumerate(indices):
            sample=view[i]
            for name,buffer in zip(FIELDS,self.arrays):buffer[j]=sample[name]
        self.n=len(indices)
    def batch(self,indices):
        return tuple(torch.as_tensor(np.ascontiguousarray(a[indices]),device='cuda') for a in self.arrays)
    def one(self,index):return self.batch(slice(index,index+1))

def environment(train=True,small=False):
    geometry=Geometry()
    training=HostData(selected_view('train'),range(16) if small else None) if train else None
    view=selected_view('validation')
    roster=readcsv(V10/'protocol/monitor_validation24.csv')
    positions={r['sample_id']:i for i,r in enumerate(view.rows)}
    val=HostData(view,[positions[r['sample_id']] for r in roster[:2 if small else 24]])
    linear=gravity_operator();bank={}
    for cap in CAPS:
        bank[cap]=[]
        for k in range(6):
            tree=load_tree(V10/'cache'/f'teacher_{cap}_{k}.npz')
            plan=TreePlan(tree,geometry);operator=original_leaf(linear,tree)
            bank[cap].append((plan,operator,weights_for(operator)))
    return geometry,training,val,bank,linear

