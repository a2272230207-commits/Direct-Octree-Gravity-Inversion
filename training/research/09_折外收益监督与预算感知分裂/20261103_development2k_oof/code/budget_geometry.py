"""Use the accepted controller and audit the actual closure of its actions."""
from common import V2, MODULES, LEVELS, external
import numpy as np

BalancedBudget = external(MODULES/'balanced_budget.py','accepted_budget09').BalancedBudget

class Lookup:
    def __init__(self):
        with np.load(V2/'protocol/score_lookup_geometry.npz') as z:
            self.geometry={k:z[k] for k in z.files}

    def indices(self, xyz, levels):
        indices=np.full(len(levels),-1,int)
        for l in LEVELS:
            mask=levels==l
            p=xyz[mask] / np.array([1000.,1000.,-500.])
            zyx=(p[:,::-1]*(2**l)).astype(int)
            indices[mask]=self.geometry[f'index_grid_L{l}'][tuple(zyx.T)]
        return indices

    def callback_values(self, scores, xyz, levels):
        ids=self.indices(xyz,levels)
        output=np.zeros(len(ids))
        for l in LEVELS:
            mask=levels==l
            output[mask]=scores[l][ids[mask]]
        return output

def positive_ranks(scores):
    values=np.concatenate([scores[l] for l in LEVELS])
    assert np.isfinite(values).all()
    rank=np.empty(len(values),dtype=float)
    rank[np.argsort(values,kind='stable')]=(np.arange(len(values))+1)/(len(values)+1)
    split=np.cumsum([8**l for l in LEVELS])[:-1]
    return dict(zip(LEVELS,np.split(rank,split)))

def face_closure(mesh, levels, index, cache):
    """One-step closure on the pre-batch tree. Exact costs audited against TreeMesh."""
    if index not in cache:
        closed={index}
        for side in mesh[index].neighbors:
            for j in np.asarray(side).ravel():
                j=int(j)
                if j>=0 and levels[j]<levels[index]:
                    closed.update(face_closure(mesh,levels,j,cache))
        cache[index]=closed
    return cache[index]

def exact_refinements(before, levels, trial, estimated=None):
    if estimated:
        ids=np.array(sorted(estimated))
        found=trial.get_containing_cells(before.cell_centers[ids])
        if 7*len(ids)==trial.n_cells-before.n_cells and np.all(trial.cell_levels_by_index(found)==levels[ids]+1):
            return set(ids.tolist())
    located=trial.get_containing_cells(before.cell_centers)
    delta=trial.cell_levels_by_index(located)-levels
    assert np.all((delta==0)|(delta==1))
    actual=set(np.flatnonzero(delta).tolist())
    assert 7*len(actual)==trial.n_cells-before.n_cells
    return actual
