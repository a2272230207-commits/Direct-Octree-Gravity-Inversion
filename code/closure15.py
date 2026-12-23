"""Exact face-only closure on a current TreeMesh; reused Stage09 audit functions."""
from common import external, MODULES
import numpy as np

module=external(MODULES/'budget_geometry.py','accepted_closure15')
BalancedBudget=module.BalancedBudget


class FaceClosures:
    def __init__(self,geometry):
        self.geometry=geometry
        self.potential={}
        for level in (4,5):
            q=(geometry.centers[level][:,::-1]/np.array([-500,1000,1000])*2**level).astype(int)
            neighbours=np.repeat((q//2)[:,None,:],3,axis=1)
            neighbours[:,np.arange(3),np.arange(3)]+=2*(q%2)-1
            valid=((neighbours>=0)&(neighbours<2**(level-1))).all(-1)
            values=np.full(valid.shape,-1,dtype=int)
            values[valid]=geometry.lookup[level-1][tuple(neighbours[valid].T)]
            self.potential[level]=values

    def census(self,mesh):
        levels=mesh.cell_levels_by_index(np.arange(mesh.n_cells))
        ids=self.geometry.node_indices(mesh.cell_centers,levels)
        candidates=np.flatnonzero(levels<6)
        remap={}
        for level in (3,4,5):
            remap[level]=np.full(8**level+1,-1,dtype=int)
            positions=np.flatnonzero(levels==level)
            remap[level][ids[positions]]=positions
        # A current L5 cell has up to3 coarser L4 faces; those cells each have up to3 L3 faces.
        packed=np.full((len(candidates),13),-1,dtype=int)
        packed[:,0]=candidates
        for level in (4,5):
            rows=np.flatnonzero(levels[candidates]==level)
            if not len(rows):
                continue
            coarse=remap[level-1][self.potential[level][ids[candidates[rows]]]]
            packed[rows,1:4]=coarse
            if level==5:
                for face in range(3):
                    valid=coarse[:,face]>=0
                    l4_ids=ids[coarse[valid,face]]
                    next_coarse=remap[3][self.potential[4][l4_ids]]
                    packed[rows[valid],4+face*3:7+face*3]=next_coarse
        packed.sort(axis=1)
        duplicate=np.zeros_like(packed,dtype=bool)
        duplicate[:,1:]=packed[:,1:]==packed[:,:-1]
        packed[duplicate]=-1
        counts=(packed>=0).sum(1)
        assert (counts>=1).all()
        return levels,ids,candidates,packed,7*counts

    def audit(self,controller,levels,candidates,packed,positions):
        cache={}
        for pos in positions:
            index=int(candidates[pos])
            estimated=set(packed[pos][packed[pos]>=0].tolist())
            reference=module.face_closure(controller.mesh,levels,index,cache)
            assert estimated==reference
            requests=controller.requests+[(controller.mesh.cell_centers[index].copy(),int(levels[index])+1)]
            trial=controller._build(requests)
            actual=module.exact_refinements(controller.mesh,levels,trial,estimated)
            assert actual==estimated and trial.n_cells-controller.mesh.n_cells==7*len(estimated)


def action_scores(levels,ids,packed,gain):
    values=np.zeros(len(levels)+1,dtype=np.float64)
    for level in (3,4,5):
        where=levels==level
        values[np.flatnonzero(where)]=gain[level][ids[where]]
    return values[packed].sum(1)


def layout(controller,geometry,active):
    mesh=controller.mesh
    levels=controller.levels()
    ids=geometry.node_indices(mesh.cell_centers,levels)
    return dict(ids=ids,levels=levels,active_ids=np.array([i for l,i in active],dtype=int),
                active_levels=np.array([l for l,i in active],dtype=int))
