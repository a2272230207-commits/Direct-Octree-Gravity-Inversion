"""Transactional one-level TreeMesh refinement with an actual leaf-count cap.

Scores are supplied externally. This module guarantees feasibility, not optimal
utility or differentiable topology. Finalized meshes are rebuilt for each trial.
"""
import numpy as np
from discretize import TreeMesh


class BalancedBudget:
    def __init__(self,budget,extent=(1000.,1000.,500.),base_level=3,max_level=6):
        self.extent=np.asarray(extent,float)
        self.base_level=int(base_level);self.max_level=int(max_level)
        self.budget=int(budget);self.requests=[];self.history=[];self.batch_history=[]
        if self.budget<8**self.base_level:raise ValueError('budget is below the base mesh')
        self.mesh=self._build([])

    def _build(self,requests):
        n=2**self.max_level
        mesh=TreeMesh([[(v/n,n)] for v in self.extent],
            x0=[0,0,-self.extent[2]],diagonal_balance=False)
        mesh.refine(self.base_level,finalize=False)
        if requests:
            mesh.insert_cells(np.asarray([r[0] for r in requests]),
                np.asarray([r[1] for r in requests],int),finalize=False,diagonal_balance=False)
        mesh.finalize()
        return mesh

    def levels(self):
        return self.mesh.cell_levels_by_index(np.arange(self.mesh.n_cells))

    def locate(self,point):
        # discretize returns a scalar for a single query, not always length-one.
        return int(np.asarray(self.mesh.get_containing_cells(np.asarray(point)[None,:])).item())

    def try_split(self,index):
        before=self.mesh.n_cells;level=int(self.levels()[index])
        center=self.mesh.cell_centers[index].copy()
        if level>=self.max_level:
            result=dict(accepted=False,reason='maximum_level',before=before,after=before,
                trial_leaves=before,increment=0,automatic_splits=0,level=level)
        else:
            requests=self.requests+[(center,level+1)]
            trial=self._build(requests)
            increment=trial.n_cells-before
            if increment<7 or increment%7:raise RuntimeError('unexpected refinement increment')
            accepted=trial.n_cells<=self.budget
            result=dict(accepted=accepted,reason='accepted' if accepted else 'budget_exceeded',
                before=before,after=trial.n_cells if accepted else before,
                trial_leaves=trial.n_cells,increment=increment,
                automatic_splits=increment//7-1,level=level)
            if accepted:self.requests=requests;self.mesh=trial
        result.update(center_x=float(center[0]),center_y=float(center[1]),center_z=float(center[2]))
        self.history.append(result)
        assert self.mesh.n_cells<=self.budget
        return result

    def run(self,score_function,progress=None):
        accepted=0
        while True:
            if self.budget-self.mesh.n_cells<7:
                self.stop_reason='budget_granularity';break
            levels=self.levels()
            scores=np.asarray(score_function(self.mesh.cell_centers,levels,self.budget-self.mesh.n_cells),float)
            if scores.shape!=(self.mesh.n_cells,) or not np.isfinite(scores).all():
                raise ValueError('scores must be a finite vector over current leaves')
            scores=np.where(levels<self.max_level,scores,-np.inf)
            candidates=np.lexsort((np.arange(len(scores)),-scores))
            committed=False
            for index in candidates:
                if scores[index]<=0:break
                if self.try_split(int(index))['accepted']:
                    accepted+=1;committed=True
                    if progress and accepted%100==0:progress(accepted,self.mesh.n_cells)
                    break
            if not committed:
                self.stop_reason='no_feasible_positive_candidate';break
        return self.mesh

    def assert_legal(self):
        assert self.mesh.n_cells<=self.budget
        assert np.isclose(self.mesh.cell_volumes.sum(),np.prod(self.extent),rtol=1e-12)
        levels=self.levels()
        assert levels.min()>=self.base_level and levels.max()<=self.max_level
        # Face neighbors can be one index or a list of fine neighbors.
        maximum=0
        for i in range(self.mesh.n_cells):
            for side in self.mesh[i].neighbors:
                for j in np.asarray(side).ravel():
                    if j>=0:maximum=max(maximum,abs(int(levels[i])-int(levels[j])))
        assert maximum<=1
        return {'volume_m3':float(self.mesh.cell_volumes.sum()),'max_face_level_difference':maximum,
            'min_level':int(levels.min()),'max_level':int(levels.max())}

    def run_batched(self,score_function,batch_size=32):
        """Choose feasible prefixes of current priorities, then rescore the new tree.

        All candidates in a batch are distinct current leaves. Trial trees include
        face-balance closure. Batched and sequential trees need not be identical.
        """
        if batch_size<1:raise ValueError('batch_size must be positive')
        while self.budget-self.mesh.n_cells>=7:
            levels=self.levels()
            scores=np.asarray(score_function(self.mesh.cell_centers,levels,self.budget-self.mesh.n_cells),float)
            if scores.shape!=(self.mesh.n_cells,) or not np.isfinite(scores).all():
                raise ValueError('scores must be finite over current leaves')
            order=np.lexsort((np.arange(len(scores)),-scores))
            order=order[(levels[order]<self.max_level)&(scores[order]>0)]
            committed=False
            while len(order):
                candidates=order[:batch_size]
                additions=[(self.mesh.cell_centers[i].copy(),int(levels[i])+1) for i in candidates]
                trial=self._build(self.requests+additions)
                k=len(additions)
                if trial.n_cells>self.budget:
                    # Prefix refinement is monotone, so find the largest fitting prefix.
                    low,high=0,k-1
                    while low<high:
                        mid=(low+high+1)//2
                        probe=self._build(self.requests+additions[:mid])
                        if probe.n_cells<=self.budget:low=mid
                        else:high=mid-1
                    k=low
                    if k:trial=self._build(self.requests+additions[:k])
                if k:
                    delta=trial.n_cells-self.mesh.n_cells
                    assert delta>=7*k and delta%7==0 and trial.n_cells<=self.budget
                    self.batch_history.append(dict(before=self.mesh.n_cells,after=trial.n_cells,
                        active_actions=k,automatic_splits=delta//7-k,increment=delta))
                    self.requests+=additions[:k];self.mesh=trial;committed=True
                    break
                order=order[1:]
            if not committed:
                self.stop_reason='no_feasible_positive_candidate';break
        else:self.stop_reason='budget_granularity'
        return self.mesh
