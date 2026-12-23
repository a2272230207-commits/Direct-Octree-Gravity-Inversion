"""Original one-action budget commits; common candidate/cost cadence for all strategies."""
from commonB import *
from closure15 import FaceClosures,BalancedBudget,module,layout
from tree_data import Geometry,send,receive
import sys,time

def run(request,grid,inp=None,out=None):
    cap=request['cap'];policy=request['policy']
    if request.get('scores'):
        with np.load(request['scores']) as z:
            scores={l:z[f'q{l}'] for l in (3,4,5)}
    else:scores=None
    c=BalancedBudget(cap);closure=FaceClosures(grid);active=[];trace=[]
    closure_seconds=0.;planning_seconds=0.;score_seconds=0.;callback_seconds=0.
    trials=0;closed_queries=0;calls=0
    start=time.perf_counter()
    while cap-c.mesh.n_cells>=7:
        clock=time.perf_counter()
        levels,ids,candidates,packed,cost=closure.census(c.mesh)
        closure_seconds+=time.perf_counter()-clock
        closed_queries+=len(candidates);calls+=1
        clock=time.perf_counter()
        values=np.zeros(len(levels)+1)
        if scores is None:
            waiting=time.perf_counter()
            send(out,dict(kind='score',levels=levels,ids=ids))
            reply=receive(inp)
            values[:-1]=reply['values']
            callback_seconds+=time.perf_counter()-waiting
        else:
            for level in (3,4,5):
                positions=np.flatnonzero(levels==level)
                values[positions]=scores[level][ids[positions]]
        raw=values[packed].sum(1) if policy in ('B1','B2','LocalMatched') else values[candidates]
        if policy=='B2':raw=raw/cost
        assert np.isfinite(raw).all()
        feasible=np.flatnonzero(cost<=cap-c.mesh.n_cells)
        trials+=len(candidates)
        if not len(feasible):break
        chosen=int(feasible[np.argsort(-raw[feasible],kind='stable')[0]])
        index=int(candidates[chosen]);expected=set(packed[chosen][packed[chosen]>=0].tolist())
        score_seconds+=time.perf_counter()-clock
        before=c.mesh;before_cells=c.mesh.n_cells
        clock=time.perf_counter()
        accepted=c.try_split(index)
        planning_seconds+=time.perf_counter()-clock
        assert accepted['accepted'] and accepted['increment']==cost[chosen]
        assert module.exact_refinements(before,levels,c.mesh,expected)==expected
        active.append((int(levels[index]),int(ids[index])))
        trace.append(dict(level=int(levels[index]),node_id=int(ids[index]),depth_m=-grid.centers[int(levels[index])][int(ids[index]),2],
            before_cells=before_cells,after_cells=c.mesh.n_cells,delta_cells=int(cost[chosen]),
            closure_levels=levels[np.array(sorted(expected))].tolist(),closure_ids=ids[np.array(sorted(expected))].tolist(),
            forced_splits=int(cost[chosen]//7-1),raw_score=float(raw[chosen]),
            predicted_closed_gain=float(values[packed[chosen]].sum()) if policy in ('B1','B2','LocalMatched') else None))
    elapsed=time.perf_counter()-start
    legal=c.assert_legal()
    return dict(kind='tree',**layout(c,grid,active),cap=cap,policy=policy,trace=trace,
        closure_seconds=closure_seconds,planning_seconds=planning_seconds,
        worker_scoring_seconds=max(0.,score_seconds-callback_seconds),callback_seconds=callback_seconds,
        worker_seconds=elapsed,candidate_score_exposures=trials,closure_queries=closed_queries,
        score_callbacks=calls,max_face_level_difference=legal['max_face_level_difference'],
        active_count=len(active),balance_count=(c.mesh.n_cells-512)//7-len(active),
        all_feasible_actions_considered=True)

def main():
    geometry=Geometry()
    inp,out=sys.stdin.buffer,sys.stdout.buffer
    while True:
        try:request=receive(inp)
        except EOFError:return
        if request['mode']=='quit':return
        result=run(request,geometry,inp,out)
        send(out,result)

if __name__=='__main__':main()
