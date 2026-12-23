"""Exact closure supervision at sampled non-Oracle training tree states."""
from commonB import *
from closure15 import FaceClosures,BalancedBudget,action_scores
from tree_data import Geometry

def select_candidates(levels,ids,candidates,cost,gain,grid,rng):
    selected={}
    depth=-grid.centers[3][0,2]
    candidate_level=levels[candidates]
    depths=np.array([-grid.centers[int(l)][int(i),2] for l,i in zip(candidate_level,ids[candidates])])
    for l in (3,4,5):
        for a,b in ((0,150),(150,300),(300,500)):
            pool=np.flatnonzero((candidate_level==l)&(depths>=a)&(depths<b))
            for j in rng.choice(pool,min(2,len(pool)),replace=False):selected[int(j)]=0
    for tag,values in [(1,gain),(2,cost)]:
        order=np.argsort(values,kind='stable')
        for bin_ids in np.array_split(order,3):
            remaining=np.array([j for j in bin_ids if int(j) not in selected],int)
            if len(remaining):selected[int(rng.choice(remaining))]=tag
    return list(selected.items())

def build_states(data,grid,seed,sid):
    states=[]
    for policy,targets in [('B0',(1024,2048)),('Structure',(3072,4096)),('Random',(1536,4096))]:
        c=BalancedBudget(4096)
        pending=list(targets)
        rng=np.random.default_rng(np.random.SeedSequence([2026,seed,sid,91]))
        scores={l:rng.random(8**l) if policy=='Random' else data[('old' if policy=='B0' else 'structure')+str(l)] for l in (3,4,5)}
        def capture():
            nonlocal pending
            if policy=='B0' and not states:
                states.append((policy,'base',c.mesh,list(c.requests)))
            if pending and c.mesh.n_cells>=pending[0]:
                target=pending.pop(0)
                states.append((policy,str(target),c.mesh,list(c.requests)))
        def scoring(xyz,levels,remaining):
            capture()
            ids=grid.node_indices(xyz,levels)
            raw=np.zeros(len(levels))
            for l in (3,4,5):
                mask=levels==l;raw[mask]=scores[l][ids[mask]]
            use=np.flatnonzero(levels<6)
            rank=use[np.argsort(raw[use],kind='stable')]
            result=np.zeros(len(levels));result[rank]=(np.arange(len(rank))+1)/(len(rank)+1)
            return result
        c.run_batched(scoring,batch_size=32)
        capture()
    return states

def main(input_path,output_path):
    import time
    start=time.perf_counter()
    with np.load(input_path,allow_pickle=False) as z:data={k:z[k] for k in z.files}
    seed,sid=int(data['seed']),int(data['sample_id'])
    grid=Geometry();closure=FaceClosures(grid)
    fields={name:[] for name in ('features','weights','member_ids','member_levels','target','local_target','cost',
        'state_id','state_cells','remaining','node_id','level','xyz','origin','old_score','structure_score','parent_rho',
        'feasible','active_slot')}
    states=build_states(data,grid,seed,sid)
    audits=0
    for state_id,(policy,tag,mesh,requests) in enumerate(states):
        c=BalancedBudget(4096);c.mesh=mesh;c.requests=requests
        levels,ids,candidates,packed,cost=closure.census(mesh)
        gain=action_scores(levels,ids,packed,{l:data[f'gain{l}'] for l in (3,4,5)})
        rng=np.random.default_rng(np.random.SeedSequence([2026,seed,sid,state_id]))
        chosen=select_candidates(levels,ids,candidates,cost,gain,grid,rng)
        closure.audit(c,levels,candidates,packed,np.array([chosen[0][0]],int))
        audits+=1
        for j,origin in chosen:
            members=packed[j][packed[j]>=0]
            features=np.zeros((13,FEATURES),np.float32)
            weights=np.zeros(13,np.float32)
            ml=np.zeros(13,np.int8);mi=np.full(13,-1,np.int32)
            local=0.
            for position,node in enumerate(members):
                l,i=int(levels[node]),int(ids[node])
                features[position]=data[f'f{l}'][i]
                weights[position]=.01/8**l
                mi[position]=i;ml[position]=l
                local+=float(data[f'gain{l}'][i])
            assert np.isclose(local,gain[j],rtol=1e-12,atol=1e-12)
            node=int(candidates[j]);level=int(levels[node]);node_id=int(ids[node])
            values=dict(features=features,weights=weights,member_ids=mi,member_levels=ml,target=gain[j],
                local_target=data[f'gain{level}'][node_id],cost=cost[j],state_id=state_id,state_cells=mesh.n_cells,
                remaining=4096-mesh.n_cells,node_id=node_id,level=level,xyz=grid.centers[level][node_id],
                origin=origin,old_score=data[f'old{level}'][node_id],
                structure_score=data[f'structure{level}'][node_id],parent_rho=data[f'rho{level}'][node_id],
                feasible=bool(cost[j]<=4096-mesh.n_cells),active_slot=int(np.flatnonzero(members==node)[0]))
            for name,value in values.items():fields[name].append(value)
    arrays={k:np.asarray(v) for k,v in fields.items()}
    arrays.update(sample_id=np.array(sid),seed=np.array(seed),group_id=data['group_id'],
                  state_policy=np.array([v[0] for v in states]),state_target=np.array([v[1] for v in states]))
    save_npz(output_path,**arrays)
    writejson(output_path.with_suffix('.json'),dict(passed=True,rows=len(fields['target']),states=len(states),
        label_seconds=time.perf_counter()-start,original_trial_audits=audits,input_sha256=old.sha(input_path),
        output_sha256=old.sha(output_path),test_arrays_read=0))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();main(Path(a.input),Path(a.output))
