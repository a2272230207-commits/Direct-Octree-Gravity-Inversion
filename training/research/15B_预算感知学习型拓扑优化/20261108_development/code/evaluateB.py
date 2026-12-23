"""Frozen-head development comparison. Decisions are GT-free; physical scoring follows."""
from commonB import *
from cachedB import evaluate
from physics import gravity_operator,original_leaf,evaluate_leaf
from evaluation14 import score_l3,l6_value
import inference14 as infer
import torch

@torch.no_grad()
def main():
    cfg=protocol();old.verify_hashes(cfg['protected_sources']);infer.setup()
    cohorts={k:chosen(k) for k in ('main120','extra120')}
    primary=[]
    for seed in SEEDS:
        selected=ROOT/'checkpoints'/f'closure_full_s{seed}_selected.pt'
        auxiliary=ROOT/'checkpoints'/f'local_matched_s{seed}_selected.pt'
        assert selected.exists() and auxiliary.exists()
        for cohort,rows in cohorts.items():
            for label,path,policies in [('baseline',None,('B0','Structure','PreviousPhysics')),
                                        ('main',selected,('B1','B2')),('local',auxiliary,('LocalMatched',))]:
                tag=f'{cohort}_{label}_final'
                out=ROOT/'tables'/f'{tag}_s{seed}_cached.csv'
                if out.exists():
                    result=old.readcsv(out)
                    if path:assert all(r['head_sha256']==old.sha(path) for r in result)
                else:
                    result=evaluate(path,seed,rows,tag,policies)
                    writecsv(out,result)
                primary.extend(result)
                print(f'{cohort} {label} seed {seed}: {len(result)} cached rows',flush=True)
    # Each candidate's selected head is fixed before this broad development evaluation.
    grid=infer.Grid();linear=gravity_operator();lookup=row_lookup('validation');results=[]
    store=ROOT/'cache/trees/metrics';store.mkdir(exist_ok=True)
    for index,record in enumerate(primary):
        seed,sid,cap=int(record['seed']),int(record['sample_id']),int(record['cap'])
        row=lookup[sid];policy=record['policy']
        path=Path(record['tree_path']);metric=store/(path.stem+'.json')
        signature=dict(tree=old.sha(path),model=old.sha(fg1(seed)),code=old.sha(Path(__file__)))
        if metric.exists():
            cached=readjson(metric);assert cached['signature']==signature
            results.append(cached['row']);continue
        data=readjson(path)['tree']
        compact={k:np.asarray(data[k],int) for k in infer.LAYOUT}
        tree=grid.restore(compact,cap);tree['max_face_level_difference']=data['max_face_level_difference']
        infer.validate_tree(tree,grid)
        with np.load(record['prediction_cache']) as z:
            rho=np.empty(len(tree['ids']),np.float32)
            for l in (3,4,5,6):
                mask=tree['levels']==l;rho[mask]=z[f'rho{l}'][tree['ids'][mask]]
            root=z['rho3'];raw=z['raw'];sigma=float(z['sigma'])
            predictions={l:z[f'rho{l}'].astype(float) for l in (3,4,5,6)}
        with np.load(old.FULL/row['path']) as z:truth=z['density_L6']
        leaf=torch.from_numpy(rho)[None].cuda();gt=torch.from_numpy(truth)[None].cuda()
        obs=torch.from_numpy(raw)[None].cuda();s=torch.tensor([sigma],device='cuda')
        op=original_leaf(linear,tree)
        metrics=evaluate_leaf(leaf,tree,gt,obs,s,op,grid.voxels)
        coarse=score_l3(root,truth,grid)
        mass_error=abs(float(np.dot(rho,tree['volumes']/5e8))-float(root.astype(float).mean()))
        assert mass_error<1e-6
        target={6:truth.astype(float)}
        for l in (5,4,3):target[l]=target[l+1][grid.children[l]].mean(-1)
        gains={}
        for l in (3,4,5):
            child=predictions[l+1][grid.children[l]]
            mu=target[l+1][grid.children[l]]
            gains[l]=((predictions[l][:,None]-mu)**2-(child-mu)**2).mean(-1)/8**l
        trace=[]
        for action in data['trace']:
            local=float(gains[int(action['level'])][int(action['node_id'])])
            closed=sum(float(gains[int(l)][int(i)]) for l,i in zip(action['closure_levels'],action['closure_ids']))
            trace.append(dict(**action,actual_local_MSE_gain=local,actual_closed_MSE_gain=closed,
                              actual_unit_cost_gain=closed/action['delta_cells']))
        trace_file=metric.with_suffix('.trace.json')
        writejson(trace_file,dict(sample_id=sid,seed=seed,policy=policy,cap=cap,actions=trace))
        final=dict(sample_id=sid,group_id=row['group_id'],seed=seed,policy=policy,cap=cap,
            cohort=record['cohort'],head_sha256=record.get('head_sha256'),FG1_sha256=old.sha(fg1(seed)),
            **metrics,**coarse,**l6_value(rho,tree,truth,grid),**infer.tree_metrics(tree,grid),**{k:row[k] for k in
                ('depth_stratum','volume_stratum','core_depth_m','core_volume_fraction','morphology_cluster')},
            cached_decision_seconds=data['worker_seconds'],closure_queries=data['closure_queries'],
            candidate_score_exposures=data['candidate_score_exposures'],planning_seconds_cached=data['planning_seconds'],
            positive_closed_action_fraction=float(np.mean([t['actual_closed_MSE_gain']>0 for t in trace])),
            positive_local_action_fraction=float(np.mean([t['actual_local_MSE_gain']>0 for t in trace])),
            mean_action_cost=float(np.mean([t['delta_cells'] for t in trace])),
            L5_positive_local_fraction=float(np.mean([t['actual_local_MSE_gain']>0 for t in trace if t['level']==5])) if any(t['level']==5 for t in trace) else None,
            mass_conservation_abs_g_cm3=mass_error,
            leaf_mass_mean_g_cm3=float(np.dot(rho,tree['volumes']/5e8)),
            leaf_mass_relative_error=float((np.dot(rho,tree['volumes']/5e8)-truth.astype(float).mean())/truth.astype(float).mean()),
            tree_path=str(path),prediction_cache=record['prediction_cache'],
            trace_path=str(trace_file),metrics_GT_only_after_tree=True,test_arrays_read=0)
        writejson(metric,dict(signature=signature,row=final));results.append(final)
        if (index+1)%100==0:print(f'physical/depth development scoring {index+1}/{len(primary)}',flush=True)
    assert len(results)==240*3*2*6
    writecsv(ROOT/'tables/development_per_case.csv',results)
    old.verify_hashes(cfg['protected_sources'])
    writejson(ROOT/'protocol/validation_complete.json',dict(passed=True,cases=240,main120=True,extra120=True,
        seeds=SEEDS,budgets=CAPS,rows=len(results),head_same_for_B1_B2=True,decoder_frozen=True,test_arrays_read=0))

if __name__=='__main__':main()
