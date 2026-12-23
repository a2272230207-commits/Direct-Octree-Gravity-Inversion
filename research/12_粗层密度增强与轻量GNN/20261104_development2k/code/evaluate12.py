"""Same fixed/adaptive evaluation protocol; GT metrics follow observation-only selection."""
from common import ROOT,V11,V10,V3,CAPS,DEPTHS,development_view,readcsv,writecsv,writejson,sha,source_hashes
from network12 import load_model
from tree_data import Geometry,TreePlan,load_tree,save_tree
from train_joint import collect,targets_at_levels
from physics import gravity_operator,original_leaf,weights_for,evaluate_leaf
from profiled_inference import generate
from planner import Planner
from joint_network import adaptive
from smoke import validate_tree
from train_density import setup
from diagnose_l3 import root_metrics
import argparse,json,re,time
import numpy as np
import torch

def catalogue(kind):
    entries=[]
    for seed in (2026,2027,2028):
        if kind=='fixed':
            path=ROOT/'checkpoints'/f'S0_s{seed}_A.pt'
            if not path.exists():
                path=V11/'checkpoints'/f'C0_P1_s{seed}.pt'
            entries.append((f'S0_s{seed}_A','S0',seed,'A','best',path))
        for selection,suffix in [('best',''),('last','_last')]:
            if kind=='fixed' and selection=='last':
                continue
            entries.append((f'S0_s{seed}_C_{selection}','S0',seed,'C',selection,
                V11/'checkpoints'/f'C0_P1_s{seed}_smooth_broad{suffix}.pt'))
    for path in sorted((ROOT/'checkpoints').glob('*.pt')):
        match=re.fullmatch(r'([A-Za-z0-9]+)_s(202[678])_([AC])(_last)?',path.stem)
        if not match or match[1]=='S0':
            continue
        variant,seed,stage,suffix=match[1],int(match[2]),match[3],match[4]
        if kind=='adaptive' and stage!='C':
            continue
        if kind=='fixed' and suffix:
            continue
        selection='last' if suffix else 'best'
        entries.append((f'{variant}_s{seed}_{stage}_{selection}',variant,seed,stage,selection,path))
    return entries

@torch.no_grad()
def coarse(model,x,truth):
    context=model.encode(x)
    state,rho=model.root(context)
    target=targets_at_levels(truth,model.geometry)[3]
    p,t=rho[0].cpu().numpy(),target[0].cpu().numpy()
    metrics=root_metrics(p,t,model.geometry)
    depth=-model.geometry.centers[3][:,2]
    for a,b in DEPTHS:
        mask=(depth>=a)&(depth<b)
        metrics[f'L3_RMSE_{a}_{b}m']=float(np.sqrt(np.mean((p[mask]-t[mask])**2)))
    coords=model.geometry.norm_coords[3]
    order=np.lexsort((coords[:,2],coords[:,1],coords[:,0])).reshape(64,8)
    left,right=np.triu_indices(8,1)
    a,b=order[:,left].ravel(),order[:,right].ravel()
    feature=state[0].cpu().numpy()
    for centered,label in [(False,'root_vertical_cosine'),(True,'root_centered_vertical_cosine')]:
        z=feature-feature.mean(0) if centered else feature
        value=np.sum(z[a]*z[b],1)/np.maximum(np.linalg.norm(z[a],axis=1)*np.linalg.norm(z[b],axis=1),1e-15)
        metrics[label]=float(value.mean())
    metrics['pred_vertical_SD']=float(p[order].std(1).mean())
    metrics['GT_vertical_SD']=float(t[order].std(1).mean())
    return metrics,p,t

@torch.no_grad()
def message_benchmark(model,x):
    if not model.spec['layers']:
        return dict(message_GPU_ms=0.,message_wall_ms=0.)
    context=model.encode(x)
    seed=context[2]
    state=model.update(context,np.arange(512),3,seed,seed.new_zeros(seed.shape[:2]))
    for _ in range(5):
        model.communicate(state)
    torch.cuda.synchronize()
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    clock=time.perf_counter()
    start.record()
    for _ in range(100):
        model.communicate(state)
    end.record()
    torch.cuda.synchronize()
    return dict(message_GPU_ms=start.elapsed_time(end)/100,message_wall_ms=(time.perf_counter()-clock)*10)

def tree_metrics(tree,geometry):
    depths=np.concatenate([-geometry.centers[l][tree[f'refined_{l}'],2] for l in (3,4,5)])
    return dict(actual_leaf_cells=len(tree['ids']),active_splits=tree['active_count'],balance_splits=tree['balance_count'],
        actual_leaf_increment=len(tree['ids'])-512,balance_leaf_increment=7*tree['balance_count'],
        **{f'leaf_L{l}':int(np.sum(tree['levels']==l)) for l in (3,4,5,6)},
        **{f'refined_{a}_{b}m':int(np.sum((depths>=a)&(depths<b))) for a,b in DEPTHS},
        shallow_refined_fraction=float(np.mean(depths<150)),middle_refined_fraction=float(np.mean((depths>=150)&(depths<300))),
        deep_refined_fraction=float(np.mean(depths>=300)))

@torch.no_grad()
def main(kind):
    setup()
    geometry=Geometry()
    view=development_view('validation')
    roster=readcsv(V3/'protocol/policy_validation120.csv')
    positions={r['sample_id']:i for i,r in enumerate(view.rows)}
    data=collect(view,[positions[r['sample_id']] for r in roster])
    monitor_ids={int(r['sample_id']) for r in readcsv(V10/'protocol/monitor_validation24.csv')}
    linear=gravity_operator()
    bank={}
    for cap in CAPS:
        tree=load_tree(V10/'cache'/f'teacher_{cap}_0.npz')
        bank[cap]=(tree,TreePlan(tree,geometry),original_leaf(linear,tree))
    cache=ROOT/'cache'/f'evaluation_{kind}'
    cache.mkdir(exist_ok=True)
    (ROOT/'cache/representative').mkdir(exist_ok=True)
    rows,spatial=[],[]
    entries=catalogue(kind)
    selection_record=json.loads((ROOT/'protocol/final_selection.json').read_text(encoding='utf-8'))
    rule_variants={selection_record['selected'],selection_record['lowest_density_candidate']}
    with Planner() as planner:
        for name,variant,seed,stage,selection,path in entries:
            signature=dict(checkpoint=sha(path),evaluation_code=sha(__file__),network_code=sha(ROOT/'code/network12.py'))
            saved=cache/f'{name}.json'
            if saved.exists():
                previous=json.loads(saved.read_text(encoding='utf-8'))
                if previous['signature']==signature:
                    rows.extend(previous['rows']);spatial.extend(previous['spatial'])
                    print('Reused '+name,flush=True)
                    continue
            model,ck=load_model(path,geometry)
            model.eval()
            if kind=='adaptive' and selection=='last':
                best_path=(V11/'checkpoints'/f'C0_P1_s{seed}_smooth_broad.pt') if variant=='S0' else ROOT/'checkpoints'/f'{variant}_s{seed}_C.pt'
                best_ck=torch.load(best_path,map_location='cpu',weights_only=True)
                if ck['block']==best_ck['block']:
                    assert all(torch.equal(ck['model'][key],best_ck['model'][key]) for key in ck['model'])
                    base_name=f'{variant}_s{seed}_C_best'
                    copied=[dict(r,run=name,selection='last',cached_equal_weights=True)
                            for r in rows if r['run']==base_name and r['policy']=='learned']
                    maps=[dict(r,run=name,selection='last') for r in spatial if r['run']==base_name]
                    assert len(copied)==240
                    rows.extend(copied);spatial.extend(maps)
                    writejson(saved,dict(signature=signature,rows=copied,spatial=maps))
                    print('Reused identical terminal weights '+name,flush=True)
                    continue
            message=message_benchmark(model,data[0][:1])
            current=[]
            error_sum=np.zeros(512);square_sum=np.zeros(512)
            gt_sum=np.zeros(512);pred_sum=np.zeros(512)
            for i,case in enumerate(roster):
                sid=int(case['sample_id'])
                x,truth,obs,sigma=(v[i:i+1] for v in data)
                root=None
                policies=('fixed',) if kind=='fixed' else (('learned','structure') if
                    selection=='best' and variant in rule_variants else ('learned',))
                for cap in CAPS:
                    for policy in policies:
                        torch.cuda.reset_peak_memory_stats()
                        memory_before=torch.cuda.memory_allocated()
                        torch.cuda.synchronize();start=time.perf_counter()
                        if policy=='fixed':
                            tree,plan,operator=bank[cap]
                            leaf,_,nodes=model.decode(x,plan,True)
                            torch.cuda.synchronize()
                            network_seconds=time.perf_counter()-start
                            timing=dict(network_seconds=network_seconds,planning_seconds=0.,score_D2H_copy_seconds=0.,
                                IPC_callback_overhead_seconds=0.,actual_generated_nodes=plan.decoded_nodes)
                        else:
                            tree,leaf,timing=generate(model,x,planner,cap,policy,ck['norm'],
                                trace=(i==0 and seed==2026 and selection=='best' and policy=='learned'))
                        torch.cuda.synchronize()
                        inference=time.perf_counter()-start
                        peak=torch.cuda.max_memory_allocated()-memory_before
                        if root is None:
                            root,p,t=coarse(model,x,truth)
                            error_sum+=p-t;square_sum+=(p-t)**2;gt_sum+=t;pred_sum+=p
                        if policy=='fixed':
                            for level in (3,4,5):
                                if len(plan.expand[level]):
                                    assert (nodes[level+1][1].reshape(1,-1,8).mean(-1)-
                                            nodes[level][1][:,plan.expand[level]]).abs().max()<1e-6
                        else:
                            operator=original_leaf(linear,tree)
                            validate_tree(tree,geometry)
                        assert torch.isfinite(leaf).all() and (leaf>=0).all()
                        metrics=evaluate_leaf(leaf,tree,truth,obs,sigma,operator,geometry.voxels)
                        counts=weights_for(operator)
                        leaf_mean=float((leaf*counts/counts.sum()).sum())
                        assert abs(leaf_mean-float(p.mean()))<1e-6
                        if policy=='learned':
                            assert timing['actual_generated_nodes']==512+8*((len(tree['ids'])-512)//7)
                        row=dict(run=name,variant=variant,seed=seed,stage=stage,selection=selection,
                            checkpoint_block=ck.get('block',0),checkpoint_epoch=ck.get('epoch',0),policy=policy,
                            cached_equal_weights=False,
                            cap=cap,sample_id=sid,in_monitor24=sid in monitor_ids,parameters=sum(p.numel() for p in model.parameters()),
                            **metrics,**root,**tree_metrics(tree,geometry),**timing,**message,
                            root_fraction_of_leaf_MSE=root['L3_MSE']/metrics['leaf_mean_RMSE_g_cm3']**2,
                            full_inference_seconds=inference+metrics['physical_forward_seconds'],
                            incremental_prediction_GPU_peak_bytes=peak)
                        assert row['root_fraction_of_leaf_MSE']<=1.0001
                        current.append(row)
                        if kind=='adaptive' and i==0 and seed==2026 and selection=='best' and policy=='learned':
                            save_tree(ROOT/'cache/representative'/f'{variant}_ID{sid:05d}_cap{cap}.npz',dict(**tree,rho=leaf[0].cpu().numpy()))
                        if kind=='adaptive' and i==0 and policy=='learned':
                            again,rho,_=adaptive(model,x,planner,cap,'learned',ck['norm'],check=True)
                            assert np.array_equal(again['fine_to_leaf'],tree['fine_to_leaf']) and torch.equal(rho,leaf)
                if (i+1)%40==0:
                    print(f'{kind} {name}: {i+1}/120',flush=True)
            positions=[]
            for node in range(512):
                positions.append(dict(run=name,variant=variant,seed=seed,stage=stage,selection=selection,node_id=node,
                    x_m=geometry.centers[3][node,0],y_m=geometry.centers[3][node,1],depth_m=-geometry.centers[3][node,2],
                    bias=error_sum[node]/120,RMSE=float(np.sqrt(square_sum[node]/120)),
                    mean_GT=gt_sum[node]/120,mean_pred=pred_sum[node]/120))
            rows.extend(current);spatial.extend(positions)
            writejson(saved,dict(signature=signature,rows=current,spatial=positions))
    writecsv(ROOT/'tables'/f'{kind}_validation_per_case.csv',rows)
    writecsv(ROOT/'tables'/f'{kind}_L3_spatial.csv',spatial)
    assert source_hashes()==json.loads((ROOT/'protocol/source_hashes_before.json').read_text(encoding='utf-8'))
    writejson(ROOT/'reports'/f'{kind}_evaluation_audit.json',dict(passed=True,models=len(entries),rows=len(rows),
        cases=120,test_arrays_read=0,all_protected_hashes_unchanged=True,GT_not_used_for_tree_or_density=True,
        same_budget_and_physics=True,leaf_to_root_mass_preserved=True))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=('fixed','adaptive'))
    main(parser.parse_args().kind)
