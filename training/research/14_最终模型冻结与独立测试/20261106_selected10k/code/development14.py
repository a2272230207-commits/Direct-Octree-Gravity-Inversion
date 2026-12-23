"""Matched FG1 topology, candidate ranks and development mass-tail diagnosis."""
from inference14 import *
from collections import defaultdict
from train_joint import targets_at_levels
from evaluate12 import coarse
from physics import gravity_operator, original_leaf, evaluate_leaf
from tree_data import save_tree

META = ('group_id','depth_stratum','volume_stratum','core_depth_m','core_volume_fraction',
        'source_peak_density','morphology_cluster')

class Census:
    """Record the union of nodes scored by the unchanged inference routine."""
    def __init__(self, planner):
        self.planner = planner
        self.ids = defaultdict(set)

    def plan(self, cap, mode, scorer, **options):
        def capture(levels, ids):
            for l in (3,4,5):
                self.ids[l].update(ids[levels==l].tolist())
            return scorer(levels,ids)
        return self.planner.plan(cap,mode,capture,**options)


@torch.no_grad()
def candidate_audit(model, ck, x, raw, sigma, row, planner, seed, cap):
    census = Census(planner)
    for policy in ('learned','structure'):
        joint_prediction(model,ck,x,sigma,census,cap,policy)
    with np.load(FULL/row['path'], allow_pickle=False) as z:
        truth = torch.from_numpy(z['density_L6'])[None].cuda()
    grid = model.geometry
    target = targets_at_levels(truth,grid)
    live = LiveNodes(model,x)
    output = []
    for level in (3,4,5):
        ids = np.array(sorted(census.ids[level]),dtype=int)
        if not len(ids):
            continue
        state, parent = live.fetch(level,ids)
        children = grid.children[level][ids]
        _, child = live.fetch(level+1,children.ravel())
        child = child.reshape(1,-1,8)
        gt = target[level+1][:,children]
        parent = parent.unsqueeze(-1)
        gain = ((gt-parent).square()-(gt-child).square()).mean(-1)[0].cpu().numpy()
        mean, sd = ck['norm'][str(level)]
        learned = ((model.split_logits(state,parent.squeeze(-1),ids,level)[0]*sd+mean)*.01/8**level).cpu().numpy()
        structure = (child.var(-1,correction=0)/8**level)[0].cpu().numpy()
        for i,node in enumerate(ids):
            output.append(dict(sample_id=row['sample_id'],seed=seed,cap=cap,level=level,node_id=node,
                depth_m=-grid.centers[level][node,2],learned=learned[i],structure=structure[i],
                actual_signed_gain_g2_cm6=gain[i],actual_global_gain=gain[i]/8**level))
    return output


def historical():
    lookup={}
    for r in readcsv(V13/'tables/adaptive_validation_per_case.csv'):
        if r['selection']=='best':
            lookup[(r['variant'],int(r['seed']),int(r['cap']),r['policy'],int(r['sample_id']))] = r
    assert len(lookup)==36000
    return lookup


@torch.no_grad()
def topology():
    setup()
    spec = load_json(FREEZE)
    for name,info in spec['checkpoints'].items():
        assert sha(Path(name))==info['sha256']
    grid = Grid()
    val = rows_for('validation')
    old = historical()
    store = ROOT/'cache/development'
    store.mkdir(exist_ok=True)
    candidate_ids = {int(r['sample_id']) for r in readcsv(V11/'protocol/candidate_diagnostic12.csv')}
    with Planner() as planner:
        for seed in SEEDS:
            model,ck = load_model(joint_checkpoint('FG1',seed),grid)
            model.eval()
            for start in range(0,1000,20):
                path = store/f'FG1_{seed}_{start:04d}.json'
                if path.exists():
                    previous = load_json(path)
                    assert previous['freeze']==sha(FREEZE) and previous['code']==sha(Path(__file__))
                    continue
                output, candidates = [], []
                for row in val[start:start+20]:
                    sid = int(row['sample_id'])
                    raw,sigma = observation(row)
                    x,s = features(raw,sigma)
                    for cap in CAPS:
                        a, p, t = joint_prediction(model,ck,x,s,planner,cap,'learned')
                        b, q, u = joint_prediction(model,ck,x,s,planner,cap,'structure')
                        for key, tree, stats in [('learned',a,t),('structure',b,u)]:
                            ref = old['FG1',seed,cap,key,sid]
                            assert len(tree['ids']) == int(ref['actual_leaf_cells'])
                            assert stats['actual_generated_nodes'] == int(ref['actual_generated_nodes'])
                            assert tree['balance_count'] == int(ref['balance_splits'])
                        ma,mb = tree_metrics(a,grid),tree_metrics(b,grid)
                        result = dict(sample_id=sid, seed=seed, cap=cap,
                            **{k:row[k] for k in META}, **overlap(a,b,grid))
                        for label, metrics, stats in [('learned',ma,t),('structure',mb,u)]:
                            ref = old['FG1',seed,cap,label,sid]
                            result.update({f'{label}_{k}':v for k,v in metrics.items() | stats.items()})
                            result.update({f'{label}_{k}':float(ref[k]) for k in
                                ('density_RelL2','gravity_WRMSE','full_inference_seconds','density_RMSE_300_500m')})
                        output.append(result)
                        if sid in candidate_ids:
                            candidates.extend(candidate_audit(model,ck,x,raw,s,row,planner,seed,cap))
                atomic_json(path,dict(freeze=sha(FREEZE),code=sha(Path(__file__)),rows=output,candidates=candidates))
                print(f'development FG1 seed {seed}: {start+20}/1000',flush=True)
    tables = [load_json(p) for p in sorted(store.glob('FG1_*.json'))]
    write_rows(ROOT/'tables/development_topology_per_case.csv',[r for t in tables for r in t['rows']])
    write_rows(ROOT/'tables/development_candidate_ranks.csv',[r for t in tables for r in t['candidates']])


@torch.no_grad()
def mass_tail():
    setup()
    grid = Grid()
    old = historical()
    linear = gravity_operator()
    rows = {int(r['sample_id']):r for r in rows_for('validation')}
    archive = ROOT/'cache/mass_examples'
    archive.mkdir(exist_ok=True)
    output = []
    ids = (19341, 27422)
    with Planner() as planner:
        for sid in ids:
            row = rows[sid]
            seed = 2027 if sid==19341 else 2026
            raw, sigma = observation(row)
            x, s = features(raw,sigma)
            with np.load(FULL/row['path'],allow_pickle=False) as z:
                truth = z['density_L6']
                clean = z['clean_gz_mGal']
            gt = torch.from_numpy(truth)[None].cuda()
            obs = torch.from_numpy(raw)[None].cuda()
            arrays = dict(truth=truth,observed=raw,clean=clean,sigma=sigma,voxel=grid.voxels)
            threshold = float(truth.max())*.5
            def characterize(values, prefix):
                core = values >= threshold
                mass = values.astype(np.float64).sum()
                volume = 5e8/262144
                centroid = np.average(grid.centers[6],axis=0,weights=values)
                center = grid.centers[6][core].mean(0) if core.any() else np.full(3,np.nan)
                return {prefix+k:v for k,v in dict(mass_kg=mass*volume*1000,
                    peak=float(values.max()),core_volume_fraction=float(core.mean()),
                    above_gt_halfpeak_mass_kg=values[core].astype(np.float64).sum()*volume*1000,
                    mass_inside_GT_core_kg=values[truth>=threshold].astype(np.float64).sum()*volume*1000,
                    mass_outside_GT_core_kg=values[truth<threshold].astype(np.float64).sum()*volume*1000,
                    centroid_x_m=centroid[0],centroid_y_m=centroid[1],centroid_depth_m=-centroid[2],
                    core_x_m=center[0],core_y_m=center[1],core_depth_m=-center[2]).items()}
            for variant in VARIANTS:
                model,ck = load_model(joint_checkpoint(variant,seed),grid)
                model.eval()
                tree, leaf, _ = joint_prediction(model,ck,x,s,planner,4096,'learned')
                op = original_leaf(linear,tree)
                root_metrics,root,root_gt = coarse(model,x,gt)
                metrics = evaluate_leaf(leaf,tree,gt,obs,s,op,grid.voxels)
                ref = old[variant,seed,4096,'learned',sid]
                for metric in ('density_RelL2','gravity_WRMSE','density_RMSE_300_500m'):
                    assert np.isclose(metrics[metric],float(ref[metric]),rtol=2e-5,atol=1e-7), (metric,metrics[metric],ref[metric])
                pred = leaf[0,tree['fine_to_leaf']].cpu().numpy()
                l3 = root[grid.ancestors[3]]
                pred_mass = pred.astype(np.float64).mean()
                assert abs(pred_mass-root.astype(np.float64).mean())<1e-7
                output.append(dict(sample_id=sid,seed=seed,variant=variant,threshold_g_cm3=threshold,
                    **metrics,**root_metrics, L3_mass_error= float(root.astype(np.float64).sum()/root_gt.astype(np.float64).sum()-1),
                    final_mass_error=float(pred_mass/truth.astype(np.float64).mean()-1),
                    **characterize(truth,'GT_'),**characterize(l3,'L3_'),**characterize(pred,'final_')))
                arrays.update({f'{variant}_{k}':v for k,v in dict(pred=pred,root=l3,
                    gravity=op(leaf)[0].cpu().numpy().reshape(50,50),levels=tree['levels'],
                    ids=tree['ids'],fine_to_leaf=tree['fine_to_leaf']).items()})
            np.savez_compressed(archive/f'ID{sid}_seed{seed}.npz',**arrays)
    write_rows(ROOT/'tables/development_mass_failure_diagnosis.csv',output)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('smoke','topology','mass'))
    args=p.parse_args()
    if args.mode=='mass':
        mass_tail()
    elif args.mode=='topology':
        topology()
    else:
        setup()
        grid=Grid()
        model,ck=load_model(joint_checkpoint('FG1',2026),grid)
        model.eval()
        row=next(r for r in rows_for('validation') if r['sample_id']=='19341')
        raw,sigma=observation(row)
        x,s=features(raw,sigma)
        with Planner() as planner:
            a,_,_=joint_prediction(model,ck,x,s,planner,2048,'learned')
            b,_,_=joint_prediction(model,ck,x,s,planner,2048,'structure')
            assert np.array_equal(a['fine_to_leaf'],grid.mapping(a['ids'],a['levels']))
            print(overlap(a,b,grid),flush=True)
            print('candidate count',len(candidate_audit(model,ck,x,raw,s,row,planner,2026,2048)),flush=True)
