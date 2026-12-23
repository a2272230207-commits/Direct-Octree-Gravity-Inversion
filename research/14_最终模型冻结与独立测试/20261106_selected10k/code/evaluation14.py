"""Independent observation-only prediction and GT evaluation phases."""
from inference14 import *
from datetime import datetime
from physics import gravity_operator, original_leaf, evaluate_leaf
from train_density import metric_rows
from diagnose_l3 import root_metrics
from development14 import META
from tree_data import TreePlan

def path_for(split,seed,start):
    return ROOT/'cache'/f'{split}_predictions'/f's{seed}_{start:04d}.npz'


def provenance(split):
    if split == 'test':
        gate = ROOT/'protocol/test_gate.json'
        assert gate.exists(), 'The pretest gate has not passed.'
        g = load_json(gate)
        assert g['passed'] and g['test_arrays_read_at_freeze']==0
        verify_hashes(g['frozen_execution'])
        verify_hashes({str(MANIFESTS['test']):g['test_manifest_sha256']})
        return sha(gate)
    return sha(FREEZE)


def commit(path, header, arrays):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, metadata=np.array(json.dumps(header,default=lambda v:v.item())),**arrays)
    tmp.replace(path)
    atomic_json(path.with_suffix('.json'),dict(signature=header['signature'],sha256=sha(path),cases=len(header['ids'])))


def storage_dict(tree, leaf):
    output = dict(rho=leaf[0].cpu().numpy())
    if tree is not None:
        output.update({k:tree[k].astype(np.uint8 if 'levels' in k else np.int32) for k in LAYOUT})
    return output


@torch.no_grad()
def predict_all(split):
    setup()
    protocol = provenance(split)
    roster = rows_for(split)
    if split=='test':
        opened = ROOT/'protocol/test_access_started.json'
        if not opened.exists():
            atomic_json(opened,dict(time=datetime.now().astimezone().isoformat(),gate_sha256=protocol,
                allowed_array_keys=['sample_id','noisy_gz_mGal','sigma_mGal'],test_GT_opened=False))
        assert load_json(opened)['gate_sha256']==protocol
    else:
        assert (ROOT/'reports/development_analysis_complete.json').exists()
        assert not (ROOT/'protocol/test_access_started.json').exists(), 'Validation protocol is closed.'
    grid = Grid()
    path_for(split,0,0).parent.mkdir(exist_ok=True)
    # All experimental models use the same file and precisely the same standardized tensor per sample.
    for seed in SEEDS:
        nets = {v:load_model(joint_checkpoint(v,seed),grid) for v in VARIANTS}
        for net,_ in nets.values():
            net.eval()
        dense,dc = load_dense(seed)
        digest = {v:sha(joint_checkpoint(v,seed)) for v in VARIANTS}
        digest['D0'] = digest['D1'] = sha(dense_checkpoint(seed))
        params = {v:sum(p.numel() for p in model.parameters()) for v,(model,_) in nets.items()}
        params['D0'] = params['D1'] = dc['parameters']
        with Planner() as planner:
            for start in range(0,len(roster),CHUNK):
                path = path_for(split,seed,start)
                signature = dict(protocol=protocol,split=split,seed=seed,start=start,models=digest,
                    code=sha(Path(__file__)),core=sha(Path(__file__).with_name('inference14.py')),
                    manifest=sha(MANIFESTS[split]),normalizer=sha(NORMALIZER))
                if path.exists() and path.with_suffix('.json').exists():
                    saved = load_json(path.with_suffix('.json'))
                    assert saved['signature']==signature and saved['sha256']==sha(path)
                    continue
                saved, metadata, topologies = {}, [], []
                cohort = roster[start:start+CHUNK]
                for i,row in enumerate(cohort):
                    sid = int(row['sample_id'])
                    if split=='test' and seed==SEEDS[0]:
                        assert sha(FULL/row['path'])==row['file_sha256']
                    raw, sigma = observation(row)
                    x,s = features(raw,sigma)
                    buffer = {}
                    def add(variant,policy,cap,tree,leaf,timing,l3):
                        index = evaluation_schema().index((variant,policy,cap))
                        values = storage_dict(tree,leaf)
                        values['l3'] = l3
                        saved.update({f'{i}_{index}_{k}':v for k,v in values.items()})
                        base = dict(sample_id=sid,seed=seed,variant=variant,policy=policy,cap=cap,
                            parameters=params[variant],checkpoint_sha256=digest[variant],**timing)
                        if tree is not None:
                            base.update(tree_metrics(tree,grid))
                            base['max_face_level_difference'] = int(tree['max_face_level_difference'])
                            mass = float((leaf*leaf.new_tensor(tree['volumes']/5e8)).sum())
                            base['leaf_to_root_mass_mean_error'] = abs(mass-float(l3.mean()))
                            assert base['leaf_to_root_mass_mean_error']<1e-6
                            if variant=='FG1':
                                buffer[cap,policy] = tree
                        else:
                            base.update(actual_leaf_cells=262144,leaf_L3=0,leaf_L4=0,leaf_L5=0,leaf_L6=262144)
                        metadata.append(base)
                    if split=='test':
                        joint = VARIANTS
                    else:
                        joint = ()
                    for variant in joint:
                        model,ck = nets[variant]
                        l3 = model.root(model.encode(x))[1][0].cpu().numpy()
                        for policy in policies(variant):
                            for cap in CAPS:
                                tree, leaf, timing = joint_prediction(model,ck,x,s,planner,cap,policy)
                                add(variant,policy,cap,tree,leaf,timing,l3)
                    for cap in CAPS:
                        if joint:
                            for policy in ('structure','previous_physics'):
                                topologies.append(dict(sample_id=sid,seed=seed,cap=cap,comparison=f'learned_vs_{policy}',
                                    **overlap(buffer[cap,'learned'],buffer[cap,policy],grid)))
                    vector,timing = dense_prediction(dense,x,grid)
                    root = np.bincount(grid.ancestors[3],weights=vector[0].cpu().numpy())/512
                    add('D0','dense',262144,None,vector,timing,root.astype(np.float32))
                    for cap in CAPS:
                        tree,leaf,d1 = dense_compression(vector,timing,planner,grid,cap)
                        add('D1','structure',cap,tree,leaf,d1,root.astype(np.float32))
                        del tree, leaf, d1
                header = dict(signature=signature,ids=[int(r['sample_id']) for r in cohort],rows=metadata,topologies=topologies)
                commit(path,header,saved)
                print(f'{split} observation-only prediction {seed}: {min(start+CHUNK,len(roster))}/{len(roster)}',flush=True)
    shards = [path_for(split,seed,i) for seed in SEEDS for i in range(0,len(roster),CHUNK)]
    atomic_json(ROOT/'protocol'/f'{split}_predictions_complete.json',dict(protocol=protocol,
        cases=len(roster),test_GT_read=False,files={str(p):load_json(p.with_suffix('.json'))['sha256'] for p in shards}))


def metric_dense(vector, gt, obs, sigma, linear, grid):
    order = grid.order
    pred = torch.empty_like(vector)
    truth = torch.empty_like(gt)
    pred[:,order] = vector
    truth[:,order] = gt
    t0 = sync()
    gravity = linear(vector)
    seconds = sync()-t0
    scores = metric_rows(pred.view(-1,64,64,64),truth.view(-1,64,64,64),gravity,obs.flatten(1),sigma)
    return {k:float(a[0]) for k,a in scores.items()} | dict(
        leaf_mean_RMSE_g_cm3=float(scores['density_RMSE_g_cm3'][0]),representation_RMSE_g_cm3=0.,
        mse_decomposition_abs_error=0.,physical_forward_seconds=seconds,
        physical_G_bytes=linear.G.numel()*linear.G.element_size(),physical_gather_bytes=0,physical_index_bytes=0)


def score_l3(l3, truth, grid):
    t = np.bincount(grid.ancestors[3],weights=truth)/512
    result = root_metrics(l3,t,grid)
    depth = -grid.centers[3][:,2]
    for a,b in ((0,150),(150,300),(300,500)):
        mask=(depth>=a)&(depth<b)
        result[f'L3_RMSE_{a}_{b}m']=float(np.sqrt(np.mean((l3[mask]-t[mask])**2)))
    return result


def l6_value(rho, tree, truth, grid):
    is_l6 = tree['levels']==6
    if not is_l6.any():
        return dict(L6_collapsed_density_RelL2=None,L6_delta_RelL2=None)
    pred = rho[tree['fine_to_leaf']].astype(np.float64)
    residual = np.sum((pred-truth)**2)
    ids = tree['ids'][is_l6]
    parents = grid.parents[6][ids]
    _, indices, counts = np.unique(parents,return_inverse=True,return_counts=True)
    assert np.all(counts==8)
    fine = rho[is_l6].astype(np.float64)
    means = np.bincount(indices,weights=fine)/counts
    extra = np.sum((means[indices]-truth[ids])**2-(fine-truth[ids])**2)
    norm = np.linalg.norm(truth.astype(np.float64))
    return dict(L6_collapsed_density_RelL2=np.sqrt(max(residual+extra,0.))/norm,
        L6_delta_RelL2=(np.sqrt(residual)-np.sqrt(max(residual+extra,0.)))/norm)


@torch.no_grad()
def evaluate_all(split):
    setup()
    protocol = provenance(split)
    plan = load_json(ROOT/'protocol'/f'{split}_predictions_complete.json')
    assert plan['protocol']==protocol and plan['test_GT_read'] is False
    verify_hashes(plan['files'])
    roster = {int(r['sample_id']):r for r in rows_for(split)}
    assert len(roster)==plan['cases']
    if split=='test':
        label_access = ROOT/'protocol/test_evaluation_started.json'
        if not label_access.exists():
            atomic_json(label_access,dict(time=datetime.now().astimezone().isoformat(),
                prediction_manifest_sha256=sha(ROOT/'protocol/test_predictions_complete.json')))
        assert load_json(label_access)['prediction_manifest_sha256']==sha(ROOT/'protocol/test_predictions_complete.json')
    grid = Grid()
    linear = gravity_operator()
    store = ROOT/'cache'/f'{split}_evaluation'
    store.mkdir(exist_ok=True)
    records=[]
    topologies=[]
    for name,digest in plan['files'].items():
        path=Path(name)
        result=store/path.with_suffix('.json').name
        with np.load(path,allow_pickle=False) as saved:
            header = json.loads(saved['metadata'].item())
            topologies.extend(header['topologies'])
            if result.exists():
                previous=load_json(result)
                assert previous['prediction_sha256']==digest and previous['code']==sha(Path(__file__))
                records.extend(previous['rows'])
                continue
            per_case = {sid:[] for sid in header['ids']}
            for row in header['rows']:
                per_case[row['sample_id']].append(row)
            chunk=[]
            for i,sid in enumerate(header['ids']):
                row=roster[sid]
                raw,sigma=observation(row)
                s=torch.tensor([sigma],device='cuda')
                obs=torch.from_numpy(raw)[None].cuda()
                with np.load(FULL/row['path'],allow_pickle=False) as source:
                    truth=source['density_L6']
                gt=torch.from_numpy(truth)[None].cuda()
                for stats in per_case[sid]:
                    arm=stats['variant'],stats['policy'],stats['cap']
                    index=evaluation_schema().index(arm)
                    prefix=f'{i}_{index}_'
                    rho=saved[prefix+'rho']
                    leaf=torch.from_numpy(rho)[None].cuda()
                    root=score_l3(saved[prefix+'l3'],truth,grid)
                    l6={}
                    torch.cuda.reset_peak_memory_stats()
                    before=torch.cuda.memory_allocated()
                    if arm[0]=='D0':
                        metrics=metric_dense(leaf,gt,obs,s,linear,grid)
                    else:
                        tree=grid.restore({k:saved[prefix+k] for k in LAYOUT},stats['cap'])
                        for k,v in tree_metrics(tree,grid).items():
                            assert np.isclose(v,stats[k],rtol=0,atol=1e-12)
                        metrics=evaluate_leaf(leaf,tree,gt,obs,s,original_leaf(linear,tree),grid.voxels)
                        l6=l6_value(rho,tree,truth,grid)
                    peak=torch.cuda.max_memory_allocated()-before
                    chunk.append(stats | metrics | root | l6 |
                        {k:row[k] for k in META} | dict(
                            full_inference_seconds=stats['prediction_seconds']+metrics['physical_forward_seconds'],
                            evaluation_GPU_incremental_peak_bytes=peak, split=split))
            atomic_json(result,dict(prediction_sha256=digest,code=sha(Path(__file__)),rows=chunk))
            records.extend(chunk)
            print(f'{split} evaluation {path.stem}, {len(records)} rows',flush=True)
    assert len(records)==len(roster)*len(SEEDS)*(15 if split=='test' else 3)
    assert len({(r['sample_id'],r['seed'],r['variant'],r['policy'],r['cap']) for r in records})==len(records)
    write_rows(ROOT/'tables'/f'{split}_per_case.csv',records)
    if topologies:
        write_rows(ROOT/'tables'/f'{split}_topology_per_case.csv',topologies)
    atomic_json(ROOT/'reports'/f'{split}_evaluation_complete.json',dict(
        passed=True,n_cases=len(roster),rows=len(records),prediction_protocol=protocol,
        evaluation_table_sha256=sha(ROOT/'tables'/f'{split}_per_case.csv')))


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('predict','evaluate'))
    cli.add_argument('split',choices=('validation','test'))
    args=cli.parse_args()
    (predict_all if args.mode=='predict' else evaluate_all)(args.split)
