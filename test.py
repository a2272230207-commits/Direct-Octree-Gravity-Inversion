"""Evaluate supplied density networks and split policies with frozen checkpoints."""
import argparse,csv,json,os,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'code'))


def readcsv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def main(args):
    if args.models is None:args.models=['FG1'] if args.protocol=='closure' else ['D0','D1','S0','F1','FG3','FG1']
    if args.policies is None:args.policies=['B2'] if args.protocol=='closure' else ['learned']
    allowed={'B0','Structure','S1','C0','LocalMatched','C1','B1','B2','PreviousPhysics'} if args.protocol=='closure' else {'learned','structure'}
    if not set(args.policies)<=allowed:raise ValueError(f'Policies for {args.protocol}: {sorted(allowed)}')
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    if args.mesh_python:os.environ['OCTREE_GEOMETRY_PYTHON']=str(Path(args.mesh_python).resolve())
    import numpy as np
    import torch
    from common import sha
    from grid import Grid
    from planner import Planner
    from network12 import load_model
    from networks import DensityNet
    from validation import setup,validate_tree
    from profiled_inference import generate
    from metrics import density_metrics
    import dense_inference as dense

    device=args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    dense.DEVICE=device
    setup()
    destination=Path(args.output).resolve()
    if destination.exists() and any(destination.iterdir()):raise FileExistsError(f'Choose an empty directory: {destination}')
    destination.mkdir(parents=True,exist_ok=True)
    base=Path(args.examples).resolve() if args.examples else ROOT/'examples'
    manifest=base/('development/manifest.csv' if args.protocol=='closure' else 'manifest.csv')
    cases=readcsv(manifest)
    if args.samples:
        cases=[r for r in cases if int(r['sample_id']) in args.samples]
        if set(args.samples)!={int(r['sample_id']) for r in cases}:raise ValueError('Some requested samples are absent from this cohort.')
    weights=Path(args.weights_dir).resolve() if args.weights_dir else ROOT/'checkpoints'
    normalization=ROOT/'configs/normalization_train7000_only.json'
    gz_norm=json.loads(normalization.read_text())['channels']['gz']
    if args.protocol=='closure':
        if args.models!=['FG1']:raise ValueError('Use --models FG1 for the closure protocol.')
        from policy_planner import Planner as ClosurePlanner
        from commonC import BASIS
        from policy_inference import live_predict
        from networkB import load_head
        manager=ClosurePlanner()
        reference=readcsv(ROOT/'reference/development_example_metrics.csv')
        refs={(int(r['sample_id']),int(r['seed']),int(r['cap']),r['policy']):r for r in reference}
    else:
        manager=Planner()
        reference=readcsv(ROOT/'reference/main_example_metrics.csv')
        refs={(int(r['sample_id']),int(r['seed']),int(r['cap']),r['variant'],r['policy']):r for r in reference}
    grid=Grid();records=[]
    tolerances={'density_RelL2':5e-6,'density_RMSE_g_cm3':5e-7,'density_correlation':5e-6,
                **{f'density_RMSE_{a}_{b}m':5e-7 for a,b in ((0,150),(150,300),(300,500))}}
    with torch.inference_mode(),manager as planner:
        for seed in args.seeds:
            heads={}
            head_hashes={}
            if args.protocol=='closure':
                for name,family in [('B2','closure_full'),('LocalMatched','local_matched')]:
                    head_path=weights/f'{family}_s{seed}_selected.pt'
                    head_hashes[name]=sha(head_path)
                    heads[name]=load_head(head_path,device=device)[0].requires_grad_(False)
            for variant in args.models:
                path=weights/(f'DensityNet_s{seed}_best.pt' if variant in ('D0','D1') else f'{variant}_s{seed}_C.pt')
                digest=sha(path)
                if variant in ('D0','D1'):
                    ck=torch.load(path,map_location='cpu',weights_only=True)
                    assert ck['normalizer_sha256']==sha(normalization)
                    model=DensityNet().to(device).eval().requires_grad_(False)
                    model.load_state_dict(ck['model'])
                else:
                    model,ck=load_model(path,grid,device=device)
                    model.eval().requires_grad_(False)
                    assert ck['normalization_sha256']==sha(normalization)
                for row in cases:
                    sid=int(row['sample_id'])
                    data_file=base/Path(row['file']).relative_to('examples')
                    assert sha(data_file)==row['file_sha256']
                    with np.load(data_file,allow_pickle=False) as archive:
                        raw=archive['noisy_gz_mGal'].copy();sigma=float(archive['sigma_mGal'])
                    assert raw.shape==(50,50) and raw.dtype==np.float32 and np.isfinite(raw).all()
                    x=torch.from_numpy(((raw-gz_norm['mean'])/gz_norm['std']).astype(np.float32))[None,None].to(device)
                    caps=[262144] if variant=='D0' else args.caps
                    policies=args.policies
                    if variant=='D0':policies=['dense']
                    elif variant=='D1':policies=['structure']
                    elif args.protocol=='main':policies=[p for p in policies if p=='learned' or (variant=='FG1' and p=='structure')]
                    for cap in caps:
                        for policy in policies:
                            start=time.perf_counter()
                            if variant in ('D0','D1'):
                                vector,timing=dense.dense_prediction(model,x,grid)
                                if variant=='D1':tree,leaf,_=dense.dense_compression(vector,timing,planner,grid,cap)
                                else:
                                    leaf=vector
                                    tree=dict(ids=np.arange(262144),levels=np.full(262144,6),centers=grid.centers[6],
                                              volumes=np.full(262144,5e8/262144),fine_to_leaf=np.arange(262144))
                            elif args.protocol=='main':tree,leaf,_=generate(model,x,planner,cap,policy,ck['norm'])
                            else:
                                basis=BASIS.get(policy,policy)
                                head=heads.get('LocalMatched' if basis=='LocalMatched' else 'B2')
                                planner.policy,planner.batch=policy,1
                                tree,leaf,_,_=live_predict(model,ck,head,raw,sigma,basis,cap,planner)
                            if variant!='D0':validate_tree(tree,grid)
                            assert torch.isfinite(leaf).all() and leaf.min()>=0
                            prediction=leaf[:,torch.as_tensor(tree['fine_to_leaf'],device=device,dtype=torch.long)]
                            # Ground truth is opened after the prediction is fixed.
                            with np.load(data_file,allow_pickle=False) as archive:
                                truth=torch.from_numpy(archive['density_L6'].copy())[None].to(device)
                            metrics,cube=density_metrics(prediction,truth,grid)
                            key=(sid,seed,cap,policy) if args.protocol=='closure' else (sid,seed,cap,variant,policy)
                            ref=refs[key]
                            expected_digest=ref['FG1_sha256'] if args.protocol=='closure' else ref['checkpoint_sha256']
                            assert digest==expected_digest
                            head_digest=''
                            if args.protocol=='closure' and policy in ('B1','B2','LocalMatched','C1'):
                                head_digest=head_hashes['LocalMatched' if policy in ('LocalMatched','C1') else 'B2']
                                assert head_digest==ref['head_sha256']
                            differences={k:abs(v-float(ref[k])) for k,v in metrics.items()}
                            if any(differences[k]>tolerances[k] for k in differences):
                                raise AssertionError(f'{variant}/{policy}/ID{sid}: {differences}')
                            record=dict(protocol=args.protocol,split=row['split'],sample_id=sid,variant=variant,seed=seed,cap=cap,
                                        policy=policy,actual_leaf_cells=len(tree['ids']),**metrics,
                                        **{k+'_abs_difference':v for k,v in differences.items()},checkpoint_sha256=digest,head_sha256=head_digest,
                                        device=device,seconds=time.perf_counter()-start)
                            records.append(record)
                            with (destination/'metrics.csv').open('w',encoding='utf-8',newline='') as stream:
                                writer=csv.DictWriter(stream,list(records[0]));writer.writeheader();writer.writerows(records)
                            if args.save_predictions:
                                np.savez_compressed(destination/f'{variant}_s{seed}_ID{sid:05d}_c{cap}_{policy}.npz',
                                    density_zyx_g_cm3=cube.cpu().numpy(),density_g_cm3=leaf[0].cpu().numpy(),
                                    centers_xyz_m=tree['centers'],volumes_m3=tree['volumes'],ids=tree['ids'],levels=tree['levels'])
                            print(f'{variant}/{policy} s{seed} ID{sid:05d} c{cap}: RelL2={metrics["density_RelL2"]:.8f}',flush=True)
    summary=dict(runs=len(records),protocol=args.protocol,device=device,python=sys.version.split()[0],torch=torch.__version__,
                 numpy=np.__version__,all_historical_checks_passed=True,training_executed=False,
                 metrics=list(tolerances),gravity_metrics_recomputed=False)
    (destination/'verification.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(f'Completed {len(records)} comparisons.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',choices=['main','closure'],default='main')
    parser.add_argument('--models',nargs='+',choices=['D0','D1','S0','F1','FG3','FG1'])
    parser.add_argument('--policies',nargs='+')
    parser.add_argument('--seeds',type=int,nargs='+',choices=[2026,2027,2028],default=[2026])
    parser.add_argument('--samples',type=int,nargs='+')
    parser.add_argument('--caps',type=int,nargs='+',choices=[2048,4096],default=[4096])
    parser.add_argument('--device',choices=['cpu','cuda'])
    parser.add_argument('--mesh-python')
    parser.add_argument('--weights-dir')
    parser.add_argument('--examples')
    parser.add_argument('--save-predictions',action='store_true')
    parser.add_argument('--output',default='outputs/test')
    main(parser.parse_args())
