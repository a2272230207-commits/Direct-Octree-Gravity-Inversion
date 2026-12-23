"""Observed gz -> direct leaves, including the frozen previous-physics comparator."""
from common import *
from network12 import load_model
from tree_data import Geometry
from joint_network import LiveNodes,gpu_index
from profiled_inference import generate
from planner import Planner
from train_density import setup
import argparse,time
import numpy as np
import torch

_grams=None

@torch.no_grad()
def predict(model,x,planner,cap,policy,norm,sigma=None,trace=False):
    if policy in ('learned','structure'):
        return generate(model,x,planner,cap,policy,norm,trace=trace)
    assert policy=='previous_physics' and sigma is not None
    global _grams
    if _grams is None:
        with np.load(FULL/'protocol/local_physics_grams.npz') as z:
            _grams={level:torch.from_numpy(z[f'H_L{level}']).to(device=x.device,dtype=x.dtype) for level in (3,4,5)}
    torch.cuda.synchronize();start=time.perf_counter();live=LiveNodes(model,x);torch.cuda.synchronize()
    network=time.perf_counter()-start;copy=0.;callbacks=0.
    def priority(levels,ids):
        nonlocal network,copy,callbacks
        clock=time.perf_counter();scores=np.zeros(len(ids))
        for level in (3,4,5):
            mask=levels==level;q=ids[mask]
            if not len(q):continue
            torch.cuda.synchronize();begin=time.perf_counter()
            _,parent=live.fetch(level,q)
            _,child=live.fetch(level+1,model.geometry.children[level][q].ravel())
            delta=child.reshape(-1,8)-parent.flatten()[:,None]
            power=torch.einsum('ni,nij,nj->n',delta,_grams[level][gpu_index(q,x.device)],delta)
            assert power.min()>-1e-10
            score=power.clamp_min(0).sqrt()/sigma
            torch.cuda.synchronize();network+=time.perf_counter()-begin
            begin=time.perf_counter();scores[mask]=score.cpu().numpy();copy+=time.perf_counter()-begin
        eligible=np.flatnonzero(levels<=5);order=eligible[np.argsort(scores[eligible],kind='stable')]
        ranks=np.zeros(len(ids));ranks[order]=(np.arange(len(order))+1)/(len(order)+1)
        callbacks+=time.perf_counter()-clock
        return ranks
    start=time.perf_counter();tree=planner.plan(cap,'adaptive',priority,trace=trace,check=True)
    rollout=time.perf_counter()-start;start=time.perf_counter();parts=[];order=[]
    for level in (3,4,5,6):
        positions=np.flatnonzero(tree['levels']==level)
        if len(positions):
            _,rho=live.fetch(level,tree['ids'][positions]);parts.append(rho);order.extend(positions.tolist())
    leaf=torch.cat(parts,1)[:,gpu_index(np.argsort(order),x.device)]
    torch.cuda.synchronize();network+=time.perf_counter()-start
    return tree,leaf,dict(network_seconds=network,score_D2H_copy_seconds=copy,
        IPC_callback_overhead_seconds=max(0.,tree['worker_callback_seconds']-callbacks),
        planning_seconds=max(0.,rollout-callbacks),actual_generated_nodes=live.generated,controller_seconds=tree['mesh_seconds'])

def main(args):
    setup();assert_frozen();geometry=Geometry()
    selection=json.loads((ROOT/'protocol/model_selection.json').read_text(encoding='utf-8'))
    path=Path(args.checkpoint) if args.checkpoint else ROOT/'checkpoints'/f"{selection['operating_point']}_s2026_C.pt"
    model,ck=load_model(path,geometry);model.eval()
    norm=selected_view('validation').normalization['channels']['gz']
    if args.raw_npy:
        raw=np.load(args.raw_npy,allow_pickle=False)
    else:
        view=selected_view('validation');row=next(r for r in view.rows if int(r['sample_id'])==args.validation_id)
        # Read only observed input, never density/GT arrays.
        with np.load(FULL/row['path']) as z:raw=z['noisy_gz_mGal']
    assert raw.shape==(50,50) and np.isfinite(raw).all()
    x=torch.from_numpy(((raw-norm['mean'])/norm['std']).astype(np.float32))[None,None].cuda()
    with Planner() as planner:tree,leaf,timing=predict(model,x,planner,args.cap,'learned',ck['norm'])
    output=ROOT/'cache'/f'inference_{path.stem}_cap{args.cap}.npz'
    np.savez_compressed(output,centers=tree['centers'],volumes=tree['volumes'],levels=tree['levels'],
                        ids=tree['ids'],rho=leaf[0].detach().cpu().numpy(),fine_to_leaf=tree['fine_to_leaf'])
    writejson(output.with_suffix('.json'),dict(checkpoint=str(path),GT_fields_read=0,test_arrays_read=0,
        cap=args.cap,actual_leaves=len(tree['ids']),normalization_training_models=7000,timing=timing))
    print(str(output),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint');p.add_argument('--raw-npy')
    p.add_argument('--validation-id',type=int,default=8256);p.add_argument('--cap',type=int,default=4096)
    main(p.parse_args())
