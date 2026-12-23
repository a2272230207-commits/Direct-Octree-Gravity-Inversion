"""GT-free prediction cache and real observation-only LiveNodes inference."""
from commonB import *
from featuresB import member_features
from networkB import load_head
from plannerB import BudgetPlanner
import inference14 as infer
from joint_network import LiveNodes,gpu_index
import torch,time

GRAMS=None
def grams(device):
    global GRAMS
    if GRAMS is None:
        with np.load(old.FULL/'protocol/local_physics_grams.npz') as z:
            GRAMS={l:torch.from_numpy(z[f'H_L{l}']).to(device=device,dtype=torch.float32) for l in (3,4,5)}
    return GRAMS

@torch.no_grad()
def prediction_cache(model,ck,grid,row,seed):
    path=prediction_path(seed,int(row['sample_id']))
    sign=dict(model=old.sha(fg1(seed)),normalizer=old.sha(old.NORMALIZER),feature_code=old.sha(ROOT/'code/featuresB.py'))
    if path.exists():
        with np.load(path) as z:assert json.loads(z['signature'].item())==sign
        return path
    raw,sigma=infer.observation(row);x,s=infer.features(raw,sigma)
    live=LiveNodes(model,x);arrays={}
    for l in (3,4,5):
        ids=np.arange(8**l)
        f,state,rho,child=member_features(model,live,l,ids)
        mean,std=ck['norm'][str(l)]
        arrays[f'f{l}']=f.cpu().numpy()
        arrays[f'B0_{l}']=((model.split_logits(state,rho,ids,l)[0]*std+mean)*.01/8**l).cpu().numpy()
        arrays[f'Structure_{l}']=(child.var(-1,correction=0)[0]/8**l).cpu().numpy()
        delta=(child-rho[...,None])[0]
        power=torch.einsum('ni,nij,nj->n',delta,grams(x.device)[l],delta)
        arrays[f'PreviousPhysics_{l}']=(power.clamp_min(0).sqrt()/sigma).cpu().numpy()
    for l in (3,4,5,6):arrays[f'rho{l}']=live.fetch(l,np.arange(8**l))[1][0].cpu().numpy()
    arrays.update(signature=np.array(json.dumps(sign)),raw=raw,sigma=np.array(sigma))
    assert not any(k.startswith('gt') or 'truth' in k or 'target' in k for k in arrays)
    save_npz(path,**arrays)
    return path

@torch.no_grad()
def q_cache(prediction,head_path,policy,destination):
    with np.load(prediction) as z:
        if policy in ('B1','B2','LocalMatched'):
            head,ck=load_head(head_path)
            q={f'q{l}':(head(torch.from_numpy(z[f'f{l}']).cuda())*.01/8**l).cpu().numpy() for l in (3,4,5)}
        else:q={f'q{l}':z[f'{policy}_{l}'] for l in (3,4,5)}
    save_npz(destination,**q)

@torch.no_grad()
def live_predict(model,ck,head,raw,sigma,policy,cap,planner):
    start=infer.sync()
    torch.cuda.reset_peak_memory_stats();memory=torch.cuda.memory_allocated()
    x,s=infer.features(raw,sigma);input_copy=infer.sync()-start
    clock=infer.sync();live=LiveNodes(model,x);network=infer.sync()-clock
    transfer=0.;head_seconds=0.;callback_gpu=0.
    score_cache={l:np.full(8**l,np.nan) for l in (3,4,5)}
    unique_scored=0
    def scoring(levels,ids):
        nonlocal network,transfer,head_seconds,callback_gpu,unique_scored
        output=np.zeros(len(ids))
        for l in (3,4,5):
            mask=levels==l;all_ids=ids[mask]
            q=all_ids[np.isnan(score_cache[l][all_ids])]
            # Frozen canonical node states are topology-independent in FG1 (GNN at L3 only).
            # All methods use the same memoization rule; closure membership is updated every action.
            if not len(q):
                output[mask]=score_cache[l][all_ids]
                continue
            clock=infer.sync()
            if policy in ('B1','B2','LocalMatched'):
                f,_,_,_=member_features(model,live,l,q)
                mid=infer.sync()
                scores=head(f)*.01/8**l
                head_seconds+=infer.sync()-mid
            else:
                state,rho=live.fetch(l,q)
                if policy=='B0':
                    mean,std=ck['norm'][str(l)]
                    scores=(model.split_logits(state,rho,q,l)[0]*std+mean)*.01/8**l
                else:
                    _,child=live.fetch(l+1,model.geometry.children[l][q].ravel())
                    child=child.reshape(-1,8)
                    if policy=='Structure':scores=child.var(-1,correction=0)/8**l
                    else:
                        delta=child-rho[0,:,None]
                        scores=torch.einsum('ni,nij,nj->n',delta,grams(x.device)[l][gpu_index(q,x.device)],delta).clamp_min(0).sqrt()/sigma
            elapsed=infer.sync()-clock;network+=elapsed;callback_gpu+=elapsed
            clock=time.perf_counter();score_cache[l][q]=scores.cpu().numpy();transfer+=time.perf_counter()-clock
            unique_scored+=len(q);output[mask]=score_cache[l][all_ids]
        return output
    tree=planner.run(cap,policy,scorer=scoring)
    groups=[];order=[]
    clock=infer.sync()
    for l in (3,4,5,6):
        positions=np.flatnonzero(tree['levels']==l)
        if len(positions):
            groups.append(live.fetch(l,tree['ids'][positions])[1]);order.extend(positions.tolist())
    leaf=torch.cat(groups,1)[:,gpu_index(np.argsort(order),x.device)]
    network+=infer.sync()-clock
    peak=torch.cuda.max_memory_allocated()-memory
    layout={k:tree[k] for k in infer.LAYOUT}
    restored=model.geometry.restore(layout,cap)
    restored['max_face_level_difference']=tree['max_face_level_difference']
    infer.validate_tree(restored,model.geometry)
    root=live.fetch(3,np.arange(512))[1][0].cpu().numpy()
    conservation=abs(float(np.dot(leaf[0].cpu().numpy(),restored['volumes']/5e8))-float(root.mean()))
    assert conservation<1e-6 and torch.isfinite(leaf).all() and leaf.min()>=0
    total=infer.sync()-start
    return restored,leaf,root,dict(prediction_seconds=total,network_seconds=network,head_seconds=head_seconds,
        closure_seconds=tree['closure_seconds'],planning_seconds=tree['planning_seconds'],
        score_D2H_seconds=transfer,IPC_and_callback_overhead_seconds=max(0.,tree['callback_seconds']-callback_gpu-transfer),input_H2D_seconds=input_copy,
        candidate_score_exposures=tree['candidate_score_exposures'],closure_queries=tree['closure_queries'],
        score_callbacks=tree['score_callbacks'],actual_generated_nodes=live.generated,
        unique_scored_nodes=unique_scored,CPU_score_cache_bytes=sum(a.nbytes for a in score_cache.values()),
        incremental_prediction_GPU_peak_bytes=peak,leaf_to_root_mass_mean_error=conservation,
        trace=tree['trace'])
