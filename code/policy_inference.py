from common import ROOT
from featuresB import member_features
from joint_network import LiveNodes,gpu_index
from policy_runtime import Runtime
import time,numpy as np,torch
GRAMS=None

def grams(device):
    global GRAMS
    if GRAMS is None:
        with np.load(ROOT/'protocol/local_physics_grams.npz') as z:
            GRAMS={l:torch.from_numpy(z[f'H_L{l}']).to(device=device,dtype=torch.float32) for l in (3,4,5)}
    return GRAMS

def live_predict(model,ck,head,raw,sigma,policy,cap,planner):
    infer=Runtime(next(model.parameters()).device)
    start=infer.sync()
    torch.cuda.reset_peak_memory_stats() if infer.device.type=='cuda' else None;memory=torch.cuda.memory_allocated() if infer.device.type=='cuda' else 0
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
    peak=torch.cuda.max_memory_allocated()-memory if infer.device.type=='cuda' else 0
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
