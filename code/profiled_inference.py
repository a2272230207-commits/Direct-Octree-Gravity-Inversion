"""Same Stage 10 priorities with explicit score-copy and IPC timing."""
from joint_network import LiveNodes,gpu_index
import time
import numpy as np
import torch

@torch.no_grad()
def generate(model,gz,planner,cap,policy,norm,max_parent=5,trace=False):
    torch.cuda.synchronize(gz.device) if gz.is_cuda else None
    start=time.perf_counter()
    live=LiveNodes(model,gz)
    torch.cuda.synchronize(gz.device) if gz.is_cuda else None
    network_seconds=time.perf_counter()-start
    copy_seconds=0.
    callback_seconds=0.
    def priority(levels,ids):
        nonlocal network_seconds,copy_seconds,callback_seconds
        callback_start=time.perf_counter()
        values=np.zeros(len(ids))
        for level in range(3,max_parent+1):
            mask=levels==level
            node_ids=ids[mask]
            if not len(node_ids):
                continue
            torch.cuda.synchronize(gz.device) if gz.is_cuda else None
            compute_start=time.perf_counter()
            state,rho=live.fetch(level,node_ids)
            if policy=='structure':
                _,child=live.fetch(level+1,model.geometry.children[level][node_ids].ravel())
                score=child.reshape(-1,8).var(-1,correction=0)/8**level
            else:
                z=model.split_logits(state,rho,node_ids,level)[0]
                mean,std=norm[str(level)]
                score=(z*std+mean)*(.01/8**level)
            torch.cuda.synchronize(gz.device) if gz.is_cuda else None
            network_seconds+=time.perf_counter()-compute_start
            copy_start=time.perf_counter()
            values[mask]=score.cpu().numpy()
            copy_seconds+=time.perf_counter()-copy_start
        eligible=np.flatnonzero(levels<=max_parent)
        order=eligible[np.argsort(values[eligible],kind='stable')]
        ranks=np.zeros(len(ids))
        ranks[order]=(np.arange(len(order))+1)/(len(order)+1)
        callback_seconds+=time.perf_counter()-callback_start
        return ranks
    rollout_start=time.perf_counter()
    tree=planner.plan(cap,'adaptive',priority,trace=trace,check=True)
    rollout_seconds=time.perf_counter()-rollout_start
    gather_start=time.perf_counter()
    groups,order=[],[]
    for level in (3,4,5,6):
        positions=np.flatnonzero(tree['levels']==level)
        if len(positions):
            _,rho=live.fetch(level,tree['ids'][positions])
            groups.append(rho)
            order.extend(positions.tolist())
    leaf=torch.cat(groups,1)[:,gpu_index(np.argsort(order),gz.device)]
    torch.cuda.synchronize(gz.device) if gz.is_cuda else None
    network_seconds+=time.perf_counter()-gather_start
    return tree,leaf,dict(network_seconds=network_seconds,score_D2H_copy_seconds=copy_seconds,
        IPC_callback_overhead_seconds=max(0.,tree['worker_callback_seconds']-callback_seconds),
        planning_seconds=max(0.,rollout_seconds-callback_seconds),
        actual_generated_nodes=live.generated,controller_seconds=tree['mesh_seconds'])
