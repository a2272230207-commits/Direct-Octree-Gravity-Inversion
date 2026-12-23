import time
import numpy as np
import torch
from validation import validate_tree
DEVICE = 'cpu'
def model_device_cuda(): return DEVICE == 'cuda'
def sync():
    if model_device_cuda(): torch.cuda.synchronize()
    return time.perf_counter()
def cuda_memory(): return torch.cuda.memory_allocated() if model_device_cuda() else 0
def cuda_peak(): return torch.cuda.max_memory_allocated() if model_device_cuda() else 0

def dense_prediction(model, x, grid):
    torch.cuda.reset_peak_memory_stats() if model_device_cuda() else None
    baseline = cuda_memory()
    start = sync()
    cube = model(x)
    vector = cube.flatten(1)[:,grid.order]
    elapsed = sync()-start
    assert vector.shape == (1,262144) and torch.isfinite(vector).all() and vector.min()>=0
    return vector, dict(network_seconds=elapsed, planning_seconds=0., actual_generated_nodes=262144,
        prediction_seconds=elapsed, resident_before_prediction_GPU_bytes=baseline,
        incremental_prediction_GPU_peak_bytes=cuda_peak()-baseline)

def dense_compression(vector, timing, planner, grid, cap):
    torch.cuda.reset_peak_memory_stats() if model_device_cuda() else None
    start = sync()
    hierarchy = {6:vector}
    scores = {}
    for level in (5,4,3):
        children = hierarchy[level+1][:,grid.children[level]]
        hierarchy[level] = children.mean(-1)
        scores[level] = (children.var(-1,correction=0)/8**level)[0].cpu().numpy()
    score_seconds = sync()-start
    def priority(levels, ids):
        result = np.zeros(len(ids))
        for level in (3,4,5):
            mask = levels==level
            result[mask] = scores[level][ids[mask]]
        eligible = np.flatnonzero(levels<6)
        ranked = eligible[np.argsort(result[eligible], kind='stable')]
        ranks = np.zeros(len(ids))
        ranks[ranked] = (np.arange(len(ranked))+1)/(len(ranked)+1)
        return ranks
    t0 = time.perf_counter()
    tree = planner.plan(cap, 'adaptive', priority, check=True)
    planning_seconds = time.perf_counter()-t0
    leaf = vector.new_empty((1,len(tree['ids'])))
    for level in (3,4,5,6):
        mask = tree['levels']==level
        leaf[:,mask] = hierarchy[level][:,tree['ids'][mask]]
    prediction_seconds = sync()-start+timing['prediction_seconds']
    peak = max(timing['incremental_prediction_GPU_peak_bytes'],
               cuda_peak()-timing['resident_before_prediction_GPU_bytes'])
    assert len(tree['ids']) == (2045 if cap==2048 else 4096)
    validate_tree(tree,grid)
    assert abs(float((leaf*leaf.new_tensor(tree['volumes']/5e8)).sum()-vector.mean())) < 1e-6
    timing = dict(timing, planning_seconds=planning_seconds, controller_seconds=tree['mesh_seconds'],
        structure_precompute_seconds=score_seconds, prediction_seconds=prediction_seconds,
        incremental_prediction_GPU_peak_bytes=peak)
    return tree,leaf,timing
