"""Frozen prediction, compact mesh encoding and shared spatial comparison."""
from stage14 import *
from tree_data import Geometry
from planner import Planner
from infer13 import predict
from network12 import load_model
from networks import DensityNet
from joint_network import LiveNodes
from train_density import setup
from smoke import validate_tree
from evaluate12 import tree_metrics
import numpy as np
import torch
import time

TIMINGS = ('network_seconds','score_D2H_copy_seconds','IPC_callback_overhead_seconds',
           'planning_seconds','actual_generated_nodes','controller_seconds',
           'prediction_seconds','incremental_prediction_GPU_peak_bytes')
LAYOUT = ('ids','levels','active_ids','active_levels')

class Grid(Geometry):
    def __init__(self):
        super().__init__()
        self.ancestors = {6: np.arange(262144, dtype=np.int32)}
        for level in (5,4,3):
            self.ancestors[level] = self.parents[level+1][self.ancestors[level+1]].astype(np.int32)
        self.order = self.voxels @ np.array([4096,64,1])

    def mapping(self, ids, levels):
        result = np.full(262144, -1, np.int32)
        for level in (3,4,5,6):
            positions = np.flatnonzero(levels == level)
            if not len(positions):
                continue
            lookup = np.full(8**level, -1, np.int32)
            lookup[ids[positions]] = positions
            covered = lookup[self.ancestors[level]]
            mask = covered >= 0
            assert np.all(result[mask] < 0)
            result[mask] = covered[mask]
        assert result.min() >= 0
        return result

    def refined(self, ids, levels):
        if not len(ids):
            return {l:np.empty(0, dtype=int) for l in (3,4,5)}
        keys = {l: [] for l in (3,4,5)}
        for level in (4,5,6):
            parents = ids[levels == level]
            for l in range(level-1, 2, -1):
                parents = np.unique(self.parents[l+1][parents])
                keys[l].append(parents)
        return {l:np.unique(np.concatenate(arrays)) for l,arrays in keys.items()}

    def restore(self, layout, cap):
        ids, levels = layout['ids'], layout['levels']
        refined = self.refined(ids, levels)
        centers = np.empty((len(ids),3))
        for level in (3,4,5,6):
            mask = levels == level
            centers[mask] = self.centers[level][ids[mask]]
        active = len(layout['active_ids'])
        return dict(**layout, cap=cap, centers=centers, volumes=5e8/8.**levels,
            fine_to_leaf=self.mapping(ids,levels), active_count=active,
            balance_count=sum(len(a) for a in refined.values())-active,
            **{f'refined_{l}':a for l,a in refined.items()})


def observation(row):
    with np.load(FULL / row['path'], allow_pickle=False) as z:
        raw = z['noisy_gz_mGal']
        sigma = np.float32(z['sigma_mGal'])
        assert int(z['sample_id']) == int(row['sample_id'])
    assert raw.shape == (50,50) and raw.dtype == np.float32 and np.isfinite(raw).all()
    assert np.isfinite(sigma) and sigma > 0
    return raw, sigma


def features(raw, sigma):
    norm = load_json(NORMALIZER)['channels']['gz']
    x = ((raw-norm['mean'])/norm['std']).astype(np.float32)
    return torch.from_numpy(x)[None,None].cuda(), torch.tensor([sigma], device='cuda')


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def joint_prediction(model, ck, x, sigma, planner, cap, policy):
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    start = sync()
    tree, leaf, timing = predict(model,x,planner,cap,policy,ck['norm'],sigma)
    timing['prediction_seconds'] = sync()-start
    timing['incremental_prediction_GPU_peak_bytes'] = torch.cuda.max_memory_allocated()-baseline
    validate_tree(tree, model.geometry)
    assert len(tree['ids']) == (2045 if cap == 2048 else 4096)
    assert torch.isfinite(leaf).all() and leaf.min() >= 0
    return tree, leaf, timing


def split_keys(tree):
    all_splits = {(l,int(i)) for l in (3,4,5) for i in tree[f'refined_{l}']}
    active = set(zip(tree['active_levels'].tolist(),tree['active_ids'].tolist()))
    assert len(active) == tree['active_count'] and active <= all_splits
    return all_splits, active, all_splits-active


def overlap(a, b, grid):
    ai, bi = a['fine_to_leaf'], b['fine_to_leaf']
    al, bl = a['levels'][ai], b['levels'][bi]
    result = dict(same_spatial_leaf_fraction=float(np.mean((al==bl)&(a['ids'][ai]==b['ids'][bi]))),
                  same_level_fraction=float(np.mean(al==bl)))
    for lower,upper in ((0,150),(150,300),(300,500)):
        mask = ((grid.voxels[:,0]+.5)*500/64>=lower)&((grid.voxels[:,0]+.5)*500/64<upper)
        result[f'same_level_{lower}_{upper}m'] = float(np.mean(al[mask]==bl[mask]))
        result[f'mean_level_delta_{lower}_{upper}m'] = float(np.mean(al[mask]-bl[mask]))
    for tag,left,right in zip(('all','active','balance'),split_keys(a),split_keys(b)):
        for level in (None,3,4,5):
            l,r = (left,right) if level is None else ({q for q in left if q[0]==level},{q for q in right if q[0]==level})
            result[f'{tag}_Jaccard'+('' if level is None else f'_L{level}')] = len(l&r)/len(l|r) if l|r else None
    return result


def load_dense(seed):
    checkpoint = torch.load(dense_checkpoint(seed), map_location='cpu', weights_only=True)
    assert checkpoint['normalizer_sha256'] == sha(NORMALIZER)
    model = DensityNet().cuda().eval()
    model.load_state_dict(checkpoint['model'])
    return model, checkpoint


@torch.no_grad()
def dense_prediction(model, x, grid):
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    start = sync()
    cube = model(x)
    vector = cube.flatten(1)[:,grid.order]
    elapsed = sync()-start
    assert vector.shape == (1,262144) and torch.isfinite(vector).all() and vector.min()>=0
    return vector, dict(network_seconds=elapsed, planning_seconds=0., actual_generated_nodes=262144,
        prediction_seconds=elapsed, resident_before_prediction_GPU_bytes=baseline,
        incremental_prediction_GPU_peak_bytes=torch.cuda.max_memory_allocated()-baseline)


@torch.no_grad()
def dense_compression(vector, timing, planner, grid, cap):
    torch.cuda.reset_peak_memory_stats()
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
               torch.cuda.max_memory_allocated()-timing['resident_before_prediction_GPU_bytes'])
    assert len(tree['ids']) == (2045 if cap==2048 else 4096)
    validate_tree(tree,grid)
    assert abs(float((leaf*leaf.new_tensor(tree['volumes']/5e8)).sum()-vector.mean())) < 1e-6
    timing = dict(timing, planning_seconds=planning_seconds, controller_seconds=tree['mesh_seconds'],
        structure_precompute_seconds=score_seconds, prediction_seconds=prediction_seconds,
        incremental_prediction_GPU_peak_bytes=peak)
    return tree,leaf,timing
