import random
import numpy as np
import torch
VOLUME=500e6

def setup():
    random.seed(2026);np.random.seed(2026);torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def validate_tree(tree,geometry):
    n=len(tree['ids'])
    assert n<=tree['cap'] and np.all((3<=tree['levels'])&(tree['levels']<=6))
    assert len(set(zip(tree['levels'],tree['ids'])))==n
    assert np.isclose(tree['volumes'].sum(),VOLUME,rtol=1e-12)
    assert np.allclose(tree['volumes'],VOLUME/8.**tree['levels'])
    assert all(np.array_equal(tree['centers'][tree['levels']==l],
                              geometry.centers[l][tree['ids'][tree['levels']==l]]) for l in (3,4,5,6))
    mapping=tree['fine_to_leaf']
    assert len(mapping)==262144 and mapping.min()==0 and mapping.max()==n-1
    assert np.allclose(np.bincount(mapping)*VOLUME/262144,tree['volumes'])
    assert tree['max_face_level_difference']<=1
    assert n==512+7*(tree['active_count']+tree['balance_count'])
