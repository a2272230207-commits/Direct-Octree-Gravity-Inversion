"""Canonical hierarchy indices and portable worker messages."""
from common import FULL, V2
import pickle
import numpy as np

class Geometry:
    def __init__(self):
        with np.load(FULL / 'protocol/geometry.npz') as archive:
            self.voxels = archive['voxel_L6']
            self.children = {l: archive[f'children_L{l}'].astype(int) for l in (3,4,5)}
        with np.load(V2 / 'protocol/score_lookup_geometry.npz') as archive:
            self.centers = {l: archive[f'centers_L{l}'] for l in (3,4,5,6)}
            self.lookup = {l: archive[f'index_grid_L{l}'] for l in (3,4,5)}
        self.parents = {}
        for l, children in self.children.items():
            parents = np.empty(children.size, int)
            parents[children.ravel()] = np.repeat(np.arange(len(children)),8)
            self.parents[l+1] = parents
        self.norm_coords = {l: (xyz / [1000,1000,-500]).astype(np.float32) for l,xyz in self.centers.items()}
        self.octants = {}
        for l in (4,5,6):
            shift = self.norm_coords[l] - self.norm_coords[l-1][self.parents[l]]
            self.octants[l] = np.sign(shift).astype(np.float32)

    def node_indices(self, xyz, levels):
        ids = np.empty(len(levels), int)
        for l in (3,4,5,6):
            mask = levels == l
            coord = ((xyz[mask] / [1000,1000,-500])[:, ::-1] * 2**l).astype(int)
            if l == 6:
                if not hasattr(self,'l6_lookup'):
                    self.l6_lookup = np.empty((64,64,64), int)
                    self.l6_lookup[tuple(self.voxels.T)] = np.arange(262144)
                ids[mask] = self.l6_lookup[tuple(coord.T)]
            else:
                ids[mask] = self.lookup[l][tuple(coord.T)]
        return ids

class TreePlan:
    """Index plans allocate tensors only for nodes actually decoded."""
    def __init__(self, tree, geometry):
        self.tree = tree
        self.ids = {3: np.arange(512)}
        self.expand = {}
        self.leaf_positions = {}
        ordered = []
        for level in (3,4,5,6):
            inv = np.full(8**level,-1,int)
            inv[self.ids[level]] = np.arange(len(self.ids[level]))
            leaves = np.flatnonzero(tree['levels']==level)
            self.leaf_positions[level] = inv[tree['ids'][leaves]]
            assert np.all(self.leaf_positions[level]>=0)
            ordered.extend(leaves.tolist())
            if level < 6:
                refined = tree[f'refined_{level}']
                self.expand[level] = inv[refined]
                assert np.all(self.expand[level]>=0)
                self.ids[level+1] = geometry.children[level][refined].ravel()
        self.leaf_order = np.argsort(ordered)
        self.decoded_nodes = sum(len(i) for i in self.ids.values())

def save_tree(path, tree):
    np.savez_compressed(path, **tree)

def load_tree(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].item() if archive[key].ndim==0 else archive[key] for key in archive.files}

def send(stream, message):
    values = {k: ('array', v.dtype.str, v.shape, v.tobytes()) if isinstance(v,np.ndarray) else v
              for k,v in message.items()}
    pickle.dump(values,stream,protocol=4)
    stream.flush()

def receive(stream):
    values = pickle.load(stream)
    return {k: np.frombuffer(v[3],dtype=v[1]).reshape(v[2]).copy()
            if isinstance(v,tuple) and len(v)==4 and v[0]=='array' else v for k,v in values.items()}
