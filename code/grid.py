from tree_data import Geometry
import numpy as np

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
