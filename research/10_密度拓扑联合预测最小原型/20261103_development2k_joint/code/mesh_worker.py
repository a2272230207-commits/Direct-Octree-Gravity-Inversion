"""TreeMesh process in the existing SimPEG environment."""
from common import MODULES, external
from tree_data import Geometry, send, receive
import sys
import time
import numpy as np

BalancedBudget = external(MODULES/'balanced_budget.py','accepted_stage10_budget').BalancedBudget

def capture(mesh, geometry, refined=True):
    levels = mesh.cell_levels_by_index(np.arange(mesh.n_cells))
    ids = geometry.node_indices(mesh.cell_centers, levels)
    result = dict(centers=mesh.cell_centers, levels=levels, ids=ids, volumes=mesh.cell_volumes)
    if refined:
        for l in (3,4,5):
            covering = mesh.get_containing_cells(geometry.centers[l])
            result[f'refined_{l}'] = np.flatnonzero(levels[covering]>l)
    return result

def finish(controller, geometry, requests, snapshots, seconds):
    mesh = controller.mesh
    tree = capture(mesh,geometry)
    tree['fine_to_leaf'] = mesh.get_containing_cells(geometry.centers[6]).astype(np.int32)
    tree['active_count'] = sum(h['active_actions'] for h in controller.batch_history)
    tree['balance_count'] = sum(h['automatic_splits'] for h in controller.batch_history)
    tree['active_levels'] = np.array([l-1 for _,l in requests],dtype=int)
    tree['active_centers'] = np.array([p for p,_ in requests]).reshape(-1,3)
    tree['active_ids'] = geometry.node_indices(tree['active_centers'],tree['active_levels'])
    tree['cap'] = controller.budget
    tree['mesh_seconds'] = seconds
    tree['round_leaves'] = np.array([h['before'] for h in controller.batch_history]+[mesh.n_cells])
    tree['round_auto'] = np.array([h['automatic_splits'] for h in controller.batch_history],dtype=int)
    if snapshots:
        for j, s in enumerate(snapshots+[capture(mesh,geometry,False)]):
            tree[f'round_{j}_centers'] = s['centers']
            tree[f'round_{j}_levels'] = s['levels']
    assert mesh.n_cells == 512 + 7*(tree['active_count']+tree['balance_count'])
    return tree

def build(args, geometry, inp, out):
    mode = args['mode']
    controller = BalancedBudget(args['cap'])
    if mode == 'template':
        rng = np.random.default_rng(args['seed'])
        rules = {l: rng.random(8**l) for l in (3,4,5)}
        center = rng.uniform([.25,.25,.22],[.75,.75,.78])
        for l in rules:
            distance = np.sum((geometry.norm_coords[l]-center)**2,axis=1)
            rules[l] += 1.1*np.exp(-distance/.10) + .08*(l-3)
    snapshots = []
    callback_seconds = 0.
    def score(xyz, levels, remaining):
        nonlocal callback_seconds
        start = time.perf_counter()
        if args.get('trace'):
            snapshots.append(dict(centers=xyz.copy(),levels=levels.copy()))
        indices = geometry.node_indices(xyz,levels)
        result = np.zeros(len(levels))
        if mode == 'template':
            for l in rules:
                mask=levels==l
                result[mask]=rules[l][indices[mask]]
        elif mode == 'balance_probe':
            result = np.where(levels<6, np.exp(-((xyz[:,0]-490)**2+(xyz[:,1]-490)**2)/1e5)+2*levels, 0.)
        else:
            send(out,dict(kind='score',levels=levels,ids=indices))
            result = receive(inp)['values']
        callback_seconds += time.perf_counter()-start
        return result
    start=time.perf_counter()
    controller.run_batched(score,batch_size=32)
    elapsed=time.perf_counter()-start
    tree=finish(controller,geometry,controller.requests,snapshots,elapsed-callback_seconds)
    tree['tree_wall_seconds']=elapsed
    tree['worker_callback_seconds']=callback_seconds
    if args.get('check'):
        tree['max_face_level_difference']=controller.assert_legal()['max_face_level_difference']
    return tree

def main():
    geometry=Geometry()
    inp,out=sys.stdin.buffer,sys.stdout.buffer
    while True:
        try:
            args=receive(inp)
        except EOFError:
            return
        if args['mode']=='quit':
            return
        tree=build(args,geometry,inp,out)
        send(out,dict(kind='tree',**tree))

if __name__=='__main__':
    main()
