"""Use accepted face closures with one-action and verified Batch32 commits."""
from commonC import AGGREGATED, COST, np
from closure15 import BalancedBudget, FaceClosures, layout, module
from tree_data import Geometry, receive, send
import sys
import time

def score_actions(values, candidates, packed, costs, arm):
    base = values[packed].sum(1) if arm in AGGREGATED else values[candidates]
    scores = base / costs if arm in COST else base
    assert np.isfinite(scores).all()
    return base, scores

def choose_batch(controller, levels, candidates, packed, scores, size, reference=False):
    """Recheck the marginal closure of each active parent before including it."""
    selected, refined = [], set()
    remaining = controller.budget - controller.mesh.n_cells
    requests = controller.requests.copy()
    added = 0
    probes = 0
    trial = controller.mesh
    for j in np.argsort(-scores, kind='stable'):
        index = int(candidates[j])
        if index in refined:
            continue
        # This batch only splits original frontier leaves once. In the accepted
        # face closure, any coarse dependency already refined is satisfied.
        members = set(packed[j][packed[j] >= 0].tolist()) - refined
        increment = 7 * len(members)
        probes += 1
        addition = (controller.mesh.cell_centers[index].copy(), int(levels[index]) + 1)
        if reference:
            checked = controller._build(requests + [addition])
            assert checked.n_cells - trial.n_cells == increment
        if increment > remaining:
            continue
        assert index in members
        if reference:
            trial = checked
        requests.append(addition)
        selected.append((int(j), members, increment))
        refined.update(members)
        remaining -= increment
        added += increment
        if len(selected) == size or remaining < 7:
            break
    if selected:
        if not reference:
            trial = controller._build(requests)
        assert trial.n_cells - controller.mesh.n_cells == added
        assert module.exact_refinements(controller.mesh, levels, trial, refined) == refined
        controller.requests, controller.mesh = requests, trial
    return selected, probes

def run(cap, arm, geometry, closure, node_scores=None, scorer=None, batch=1,
        reference=False, delta_ipc=True):
    start = time.perf_counter()
    controller = BalancedBudget(cap)
    current = node_scores
    if current is None:
        current = {level: np.full(8**level, np.nan) for level in (3,4,5)}
    active, trace = [], []
    closure_seconds = planning_seconds = ranking_seconds = callback_seconds = 0.
    exposures = callbacks = marginal_checks = mesh_builds = score_bytes = 0
    while cap - controller.mesh.n_cells >= 7:
        clock = time.perf_counter()
        before = controller.mesh.n_cells
        levels, ids, candidates, packed, costs = closure.census(controller.mesh)
        closure_seconds += time.perf_counter() - clock
        exposures += len(candidates)
        callbacks += 1
        if scorer is not None:
            clock = time.perf_counter()
            use = levels < 6
            if delta_ipc:
                for level in (3,4,5):
                    pos = np.flatnonzero(levels == level)
                    use[pos] = np.isnan(current[level][ids[pos]])
            else:
                use[:] = True
            if use.any():
                ls, ks = levels[use], ids[use]
                prediction = scorer(ls, ks)
                score_bytes += ls.nbytes + ks.nbytes + prediction.nbytes
                for level in (3,4,5):
                    take = ls == level
                    current[level][ks[take]] = prediction[take]
            callback_seconds += time.perf_counter() - clock
        clock = time.perf_counter()
        values = np.zeros(len(levels) + 1)
        for level in (3,4,5):
            pos = np.flatnonzero(levels == level)
            values[pos] = current[level][ids[pos]]
        base, scores = score_actions(values, candidates, packed, costs, arm)
        feasible = np.flatnonzero(costs <= cap - before)
        if not len(feasible):
            break
        best = int(feasible[np.argmax(scores[feasible])])
        raw_best = int(feasible[np.argmax(base[feasible])])
        ranking_seconds += time.perf_counter() - clock
        clock = time.perf_counter()
        if batch == 1:
            index = int(candidates[best])
            members = set(packed[best][packed[best] >= 0].tolist())
            old_mesh = controller.mesh
            accepted = controller.try_split(index)
            assert accepted['accepted'] and accepted['increment'] == costs[best]
            assert module.exact_refinements(old_mesh, levels, controller.mesh, members) == members
            selected, probes = [(best, members, int(costs[best]))], 1
        else:
            selected, probes = choose_batch(controller, levels, candidates, packed, scores, batch, reference)
        planning_seconds += time.perf_counter() - clock
        marginal_checks += probes
        mesh_builds += 1
        assert selected
        for j, members, increment in selected:
            index = int(candidates[j])
            level, node = int(levels[index]), int(ids[index])
            order = sorted(members)
            active.append((level, node))
            trace.append(dict(level=level, node_id=node, before_cells=before, after_cells=before+increment,
                delta_cells=increment, closure_levels=levels[order].tolist(), closure_ids=ids[order].tolist(),
                base_score=float(base[j]), raw_score=float(scores[j]), frontier_cost=int(costs[j]),
                negative_cost_promotion=bool(batch == 1 and arm in COST and base[j] < base[raw_best] < 0
                                             and costs[j] > costs[raw_best])))
            before += increment
        assert before == controller.mesh.n_cells
    assert controller.mesh.n_cells == (2045 if cap == 2048 else 4096)
    legal = controller.assert_legal()
    return dict(**layout(controller, geometry, active), trace=trace,
        closure_seconds=closure_seconds, planning_seconds=planning_seconds,
        worker_scoring_seconds=ranking_seconds, callback_seconds=callback_seconds,
        worker_seconds=time.perf_counter()-start, candidate_score_exposures=exposures,
        closure_queries=exposures, score_callbacks=callbacks, marginal_cost_checks=marginal_checks,
        mesh_trial_builds=mesh_builds, score_payload_bytes=score_bytes,
        max_face_level_difference=legal['max_face_level_difference'])

def main():
    geometry = Geometry()
    closure = FaceClosures(geometry)
    inp, out = sys.stdin.buffer, sys.stdout.buffer

    def score(levels, ids):
        send(out, dict(kind='score', levels=levels, ids=ids))
        return receive(inp)['values']

    while True:
        try:
            request = receive(inp)
        except EOFError:
            return
        if request['mode'] == 'quit':
            return
        result = run(request['cap'], request['policy'], geometry, closure, scorer=score,
                     batch=request['batch'], delta_ipc=request['delta_ipc'])
        send(out, dict(kind='tree', **result))

if __name__ == '__main__':
    main()
