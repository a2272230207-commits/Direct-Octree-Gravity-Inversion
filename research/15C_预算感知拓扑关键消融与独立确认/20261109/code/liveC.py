"""Drive the accepted frozen observation-only decoder with a 15C geometry worker."""
import subprocess
from commonC import *
from plannerB import BudgetPlanner
from tree_data import send, receive

class LegacyPlanner(BudgetPlanner):
    def run(self, cap, policy, scorer):
        self.score_payload_bytes = 0
        def measure(levels, ids):
            values = scorer(levels, ids)
            self.score_payload_bytes += levels.nbytes + ids.nbytes + values.nbytes
            return values
        self.last = super().run(cap, policy, scorer=measure)
        self.last["score_payload_bytes"] = self.score_payload_bytes
        return self.last

class Planner(BudgetPlanner):
    def __enter__(self):
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        self.process = subprocess.Popen([CPU, '-B', '-u', str(ROOT/'code/workerC.py')],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return self

    def run(self, cap, basis, scorer):
        send(self.process.stdin, dict(mode='run', cap=cap, policy=self.policy,
                                     batch=self.batch, delta_ipc=True))
        while True:
            reply = receive(self.process.stdout)
            if reply['kind'] == 'tree':
                self.last = reply
                return reply
            assert reply['kind'] == 'score'
            send(self.process.stdin, dict(values=scorer(reply['levels'], reply['ids'])))

def predict(model, ck, heads, raw, sigma, arm, cap, planner, batch=1):
    from inferB import live_predict
    planner.policy, planner.batch = arm, batch
    basis = BASIS.get(arm, arm)
    head = heads.get('LocalMatched' if basis=='LocalMatched' else 'B2')
    return live_predict(model, ck, head, raw, sigma, basis, cap, planner)

def load(seed, grid):
    import inference14 as infer
    from networkB import load_head
    model, ck = infer.load_model(prior.fg1(seed), grid)
    model.eval().requires_grad_(False)
    heads = {arm: load_head(head_file(arm, seed))[0].eval().requires_grad_(False)
             for arm in ('B2','LocalMatched')}
    return model, ck, heads
