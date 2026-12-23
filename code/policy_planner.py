import os,subprocess
from common import ROOT, GEOMETRY_PYTHON as CPU
from commonC import BASIS
from tree_data import send,receive

class BudgetPlanner:
    def __enter__(self):
        env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        self.process=subprocess.Popen([CPU,'-B','-u',str(ROOT/'code/workerB.py')],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return self
    def __exit__(self,kind,error,tb):
        if self.process.poll() is None:
            if kind is None:send(self.process.stdin,dict(mode='quit'))
            else:self.process.terminate()
        self.process.wait();self.process.stdin.close();self.process.stdout.close()
    def run(self,cap,policy,scores=None,scorer=None):
        send(self.process.stdin,dict(mode='run',cap=cap,policy=policy,scores=str(scores) if scores else None))
        while True:
            reply=receive(self.process.stdout)
            if reply['kind']=='tree':return reply
            assert reply['kind']=='score' and scorer is not None
            values=scorer(reply['levels'],reply['ids'])
            send(self.process.stdin,dict(values=values))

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
