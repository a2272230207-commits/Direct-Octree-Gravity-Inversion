"""Call the untouched BalancedBudget across the installed Python environments."""
from common import ROOT, GEOMETRY_PYTHON
from tree_data import send, receive
import os
import subprocess

class Planner:
    def __enter__(self):
        env=os.environ.copy()
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
            env[key]='1'
        self.process=subprocess.Popen([GEOMETRY_PYTHON,'-u',str(ROOT/'code/mesh_worker.py')],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.process.poll() is None:
            if exc_type is None:
                send(self.process.stdin,dict(mode='quit'))
            else:
                self.process.terminate()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()

    def plan(self, cap, mode, scorer=None, **options):
        send(self.process.stdin,dict(cap=cap,mode=mode,**options))
        while True:
            try:
                reply=receive(self.process.stdout)
            except EOFError as error:
                raise RuntimeError('TreeMesh worker exited. Inspect the process log.') from error
            kind=reply.pop('kind')
            if kind=='tree':
                return reply
            assert kind=='score' and scorer is not None
            send(self.process.stdin,dict(values=scorer(reply['levels'],reply['ids'])))
