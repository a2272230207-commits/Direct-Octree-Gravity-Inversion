"""Head predictions and GT-free single-action trees, followed by separate validation metrics."""
from commonB import *
from plannerB import BudgetPlanner
from inferB import prediction_cache,q_cache
from concurrent.futures import ThreadPoolExecutor,as_completed
import inference14 as infer
import torch

def tree_path(seed,sid,policy,cap,tag):
    return ROOT/'cache/trees'/f'{tag}_s{seed}_id{sid:05d}_{policy}_c{cap}.json'

def run_task(score,seed,row,policy,cap,tag,head_sha):
    sid=int(row['sample_id']);path=tree_path(seed,sid,policy,cap,tag)
    sign=dict(scores=old.sha(score),head=head_sha,worker=old.sha(ROOT/'code/workerB.py'),policy=policy,cap=cap)
    if path.exists():
        data=readjson(path);assert data['signature']==sign;return path
    with BudgetPlanner() as planner:result=planner.run(cap,policy,scores=score)
    writejson(path,dict(signature=sign,tree=result))
    return path

@torch.no_grad()
def evaluate(head_path,seed,cohort,tag,policies=('B1','B2'),monitor=False):
    grid=infer.Grid()
    model,ck=infer.load_model(fg1(seed),grid);model.eval().requires_grad_(False)
    predictions={}
    for row in cohort:predictions[int(row['sample_id'])]=prediction_cache(model,ck,grid,row,seed)
    del model
    score_dir=ROOT/'cache/monitor'/tag;score_dir.mkdir(parents=True,exist_ok=True)
    head_sha=old.sha(head_path) if head_path else None
    tasks=[]
    for row in cohort:
        sid=int(row['sample_id'])
        for policy in policies:
            # B1 and B2 deliberately use byte-identical member predictions.
            key='B1B2' if policy in ('B1','B2') else policy
            score=score_dir/f's{seed}_id{sid:05d}_{key}.npz'
            if not score.exists():q_cache(predictions[sid],head_path,policy,score)
            for cap in CAPS:tasks.append((score,seed,row,policy,cap,tag,head_sha))
    paths=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(run_task,*task):task for task in tasks}
        for f in as_completed(futures):paths.append((f.result(),futures[f]))
    # No truth enters q_cache or run_task. Metrics begin after all trees are committed.
    results=[]
    for path,(_,seed,row,policy,cap,tag,_) in paths:
        sid=int(row['sample_id']);result=readjson(path)['tree']
        compact={k:np.asarray(result[k],int) for k in infer.LAYOUT}
        tree=grid.restore(compact,cap)
        tree['max_face_level_difference']=result['max_face_level_difference'];infer.validate_tree(tree,grid)
        assert len(tree['ids'])==(2045 if cap==2048 else 4096)
        with np.load(predictions[sid]) as z:
            rho=np.empty(len(tree['ids']),np.float32)
            for l in (3,4,5,6):
                use=tree['levels']==l;rho[use]=z[f'rho{l}'][tree['ids'][use]]
            root=z['rho3']
        with np.load(old.FULL/row['path']) as z:truth=z['density_L6']
        estimate=rho[tree['fine_to_leaf']]
        denominator=np.sum(truth.astype(float)**2)
        rel=np.sqrt(np.sum((estimate.astype(float)-truth)**2)/denominator)
        results.append(dict(sample_id=sid,group_id=row['group_id'],seed=seed,policy=policy,cap=cap,
            density_RelL2=rel,actual_leaf_cells=len(rho),head_sha256=head_sha,tree_path=str(path),
            prediction_cache=str(predictions[sid]),cohort=tag))
    return results

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--head');p.add_argument('--seed',type=int,required=True)
    p.add_argument('--cohort',default='monitor24');p.add_argument('--tag',required=True)
    p.add_argument('--baseline',action='store_true')
    a=p.parse_args();infer.setup()
    rows=evaluate(Path(a.head) if a.head else None,a.seed,chosen(a.cohort),a.tag,
        ('B0','Structure','PreviousPhysics') if a.baseline else ('B1','B2'))
    out=ROOT/'tables'/f'{a.tag}_s{a.seed}_cached.csv';writecsv(out,rows)
    print(json.dumps(dict(tag=a.tag,seed=a.seed,mean_RelL2=float(np.mean([r['density_RelL2'] for r in rows])))),flush=True)

if __name__=='__main__':main()
