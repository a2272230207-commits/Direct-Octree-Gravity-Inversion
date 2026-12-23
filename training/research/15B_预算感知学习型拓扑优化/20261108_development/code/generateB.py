"""Frozen FG1 prediction features, followed by training-side closure labels only."""
from commonB import *
import inference14 as infer
from joint_network import LiveNodes
from concurrent.futures import ThreadPoolExecutor
import torch,time,subprocess

@torch.no_grad()
def predicted_arrays(model,ck,grid,row,seed,truth):
    raw,sigma=infer.observation(row)
    x,_=infer.features(raw,sigma)
    live=LiveNodes(model,x)
    arrays={}
    for l in (3,4,5,6):
        ids=np.arange(8**l)
        state,rho=live.fetch(l,ids)
        arrays[f'rho{l}']=rho[0].cpu().numpy()
        if l<6:
            _,child=live.fetch(l+1,grid.children[l][ids].ravel())
            child=child.reshape(1,-1,8)
            child_state,_=live.fetch(l+1,grid.children[l][ids].ravel())
            change=(child_state.reshape(1,-1,8,32)-state[:,:,None]).square().mean((2,3)).sqrt()
            features=torch.cat([model.split_features(state,rho,ids,l),
                (child-rho[...,None])/.1,change[...,None],child.std(-1,correction=0)[...,None]/.1],-1)[0]
            assert features.shape==(8**l,FEATURES)
            arrays[f'f{l}']=features.cpu().numpy()
            mean,std=ck['norm'][str(l)]
            arrays[f'old{l}']=((model.split_logits(state,rho,ids,l)[0]*std+mean)*.01/8**l).cpu().numpy()
            arrays[f'structure{l}']=(child.var(-1,correction=0)[0]/8**l).cpu().numpy()
    target={6:truth.astype(np.float64)}
    for l in (5,4,3):target[l]=target[l+1][grid.children[l]].mean(-1)
    for l in (3,4,5):
        child=arrays[f'rho{l+1}'][grid.children[l]].astype(float)
        parent=arrays[f'rho{l}'].astype(float)[:,None]
        assert np.max(abs(child.mean(-1)-parent[:,0]))<1e-6
        mu=target[l+1][grid.children[l]]
        arrays[f'gain{l}']=((parent-mu)**2-(child-mu)**2).mean(-1)/8**l
    arrays.update(seed=np.array(seed),sample_id=np.array(int(row['sample_id'])),group_id=np.array(row['group_id']))
    return arrays

def signature(seed,row):
    return dict(model=old.sha(fg1(seed)),source=row['file_sha256'],protocol=old.sha(ROOT/'protocol/frozen_protocol.json'),
                feature_code=old.sha(Path(__file__)),worker=old.sha(ROOT/'code/labels_workerB.py'))

def finish(input_path,output_path,sign):
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    done=subprocess.run([CPU,'-B',str(ROOT/'code/labels_workerB.py'),'--input',str(input_path),'--output',str(output_path)],
                        capture_output=True,env=env)
    if done.returncode:raise RuntimeError(done.stderr.decode('utf-8',errors='replace'))
    data=readjson(output_path.with_suffix('.json'));data['signature']=sign
    writejson(output_path.with_suffix('.json'),data)
    assert input_path.resolve().is_relative_to((ROOT/'cache/temp').resolve())
    input_path.unlink()
    return data

def main(phase):
    init();cfg=protocol();old.verify_hashes(cfg['protected_sources'])
    if phase=='full':assert readjson(ROOT/'protocol/pilot_acceptance.json')['passed']
    names=('pilot_fit','pilot_holdout') if phase=='pilot' else ('head_fit','head_holdout')
    rows=chosen(names[0])+chosen(names[1])
    if phase=='smoke':rows=rows[:3]
    seeds=SEEDS if phase=='full' else (2026,)
    infer.setup();grid=infer.Grid();results=[]
    with ThreadPoolExecutor(max_workers=4) as executor:
        pending=[]
        for seed in seeds:
            model,ck=infer.load_model(fg1(seed),grid);model.eval().requires_grad_(False)
            before=tensor_sha(model)
            for i,row in enumerate(rows):
                sid=int(row['sample_id']);dest=action_path(seed,sid);sign=signature(seed,row)
                if dest.exists() and dest.with_suffix('.json').exists():
                    record=readjson(dest.with_suffix('.json'))
                    assert record['signature']==sign and record['output_sha256']==old.sha(dest)
                    results.append(record);continue
                # Features are generated without GT. Truth is used only to derive detached labels.
                with np.load(old.FULL/row['path']) as z:truth=z['density_L6']
                arrays=predicted_arrays(model,ck,grid,row,seed,truth)
                temporary=ROOT/'cache/temp'/f's{seed}_id{sid:05d}.npz'
                np.savez(temporary,**arrays)
                pending.append(executor.submit(finish,temporary,dest,sign))
                if len(pending)>=8:results.append(pending.pop(0).result())
                if (i+1)%100==0:print(f'{phase} labels seed {seed}: {i+1}/{len(rows)}',flush=True)
            assert tensor_sha(model)==before and old.sha(fg1(seed))==sign['model']
            del model
        results.extend(f.result() for f in pending)
    writejson(ROOT/'protocol'/f'labels_{phase}_complete.json',dict(passed=True,sources=len(rows),seeds=seeds,
        actions=sum(r['rows'] for r in results),original_trial_audits=sum(r['original_trial_audits'] for r in results),
        feature_dim=FEATURES,decoder_frozen=True,test_arrays_read=0))
    print(f'{phase} labels complete: {len(rows)} sources x {len(seeds)} seeds',flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('smoke','pilot','full'))
    main(p.parse_args().phase)
