"""Only new score-head parameters are optimized; density checkpoints remain protected."""
from commonB import *
from networkB import ClosureHead
import torch,time
from torch.nn import functional as F
from scipy.stats import spearmanr
import subprocess

def gather(seed,name,phase):
    rows=chosen(name);paths=[action_path(seed,int(r['sample_id'])) for r in rows]
    folder=ROOT/'cache'/f'dataset_{phase}_{seed}_{name}';folder.mkdir(exist_ok=True)
    info=folder/'complete.json'
    signature=dict(sources={str(p):old.sha(p) for p in paths},features=FEATURES)
    if not info.exists():
        n=sum(len(np.load(p)['target']) for p in paths)
        shapes={'features':(n,13,FEATURES),'weights':(n,13),'target':(n,),
                'origin':(n,),'level':(n,),'cost':(n,)}
        arrays={key:np.lib.format.open_memmap(folder/f'{key}.npy',mode='w+',dtype=np.float32 if key in ('features','weights','target') else np.int32,shape=shape)
                for key,shape in shapes.items()}
        offset=0
        for path in paths:
            with np.load(path) as z:
                count=len(z['target'])
                for key in arrays:arrays[key][offset:offset+count]=z[key]
                offset+=count
        for a in arrays.values():a.flush()
        writejson(info,dict(signature=signature,n=n))
    else:assert readjson(info)['signature']==signature
    return {key:np.load(folder/f'{key}.npy',mmap_mode='r') for key in ('features','weights','target','origin','level','cost')}

def normalization(data):
    total=0.;sums=np.zeros(FEATURES);squares=np.zeros(FEATURES)
    for start in range(0,len(data['target']),4096):
        feature=data['features'][start:start+4096];mask=data['weights'][start:start+4096]>0
        x=feature[mask].astype(float)
        sums+=x.sum(0);squares+=(x*x).sum(0);total+=len(x)
    mean=sums/total;std=np.sqrt(np.maximum(squares/total-mean*mean,1e-10))
    scale=max(float(np.median(abs(data['target']))),1e-9)
    return mean.astype(np.float32),std.astype(np.float32),scale

def batch(data,idx):
    return tuple(torch.as_tensor(np.array(data[k][idx],copy=True,order='C'),device='cuda') for k in ('features','weights','target'))

@torch.no_grad()
def evaluate(net,data):
    results=[]
    for start in range(0,len(data['target']),4096):
        f,w,y=batch(data,slice(start,start+4096))
        results.append(net.closure(f,w).cpu().numpy())
    p=np.concatenate(results);t=np.asarray(data['target'])
    error=p-t;scale=float(net.target_scale)
    transformed=np.arcsinh(p/scale)-np.arcsinh(t/scale)
    out=dict(MAE=float(abs(error).mean()),RMSE=float(np.sqrt(np.mean(error**2))),
        sign_accuracy=float(np.mean((p>0)==(t>0))),Spearman=float(spearmanr(p,t).statistic),
        transformed_MSE=float(np.mean(transformed**2)),zero_RMSE=float(np.sqrt(np.mean(t*t))),
        n=len(t),positive_fraction=float(np.mean(t>0)))
    for tag,mask in [('uniform_strata',data['origin']==0),('enriched',data['origin']!=0)]:
        out[tag+'_Spearman']=float(spearmanr(p[mask],t[mask]).statistic)
    return out,p

def checkpoint(path,head,seed,epoch,mean,std,scale,metrics,phase):
    saved=dict(model={k:v.detach().cpu() for k,v in head.state_dict().items()},feature_mean=mean,
        feature_std=std,target_scale=scale,seed=seed,epoch=epoch,metrics=metrics,phase=phase,
        FG1_sha256=old.sha(fg1(seed)),protocol_sha256=old.sha(ROOT/'protocol/frozen_protocol.json'),
        new_trainable_parameters=sum(p.numel() for p in head.parameters()),density_network_trainable_parameters=0)
    temp=path.with_suffix('.tmp');torch.save(saved,temp);temp.replace(path)

def main(phase):
    cfg=protocol();old.verify_hashes(cfg['protected_sources'])
    if phase=='full':
        assert readjson(ROOT/'protocol/pilot_acceptance.json')['passed']
        freeze=ROOT/'protocol/head_training_source_freeze.json'
        names=('featuresB.py','networkB.py','trainB.py','train_localB.py','workerB.py','inferB.py',
               'cachedB.py','generateB.py','labels_workerB.py')
        digests={str(ROOT/'code'/n):old.sha(ROOT/'code'/n) for n in names}
        if freeze.exists():assert readjson(freeze)==digests
        else:writejson(freeze,digests)
        for row in old.rows_for('train'):
            assert old.sha(old.FULL/row['path'])==row['file_sha256']
    seeds=SEEDS if phase=='full' else (2026,)
    for seed in seeds:
        selected=ROOT/'checkpoints'/f'closure_{phase}_s{seed}_selected.pt'
        if selected.exists():continue
        fit_name,hold_name=('head_fit','head_holdout') if phase=='full' else ('pilot_fit','pilot_holdout')
        fit=gather(seed,fit_name,phase);hold=gather(seed,hold_name,phase)
        mean,std,scale=normalization(fit)
        np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.set_num_threads(4)
        head=ClosureHead(mean,std,scale).cuda()
        optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001)
        epochs=16 if phase=='full' else 8
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.0001)
        history=[];options=[];begin=time.perf_counter()
        for epoch in range(1,epochs+1):
            head.train();losses=[];torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            for idx in np.array_split(np.random.default_rng(seed+epoch*100).permutation(len(fit['target'])),
                                      int(np.ceil(len(fit['target'])/2048))):
                f,w,y=batch(fit,idx);optimizer.zero_grad(set_to_none=True)
                pred=head.closure(f,w)
                loss=F.smooth_l1_loss(torch.asinh(pred/head.target_scale),torch.asinh(y/head.target_scale),beta=.5)
                assert torch.isfinite(loss);loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),5,error_if_nonfinite=True)
                optimizer.step();losses.append(float(loss.detach()))
            scheduler.step();head.eval()
            metrics,_=evaluate(head,hold)
            row=dict(seed=seed,epoch=epoch,train_loss=float(np.mean(losses)),seconds=time.perf_counter()-start,
                     GPU_peak_bytes=torch.cuda.max_memory_allocated(),**metrics)
            history.append(row)
            path=ROOT/'checkpoints'/f'closure_{phase}_s{seed}_e{epoch:02d}.pt'
            checkpoint(path,head,seed,epoch,mean,std,scale,metrics,phase)
            if phase=='full' and epoch in CHECK_EPOCHS:
                # Both policies and both budgets share this exact checkpoint during monitor evaluation.
                tag=f'monitor_s{seed}_e{epoch:02d}'
                done=subprocess.run([GPU,'-B','-u',str(ROOT/'code/cachedB.py'),'--head',str(path),
                    '--seed',str(seed),'--cohort','monitor24','--tag',tag],capture_output=True)
                if done.returncode:raise RuntimeError(done.stderr.decode('utf-8',errors='replace'))
                monitor=old.readcsv(ROOT/'tables'/f'{tag}_s{seed}_cached.csv')
                criterion=float(np.mean([float(v['density_RelL2']) for v in monitor]))
                options.append((criterion,epoch,path))
                row['monitor24_mean_RelL2_B1B2_both_caps']=criterion
                print(done.stdout.decode('utf-8',errors='replace').strip(),flush=True)
            writecsv(ROOT/'tables'/f'head_training_{phase}_s{seed}.csv',history)
            print(f'{phase} score seed {seed} epoch {epoch}: holdout Spearman={metrics["Spearman"]:.3f}, sign={metrics["sign_accuracy"]:.3f}',flush=True)
        if phase=='pilot':
            best=min(history,key=lambda v:(v['transformed_MSE'],v['epoch']))
            winner=ROOT/'checkpoints'/f'closure_pilot_s{seed}_e{best["epoch"]:02d}.pt'
            passed=np.isfinite(best['RMSE']) and best['RMSE']<best['zero_RMSE'] and best['Spearman']>0
            writejson(ROOT/'protocol/pilot_acceptance.json',dict(passed=bool(passed),heldout=best,
                label_sources_fit=64,label_sources_holdout=12,weights_frozen=True,
                head_only_training=True,test_arrays_read=0))
            assert passed,'Pilot failed; inspect labels and training before expansion.'
        else:
            criterion,epoch,winner=min(options,key=lambda v:(v[0],v[1]))
        selected.write_bytes(winner.read_bytes())
        old.verify_hashes(cfg['protected_sources'])
        writejson(ROOT/'protocol'/f'head_{phase}_s{seed}_complete.json',dict(passed=True,selected=str(selected),
            checkpoint_sha256=old.sha(selected),epochs=epochs,fit_actions=len(fit['target']),holdout_actions=len(hold['target']),
            training_seconds=time.perf_counter()-begin,density_checkpoints_unchanged=True,test_arrays_read=0))
    writejson(ROOT/'protocol'/f'training_{phase}_complete.json',dict(passed=True,seeds=seeds,test_arrays_read=0))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('pilot','full'))
    main(p.parse_args().phase)
