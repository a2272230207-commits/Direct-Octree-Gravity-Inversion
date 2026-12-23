"""Matched A/B/C training; unchanged network/physics/budget, host-side label shards."""
from common import *
from data13 import environment
from network12 import DensityNet12,load_model,specs
from fixed_training import setup_seed
from train_joint import targets_at_levels,split_examples,normalized_target
from physics import loss_terms,evaluate_leaf,original_leaf,weights_for
from diagnose_l3 import root_metrics
from tree_data import TreePlan
from joint_network import adaptive
from planner import Planner
import argparse,time
import numpy as np
import torch

def checkpoint(model,variant,seed,stage,**metadata):
    return dict(model=model.state_dict(),spec=model.spec,variant=variant,seed=seed,stage=stage,
        profile='selected10k',normalization_sha256=sha(SUBSET/'configs/normalization_train7000_only.json'),
        registration_sha256=sha(ROOT/'protocol/registration.json'),physics_weight=.00025,parameterization='C0',**metadata)

@torch.no_grad()
def monitor(model,val,bank,planner=None,linear=None,norm=None):
    model.eval();rows=[]
    for cap in CAPS:
        for i in range(val.n):
            x,truth,obs,sigma=val.one(i)
            if norm is None:
                plan,operator,_=bank[cap][0];tree=plan.tree
                leaf,_,nodes=model.decode(x,plan,True);rho=nodes[3][1]
            else:
                tree,leaf,_=adaptive(model,x,planner,cap,'learned',norm)
                operator=original_leaf(linear,tree)
                _,rho=model.root(model.encode(x))
            target=targets_at_levels(truth,model.geometry)[3]
            metrics=evaluate_leaf(leaf,tree,truth,obs,sigma,operator,model.geometry.voxels)
            metrics.update(root_metrics(rho.cpu().numpy(),target.cpu().numpy(),model.geometry))
            rows.append(dict(cap=cap,sample_id=val.rows[i]['sample_id'],**metrics))
    keys=('density_RelL2','gravity_WRMSE','L3_RMSE','density_RMSE_300_500m','mass_absolute_relative_error')
    summary={k:float(np.mean([r[k] for r in rows])) for k in keys}
    mass=np.array([r['mass_absolute_relative_error'] for r in rows])
    summary.update(mass_median=float(np.median(mass)),mass_P95=float(np.quantile(mass,.95)),
        mass_max=float(mass.max()),mass_over20pct_fraction=float(np.mean(mass>.2)),
        mass_signed_mean=float(np.mean([r['mass_relative_error'] for r in rows])))
    return summary,rows

def train_a(variant,seed,geometry,train,val,bank,smoke=False):
    run=f'{variant}_s{seed}';suffix='_smoke' if smoke else ''
    done=ROOT/'reports'/f'{run}_A{suffix}_done.json'
    if done.exists():return
    setup_seed(seed);model=DensityNet12(geometry,specs()[variant]).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    epochs=1 if smoke else 10
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.0001)
    rng=np.random.default_rng(seed);history=[];details=[];best=float('inf');updates=0
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();order=rng.permutation(train.n);total=np.zeros(2)
        for step,offset in enumerate(range(0,len(order),8)):
            ids=order[offset:offset+8];cap=CAPS[(step+epoch)%2]
            plan,operator,counts=bank[cap][(step//2+epoch)%6]
            case=train.batch(ids);optimizer.zero_grad(set_to_none=True)
            leaf=model.decode(case[0],plan)
            d,p=loss_terms(leaf,*case[1:],operator,counts)
            loss=d+.00025*p;assert torch.isfinite(loss)
            loss.backward();assert torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)>0
            optimizer.step();updates+=1;total+=np.array([float(d.detach()),float(p.detach())])*len(ids)
        scheduler.step();summary,rows=monitor(model,val,bank)
        history.append(dict(epoch=epoch,updates=updates,train_density_loss=total[0]/train.n,
                            train_physics_loss=total[1]/train.n,**summary))
        details.extend(dict(epoch=epoch,**r) for r in rows)
        ck=checkpoint(model,variant,seed,'A',epoch=epoch,updates=updates,monitor=summary)
        torch.save(ck,ROOT/'checkpoints'/f'{run}_A{suffix}_last.pt')
        if not smoke:torch.save(ck,ROOT/'checkpoints'/f'{run}_A_epoch{epoch:02d}.pt')
        if summary['density_RelL2']<best:
            best=summary['density_RelL2'];torch.save(ck,ROOT/'checkpoints'/f'{run}_A{suffix}.pt')
        writecsv(ROOT/'tables'/f'{run}_A{suffix}_history.csv',history)
        writecsv(ROOT/'tables'/f'{run}_A{suffix}_monitor.csv',details)
        print(json.dumps(dict(run=run,stage='A',epoch=epoch,**summary)),flush=True)
    writejson(done,dict(passed=True,variant=variant,seed=seed,epochs=epochs,updates=updates,train_cases=train.n,
        seconds=time.perf_counter()-start,peak_GPU_bytes=torch.cuda.max_memory_allocated(),
        parameters=sum(p.numel() for p in model.parameters()),test_arrays_read=0))

def train_b(variant,seed,geometry,train,bank,smoke=False):
    run=f'{variant}_s{seed}';suffix='_smoke' if smoke else ''
    path=ROOT/'checkpoints'/f'{run}_B{suffix}.pt'
    done=ROOT/'reports'/f'{run}_B{suffix}_done.json'
    if done.exists():return load_model(path,geometry)
    model,metadata=load_model(ROOT/'checkpoints'/f'{run}_A{suffix}.pt',geometry)
    setup_seed(seed);model.eval();rng=np.random.default_rng(seed)
    folder=ROOT/'cache/labels'/f'{run}{suffix}';folder.mkdir(parents=True,exist_ok=True)
    sums=np.zeros((3,7));start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    files=[];label_count=0
    # Same 96-node-per-level definition as accepted Stage12, but CPU chunks avoid retained GPU labels.
    with torch.no_grad():
        for step,offset in enumerate(range(0,train.n,16)):
            if step==0:order=rng.permutation(train.n)
            idx=order[offset:offset+16];plan=bank[CAPS[step%2]][(step//2)%6][0]
            x,y,_,_=train.batch(idx);_,context,nodes=model.decode(x,plan,True)
            f,target,structure,level=split_examples(model,context,nodes,plan,y,rng,96)
            arrays=[v.cpu().numpy() for v in (f,target,structure,level)]
            p=folder/f'chunk_{step:04d}.npz'
            np.savez_compressed(p,features=arrays[0],gain=arrays[1],structure=arrays[2],level=arrays[3],
                                sample_ids=np.array([int(train.rows[j]['sample_id']) for j in idx]))
            files.append(p);label_count+=len(arrays[1])
            for l in (3,4,5):
                a=arrays[1][arrays[3]==l].astype(float);b=arrays[2][arrays[3]==l].astype(float)
                sums[l-3]+=[len(a),a.sum(),np.dot(a,a),(a<0).sum(),b.sum(),np.dot(b,b),np.dot(a,b)]
    norm={};labels=[]
    for l in (3,4,5):
        n,s,ss,neg,bs,bss,cross=sums[l-3];mean=s/n;std=np.sqrt(max(0.,ss/n-mean**2))
        norm[str(l)]=[float(mean),max(float(std),1e-5)]
        corr=(cross/n-mean*bs/n)/max(std*np.sqrt(max(0.,bss/n-(bs/n)**2)),1e-30)
        labels.append(dict(level=l,n=int(n),actual_mean=mean,actual_std=std,actual_negative_fraction=neg/n,
                           gt_structure_mean=bs/n,actual_vs_GT_structure_pearson=corr))
    optimizer=torch.optim.AdamW(model.split.parameters(),lr=.001,weight_decay=.0001)
    history=[];best=float('inf');epochs=1 if smoke else 12
    for epoch in range(1,epochs+1):
        total=0.;count=0
        for j in rng.permutation(len(files)):
            with np.load(files[j]) as z:
                feature=torch.from_numpy(z['features']).cuda();y=torch.from_numpy(z['gain']).cuda()
                level=torch.from_numpy(z['level']).cuda()
            target=normalized_target(y,level,norm)
            for idx in torch.randperm(len(y),device='cuda').split(4096):
                optimizer.zero_grad(set_to_none=True)
                loss=(model.split(feature[idx]).squeeze(-1)-target[idx]).square().mean()
                loss.backward();assert torch.nn.utils.clip_grad_norm_(model.split.parameters(),5,error_if_nonfinite=True)>0
                optimizer.step();total+=float(loss.detach())*len(idx);count+=len(idx)
        mse=total/count;history.append(dict(epoch=epoch,split_train_MSE=mse,labeled_nodes=count))
        ck=checkpoint(model,variant,seed,'B',norm=norm,epoch=epoch,split_train_MSE=mse)
        torch.save(ck,path);torch.save(ck,ROOT/'checkpoints'/f'{run}_B{suffix}_last.pt')
        if mse<best:
            best=mse;torch.save(ck,ROOT/'checkpoints'/f'{run}_B{suffix}_train_best.pt')
        if epoch in (1,epochs):print(json.dumps(dict(run=run,stage='B',epoch=epoch,MSE=mse)),flush=True)
    writecsv(ROOT/'tables'/f'{run}_B{suffix}_labels.csv',labels)
    writecsv(ROOT/'tables'/f'{run}_B{suffix}_history.csv',history)
    writejson(done,dict(passed=True,variant=variant,seed=seed,epochs=epochs,labeled_nodes=label_count,shards=len(files),
        normalization_train_only=True,current_A_sha256=sha(ROOT/'checkpoints'/f'{run}_A{suffix}.pt'),
        train_cases=train.n,seconds=time.perf_counter()-start,peak_GPU_bytes=torch.cuda.max_memory_allocated(),test_arrays_read=0))
    return model,ck

def train_c(variant,seed,geometry,train,val,bank,linear,planner,smoke=False):
    run=f'{variant}_s{seed}';suffix='_smoke' if smoke else ''
    done=ROOT/'reports'/f'{run}_C{suffix}_done.json'
    if done.exists():return
    model,metadata=train_b(variant,seed,geometry,train,bank,smoke);setup_seed(seed)
    norm=metadata['norm'];density=[p for name,p in model.named_parameters() if not name.startswith('split.')]
    optimizer=torch.optim.AdamW([dict(params=density,lr=.0001),dict(params=model.split.parameters(),lr=.0001)],weight_decay=.0001)
    rng=np.random.default_rng(seed+1100);order=rng.permutation(train.n)
    size=2 if smoke else 1400;history=[];details=[];steps=[];best=float('inf')
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    summary,rows=monitor(model,val,bank,planner,linear,norm)
    history.append(dict(block=0,train_density_loss=0.,train_physics_loss=0.,train_split_loss=0.,**summary))
    details.extend(dict(block=0,**r) for r in rows)
    for block,fraction in enumerate((0.,.25,.5,.75,1.)):
        flags=np.zeros(size,bool);flags[rng.permutation(size)[:round(size*fraction)]]=True;total=np.zeros(3)
        for within,(idx,own) in enumerate(zip(order[block*size:(block+1)*size],flags)):
            step=block*size+within;cap=CAPS[step%2];case=train.one(idx)
            if own:
                model.eval();tree,_,_=adaptive(model,case[0],planner,cap,'learned',norm)
                plan=TreePlan(tree,geometry);operator=original_leaf(linear,tree);counts=weights_for(operator)
            else:plan,operator,counts=bank[cap][step%6];tree=plan.tree
            model.train();optimizer.zero_grad(set_to_none=True)
            leaf,context,nodes=model.decode(case[0],plan,True)
            d,p=loss_terms(leaf,*case[1:],operator,counts)
            f,label,_,level=split_examples(model,context,nodes,plan,case[1],rng,48)
            assert not f.requires_grad and not label.requires_grad
            split=(model.split(f).squeeze(-1)-normalized_target(label,level,norm)).square().mean()
            loss=d+.00025*p+.05*split;assert torch.isfinite(loss)
            loss.backward();assert torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)>0
            optimizer.step();values=[float(v.detach()) for v in (d,p,split)];total+=values
            steps.append(dict(step=step,block=block+1,sample_id=train.rows[idx]['sample_id'],autonomous=bool(own),
                cap=cap,actual_leaf_cells=len(tree['ids']),active_splits=tree['active_count'],balance_splits=tree['balance_count'],
                density_loss=values[0],physics_loss=values[1],split_loss=values[2]))
            if (within+1)%350==0:
                print(json.dumps(dict(run=run,stage='C_progress',updates=step+1,planned=7000)),flush=True)
        summary,rows=monitor(model,val,bank,planner,linear,norm)
        row=dict(block=block+1,train_density_loss=total[0]/size,train_physics_loss=total[1]/size,train_split_loss=total[2]/size,**summary)
        history.append(row);details.extend(dict(block=block+1,**r) for r in rows)
        ck=checkpoint(model,variant,seed,'C',norm=norm,block=block+1,total_updates=(block+1)*size,monitor=summary)
        torch.save(ck,ROOT/'checkpoints'/f'{run}_C{suffix}_last.pt')
        if not smoke:torch.save(ck,ROOT/'checkpoints'/f'{run}_C_block{block+1}.pt')
        if summary['density_RelL2']<best:
            best=summary['density_RelL2'];torch.save(ck,ROOT/'checkpoints'/f'{run}_C{suffix}.pt')
        writecsv(ROOT/'tables'/f'{run}_C{suffix}_history.csv',history)
        writecsv(ROOT/'tables'/f'{run}_C{suffix}_monitor.csv',details)
        writecsv(ROOT/'tables'/f'{run}_C{suffix}_steps.csv',steps)
        print(json.dumps(dict(run=run,stage='C',**row)),flush=True)
    assert len(steps)==len({r['sample_id'] for r in steps})==5*size
    if not smoke:assert sum(r['autonomous'] for r in steps)==3500
    writejson(done,dict(passed=True,variant=variant,seed=seed,updates=len(steps),unique_training_models=len(steps),
        autonomous_updates=sum(r['autonomous'] for r in steps),seconds=time.perf_counter()-start,
        peak_GPU_bytes=torch.cuda.max_memory_allocated(),test_arrays_read=0))

def main(smoke=False):
    assert_frozen()
    assert json.loads((ROOT/'reports/correctness_gate.json').read_text(encoding='utf-8'))['passed']
    geometry,train,val,bank,linear=environment(small=smoke)
    with Planner() as planner:
        for seed in ((2026,) if smoke else SEEDS):
            for variant in (('FG1',) if smoke else VARIANTS):
                train_a(variant,seed,geometry,train,val,bank,smoke)
                train_c(variant,seed,geometry,train,val,bank,linear,planner,smoke)
    if smoke:writejson(ROOT/'reports/smoke_training.json',dict(passed=True,formal_training_weights_not_used=True,test_arrays_read=0))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true')
    main(parser.parse_args().smoke)
