"""Same initialization, topologies and optimization schedule for fixed-tree controls."""
from common import ROOT,V10,V1,V3,CAPS,RHO_SCALE,VOLUME,development_view,readcsv,writecsv,writejson
from density_model import DensityNet11,consistency_loss,load_model
from tree_data import Geometry,TreePlan,load_tree
from train_joint import collect,targets_at_levels
from physics import gravity_operator,original_leaf,weights_for,loss_terms,evaluate_leaf,leaf_means
from train_density import setup
import argparse,json,random,time
import numpy as np
import torch

SEEDS=(2026,2027,2028)
EPOCHS=10
CONSISTENCY_WEIGHT=.1

def setup_seed(seed):
    setup()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def data_and_bank():
    geometry=Geometry()
    train_view=development_view('train')
    validation_view=development_view('validation')
    assert len(train_view)==2000 and len(validation_view)==1000
    cohort=readcsv(V10/'protocol/monitor_validation24.csv')
    positions={r['sample_id']:i for i,r in enumerate(validation_view.rows)}
    train=collect(train_view,np.arange(len(train_view)))
    val=collect(validation_view,[positions[r['sample_id']] for r in cohort])
    linear=gravity_operator()
    bank={}
    for cap in CAPS:
        bank[cap]=[]
        for k in range(6):
            tree=load_tree(V10/'cache'/f'teacher_{cap}_{k}.npz')
            plan=TreePlan(tree,geometry)
            operator=original_leaf(linear,tree)
            bank[cap].append((plan,operator,weights_for(operator)))
    return geometry,train,val,bank,linear

def lambda_at(weight,schedule,epoch):
    return weight if schedule=='fixed' else weight*min(1.,max(0.,(epoch-5)/5))

@torch.no_grad()
def monitor(model,val,bank,weight,mode):
    rows=[]
    model.eval()
    for cap in CAPS:
        plan,operator,counts=bank[cap][0]
        for i in range(len(val[0])):
            case=tuple(t[i:i+1] for t in val)
            leaf,_,nodes=model.decode(case[0],plan,True)
            metrics=evaluate_leaf(leaf,plan.tree,*case[1:],operator,model.geometry.voxels)
            mass=(leaf*counts/counts.sum()).sum()
            true=case[1].mean()
            metrics.update(cap=cap,validation_order=i,relative_mass_error=float((mass-true)/true),
                mass_absolute_relative_error=float(abs((mass-true)/true)),
                consistency_loss=float(consistency_loss(nodes,plan)))
            rows.append(metrics)
    summary={key:float(np.mean([r[key] for r in rows])) for key in rows[0] if key not in ('cap','validation_order')}
    return summary,rows

def gradient_probe(model,case,plan,operator,counts,weight,run,epoch):
    model.eval()
    leaf=model.decode(case[0],plan)
    density,physics=loss_terms(leaf,*case[1:],operator,counts,physics_gradient=True)
    named=[(n,p) for n,p in model.named_parameters() if not n.startswith('split.')]
    params=[p for _,p in named]
    g_density=torch.autograd.grad(density,params,retain_graph=True,allow_unused=True)
    g_physics=torch.autograd.grad(physics,params,allow_unused=True)
    rows=[]
    for group,prefix in [('all',''),('encoder','encoder'),('node','node'),('density','density'),('coarse','roots')]:
        square_d=square_p=dot=0.
        for (name,_),gd,gp in zip(named,g_density,g_physics):
            if not name.startswith(prefix) or gd is None or gp is None:
                continue
            square_d+=float(gd.double().square().sum())
            square_p+=float(gp.double().square().sum())
            dot+=float((gd.double()*gp.double()).sum())
        norm_d,norm_p=square_d**.5,square_p**.5
        rows.append(dict(run=run,epoch=epoch,parameter_group=group,density_gradient_norm=norm_d,
            physical_gradient_norm=norm_p,cosine=dot/max(norm_d*norm_p,1e-30),
            lambda_value=weight,weighted_physics_to_density_norm_ratio=weight*norm_p/max(norm_d,1e-30),
            density_loss=float(density.detach()),physics_loss=float(physics.detach())))
    return rows

def train_one(run,parameterization,weight,seed,geometry,train,val,bank,schedule='fixed'):
    checkpoint_path=ROOT/'checkpoints'/f'{run}.pt'
    if checkpoint_path.exists() and (ROOT/'reports'/f'{run}_done.json').exists():
        print(f'Reusing completed {run}',flush=True)
        return
    setup_seed(seed)
    model=DensityNet11(geometry,parameterization).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,EPOCHS,eta_min=.0001)
    rng=np.random.default_rng(seed)
    best=float('inf')
    gradients,history,details=[],[],[]
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for epoch in range(1,EPOCHS+1):
        current_weight=lambda_at(weight,schedule,epoch)
        if epoch in (1,3,5,10):
            idx=np.arange(8)
            probe_case=tuple(t[idx] for t in train)
            plan,operator,counts=bank[4096][0]
            gradients.extend(gradient_probe(model,probe_case,plan,operator,counts,current_weight,run,epoch-1))
        model.train()
        order=rng.permutation(len(train[0]))
        totals=torch.zeros(3,device='cuda')
        for step,offset in enumerate(range(0,len(order),8)):
            idx=order[offset:offset+8]
            cap=CAPS[(step+epoch)%2]
            plan,operator,counts=bank[cap][(step//2+epoch)%6]
            case=tuple(t[idx] for t in train)
            optimizer.zero_grad(set_to_none=True)
            leaf,_,nodes=model.decode(case[0],plan,True)
            density,physics=loss_terms(leaf,*case[1:],operator,counts,physics_gradient=bool(current_weight))
            consistency=consistency_loss(nodes,plan)
            penalty=CONSISTENCY_WEIGHT*consistency if parameterization=='C2' else consistency*0.
            loss=density+current_weight*physics+penalty
            assert torch.isfinite(loss)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            assert grad>0
            optimizer.step()
            totals+=torch.stack([density,physics,consistency]).detach()*len(idx)
        scheduler.step()
        scores,rows=monitor(model,val,bank,current_weight,parameterization)
        details.extend(dict(run=run,epoch=epoch,**r) for r in rows)
        d,p,c=(totals/len(order)).tolist()
        history.append(dict(run=run,seed=seed,parameterization=parameterization,lambda_target=weight,
            lambda_actual=current_weight,schedule=schedule,epoch=epoch,train_density_loss=d,
            train_physics_loss=p,train_consistency_loss=c,**scores))
        if scores['density_RelL2']<best:
            best=scores['density_RelL2']
            torch.save(dict(model=model.state_dict(),parameterization=parameterization,seed=seed,
                physics_weight=weight,physics_schedule=schedule,epoch=epoch,run=run,
                consistency_weight=CONSISTENCY_WEIGHT if parameterization=='C2' else 0.,
                monitor_RelL2=best,monitor_WRMSE=scores['gravity_WRMSE'],
                monitor_mass_relative_error=scores['mass_absolute_relative_error']),checkpoint_path)
        if epoch in (1,5,10):
            print(json.dumps(dict(run=run,epoch=epoch,RelL2=scores['density_RelL2'],
                WRMSE=scores['gravity_WRMSE'],mass_abs_rel=scores['mass_absolute_relative_error'])),flush=True)
    writecsv(ROOT/'tables'/f'{run}_history.csv',history)
    writecsv(ROOT/'tables'/f'{run}_monitor.csv',details)
    writecsv(ROOT/'tables'/f'{run}_gradient.csv',gradients)
    model,ck=load_model(checkpoint_path,geometry)
    with torch.no_grad():
        a=model.decode(val[0][:1],bank[4096][0][0])
        second,_=load_model(checkpoint_path,geometry)
        b=second.eval().decode(val[0][:1],bank[4096][0][0])
        assert torch.equal(a,b)
    writejson(ROOT/'reports'/f'{run}_done.json',dict(passed=True,run=run,parameterization=parameterization,
        seed=seed,lambda_value=weight,schedule=schedule,epochs=EPOCHS,optimizer_steps=250*EPOCHS,
        train_cases=2000,parameters=sum(p.numel() for p in model.parameters()),
        checkpoint_epoch=ck['epoch'],monitor_RelL2=ck['monitor_RelL2'],monitor_WRMSE=ck['monitor_WRMSE'],
        monitor_mass_relative_error=ck['monitor_mass_relative_error'],
        training_seconds=time.perf_counter()-start,peak_GPU_bytes=torch.cuda.max_memory_allocated(),
        finite_gradients=True,reload_exact=True,test_arrays_read=0))

def select_mass():
    candidates=[json.loads((ROOT/'reports'/f'{mode}_P0_s2026_done.json').read_text(encoding='utf-8')) for mode in ('C0','C1','C2')]
    baseline=candidates[0]['monitor_mass_relative_error']
    feasible=[r for r in candidates if r['monitor_mass_relative_error']<=1.10*baseline]
    best=min(feasible,key=lambda r:r['monitor_RelL2'])
    result=dict(selected=best['parameterization'],candidates=candidates,
        rule='minimum 24-case fixed-tree RelL2 subject to mean absolute total-mass relative error <= 1.10 * strict baseline',
        validation_cases=24)
    writejson(ROOT/'protocol/mass_selection.json',result)
    return best['parameterization']

def select_weight(mode):
    runs=[f'{mode}_P{i}_s2026' for i in range(5)]
    candidates=[json.loads((ROOT/'reports'/f'{r}_done.json').read_text(encoding='utf-8')) for r in runs]
    reference=candidates[0]
    feasible=[r for r in candidates if r['monitor_RelL2']<=reference['monitor_RelL2']*1.01
        and r['monitor_mass_relative_error']<=reference['monitor_mass_relative_error']*1.10]
    best=min(feasible,key=lambda r:r['monitor_WRMSE'])
    result=dict(selected_run=best['run'],parameterization=mode,lambda_value=best['lambda_value'],
        rule='minimum WRMSE among fixed presets within 1% relative RelL2 and 10% relative mass-error increase of P0',
        candidates=candidates)
    writejson(ROOT/'protocol/weight_selection.json',result)
    return result

def main(task):
    assert json.loads((ROOT/'reports/diagnosis_gate.json').read_text())['passed']
    geometry,train,val,bank,_=data_and_bank()
    if task=='mass':
        for mode in ('C0','C1','C2'):
            train_one(f'{mode}_P0_s2026',mode,0.,2026,geometry,train,val,bank)
        mode=select_mass()
        print(f'Selected mass parameterization {mode}',flush=True)
    elif task=='weights':
        mode=json.loads((ROOT/'protocol/mass_selection.json').read_text())['selected']
        for i,weight in enumerate((0.,.00025,.0005,.001,.002)):
            train_one(f'{mode}_P{i}_s2026',mode,weight,2026,geometry,train,val,bank)
        select_weight(mode)
    else:
        chosen=json.loads((ROOT/'protocol/weight_selection.json').read_text())
        mode,weight=chosen['parameterization'],chosen['lambda_value']
        preset=(0.,.00025,.0005,.001,.002).index(weight)
        for seed in SEEDS:
            cases={(mode,preset,weight),('C0',4,.002)}
            for m,pi,pw in sorted(cases):
                train_one(f'{m}_P{pi}_s{seed}',m,pw,seed,geometry,train,val,bank)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=('mass','weights','repeat'))
    main(parser.parse_args().task)
