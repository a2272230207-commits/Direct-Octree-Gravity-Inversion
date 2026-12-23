"""Development-only staged training with fixed-tree physical backpropagation."""
from common import ROOT,V1,V3,CAPS,RHO_SCALE,development_view,readcsv,writecsv,writejson,sha
from tree_data import Geometry,TreePlan,save_tree,load_tree
from joint_network import JointNet,adaptive
from planner import Planner
from physics import gravity_operator,original_leaf,weights_for,loss_terms,evaluate_leaf
from train_density import setup
import argparse,hashlib,json,time
import numpy as np
import torch

CONFIG=dict(seed=2026,stage_A_epochs=10,stage_A_batch=8,stage_A_lr=.001,stage_A_lr_min=.0001,
            stage_B_epochs=12,stage_B_batch=4096,stage_B_lr=.001,stage_C_epochs=2,
            stage_C_train_cases=240,stage_C_autonomous_fractions=[.5,1.],stage_C_lr=.0002,
            stage_C_split_lr=.0003,stage_C_split_loss_weight=.05,physics_weights=[.002,0.],
            cap_options=CAPS,weight_decay=.0001,gradient_clip=5,templates_per_cap=6,
            comparison_seed=2026,stage_A_checkpoint='best mean fixed-tree validation RelL2 on fixed 24 cases',
            stage_B_checkpoint='last epoch',stage_C_checkpoint='best mean autonomous validation RelL2 on fixed 24 cases')

def collect(view,ids):
    fields=('features','density_L6','observed_gz_mGal','sigma_mGal')
    shapes=((1,50,50),(262144,),(50,50),())
    buffers=[np.empty((len(ids),*shape),np.float32) for shape in shapes]
    for j,i in enumerate(ids):
        data=view[int(i)]
        for field,b in zip(fields,buffers):
            b[j]=data[field]
    return tuple(torch.as_tensor(b,device='cuda') for b in buffers)

def template_bank(planner,geometry,linear):
    bank={}
    for cap in CAPS:
        bank[cap]=[]
        for k in range(CONFIG['templates_per_cap']):
            path=ROOT/'cache'/f'teacher_{cap}_{k}.npz'
            if path.exists():
                tree=load_tree(path)
            else:
                tree=planner.plan(cap,'template',seed=9000+k,check=True)
                assert tree['max_face_level_difference']<=1
                save_tree(path,tree)
            plan=TreePlan(tree,geometry)
            op=original_leaf(linear,tree)
            bank[cap].append((plan,op,weights_for(op)))
    return bank

def save_model(path,model,**params):
    torch.save(dict(model=model.state_dict(),**params),path)

def load_model(path,geometry):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=JointNet(geometry).cuda()
    model.load_state_dict(ck['model'])
    return model,ck

@torch.no_grad()
def evaluate(model,val,bank,planner,linear,norm=None):
    model.eval()
    rows=[]
    for cap in CAPS:
        for i in range(len(val[0])):
            x,y,obs,sigma=(v[i:i+1] for v in val)
            if norm is None:
                plan,op,_=bank[cap][0]
                tree=plan.tree
                leaf=model.decode(x,plan)
            else:
                tree,leaf,_=adaptive(model,x,planner,cap,'learned',norm)
                op=original_leaf(linear,tree)
            metrics=evaluate_leaf(leaf,tree,y,obs,sigma,op,model.geometry.voxels)
            rows.append(dict(cap=cap,**metrics))
    keys=('density_RelL2','density_RMSE_g_cm3','gravity_WRMSE','leaf_mean_RMSE_g_cm3',
          'density_RMSE_0_150m','density_RMSE_150_300m','density_RMSE_300_500m')
    return {k:float(np.mean([r[k] for r in rows])) for k in keys},rows

def step_loss(leaf,case,op,counts,weight):
    density,gravity=loss_terms(leaf,*case[1:],op,counts,physics_gradient=bool(weight))
    return density,gravity,density+weight*gravity

def stage_a(model,train,val,bank,planner,linear,weight,tag):
    path=ROOT/'checkpoints'/f'{tag}_A_best.pt'
    optim=torch.optim.AdamW(model.parameters(),lr=CONFIG['stage_A_lr'],weight_decay=CONFIG['weight_decay'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,CONFIG['stage_A_epochs'],eta_min=CONFIG['stage_A_lr_min'])
    rng=np.random.default_rng(CONFIG['seed'])
    best=float('inf')
    rows=[]
    validation=[]
    for epoch in range(1,CONFIG['stage_A_epochs']+1):
        start=time.perf_counter()
        model.train()
        order=rng.permutation(len(train[0]))
        totals=torch.zeros(2,device='cuda')
        for step,off in enumerate(range(0,len(order),CONFIG['stage_A_batch'])):
            idx=order[off:off+CONFIG['stage_A_batch']]
            cap=CAPS[(step+epoch)%2]
            plan,op,count=bank[cap][(step//2+epoch)%CONFIG['templates_per_cap']]
            case=tuple(t[idx] for t in train)
            optim.zero_grad(set_to_none=True)
            leaf=model.decode(case[0],plan)
            d,g,loss=step_loss(leaf,case,op,count,weight)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            assert grad>0 and torch.isfinite(loss)
            optim.step()
            totals+=torch.stack([d,g]).detach()*len(idx)
        sched.step()
        scores,detail=evaluate(model,val,bank,planner,linear)
        validation.extend(dict(stage='A',variant=tag,epoch=epoch,case_order=j%len(val[0]),**r) for j,r in enumerate(detail))
        d,g=(totals/len(order)).tolist()
        row=dict(stage='A',variant=tag,epoch=epoch,train_density_loss=d,train_physics_loss=g,
                 train_split_loss=0.,autonomous_cases=0,teacher_cases=len(order),
                 time_s=time.perf_counter()-start,**scores)
        rows.append(row)
        print(json.dumps(row),flush=True)
        if scores['density_RelL2']<best:
            best=scores['density_RelL2']
            save_model(path,model,stage='A',epoch=epoch,physics_weight=weight,configuration=CONFIG,
                       validation_RelL2=best)
    model.load_state_dict(torch.load(path,weights_only=True)['model'])
    return rows,validation

def targets_at_levels(truth,geometry):
    target={6:truth}
    for l in (5,4,3):
        target[l]=target[l+1][:,geometry.children[l]].mean(-1)
    return target

@torch.no_grad()
def split_examples(model,context,nodes,plan,truth,rng,limit):
    target=targets_at_levels(truth,model.geometry)
    features,labels,structure,levels=[],[],[],[]
    for l in (3,4,5):
        ids=plan.ids[l]
        if not len(ids):
            continue
        pos=rng.choice(len(ids),size=min(limit,len(ids)),replace=False)
        parents=ids[pos]
        state,rho=nodes[l]
        state,rho=state.detach()[:,pos],rho.detach()[:,pos]
        child_ids=model.geometry.children[l][parents]
        _,child=model.spawn(context,l,parents,state,rho)
        child=child.reshape(len(truth),-1,8)
        observed=target[l+1][:,child_ids]
        actual=((observed-rho[...,None]).square()-(observed-child).square()).mean(-1)/RHO_SCALE**2
        gt_structure=observed.var(-1,correction=0)/RHO_SCALE**2
        features.append(model.split_features(state,rho,parents,l).reshape(-1,37))
        labels.append(actual.flatten())
        structure.append(gt_structure.flatten())
        levels.append(torch.full_like(actual.flatten(),l,dtype=torch.long))
    return tuple(torch.cat(items) for items in (features,labels,structure,levels))

def normalized_target(y,levels,norm):
    mean=y.new_tensor([norm[str(l)][0] for l in (3,4,5)])
    std=y.new_tensor([norm[str(l)][1] for l in (3,4,5)])
    return (y-mean[levels-3])/std[levels-3]

def stage_b(model,train,bank,weight,tag):
    model.eval()
    rng=np.random.default_rng(2026)
    blocks=[]
    order=rng.permutation(len(train[0]))
    with torch.no_grad():
        for step,idx in enumerate(np.array_split(order,250)):
            cap=CAPS[step%2]
            plan=bank[cap][(step//2)%CONFIG['templates_per_cap']][0]
            x,y,_,_=(t[idx] for t in train)
            _,context,nodes=model.decode(x,plan,True)
            blocks.append(split_examples(model,context,nodes,plan,y,rng,96))
    features,y,structure,levels=(torch.cat(xs) for xs in zip(*blocks))
    norm={}
    diagnostics=[]
    for l in (3,4,5):
        mask=levels==l
        a=y[mask].cpu().numpy()
        b=structure[mask].cpu().numpy()
        norm[str(l)]=[float(a.mean()),max(float(a.std()),1e-5)]
        diagnostics.append(dict(variant=tag,level=l,n=len(a),actual_mean=float(a.mean()),
            actual_std=float(a.std()),actual_negative_fraction=float(np.mean(a<0)),
            gt_structure_mean=float(b.mean()),actual_vs_GT_structure_pearson=float(np.corrcoef(a,b)[0,1])))
    target=normalized_target(y,levels,norm)
    optim=torch.optim.AdamW(model.split.parameters(),lr=CONFIG['stage_B_lr'],weight_decay=CONFIG['weight_decay'])
    rows=[]
    for epoch in range(1,CONFIG['stage_B_epochs']+1):
        start=time.perf_counter()
        total=torch.zeros((),device='cuda')
        for idx in torch.randperm(len(y),device='cuda').split(CONFIG['stage_B_batch']):
            optim.zero_grad(set_to_none=True)
            loss=(model.split(features[idx]).squeeze(-1)-target[idx]).square().mean()
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.split.parameters(),5,error_if_nonfinite=True)
            assert grad>0
            optim.step()
            total+=loss.detach()*len(idx)
        rows.append(dict(stage='B',variant=tag,epoch=epoch,split_train_MSE=float(total/len(y)),
                         labeled_nodes=len(y),time_s=time.perf_counter()-start))
        if epoch in (1,CONFIG['stage_B_epochs']):
            print(json.dumps(rows[-1]),flush=True)
    save_model(ROOT/'checkpoints'/f'{tag}_B.pt',model,stage='B',physics_weight=weight,norm=norm,
               configuration=CONFIG)
    return norm,rows,diagnostics

def curriculum_ids(view):
    rows=view.rows
    groups={}
    for i,r in enumerate(rows):
        groups.setdefault((r['depth_stratum'],r['volume_stratum']),[]).append(i)
    output=[]
    for group in groups.values():
        group.sort(key=lambda i:hashlib.sha256(f'joint-stageC-2026|{rows[i]["sample_id"]}'.encode()).digest())
        output.extend(group[:20])
    assert len(output)==CONFIG['stage_C_train_cases']
    return np.asarray(output)

def stage_c(model,train,val,bank,planner,linear,norm,weight,tag,ids):
    rng=np.random.default_rng(2026)
    split_params=list(model.split.parameters())
    density_params=[p for name,p in model.named_parameters() if not name.startswith('split.')]
    optim=torch.optim.AdamW([dict(params=density_params,lr=CONFIG['stage_C_lr']),
        dict(params=split_params,lr=CONFIG['stage_C_split_lr'])],weight_decay=CONFIG['weight_decay'])
    history,validation,per_case=[],[],[]
    start=time.perf_counter()
    scores,initial=evaluate(model,val,bank,planner,linear,norm)
    history.append(dict(stage='C',variant=tag,epoch=0,train_density_loss=0.,train_physics_loss=0.,
                        train_split_loss=0.,autonomous_cases=0,teacher_cases=0,time_s=time.perf_counter()-start,**scores))
    validation.extend(dict(stage='C',variant=tag,epoch=0,case_order=j%len(val[0]),**r) for j,r in enumerate(initial))
    best=float('inf')
    for epoch,fraction in enumerate(CONFIG['stage_C_autonomous_fractions'],1):
        start=time.perf_counter()
        order=rng.permutation(ids)
        total=np.zeros(3)
        self_count=int(len(order)*fraction)
        for step,i in enumerate(order):
            cap=CAPS[(step+epoch)%2]
            case=tuple(t[i:i+1] for t in train)
            autonomous=step<self_count
            if autonomous:
                model.eval()
                tree,_,_=adaptive(model,case[0],planner,cap,'learned',norm)
                plan=TreePlan(tree,model.geometry)
                op=original_leaf(linear,tree)
                counts=weights_for(op)
            else:
                plan,op,counts=bank[cap][step%CONFIG['templates_per_cap']]
                tree=plan.tree
            model.train()
            optim.zero_grad(set_to_none=True)
            leaf,context,nodes=model.decode(case[0],plan,True)
            d,g,loss=step_loss(leaf,case,op,counts,weight)
            features,labels,_,lv=split_examples(model,context,nodes,plan,case[1],rng,48)
            split=(model.split(features).squeeze(-1)-normalized_target(labels,lv,norm)).square().mean()
            assert not features.requires_grad and not labels.requires_grad
            objective=loss+CONFIG['stage_C_split_loss_weight']*split
            objective.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            assert grad>0 and torch.isfinite(objective)
            optim.step()
            values=torch.stack([d,g,split]).detach().cpu().numpy()
            total+=values
            per_case.append(dict(variant=tag,epoch=epoch,train_index=int(i),cap=cap,autonomous=autonomous,
                leaf_cells=len(tree['ids']),active_splits=tree['active_count'],automatic_splits=tree['balance_count'],
                train_density_loss=float(values[0]),train_physics_loss=float(values[1]),train_split_loss=float(values[2])))
            if (step+1)%60==0:
                print(f'{tag} Stage C epoch {epoch}: {step+1}/{len(order)}',flush=True)
        scores,detail=evaluate(model,val,bank,planner,linear,norm)
        validation.extend(dict(stage='C',variant=tag,epoch=epoch,case_order=j%len(val[0]),**r) for j,r in enumerate(detail))
        d,g,s=total/len(order)
        row=dict(stage='C',variant=tag,epoch=epoch,train_density_loss=float(d),train_physics_loss=float(g),
                 train_split_loss=float(s),autonomous_cases=self_count,teacher_cases=len(order)-self_count,
                 time_s=time.perf_counter()-start,**scores)
        history.append(row)
        print(json.dumps(row),flush=True)
        params=dict(stage='C',epoch=epoch,physics_weight=weight,norm=norm,configuration=CONFIG,
                    validation_RelL2=scores['density_RelL2'])
        save_model(ROOT/'checkpoints'/f'{tag}_C{epoch}.pt',model,**params)
        if scores['density_RelL2']<best:
            best=scores['density_RelL2']
            save_model(ROOT/'checkpoints'/f'{tag}_best.pt',model,**params)
    return history,validation,per_case

def main(tag):
    assert json.loads((ROOT/'reports/correctness_gates.json').read_text(encoding='utf-8'))['passed']
    setup()
    weight=.002 if tag=='physics' else 0.
    writejson(ROOT/'protocol/training_configuration.json',CONFIG)
    train_view=development_view('train')
    val_view=development_view('validation')
    assert len(train_view)==2000 and len(val_view)==1000
    assert not ({r['group_id'] for r in train_view.rows}&{r['group_id'] for r in val_view.rows})
    held=readcsv(V1/'protocol/policy_validation24.csv')
    lookup={r['sample_id']:i for i,r in enumerate(val_view.rows)}
    validation_ids=[lookup[r['sample_id']] for r in held]
    writecsv(ROOT/'protocol/monitor_validation24.csv',held)
    ids=curriculum_ids(train_view)
    writecsv(ROOT/'protocol/stageC_train240.csv',[dict(train_index=int(i),sample_id=train_view.rows[i]['sample_id'],
             group_id=train_view.rows[i]['group_id'],depth_stratum=train_view.rows[i]['depth_stratum'],
             volume_stratum=train_view.rows[i]['volume_stratum']) for i in ids])
    print(f'{tag}: loading development train and monitor validation',flush=True)
    train=collect(train_view,np.arange(2000))
    val=collect(val_view,validation_ids)
    geometry=Geometry()
    linear=gravity_operator()
    model=JointNet(geometry).cuda()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    with Planner() as planner:
        bank=template_bank(planner,geometry,linear)
        a,va=stage_a(model,train,val,bank,planner,linear,weight,tag)
        writecsv(ROOT/'tables'/f'{tag}_stage_A.csv',a)
        norm,b,labels=stage_b(model,train,bank,weight,tag)
        writecsv(ROOT/'tables'/f'{tag}_stage_B.csv',b)
        writecsv(ROOT/'tables'/f'{tag}_split_label_diagnostics.csv',labels)
        c,vc,steps=stage_c(model,train,val,bank,planner,linear,norm,weight,tag,ids)
    writecsv(ROOT/'tables'/f'{tag}_stage_C.csv',c)
    writecsv(ROOT/'tables'/f'{tag}_monitor_per_case.csv',va+vc)
    writecsv(ROOT/'tables'/f'{tag}_stage_C_updates.csv',steps)
    ck=torch.load(ROOT/'checkpoints'/f'{tag}_best.pt',map_location='cpu',weights_only=True)
    writejson(ROOT/'reports'/f'{tag}_training_audit.json',dict(passed=True,variant=tag,physics_weight=weight,
        params=sum(p.numel() for p in model.parameters()),stage_A_cases=2000,stage_B_cases=2000,
        stage_C_distinct_cases=len(ids),stage_C_autonomous_updates=sum(r['autonomous'] for r in steps),
        stage_C_teacher_updates=sum(not r['autonomous'] for r in steps),best_stage_C_epoch=ck['epoch'],
        best_validation_RelL2=ck['validation_RelL2'],peak_GPU_bytes=torch.cuda.max_memory_allocated(),
        reserved_GPU_bytes=torch.cuda.max_memory_reserved(),training_s=time.perf_counter()-start,
        checkpoint_sha256=sha(ROOT/'checkpoints'/f'{tag}_best.pt'),test_arrays_read=0))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('variant',choices=('physics','density_only'))
    main(parser.parse_args().variant)
