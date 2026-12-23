"""Small development-only density experiment using the original physics module."""
from common import ROOT,SUBSET,FULL,PHYSICS,MODULES,development_view,external,protected_snapshot,sha,readcsv,writecsv,writejson
import random,time,json,os
import numpy as np
import torch
from torch.utils.data import DataLoader
from networks import DensityNet

CONFIG={'seed':2026,'profile':'development2k','input':'gz','train_models':2000,'validation_models':1000,
    'test_enabled':False,'epochs':12,'batch_size':16,'workers':2,'learning_rate':.001,'min_learning_rate':.0001,
    'weight_decay':.0001,'density_scale_g_cm3':.1,'physics_loss_weight':.002,'gradient_clip_norm':5.,
    'checkpoint_selection':'minimum validation mean per-case density RelL2','precision':'float32; TF32 disabled',
    'density_output':'nonnegative softplus in g/cm3','no_SimPEG_correction':True,'no_GNN':True}

def setup():
    random.seed(CONFIG['seed']);np.random.seed(CONFIG['seed']);torch.manual_seed(CONFIG['seed'])
    torch.cuda.manual_seed_all(CONFIG['seed']);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def gravity_operator():
    protocol=json.loads((FULL/'protocol/dataset_protocol.json').read_text(encoding='utf-8'))
    path=PHYSICS/'cache/G_L6.npy';assert sha(path)==protocol['operators']['L6']['sha256']
    original=external(MODULES/'torch_gravity.py','verified_linear_gravity')
    return original.LinearGravity(torch.from_numpy(np.load(path)).cuda())

def gather_indices(geometry):
    v=geometry['voxel_L6'];return torch.from_numpy(v[:,0]*4096+v[:,1]*64+v[:,2]).cuda()

def metric_rows(pred,target,gpred,obs,sigma):
    p=pred.flatten(1);t=target.flatten(1);e=p-t
    mse=e.square().mean(1);pc=p-p.mean(1,keepdim=True);tc=t-t.mean(1,keepdim=True)
    corr=(pc*tc).sum(1)/(pc.square().sum(1)*tc.square().sum(1)).sqrt().clamp_min(1e-20)
    values={'density_RelL2':e.square().sum(1).sqrt()/t.square().sum(1).sqrt().clamp_min(1e-20),
        'density_RMSE_g_cm3':mse.sqrt(),'density_correlation':corr,
        'gravity_RelL2':(gpred-obs).square().sum(1).sqrt()/obs.square().sum(1).sqrt(),
        'gravity_RMSE_mGal':(gpred-obs).square().mean(1).sqrt(),
        'gravity_WRMSE':((gpred-obs)/sigma[:,None]).square().mean(1).sqrt()}
    z=(torch.arange(64,device=pred.device)+.5)*500/64
    for a,b in ((0,150),(150,300),(300,500)):
        mask=(z>=a)&(z<b);values[f'density_RMSE_{a}_{b}m']=(pred[:,mask]-target[:,mask]).square().flatten(1).mean(1).sqrt()
    return {k:v.cpu().numpy() for k,v in values.items()}

def evaluate(net,loader,op,order,split,freeze=False,model_sha=None):
    net.eval();rows=[];start=time.perf_counter();inference_seconds=0.;forward_seconds=0.
    if freeze:(ROOT/'frozen_predictions'/split).mkdir(exist_ok=True)
    with torch.no_grad():
        for batch in loader:
            x=batch['features'].cuda(non_blocking=True);target=batch['density_dzyx'].cuda(non_blocking=True)
            obs=batch['observed_gz_mGal'].cuda(non_blocking=True).flatten(1);sigma=batch['sigma_mGal'].float().cuda()
            torch.cuda.synchronize();tt=time.perf_counter();pred=net(x);torch.cuda.synchronize();inference_seconds+=time.perf_counter()-tt
            m=pred.flatten(1)[:,order]
            tt=time.perf_counter();gp=op(m);torch.cuda.synchronize();forward_seconds+=time.perf_counter()-tt
            metrics=metric_rows(pred,target,gp,obs,sigma)
            for i,sid in enumerate(batch['sample_id'].tolist()):
                row=dict(sample_id=sid,split=split,actual_leaf_cells=262144,
                    **{k:float(v[i]) for k,v in metrics.items()})
                rows.append(row)
                if freeze:
                    p=ROOT/'frozen_predictions'/split/f'pred_ID{sid:05d}.npz'
                    np.savez_compressed(p,sample_id=sid,density_pred_L6=m[i].cpu().numpy(),
                        checkpoint_sha256=np.array(model_sha),normalizer_sha256=np.array(sha(SUBSET/'configs/normalization_train2000_only.json')))
    means={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ('sample_id','split','actual_leaf_cells')}
    return rows,dict(**means,wall_seconds=time.perf_counter()-start,network_seconds=inference_seconds,physics_seconds=forward_seconds)

def integration_checks(net,view,op,order):
    c=view[0];cube=torch.tensor(c['density_dzyx'],device='cuda',dtype=torch.float64,requires_grad=True)
    ref=np.load(PHYSICS/'cache/G_L6_check64.npy');old=external(MODULES/'torch_gravity.py','checked_original_operator')
    small=old.LinearGravity(torch.from_numpy(ref).cuda());m=cube.flatten()[order]
    observed=small(m).detach()+torch.linspace(-.5,.5,36,device='cuda')*c['sigma_mGal']
    loss=small.data_loss(m,observed,c['sigma_mGal']);gradient=torch.autograd.grad(loss,cube)[0]
    residual=(ref@c['density_L6'].astype(float)-observed.cpu().numpy())/c['sigma_mGal']**2
    expected_tree=ref.T@residual/36;expected=np.empty(262144);expected[order.cpu().numpy()]=expected_tree
    relative=float(np.linalg.norm(gradient.cpu().numpy().ravel()-expected)/np.linalg.norm(expected));assert relative<1e-8
    gt=torch.from_numpy(c['density_L6']).cuda()
    with np.load(view.root/view.rows[0]['path']) as z:clean=z['clean_gz_mGal']
    actual=op(gt).detach().cpu().numpy().reshape(50,50)
    err=float(np.max(abs(actual-clean)));assert err<1e-5 and actual.max()<0
    x=torch.from_numpy(c['features'][None]).cuda();pred=net(x);gp=op(pred.flatten(1)[:,order])
    obs=torch.from_numpy(c['observed_gz_mGal'].reshape(1,-1)).cuda()
    physics=(.5*((gp-obs)/c['sigma_mGal']).square().mean())
    net_gradient=torch.autograd.grad(physics,net.output.weight)[0];gn=float(net_gradient.norm())
    assert torch.isfinite(net_gradient).all() and gn>0
    result={'passed':True,'original_LinearGravity_reused':True,'voxel_to_tree_bijection':len(np.unique(order.cpu()))==262144,
        'physical_gradient_through_permutation_relative_error':relative,
        'original_forward_replay_max_abs_mGal':err,'upward_gz_sign_correct':True,
        'physics_gradient_to_network_output_weight_norm':gn,'density_unit':'g/cm3','gravity_unit':'mGal',
        'normalization_inverse_not_used_in_physical_loss':True,'test_cases_opened':0}
    writejson(ROOT/'reports/integration_checks.json',result);return result

def main():
    setup();assert torch.cuda.is_available();snapshot=protected_snapshot()
    train=development_view('train');validation=development_view('validation')
    assert len(train)==2000 and len(validation)==1000 and train.normalization['training_models']==2000
    assert train.normalization==validation.normalization
    assert not ({r['group_id'] for r in train.rows}&{r['group_id'] for r in validation.rows})
    protocol=dict(CONFIG,protected_source_hashes=snapshot,
        original_module_hashes={n:sha(MODULES/n) for n in ('torch_gravity.py','balanced_budget.py')},
        native_depth_layers=20,independent_64_layer_truth=False,density_nonnegative_only=True,
        stage2_budgets=[2048,4096],strategy_validation_models=24,nominal_split_children=8,
        strategy_protocol='frozen common density; same BalancedBudget.run_batched(batch_size=32); strict cap, spend feasible budget')
    writejson(ROOT/'protocol/experiment.json',protocol)
    dlargs=dict(batch_size=CONFIG['batch_size'],num_workers=CONFIG['workers'],pin_memory=True,persistent_workers=True)
    generator=torch.Generator().manual_seed(CONFIG['seed'])
    trainloader=DataLoader(train,shuffle=True,generator=generator,**dlargs)
    validloader=DataLoader(validation,shuffle=False,**dlargs)
    net=DensityNet().cuda();params=sum(p.numel() for p in net.parameters());op=gravity_operator();order=gather_indices(train.geometry)
    integration_checks(net,train,op,order)
    optimizer=torch.optim.AdamW(net.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,CONFIG['epochs'],eta_min=CONFIG['min_learning_rate'])
    torch.cuda.reset_peak_memory_stats();history=[];t0=time.perf_counter();best=float('inf')
    _,initial=evaluate(net,validloader,op,order,'validation');writejson(ROOT/'reports/untrained_validation.json',initial)
    print(json.dumps({'event':'untrained_validation','parameters':params,**initial}),flush=True)
    for epoch in range(1,CONFIG['epochs']+1):
        net.train();epoch_start=time.perf_counter();total=0.;rho_sum=0.;physical_sum=0.;count=0;maxgn=0.
        for batch in trainloader:
            x=batch['features'].cuda(non_blocking=True);target=batch['density_dzyx'].cuda(non_blocking=True)
            obs=batch['observed_gz_mGal'].cuda(non_blocking=True).flatten(1);sigma=batch['sigma_mGal'].float().cuda()
            optimizer.zero_grad(set_to_none=True);pred=net(x)
            lrho=((pred-target)/CONFIG['density_scale_g_cm3']).square().mean()
            lphysics=op.data_loss(pred.flatten(1)[:,order],obs,sigma[:,None])
            loss=lrho+CONFIG['physics_loss_weight']*lphysics
            assert torch.isfinite(loss);loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(net.parameters(),CONFIG['gradient_clip_norm'],error_if_nonfinite=True)
            maxgn=max(maxgn,float(gn));optimizer.step()
            b=len(x);total+=float(loss.detach())*b;rho_sum+=float(lrho.detach())*b;physical_sum+=float(lphysics.detach())*b;count+=b
        _,val=evaluate(net,validloader,op,order,'validation')
        row=dict(epoch=epoch,train_models=count,train_loss=total/count,train_density_loss=rho_sum/count,
            train_physics_half_WRMSE_squared=physical_sum/count,learning_rate=optimizer.param_groups[0]['lr'],
            max_gradient_norm_before_clip=maxgn,epoch_wall_seconds=time.perf_counter()-epoch_start,**{f'validation_{k}':v for k,v in val.items()})
        history.append(row);writecsv(ROOT/'tables/density_training_history.csv',history)
        checkpoint={'epoch':epoch,'model':net.state_dict(),'optimizer':optimizer.state_dict(),'config':CONFIG,
            'network_parameters':params,'validation':val,'input_normalizer_sha256':sha(SUBSET/'configs/normalization_train2000_only.json'),
            'train_manifest_sha256':sha(SUBSET/'manifests/train_2000.csv'),
            'validation_manifest_sha256':sha(SUBSET/'manifests/validation_1000.csv'),'torch_rng_state':torch.get_rng_state()}
        torch.save(checkpoint,ROOT/'checkpoints/density_last.pt')
        if val['density_RelL2']<best:
            best=val['density_RelL2'];torch.save(checkpoint,ROOT/'checkpoints/density_best.pt')
        scheduler.step()
        print(json.dumps({'event':'density_epoch','epoch':epoch,'train_loss':row['train_loss'],
            'validation_RelL2':val['density_RelL2'],'validation_RMSE':val['density_RMSE_g_cm3'],
            'validation_correlation':val['density_correlation'],'validation_gravity_WRMSE':val['gravity_WRMSE'],
            'epoch_seconds':row['epoch_wall_seconds']}),flush=True)
    train_seconds=time.perf_counter()-t0
    saved=torch.load(ROOT/'checkpoints/density_best.pt',map_location='cuda',weights_only=False);net.load_state_dict(saved['model']);net.eval()
    c=validation[0];x=torch.from_numpy(c['features'][None]).cuda()
    with torch.no_grad():before=net(x).cpu().numpy()
    reload_net=DensityNet().cuda();reload_net.load_state_dict(saved['model']);reload_net.eval()
    with torch.no_grad():after=reload_net(x).cpu().numpy()
    reload_error=float(np.max(abs(before-after)));assert reload_error==0;del reload_net
    model_sha=sha(ROOT/'checkpoints/density_best.pt');frozen_rows=[];timing={}
    for split,view in [('train',train),('validation',validation)]:
        loader=DataLoader(view,batch_size=16,shuffle=False,num_workers=0)
        rr,mm=evaluate(net,loader,op,order,split,freeze=True,model_sha=model_sha);frozen_rows+=rr;timing[split]=mm
        print(json.dumps({'event':'predictions_frozen','split':split,'models':len(rr),'metrics':mm}),flush=True)
    writecsv(ROOT/'tables/frozen_density_metrics.csv',frozen_rows)
    # Cohort selection uses existing native strata and a fixed hash, not outcomes.
    original={r['sample_id']:r for r in readcsv(SUBSET/'manifests/validation_1000.csv')}
    cohort=[];seen=set()
    for d in range(3):
        for v in range(4):
            rr=[r for r in original.values() if int(r['depth_stratum'])==d and int(r['volume_stratum'])==v]
            rr.sort(key=lambda r:__import__('hashlib').sha256(f'stage7-policy-2026|{r["sample_id"]}'.encode()).hexdigest())
            selected=[]
            for r in rr:
                if r['group_id'] not in seen:selected.append(r);seen.add(r['group_id'])
                if len(selected)==2:break
            assert len(selected)==2;cohort+=selected
    writecsv(ROOT/'protocol/policy_validation24.csv',cohort)
    assert protected_snapshot()==snapshot
    writejson(ROOT/'reports/density_training_complete.json',{'best_epoch':saved['epoch'],'network_parameters':params,
        'training_seconds_including_epoch_validation':train_seconds,'validation_metrics':timing['validation'],
        'train_metrics':timing['train'],'checkpoint_reload_max_abs_error':reload_error,'checkpoint_sha256':model_sha,
        'peak_GPU_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,'GPU':torch.cuda.get_device_name(),
        'all_gradients_finite':True,'original_sources_unchanged':True,'test_NPZ_opened':0,'seed':2026})
    print(json.dumps({'event':'density_complete','best_epoch':saved['epoch'],'training_seconds':train_seconds}),flush=True)

if __name__=='__main__':main()
