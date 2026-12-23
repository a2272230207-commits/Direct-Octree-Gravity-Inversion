"""Matched-capacity local-label ablation, selected at the B1-selected epoch."""
from commonB import *
from trainB import gather,normalization,batch,checkpoint
from networkB import ClosureHead
import torch,time

def main():
    cfg=protocol();old.verify_hashes(cfg['protected_sources'])
    for seed in SEEDS:
        path=ROOT/'checkpoints'/f'local_matched_s{seed}_selected.pt'
        if path.exists():continue
        fit=gather(seed,'head_fit','full')
        # Read the active slot and local target from the exact same source action files.
        local=[];slots=[]
        for row in chosen('head_fit'):
            with np.load(action_path(seed,int(row['sample_id']))) as z:
                local.append(z['local_target']);slots.append(z['active_slot'])
        targets=np.concatenate(local).astype(np.float32);positions=np.concatenate(slots)
        assert len(targets)==len(fit['target'])
        mean,std,_=normalization(fit)
        scale=max(float(np.median(abs(targets))),1e-9)
        np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        head=ClosureHead(mean,std,scale).cuda()
        optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,16,eta_min=.0001)
        chosen_main=torch.load(ROOT/'checkpoints'/f'closure_full_s{seed}_selected.pt',map_location='cpu',weights_only=False)
        selected_epoch=chosen_main['epoch'];history=[]
        for epoch in range(1,17):
            start=time.perf_counter();losses=[]
            for idx in np.array_split(np.random.default_rng(seed+epoch*100).permutation(len(targets)),
                                      int(np.ceil(len(targets)/2048))):
                feature=np.array(fit['features'][idx,np.asarray(positions[idx])],copy=True)
                weight=np.array(fit['weights'][idx,np.asarray(positions[idx])],copy=True)
                x=torch.from_numpy(feature).cuda();w=torch.from_numpy(weight).cuda()
                y=torch.from_numpy(targets[idx]).cuda()
                optimizer.zero_grad(set_to_none=True)
                pred=head(x)*w
                loss=torch.nn.functional.smooth_l1_loss(torch.asinh(pred/head.target_scale),torch.asinh(y/head.target_scale),beta=.5)
                loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5,error_if_nonfinite=True)
                optimizer.step();losses.append(float(loss.detach()))
            scheduler.step()
            history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),seconds=time.perf_counter()-start))
            if epoch==selected_epoch:
                checkpoint(path,head,seed,epoch,mean,std,scale,{},'local_matched')
        writecsv(ROOT/'tables'/f'local_matched_training_s{seed}.csv',history)
        old.verify_hashes(cfg['protected_sources'])
    writejson(ROOT/'protocol/local_training_complete.json',dict(passed=True,seeds=SEEDS,
        same_architecture=True,same_sources=True,same_selected_epochs_as_B1=True,test_arrays_read=0))

if __name__=='__main__':main()
