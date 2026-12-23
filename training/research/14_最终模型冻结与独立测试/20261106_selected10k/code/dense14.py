"""Matched-size training with the unchanged Stage07 dense architecture."""
from inference14 import *
from data13 import HostData
from physics import gravity_operator

def atomic_torch(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value,temporary)
    temporary.replace(path)


@torch.no_grad()
def monitor(model, validation, order):
    model.eval()
    output = []
    for i in range(0,validation.n,8):
        x,t,_,_ = validation.batch(slice(i,i+8))
        y = model(x).flatten(1)[:,order]
        output.extend(((y-t).norm(dim=1)/t.norm(dim=1)).cpu().tolist())
    return float(np.mean(output))


def train():
    setup()
    verify_hashes({str(path):load_json(ROOT/'protocol/inherited_sha256.json')[str(path)]
                   for path in (MANIFESTS['train'],MANIFESTS['validation'],NORMALIZER)})
    assert load_json(FREEZE)['dense_training']==DENSE
    assert (ROOT/'reports/development_analysis_complete.json').exists()
    assert not (ROOT/'protocol/test_access_started.json').exists()
    if all(dense_checkpoint(seed).exists() for seed in SEEDS):
        return
    grid = Grid()
    order = torch.from_numpy(grid.order).cuda()
    linear = gravity_operator()
    val = accepted.selected_view('validation')
    lookup = {r['sample_id']:i for i,r in enumerate(val.rows)}
    monitor_ids = [lookup[r['sample_id']] for r in readcsv(V10/'protocol/monitor_validation24.csv')]
    training = HostData(accepted.selected_view('train'))
    validation = HostData(val,monitor_ids)
    assert training.n == 7000 and validation.n == 24
    n = training.n
    total_steps = DENSE['optimization_steps']
    batch = DENSE['batch_size']
    for seed in SEEDS:
        if dense_checkpoint(seed).exists():
            continue
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = DensityNet().cuda()
        opt = torch.optim.AdamW(model.parameters(),lr=DENSE['learning_rate'],weight_decay=DENSE['weight_decay'])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,total_steps,eta_min=DENSE['final_learning_rate'])
        def epoch_path(epoch):
            return ROOT/'checkpoints'/f'DensityNet_s{seed}_epoch{epoch:02}.pt'
        history = []
        for epoch in range(1,DENSE['epochs']+1):
            existing = epoch_path(epoch)
            if existing.exists():
                state = torch.load(existing,map_location='cpu',weights_only=True)
                assert state['training_code_sha256']==sha(Path(__file__)) and state['freeze_sha256']==sha(FREEZE)
                model.load_state_dict(state['model'])
                opt.load_state_dict(state['optimizer'])
                schedule.load_state_dict(state['schedule'])
                history.append(state['metrics'])
                continue
            # Fixed epoch permutations make the completed checkpoint a resume boundary.
            perm = np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(n)
            losses = torch.zeros(3,device='cuda')
            model.train()
            torch.cuda.reset_peak_memory_stats()
            t0 = sync()
            for i in range(0,n,batch):
                x, truth, raw, sigma = training.batch(perm[i:i+batch])
                opt.zero_grad(set_to_none=True)
                p = model(x).flatten(1)[:,order]
                ld = ((p-truth)/DENSE['density_scale']).square().mean()
                lp = linear.data_loss(p,raw.flatten(1),sigma[:,None])
                loss = ld+DENSE['physics_weight']*lp
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),DENSE['gradient_clip'],error_if_nonfinite=True)
                opt.step()
                schedule.step()
                losses += torch.stack((loss.detach(),ld.detach(),lp.detach()))
            train_seconds = sync()-t0
            peak = torch.cuda.max_memory_allocated()
            monitor_start = sync()
            heldout = monitor(model,validation,order)
            monitor_seconds = sync()-monitor_start
            l,d,g = (losses/(n//batch)).cpu().tolist()
            metrics = dict(seed=seed,epoch=epoch,train_exposures=n,optimization_steps=n//batch,
                train_loss=l,density_loss=d,physical_loss=g,monitor24_RelL2=heldout,
                train_seconds=train_seconds,monitor_seconds=monitor_seconds,train_peak_GPU_bytes=peak,
                learning_rate=opt.param_groups[0]['lr'])
            assert np.isfinite([l,d,g,heldout]).all()
            history.append(metrics)
            atomic_torch(existing,dict(model=model.state_dict(),optimizer=opt.state_dict(),schedule=schedule.state_dict(),
                metrics=metrics,parameters=sum(p.numel() for p in model.parameters()),normalizer_sha256=sha(NORMALIZER),
                freeze_sha256=sha(FREEZE),training_code_sha256=sha(Path(__file__))))
            write_rows(ROOT/'tables'/f'dense_training_s{seed}.csv',history)
            print(json.dumps(metrics),flush=True)
        best = min(history,key=lambda m:(m['monitor24_RelL2'],m['epoch']))
        state = torch.load(epoch_path(best['epoch']),map_location='cpu',weights_only=True)
        state.pop('optimizer')
        state.pop('schedule')
        state['config'] = DENSE
        state['history'] = history
        atomic_torch(dense_checkpoint(seed),state)
        print(f'Dense seed {seed}, best epoch {best["epoch"]}',flush=True)


if __name__=='__main__':
    train()
