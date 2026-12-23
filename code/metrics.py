"""Density diagnostics in the original full-volume evaluation convention."""
import torch


def density_metrics(prediction, truth, grid):
    order = torch.as_tensor(grid.voxels[:,0]*4096 + grid.voxels[:,1]*64 + grid.voxels[:,2],
                            device=prediction.device)
    p = torch.empty_like(prediction)
    t = torch.empty_like(truth)
    p[:,order] = prediction
    t[:,order] = truth
    e = p-t
    pc, tc = p-p.mean(1,keepdim=True), t-t.mean(1,keepdim=True)
    values = {
        'density_RelL2': e.square().sum(1).sqrt()/t.square().sum(1).sqrt().clamp_min(1e-20),
        'density_RMSE_g_cm3': e.square().mean(1).sqrt(),
        'density_correlation': (pc*tc).sum(1)/(pc.square().sum(1)*tc.square().sum(1)).sqrt().clamp_min(1e-20),
    }
    cube = e.reshape(-1,64,64,64)
    depth = (torch.arange(64,device=p.device)+0.5)*500/64
    for lower,upper in ((0,150),(150,300),(300,500)):
        mask = (depth>=lower)&(depth<upper)
        values[f'density_RMSE_{lower}_{upper}m'] = cube[:,mask].square().flatten(1).mean(1).sqrt()
    return {name:float(value[0].cpu()) for name,value in values.items()}, p[0].reshape(64,64,64)
