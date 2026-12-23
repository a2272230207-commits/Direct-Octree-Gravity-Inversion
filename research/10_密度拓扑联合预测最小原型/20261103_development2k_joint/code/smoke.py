"""Required gates before expanded experiments."""
from common import ROOT,VOLUME,development_view,init_dirs,source_hashes,writejson,writecsv
from joint_network import JointNet, adaptive
from tree_data import Geometry, TreePlan
from planner import Planner
from physics import gravity_operator, original_leaf, weights_for, loss_terms
from train_density import setup
import numpy as np
import torch

def validate_tree(tree,geometry):
    n=len(tree['ids'])
    assert n<=tree['cap'] and np.all((3<=tree['levels'])&(tree['levels']<=6))
    assert len(set(zip(tree['levels'],tree['ids'])))==n
    assert np.isclose(tree['volumes'].sum(),VOLUME,rtol=1e-12)
    assert np.allclose(tree['volumes'],VOLUME/8.**tree['levels'])
    assert all(np.array_equal(tree['centers'][tree['levels']==l],
                              geometry.centers[l][tree['ids'][tree['levels']==l]]) for l in (3,4,5,6))
    mapping=tree['fine_to_leaf']
    assert len(mapping)==262144 and mapping.min()==0 and mapping.max()==n-1
    assert np.allclose(np.bincount(mapping)*VOLUME/262144,tree['volumes'])
    assert tree['max_face_level_difference']<=1
    assert n==512+7*(tree['active_count']+tree['balance_count'])

def sample(view,index):
    data=view[index]
    def gpu(a):
        return torch.as_tensor(a,dtype=torch.float32,device='cuda').unsqueeze(0)
    return gpu(data['features']),gpu(data['density_L6']),gpu(data['observed_gz_mGal']),gpu(data['sigma_mGal'])

def gradients(network,leaf,operator,obs,sigma):
    gp=operator(leaf)
    loss=.5*((gp-obs.flatten(1))/sigma[:,None]).square().mean()
    parameter=network.node[0].weight
    leaf_grad,net_grad=torch.autograd.grad(loss,(leaf,parameter))
    residual=((gp.detach()-obs.flatten(1))/sigma[:,None].square())/gp.shape[-1]
    fine=residual@operator.operator.G
    expected=torch.zeros_like(leaf).scatter_add_(1,operator.fine_to_leaf[None,:],fine)
    error=float(((leaf_grad-expected).norm()/expected.norm()).cpu())
    assert error<1e-5 and torch.isfinite(net_grad).all() and net_grad.norm()>0
    return error,float(net_grad.norm().cpu())

def main():
    init_dirs()
    setup()
    writejson(ROOT/'protocol/source_hashes_before.json',source_hashes())
    geometry=Geometry()
    model=JointNet(geometry).cuda()
    view=development_view('train')
    x,truth,obs,sigma=sample(view,0)
    linear=gravity_operator()
    norm={str(l):(0.,1.) for l in (3,4,5)}
    checks=[]
    with Planner() as planner:
        for cap in (1024,2048,4096):
            tree,leaf,stats=adaptive(model.eval(),x,planner,cap,'learned',norm,trace=cap==1024,check=True)
            validate_tree(tree,geometry)
            assert torch.isfinite(leaf).all() and leaf.min()>=0 and stats['decoded_nodes']<262144
            tree2,leaf2,_=adaptive(model,x,planner,cap,'learned',norm,check=True)
            assert np.array_equal(tree['fine_to_leaf'],tree2['fine_to_leaf']) and torch.equal(leaf,leaf2)
            assert len(leaf.flatten())==(1023 if cap==1024 else 2045 if cap==2048 else 4096)
            checks.append(dict(cap=cap,leaves=len(tree['ids']),decoded=stats['decoded_nodes'],
                               automatic_splits=tree['balance_count'],max_level=int(tree['levels'].max()),
                               repeat_exact=True))
        forced=planner.plan(2048,'balance_probe',check=True)
        validate_tree(forced,geometry)
        assert forced['balance_count']>0 and int(forced['levels'].max())==6
        plan=TreePlan(forced,geometry)
        leaf,ctx,nodes=model.decode(x,plan,True)
        mass_errors=[]
        auto_checked=0
        for l in (3,4,5):
            parent=nodes[l][1][:,plan.expand[l]]
            child=nodes[l+1][1].reshape(1,-1,8)
            if child.numel():
                mass_errors.append(float((parent-child.mean(-1)).abs().max().detach().cpu()))
            active=set(forced['active_ids'][forced['active_levels']==l])
            automatically_split=set(forced[f'refined_{l}'])-active
            auto_checked+=len(automatically_split)
            assert set(forced[f'refined_{l}'])>=active
        assert auto_checked==forced['balance_count'] and max(mass_errors)<5e-8
        masses=torch.as_tensor(forced['volumes']/VOLUME,device='cuda')
        global_error=abs(float((leaf*masses).sum().detach().cpu())-float(nodes[3][1].mean().detach().cpu()))
        assert global_error<5e-8 and torch.isfinite(leaf).all()
        op=original_leaf(linear,forced)
        grad_error,grad_norm=gradients(model,leaf,op,obs,sigma)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        train_history=[]
        for step in range(8):
            optimizer.zero_grad(set_to_none=True)
            density,physics=loss_terms(model.decode(x,plan),truth,obs,sigma,op,weights_for(op))
            (density+.002*physics).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            optimizer.step()
            train_history.append(dict(step=step,density=float(density.detach()),physics=float(physics.detach())))
        assert train_history[-1]['density']<train_history[0]['density']
        path=ROOT/'checkpoints/smoke_joint.pt'
        torch.save(model.state_dict(),path)
        replay=JointNet(geometry).cuda().eval()
        replay.load_state_dict(torch.load(path,weights_only=True))
        with torch.no_grad():
            a=adaptive(model.eval(),x,planner,1024,'learned',norm,check=True)
            b=adaptive(replay,x,planner,1024,'learned',norm,check=True)
        assert np.array_equal(a[0]['fine_to_leaf'],b[0]['fine_to_leaf']) and torch.equal(a[1],b[1])
    writecsv(ROOT/'tables/smoke_optimization.csv',train_history)
    writejson(ROOT/'reports/correctness_gates.json',dict(passed=True,single_case_forward=checks,
        forced_nodes_generated=auto_checked,mass_consistency_max_abs=max(mass_errors),
        volume_weighted_mass_mean_abs_error=global_error,physical_adjoint_relative_error=grad_error,
        network_physics_grad_norm=grad_norm,leaf_unit='g/cm3',physical_observation_unit='mGal',
        inference_signature='normalized gz, network, planner, cap and policy only',
        saved_checkpoint_topology_and_density_exact=True,hidden_dense_model=False,GT_used_for_topology=False,
        test_arrays_read=0))
    print('Smoke checks passed.',flush=True)

if __name__=='__main__':
    main()
