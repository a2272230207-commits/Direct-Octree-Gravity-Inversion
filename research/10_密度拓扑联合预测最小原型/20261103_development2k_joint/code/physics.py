"""Leaf training and evaluation with the already validated gravity modules."""
from common import MODULES, RHO_SCALE, external
from train_density import gravity_operator, metric_rows
import time
import numpy as np
import torch

def original_leaf(operator, tree):
    module=external(MODULES/'torch_gravity.py','stage10_leaf_gravity')
    return module.LeafGravity(operator,tree['fine_to_leaf'],len(tree['ids'])).to(operator.G.device)

def weights_for(operator):
    counts=torch.bincount(operator.fine_to_leaf,minlength=operator.n_leaf)
    assert torch.all(counts>0)
    return counts

def leaf_means(truth,operator,counts):
    target=truth.new_zeros((len(truth),operator.n_leaf))
    target.scatter_add_(1,operator.fine_to_leaf.expand(len(truth),-1),truth)
    return target/counts

def loss_terms(leaf,truth,raw,sigma,operator,counts,physics_gradient=True):
    target=leaf_means(truth,operator,counts)
    density=((leaf-target)/RHO_SCALE).square().mul(counts/counts.sum()).sum(1).mean()
    with torch.set_grad_enabled(torch.is_grad_enabled() and physics_gradient):
        gravity=operator.data_loss(leaf,raw.flatten(1),sigma[:,None])
    return density,gravity

def evaluate_leaf(leaf,tree,truth,obs,sigma,operator,voxels):
    lift_index=operator.fine_to_leaf
    counts=weights_for(operator)
    target=leaf_means(truth,operator,counts)
    leaf_error=float(((leaf-target).square()*counts/counts.sum()).sum().cpu())
    representation_error=float((target[:,lift_index]-truth).square().mean().cpu())
    dense=tree.get('dense_reference',False)
    estimate=leaf if dense else leaf[:,lift_index]
    full_error=float((estimate-truth).square().mean().cpu())
    identity=abs(full_error-leaf_error-representation_error)
    assert identity<5e-8
    torch.cuda.synchronize()
    start=time.perf_counter()
    gravity=operator.operator(leaf) if dense else operator(leaf)
    torch.cuda.synchronize()
    physics_seconds=time.perf_counter()-start
    order=torch.as_tensor(voxels[:,0]*4096+voxels[:,1]*64+voxels[:,2],device=truth.device)
    predicted_cube=torch.empty_like(estimate)
    true_cube=torch.empty_like(truth)
    predicted_cube[:,order]=estimate
    true_cube[:,order]=truth
    result=metric_rows(predicted_cube.reshape(-1,64,64,64),true_cube.reshape(-1,64,64,64),
                       gravity,obs.flatten(1),sigma)
    return {k:float(v[0]) for k,v in result.items()} | dict(leaf_mean_RMSE_g_cm3=leaf_error**.5,
        representation_RMSE_g_cm3=representation_error**.5,mse_decomposition_abs_error=identity,
        physical_forward_seconds=physics_seconds,
        physical_G_bytes=operator.operator.G.numel()*operator.operator.G.element_size(),
        physical_gather_bytes=0 if dense else estimate.numel()*estimate.element_size(),
        physical_index_bytes=0 if dense else lift_index.numel()*lift_index.element_size())
