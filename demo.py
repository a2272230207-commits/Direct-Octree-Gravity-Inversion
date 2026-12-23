"""Run frozen direct-decoder inference on the three supplied synthetic examples."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'code'))


def main(args):
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    if args.mesh_python:
        os.environ['OCTREE_GEOMETRY_PYTHON'] = str(Path(args.mesh_python).resolve())
    import numpy as np
    import torch
    from common import sha
    from tree_data import Geometry
    from planner import Planner
    from network12 import load_model
    from profiled_inference import generate
    from validation import setup, validate_tree

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Run with --device cpu or install a compatible PyTorch build.')
    destination = Path(args.output).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'Choose an empty output directory: {destination}')
    destination.mkdir(parents=True, exist_ok=True)
    setup()
    normalization = ROOT / 'configs/normalization_train7000_only.json'
    norm = json.loads(normalization.read_text(encoding='utf-8'))['channels']['gz']
    geometry = Geometry()
    order = geometry.voxels @ np.array([4096, 64, 1])
    with (ROOT/'examples/manifest.csv').open(encoding='utf-8', newline='') as stream:
        examples = list(csv.DictReader(stream))
    with (ROOT/'reference/example_metrics.csv').open(encoding='utf-8', newline='') as stream:
        reference = {(int(r['sample_id']), r['variant'], int(r['seed']), int(r['cap']), r['policy']): r
                     for r in csv.DictReader(stream)}
    requested = set(args.samples) if args.samples else {int(r['sample_id']) for r in examples}
    if not requested <= {int(r['sample_id']) for r in examples}:
        raise ValueError('Supported sample IDs are 6715, 2159 and 24374.')
    records = []
    with torch.inference_mode(), Planner() as planner:
        for variant in args.variants:
            for seed in args.seeds:
                path = ROOT/'checkpoints'/f'{variant}_s{seed}_C.pt'
                checkpoint_sha = sha(path)
                model, ck = load_model(path, geometry, device=device)
                model.eval().requires_grad_(False)
                assert ck['normalization_sha256'] == sha(normalization)
                assert ck['variant'] == variant and ck['seed'] == seed
                for row in examples:
                    sid = int(row['sample_id'])
                    if sid not in requested:
                        continue
                    source = ROOT / row['file']
                    assert sha(source) == row['file_sha256']
                    # The model receives the noisy gravity image and fixed normalization.
                    with np.load(source, allow_pickle=False) as data:
                        raw = data['noisy_gz_mGal'].copy()
                        assert int(data['sample_id']) == sid
                    assert raw.shape == (50,50) and raw.dtype == np.float32 and np.isfinite(raw).all()
                    x = torch.from_numpy(((raw-norm['mean'])/norm['std']).astype(np.float32))[None,None].to(device)
                    for cap in args.caps:
                        for policy in args.policies:
                            if policy == 'structure' and variant != 'FG1':
                                continue
                            start = time.perf_counter()
                            tree, leaf, timing = generate(model, x, planner, cap, policy, ck['norm'])
                            validate_tree(tree, geometry)
                            assert torch.isfinite(leaf).all() and leaf.min() >= 0
                            assert len(tree['ids']) == (2045 if cap == 2048 else 4096)
                            seconds = time.perf_counter() - start
                            tag = f'{variant}_s{seed}_ID{sid:05d}_c{cap}_{policy}'
                            fine = leaf[:, torch.as_tensor(tree['fine_to_leaf'], dtype=torch.long, device=device)]
                            estimate = torch.empty_like(fine)
                            estimate[:, torch.as_tensor(order, device=device)] = fine
                            cube = estimate[0].cpu().numpy().reshape(64,64,64)
                            np.savez_compressed(destination/(tag+'.npz'),
                                centers_xyz_m=tree['centers'], volumes_m3=tree['volumes'],
                                ids=tree['ids'], levels=tree['levels'],
                                density_g_cm3=leaf[0].cpu().numpy(), fine_to_leaf=tree['fine_to_leaf'],
                                density_zyx_g_cm3=cube, reference_voxels_zyx=geometry.voxels)
                            with np.load(source, allow_pickle=False) as data:
                                truth = torch.from_numpy(data['density_L6'].copy())[None].to(device)
                            true_cube = torch.empty_like(truth)
                            true_cube[:, torch.as_tensor(order, device=device)] = truth
                            difference = estimate - true_cube
                            rel = float((difference.square().sum(1).sqrt() /
                                         true_cube.square().sum(1).sqrt().clamp_min(1e-20))[0])
                            rmse = float(difference.square().mean().sqrt())
                            context = model.encode(x)
                            root_mean = float(model.root(context)[1].mean())
                            leaf_mean = float((leaf * leaf.new_tensor(tree['volumes']/5e8)).sum())
                            conservation = abs(root_mean-leaf_mean)
                            assert conservation < 5e-8
                            ref = reference[(sid, variant, seed, cap, policy)]
                            assert ref['checkpoint_sha256'] == checkpoint_sha
                            rel_error = abs(rel-float(ref['density_RelL2']))
                            rmse_error = abs(rmse-float(ref['density_RMSE_g_cm3']))
                            if rel_error > 5e-6 or rmse_error > 5e-7:
                                raise AssertionError(f'{tag}: historical metrics mismatch: {rel_error=}, {rmse_error=}')
                            record = dict(sample_id=sid, variant=variant, seed=seed, cap=cap, policy=policy,
                                          actual_leaves=len(tree['ids']), density_RelL2=rel, density_RMSE_g_cm3=rmse,
                                          historical_RelL2=float(ref['density_RelL2']), historical_RMSE_g_cm3=float(ref['density_RMSE_g_cm3']),
                                          RelL2_abs_difference=rel_error, RMSE_abs_difference=rmse_error,
                                          mass_mean_abs_difference=conservation, checkpoint_sha256=checkpoint_sha,
                                          device=device, demo_seconds=seconds)
                            records.append(record)
                            with (destination/'metrics.csv').open('w', encoding='utf-8', newline='') as stream:
                                writer = csv.DictWriter(stream, list(records[0]))
                                writer.writeheader()
                                writer.writerows(records)
                            print(f'{tag}: leaves={len(tree["ids"])}, RelL2={rel:.8f}, RMSE={rmse:.8f}', flush=True)
    summary = dict(runs=len(records), device=device, python=sys.version.split()[0], torch=torch.__version__,
                   numpy=np.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name() if device=='cuda' else None,
                   models_read_only=True, all_historical_metric_checks_passed=True,
                   gravity_metrics_computed=False)
    (destination/'verification.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(f'Completed {len(records)} comparisons. Results: {destination}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu','cuda'])
    parser.add_argument('--mesh-python', help='Optional Python executable with discretize installed')
    parser.add_argument('--variants', nargs='+', choices=['S0','F1','FG3','FG1'], default=['FG1'])
    parser.add_argument('--seeds', type=int, nargs='+', choices=[2026,2027,2028], default=[2026])
    parser.add_argument('--samples', type=int, nargs='+')
    parser.add_argument('--caps', type=int, nargs='+', choices=[2048,4096], default=[4096])
    parser.add_argument('--policies', nargs='+', choices=['learned','structure'], default=['learned'])
    parser.add_argument('--output', default='outputs/demo')
    main(parser.parse_args())
