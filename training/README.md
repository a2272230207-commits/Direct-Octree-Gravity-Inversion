**Original training and full-evaluation source**

The `research` directory preserves the historical stage layout needed by the training modules. Architecture and optimization logic come from the completed experiments. A few interpreter defaults use the current Python executable, and the source manifest records these portability changes.

| Network or head | Entry | Schedule |
|---|---|---|
| S0, F1, FG3, FG1 | `13_7000组训练规模与模型定型/20261105_selected10k/code/train13.py` | Fixed-template density training for 10 epochs, original split-head training for 12 epochs, then 7000 mixed-tree updates |
| D0 | `14_最终模型冻结与独立测试/20261106_selected10k/code/dense14.py` | 11 epochs, batch size 8, with the original density and gravity losses |
| B1/B2 member head | `15B_预算感知学习型拓扑优化/20261108_development/code/trainB.py` | 16 epochs on the original 6300-source fit cohort, with a 700-source head holdout |
| LocalMatched/C1 member head | `15B_预算感知学习型拓扑优化/20261108_development/code/train_localB.py` | Same architecture and optimization schedule, using local labels and the closure-selected epoch |

D1 compresses frozen D0 output. It has no separate training procedure. B1/B2 share one trained member head, and LocalMatched/C1 share one matched local head. The held-out head sources have been seen by the density decoder, as described in Supporting Note S1.

`generateB.py` and `labels_workerB.py` implement the existing closure-label generation. `cachedB.py`, `inferB.py`, `workerB.py`, `closure15.py`, `workerC.py` and related modules retain scoring and evaluation operations. `evaluation14.py` is the original full-test prediction/evaluation pipeline. `test.py` at the repository root is the runnable public example evaluator.

`train_density.py` and other older files also appear as dependencies of the later scripts. Their older standalone settings are retained. The main D0 schedule is defined in Stage 14 `dense14.py`, and the main direct-decoder schedule in Stage 13 `train13.py`.

**Full experimental materials**

The complete training workflow expects the following material classes in the original stage structure.

- Training and validation NPZ data, master manifest, grouping and split lists.
- Fixed normalization and dataset protocol records.
- Shared geometry, lookup tables, 12 balanced training templates and the 24-model validation monitor.
- The original L6 gravity operator. The 2500 × 262144 float32 matrix occupies about 2.44 GiB.
- For member-head training, the original source-action and supervision files and the frozen density decoders.
- The original registration, selection and acceptance records for the corresponding workflow.

Additional materials can be requested from the corresponding author, Zhuo Jia, at jiazhuo.2020@tsinghua.org.cn. The release provides test examples and a separate development cohort. These examples are not a replacement training dataset.

Run the following command to list the supplied training entries.

```bash
python train.py
```

After obtaining the complete experimental directory, inspect its material layout without starting training.

```bash
python train.py --family direct --project-root /path/to/complete-working-copy
```

The wrapper checks file categories listed in `required_materials.json`. This is an input-layout check. It leaves the original script's hash checks and stage checks in place. Replace `direct` with `dense`, `closure` or `local` for the other workflows.

To reproduce training with a complete working copy, use the original entry there. The dispatcher can invoke it with an explicit execution flag.

```bash
python train.py --family direct --project-root /path/to/complete-working-copy --execute
```

The directory must contain the supplied research code and full protocol materials in the historical layout. Original protocol records can contain machine-specific locations and need the corresponding original material layout. Their hashes and acceptance checks were not rewritten to make an incomplete package pass. A completed-results directory is not a fresh training workspace. The dense workflow retains its pre-test stage requirement.

This release checked Python compilation, imports of the four training entries and original evaluation entry, and material categories against the existing full project. It did not perform an optimizer step or rerun training. Use the root `test.py` to load the uploaded weights and calculate the supplied examples' density metrics directly.
