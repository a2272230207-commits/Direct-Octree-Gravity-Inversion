**Direct octree gravity inversion**

Code and frozen checkpoints accompanying *Learning density and octree topology for three-dimensional gravity inversion under a leaf budget*.

The public examples support loading the supplied weights, reconstructing density and computing full-volume density metrics. Original training and full-test source code is included under `training/research/`. Additional experimental materials can be requested from the corresponding author, Zhuo Jia, at jiazhuo.2020@tsinghua.org.cn.

**Models and checkpoints**

| Method | Architecture or operation | Checkpoints |
|---|---|---|
| D0 | Dense convolutional encoder and 3-D transposed-convolution decoder | `DensityNet_s2026_best.pt`, with counterparts for seeds 2027 and 2028 |
| D1 | Balanced octree compression of the frozen D0 output | Shares the corresponding D0 checkpoint |
| S0 | Direct node decoder, first observation feature map | `S0_s2026_C.pt`, with counterparts for seeds 2027 and 2028 |
| F1 | Direct node decoder, multiscale observation features | `F1_s2026_C.pt`, with counterparts for seeds 2027 and 2028 |
| FG3 | Multiscale features and capacity-matched self-MLP | `FG3_s2026_C.pt`, with counterparts for seeds 2027 and 2028 |
| FG1 | Multiscale features and face-neighbour aggregation at L3 | `FG1_s2026_C.pt`, with counterparts for seeds 2027 and 2028 |
| B1 / B2 | Shared closure-supervised member MLP on the frozen FG1 decoder | `closure_full_s2026_selected.pt`, with counterparts for seeds 2027 and 2028 |
| LocalMatched / C1 | Matched local-supervised member MLP on the frozen FG1 decoder | `local_matched_s2026_selected.pt`, with counterparts for seeds 2027 and 2028 |

There are 21 checkpoint files. D1 requires no separate trained network. B1 and B2 share the same member head, while C1 and LocalMatched share the local head. `code/networks.py` defines D0, `joint_network.py`, `density_model.py` and `network12.py` define the direct decoders, and `networkB.py` defines the auxiliary member MLP.

**Install and test on a CPU**

Use 64-bit Python 3.11. From the repository directory, create a virtual environment.

```bash
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` on Linux. The release was tested on Windows. Install the CPU dependencies and check the files.

```bash
python -m pip install -r requirements-cpu.txt
python verify_files.py
python test.py --device cpu
```

The default test runs D0, D1, S0, F1, FG3 and FG1 on the three formal test examples, using seed 2026 and the 4096-leaf budget for octree methods. D0 retains its 262144 dense values. It produces 18 comparisons and saves `metrics.csv` and `verification.json` in `outputs/test`. Set `--save-predictions` to also save density arrays. Select an empty `--output` directory for another run.

The following command checks all supplied main-network seed and budget combinations, including the original FG1 structure-score control.

```bash
python test.py --device cpu --seeds 2026 2027 2028 --caps 2048 4096 --policies learned structure --output outputs/main_all
```

This gives 117 comparisons. The main protocol uses the original 32-action batched controller. In this protocol `learned` denotes the original local-gain score. A cap of 2048 gives 2045 actual leaves, and a cap of 4096 gives 4096. The original `demo.py` remains available as a smaller FG1 example.

**Test the closure and cost controls**

These examples use the development cohort and the original sequential decision schedule. They are kept separate from the formal test cohort.

```bash
python test.py --protocol closure --device cpu --output outputs/closure_example
```

This runs B2 with seed 2026 on the four supplied development examples. To compare the available policies, use the following command.

```bash
python test.py --protocol closure --device cpu --policies Structure S1 B0 C0 LocalMatched C1 B1 B2 PreviousPhysics --output outputs/policy_comparison
```

| Policy | Action score |
|---|---|
| Structure | Volume-weighted variance of predicted child densities |
| S1 | Structure score divided by actual added-leaf cost |
| B0 | Original local-gain head score at the active candidate |
| C0 | B0 score divided by actual added-leaf cost |
| LocalMatched | Sum of local-supervised member contributions over the closure |
| C1 | LocalMatched sum divided by actual added-leaf cost |
| B1 | Sum of closure-supervised member contributions over the closure |
| B2 | B1 sum divided by actual added-leaf cost |
| PreviousPhysics | The existing local predicted-gravity score using saved Gram matrices |

The code retains signed scores and the original budget-filling rule. The policy examples use FG1 and its auxiliary heads. Their names refer to split policies and should be distinguished from the main S0 density architecture.

**Examples and data convention**

| Cohort | IDs | Selection |
|---|---|---|
| Formal test | 06715, 02159, 24374 | Existing test illustrations from three relative core-depth groups |
| Development | 22844, 22201, 01715 | Existing outcome-blind, depth-stratified illustration list |
| Development | 22241 | Existing retrospective B2 degradation example |

`examples/manifest.csv` and `examples/development/manifest.csv` give split membership, source hashes and relative file locations. All example NPZ arrays are unchanged copies. Truth is read after prediction for evaluation. The source morphology library has native 20 × 80 × 80 arrays, with unavailable original generator parameters and parent-model identifiers. Conservative projection to the 64³ reference preserves integrated mass. Known groups and hashes are retained. See Supporting Note S3 for the available provenance.

The input is the saved float32 `noisy_gz_mGal` channel, 50 × 50, standardized with the fixed gz constants in `configs/normalization_train7000_only.json`. Model input excludes clean gravity, THDR and density truth. Density predictions retain physical g/cm³ units. X and Y span 0 to 1000 m, with Z from −500 to 0 m and positive upward.

`density_L6` uses the saved canonical octree ordering. `grid.voxels` maps it to a regular depth–Y–X array, with depth index 0 nearest the surface. Saved predictions include the regular cube `density_zyx_g_cm3`, leaf densities, cell centres, volumes, IDs and levels.

**Metrics and validation**

`code/metrics.py` computes density RelL2, density RMSE, Pearson correlation and RMSE for the 0–150, 150–300 and 300–500 m depth bands, using the existing full-volume evaluation convention. It accepts predicted and true density arrays in the same canonical order. The small example runner does not recompute gravity-fit metrics. Published gravity results remain in the archived reference tables.

`test.py` accepts `--models`, `--seeds`, `--caps`, `--samples`, `--weights-dir` and `--examples`. The last two options allow moving the supplied checkpoint and example directories. The shipped references identify the supplied weights and cases. Each run checks prediction metrics against these references. Absolute tolerances are 5e-6 for RelL2 and correlation, and 5e-7 g/cm³ for RMSE. Octree outputs also undergo volume, index and face-balance checks.

`provenance/` records the reused sources, portability changes, training-import checks and actual numerical verification. `reference/main_example_metrics.csv` and `reference/development_example_metrics.csv` contain the corresponding historical rows. Existing full-test tables are included as archived records. Recomputing the complete tables requires the full datasets.

**Training and original full-test code**

`python train.py` prints the four original training entries. `training/README.md` describes their dependencies and the original experimental layout. `training/research/` includes the training and full-evaluation modules and their imported research-code dependencies.

| Workflow | Original entry |
|---|---|
| S0 / F1 / FG3 / FG1 training | Stage 13 `code/train13.py` |
| D0 training | Stage 14 `code/dense14.py` |
| Closure member head | Stage 15B `code/trainB.py` |
| Matched local member head | Stage 15B `code/train_localB.py` |
| Original full validation/test | Stage 14 `code/evaluation14.py` |

Complete training requires the 7000-model training set, validation data, fixed templates, the dense gravity operator, supervision caches and original frozen protocol records. These materials can be requested from Zhuo Jia at jiazhuo.2020@tsinghua.org.cn. The public examples are evaluation samples. Full training was not executed for this release. Training files underwent compilation, import and input-layout checks. Original protocol checks remain in the source.

**CUDA and source changes**

Install a [PyTorch build suitable for the GPU](https://pytorch.org/get-started/locally/) and the dependencies in `requirements.txt`, then use `--device cuda`. `--mesh-python` can select a separate interpreter with discretize 0.12.0. Training follows the original CUDA implementation.

Network equations, architecture choices, interpolation, scoring rules, state dictionaries and sample arrays retain their original implementation or bytes. The public runner supplies relative paths, device selection and CPU timing guards. Extracted functions and original training-source locations are recorded in `provenance/`. No new open-source licence is assigned to this release.
