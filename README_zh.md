**八叉树重力反演代码与复现示例**

本仓库提供论文《Learning density and octree topology for three-dimensional gravity inversion under a leaf budget》使用的模型结构、原训练源码、冻结权重和合成示例。其余实验材料可联系通讯作者贾卓申请，邮箱为 jiazhuo.2020@tsinghua.org.cn。

**模型和权重**

| 方法 | 实现 | 对应权重 |
|---|---|---|
| D0 | 二维卷积编码器及三维转置卷积解码器 | DensityNet_s2026_best.pt 等三份 |
| D1 | 将 D0 的冻结预测压缩为平衡八叉树 | 与 D0 共用三份权重 |
| S0 | 第一层观测特征的直接节点解码器 | S0_s2026_C.pt 等三份 |
| F1 | 多尺度观测特征的直接节点解码器 | F1_s2026_C.pt 等三份 |
| FG3 | 多尺度特征及等容量自身 MLP | FG3_s2026_C.pt 等三份 |
| FG1 | 多尺度特征及 L3 面邻接节点聚合 | FG1_s2026_C.pt 等三份 |
| B1、B2 | 共享闭包监督的成员收益头 | closure_full_s2026_selected.pt 等三份 |
| LocalMatched、C1 | 共享匹配局部监督的成员收益头 | local_matched_s2026_selected.pt 等三份 |

随机种子均为 2026、2027、2028，共 21 份冻结权重。D1 复用 D0 的网络输出，没有单独训练的网络。B1、B2 使用相同的收益头，LocalMatched、C1 使用相同的局部收益头。

**运行统一测试**

使用 64 位 Python 3.11。先创建并激活虚拟环境，安装 CPU 依赖。本次在 Windows 上进行了验证。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-cpu.txt
python verify_files.py
python test.py --device cpu
```

默认对三个正式测试样本，分别运行 D0、D1、S0、F1、FG3 和 FG1，使用随机种子 2026。八叉树方法采用 4096 叶预算，D0 保留 262144 个密度值。共计算 18 条结果，保存在 outputs/test。

输出包括 metrics.csv 和 verification.json。添加 --save-predictions 可以保存预测密度数组。再次运行时，使用 --output 指定另一个空目录。

全部主网络、三个随机种子、两种预算及 FG1 结构评分对照可以这样运行。

```powershell
python test.py --device cpu --seeds 2026 2027 2028 --caps 2048 4096 --policies learned structure --output outputs/main_all
```

共得到 117 条结果。主网络协议沿用原始每轮最多 32 个操作的批量控制器。learned 对应原始局部增益评分。2048 的预算对应 2045 个实际叶单元，4096 的预算对应 4096 个。原 demo.py 仍保留为较小的 FG1 演示入口。

**闭包和成本对照**

下列命令使用开发集案例与原有逐操作分配方式，默认运行 B2。

```powershell
python test.py --protocol closure --device cpu --output outputs/closure_example
```

全部评分策略可以这样比较。

```powershell
python test.py --protocol closure --device cpu --policies Structure S1 B0 C0 LocalMatched C1 B1 B2 PreviousPhysics --output outputs/policy_comparison
```

| 策略 | 评分方式 |
|---|---|
| Structure | 子节点预测密度方差乘以体积分数 |
| S1 | Structure 除以实际新增叶单元成本 |
| B0 | 原始增益头对当前主动候选节点的评分 |
| C0 | B0 除以实际新增叶单元成本 |
| LocalMatched | 对闭包内的局部监督成员贡献求和 |
| C1 | LocalMatched 的总和除以实际新增叶单元成本 |
| B1 | 对闭包监督得到的成员贡献求和 |
| B2 | B1 的总和除以实际新增叶单元成本 |
| PreviousPhysics | 使用保存的 Gram 矩阵计算原局部预测重力评分 |

保留有符号评分及原预算填充规则。此处 S1 等代号表示分裂策略，应与主网络 S0 的架构名称区分。

**示例与指标**

正式测试样本仍为 06715、02159、24374。开发集包含原有盲于结果的分层案例 22844、22201、01715，以及事后选取的退化案例 22241。两个队列分别有清单和参考指标。示例 NPZ 均是原文件的直接副本，模型预测固定后再读取真值计算误差。

test.py 统一计算密度 RelL2、RMSE、Pearson 相关系数和 0–150、150–300、300–500 m 三个深度段的 RMSE。计算方式沿用原全体积评价口径。原始重力拟合统计保存在 reference 中，示例测试不重新计算重力拟合误差。

重力输入 noisy_gz_mGal 为 50×50 的 float32 数组，单位是 mGal，仅使用固定训练集重力均值和标准差做标准化。密度保留 g/cm³ 物理单位。模型范围为 X、Y 各 0 至 1000 m，Z 为 -500 至 0 m，Z 向上为正。

density_L6 使用八叉树规范顺序。grid.voxels 给出其与规则深度、Y、X 数组的对应关系，深度索引 0 靠近地表。输出中的 density_zyx_g_cm3 是 64×64×64 规则密度数组。

本包支持用 --models、--seeds、--caps、--samples 选择测试组合。--weights-dir 和 --examples 可以指定另一个位置的同一套权重及样本目录。程序核对这些已发布权重及样本的历史指标，并检查网格。RelL2 和相关系数的绝对误差容限为 5e-6，密度 RMSE 的容限为 5e-7 g/cm³。

底层数值形态库的原生成参数及母模型标识缺失，保留的已知来源、哈希和分组限制见补充说明 S3。公开包没有替换或重新生成这些数据。

**训练及原始全量测试源码**

training/research 保留原阶段目录结构及其代码依赖。主要入口包括第 13 阶段 train13.py、第 14 阶段 dense14.py 和 evaluation14.py，以及第 15B 阶段 trainB.py 和 train_localB.py。

```powershell
python train.py
```

此命令列出原训练入口。取得完整实验目录后，可以检查相应材料是否齐全。

```powershell
python train.py --family direct --project-root 完整实验工作副本目录
```

direct 对应四种直接解码模型。dense、closure、local 分别对应 D0、闭包收益头和匹配局部收益头。明确指定 --execute 后，入口才会调用该完整工作目录中的原训练程序。

完整训练需要 7000 组训练数据、验证集、固定模板、正演矩阵、监督缓存和冻结协议记录。这些材料可联系通讯作者申请。原程序保留阶段和校验要求，材料中的旧路径需要与完整工作目录对应。training/README.md 给出了详细说明。本次仅检查了训练源码的编译、导入和材料目录，未执行训练或优化器更新。

**文件来源与运行环境**

code 中包含模型结构、直接解码、稠密预测压缩、闭包评分、网格控制和指标计算。provenance 记录来源、适配改动和真实验证结果。reference 包含示例的历史对照以及原完整测试汇总。重新计算全部测试统计需要完整数据。

安装兼容显卡的 PyTorch 和 requirements.txt 中的依赖后，可以指定 --device cuda。--mesh-python 可指定单独安装了 discretize 0.12.0 的解释器。训练沿用原 CUDA 实现。

副本中适配了相对路径、设备加载和 CPU 计时同步。网络方程、评分规则、权重及样本保留原实现或原始字节。本版本暂未指定开源许可证。
