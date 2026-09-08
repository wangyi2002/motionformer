# MSM-01：相邻帧驱动的时间尺度 Δt

- 状态：代码实现及 CPU 单元验证完成；真实 CUDA/Mamba2 验证与训练尚未完成。
- 基线分支：`mamba2`。
- 基线提交：`a2f5bf0bd8dbb39d7fadecbc20ed130a63c8685c`。
- 实验分支：`feat/msm-dt-v1`。
- 目的：单独检验相邻帧信息生成 Δt 的作用，为方向②建立可追溯的首次修改。

## 1. 修改范围

只在时间 MAM 中引入 SAMA MSM 的两帧时间尺度机制。空间 MAM、DynamicGCN、输入端 GCN、时间 Top-K 图残差、Attention、MLP、损失和训练循环均沿用基线。未实现 SSI，未将 SSD 改为纯 PyTorch，未修改 `sama-code`。

配置核对说明：用户提供的 YAML 仅供查阅，没有加入或覆盖仓库中的 YAML。该配置设定 26 层、128 维、243 帧、batch=4，且 `mamba_temporal_bidirectional: False`；本实现尊重这个显式的单向设置。两帧机制也支持现有的共享权重双向调用方式。

**基线身份差异：**提供的 `mamba_mlp_ratio: 0` 在基线提交的 `load_model` 和主模型中未被读取，实际仍由 `mlp_ratio` 控制各子块 MLP。本次没有补做去 MLP 修改，不能将本分支结果与本地去 MLP 版本直接视为单变量比较。开始训练前应以实际源码、配置及参数统计确认基线。

## 2. 计算与初始化

原始 packed 输入投影产生 `[z, x, B, C, dt]`，最后 `nheads` 行是当前帧的 dt 线性映射。新增：

```text
dt_logit[t] = W_current @ u[t] + W_previous @ u[t-1]
u[-1] = 0
Delta[t] = softplus(dt_logit[t] + original_dt_bias)
```

这是无额外 bias、左补零、kernel_size=2 的时间卷积。实现使用两项线性投影的等价分解：当前帧项复用原来的 packed `in_proj`，前帧项只处理 T-1 个位置并在左侧补零。这样不重复计算当前帧 dt，不丢弃原投影参数，也不需要改写官方 SSD。

- `W_current` 保留原来的 `in_proj.weight` 最后 `nheads` 行。
- `W_previous` 为唯一新增参数 `in_proj.previous_weight`，初始化为零。
- 替换投影时保留旧参数对象与键名，不消耗额外随机数，避免改变后续模块初始化。
- 原 Mamba2 继续负责 dt_bias、softplus、A、D、卷积、门控归一化和 SSD。softplus 仅应用一次。
- 原来的 `use_mem_eff_path` 保持不变；新增投影发生在原核心 forward 调用 `in_proj` 时，之后仍进入原融合内核。
- 双向模式先反转整段输入，再执行同一个模块。反向扫描中的“前帧”是原时间轴的下一帧，边界相应位于原序列末尾。
- 单向 MSM 本身不读取未来帧；完整模型的非因果时间图与 Attention 仍可能读取未来信息，不能称为因果模型。

相较 SAMA 参考代码，本版不采用固定 4 个输出通道、不使用 `padding="same"`，不继承其未明确初始化的状态参数。它是适配本基线的机制迁移，不是完整 SAMA 复现。

## 3. 开关与文件位置

本实验分支默认启用 MSM；已有本地 YAML 不添加字段也会启用。需要显式区分两组时，仅修改本地配置：

```yaml
# MSM-01
mamba_temporal_msm: true

# 对照组使用 false；同一个 YAML 中只保留一个该字段
```

`false` 会直接保留原生 `nn.Linear` 投影，不创建新增参数。方向仍由独立的 `mamba_temporal_bidirectional` 控制。

| 文件 | 作用 |
|---|---|
| `model/modules/msm_dt.py` | 可复用的两帧 dt 投影，保留原参数，零初始化新增核 |
| `model/modules/mamba.py` | 仅为 temporal MAM 安装该投影 |
| `model/MotionAGFormer.py` | 从模型到三阶段各时间子块传递开关 |
| `utils/learning.py` | 从配置读取开关，默认 true |
| `tools/profile_mamba2_complexity.py` | 单列新增前帧投影 MACs，双向计两次 |
| `tests/test_msm_dt.py` | 不依赖 CUDA/mamba_ssm 的实际投影测试 |
| `tools/verify_msm_cuda.py` | 真实 MAM 的输出/梯度对照及可选完整模型检查 |

## 4. 验证记录与边界

已完成：Python 编译检查、配置参数传递静态核对，以及 8 项 CPU unittest。环境为 Python 3.12、PyTorch 2.14.0+cpu。

1. 零初始化时输出、输入梯度和共享权重梯度与基线一致；长度包含 1/17/243，维度与 head 包含 16/2、128/4、256/8。
2. 前帧权重非零时，与显式左补零 Conv1d 的输出和梯度一致；其他 packed 分支不变。
3. 不读取未来帧，序列首帧边界正确。
4. 反向扫描的前帧项正确对应原序列下一帧。
5. 不改变随机数状态、保留原权重对象，新增参数 checkpoint 严格回读一致。
6. 新增核有非零梯度，优化器能够更新参数。
7. CPU bfloat16 autocast 输出及梯度检查。
8. 明确拒绝不支持的扁平序列和空序列。

**未完成：**当前环境没有 CUDA，实际 mamba_ssm/Triton forward/backward、目标 batch 显存、整网数值等价和训练指标均未验证。CPU PASS 只证明投影层性质，不能替代上述 GPU 验证。CUDA 脚本在此环境明确返回 NOT RUN 和非零退出码。

本地训练环境中，从仓库根目录执行：

```bash
python -m unittest discover -s tests -p 'test_msm_dt.py' -v
python tools/verify_msm_cuda.py
python tools/verify_msm_cuda.py --config configs/h36m/MotionAGFormer-base.yaml --batch-size 4
python tools/profile_mamba2_complexity.py --config configs/h36m/MotionAGFormer-base.yaml
```

YAML 路径是用户本地现有文件的示例，不表示本分支提交了它。CUDA 检查默认比较单个完整 temporal MAM（T=243），覆盖单/双向和融合/分离内核路径，检查输出、输入梯度、共享参数梯度和新增参数梯度。带 `--config` 时额外运行一次配置指定架构的合成输入整网 forward/backward 并报告峰值 allocated 显存；它不执行真实数据训练、完整训练损失、优化器状态分配，也不证明最终训练显存足够。

## 5. 开销与复现注意

按报告/参考配置的 26 层三阶段分配，共 18 个时间 MAM。128 维、expand=2、headdim=64 对应 4 个 head：

- 每个时间 MAM 新增 128×4=512 个参数；合计 **9,216 个参数**。
- T=243、J=17、batch=1、单向时新增前帧投影 **37,914,624 MACs/片段**（约 0.0379G）；双向翻倍，参数不翻倍。
- 这是理论 MACs，不包含拼接、补零和数据搬运，不是实测时延或显存结论。

原基线 checkpoint 缺少新增的 `previous_weight`。建议首次比较从同一随机种子分别训练，记录开关和提交。不要直接用原基线的 `--resume`：模型键和优化器参数组均有变化。若专门做权重初始化迁移，应在新建模型上允许且仅允许新增 `previous_weight` 缺失（保持零），并创建新的优化器；CUDA 验证脚本展示了严格检查缺失键的做法。MSM 分支自身保存的完整 checkpoint 才用于同结构续训。

接口范围：当前项目的完整序列 MAM 路径。未扩展 Mamba2 的逐 token cache/step 或 flattened packed-sequence 接口，不应将该投影直接用于这些推理方式。

## 6. 后续记录

训练结果暂留空，不填入推测指标。后续补充：提交、实际 YAML 的本地快照、seed、MSM 开关、单/双向、MLP 实际设置、依赖版本、P1/P2/加速度误差、最佳轮次、每轮耗时和显存。

先比较原基线与 MSM-only，再独立实现 SSI-only，最后讨论组合。当前不增加特征差分、噪声门控或其他运动模块，保证 MSM-01 的解释边界。
