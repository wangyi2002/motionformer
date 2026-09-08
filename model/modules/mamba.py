
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, repeat
from mamba_ssm import Mamba2 as _Mamba2
from model.modules.msm_dt import MotionAwareDtProjection


# ==============================================================================
# DynamicGCN / DynamicTemporalGCN — 完全保留，不动
# ==============================================================================

class DynamicGCN(nn.Module):
    def __init__(self, channels, num_joints=17, factory_kwargs=None):
        super().__init__()
        factory_kwargs = factory_kwargs or {}
        graph_kwargs = dict(factory_kwargs)
        graph_kwargs["dtype"] = torch.float32

        # 1. 定义 H36M 物理骨架连线 (先验知识)
        h36m_skeleton = [
            (0, 1), (1, 2), (2, 3),  # 左腿
            (0, 4), (4, 5), (5, 6),  # 右腿
            (0, 7), (7, 8), (8, 9), (9, 10),  # 躯干到头
            (8, 11), (11, 12), (12, 13),  # 右臂
            (8, 14), (14, 15), (15, 16)   # 左臂
        ]

        # 2. 构建基础拓扑掩码 (0 表示断开，1 表示连接)
        mask = torch.zeros(num_joints, num_joints, **graph_kwargs)
        for i in range(num_joints):
            mask[i, i] = 1  # 允许自连接
        for (i, j) in h36m_skeleton:
            mask[i, j] = 1
            mask[j, i] = 1  # 无向图双向连接

        # 3. 转换为 -inf 掩码 (为了加在可学习参数上)
        inf_mask = torch.where(mask == 0, float('-inf'), 0.0).float()
        self.register_buffer('inf_mask', inf_mask)

        # 邻接矩阵参数强制使用 fp32，避免 mixed precision 下 softmax 数值不稳定
        init_adj = (mask + torch.randn(num_joints, num_joints, **graph_kwargs) * 0.01).float()
        self.adj = nn.Parameter(init_adj)

        # 5. 深度可分离卷积，微调通道特征
        self.conv = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=1,
            groups=channels,
            **factory_kwargs
        )
        self.act = nn.SiLU()

    def forward(self, x):
        # x shape: [Batch*T, Channels, Joints]
        # 在 fp32 中完成邻接归一化，再 cast 回输入 dtype
        masked_adj = self.adj.float() + self.inf_mask
        adj_normalized = F.softmax(masked_adj, dim=-1).to(x.dtype)

        # 空间路由 (只有物理相连的节点才会交换信息)
        x_mixed = torch.einsum('bcj, jk -> bck', x, adj_normalized)
        x_res = x + x_mixed

        out = self.conv(x_res)
        return self.act(out)


class DynamicTemporalGCN(nn.Module):
    def __init__(self, channels, k=5, causal=True):
        """
        k: 稀疏构图参数。每个时间节点只和全序列中最相似的 k 帧进行图卷积交互。
        """
        super().__init__()
        self.k = k
        self.causal = causal

        # 降维投影，极大减少计算量，同时剥离冗余信息提取核心"语义"
        self.query = nn.Linear(channels, channels // 4)
        self.key = nn.Linear(channels, channels // 4)
        self.value = nn.Linear(channels, channels)

    def forward(self, x):
        # x 的输入形状: [B*J, Channels, T]
        x_trans = rearrange(x, 'b c t -> b t c')

        q = self.query(x_trans)  # [B*J, T, C/4]
        k = self.key(x_trans)    # [B*J, T, C/4]
        v = self.value(x_trans)  # [B*J, T, C]

        attn = torch.einsum('b t c, b s c -> b t s', q, k)
        attn = attn / (q.shape[-1] ** 0.5)

        if self.causal:
            seq_len = attn.shape[-1]
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=attn.device, dtype=torch.bool), diagonal=1
            )
            attn = attn.masked_fill(causal_mask.unsqueeze(0), float('-inf'))

        # Top-K 稀疏化掩码
        if self.k is not None and self.k < attn.shape[-1]:
            topk_vals, _ = torch.topk(attn, self.k, dim=-1)
            kth_vals = topk_vals[..., -1:]
            mask = attn < kth_vals
            attn = attn.masked_fill(mask, float('-inf'))

        attn = attn.softmax(dim=-1)

        out = torch.einsum('b t s, b s c -> b t c', attn, v)
        out = rearrange(out, 'b t c -> b c t')
        return out


# ==============================================================================
# MAM — Mamba Augmented Module (Mamba2 升级版)
# ==============================================================================
#
# 核心变化 (v_current → v2):
#   ┌──────────────────────┬─────────────────────┬──────────────────────┐
#   │                      │  v_current (cat)    │  v2 (Mamba2)         │
#   ├──────────────────────┼─────────────────────┼──────────────────────┤
#   │ SSM 引擎              │ selective_scan_fn  │ mamba_ssm.Mamba2     │
#   │ 算法                  │ Mamba1 (S6)        │ Mamba2 (SSD chunked) │
#   │ 内部门控              │ cat(y,z)→2C²       │ Mamba2 内置 y*silu(z)│
#   │ GCN 注入              │ x/z 双轨外部注入    │ 输入级单轨注入        │
#   │ Temporal GCN          │ x/z 双轨 + 残差    │ 仅 x 单轨后置残差     │
#   │ 双向扫描              │ 手写 flip + scan   │ flip + 同 Mamba2 复用 │
#   │ d_state 默认值        │ 8 → 128 (16x)     │ 128 (Mamba2 标准)     │
#   │ d_conv 默认值         │ 3 → 4             │ 4 (Mamba2 标准)       │
#   │ expand 默认值         │ 1 → 2             │ 2 (Mamba2 标准)       │
#   │ 推荐 headdim          │ N/A               │ 64 (d_inner=256 整除) │
#   └──────────────────────┴─────────────────────┴──────────────────────┘
#
# Spatial 流程:
#   [(B*T), J, C] → [GCN 门控注入] → [(B*T), J, C] → Mamba2 → [(B*T), J, C]
#
# Temporal 流程:
#   [(B*J), T, C] → Mamba2 → [(B*J), T, C] → [+ TemporalGCN 长程残差]
#                   └── 可选双向 flip ──┘
#
# Mamba2 内部自动完成: in_proj → conv1d → SSD → y*silu(z) → RMSNorm → out_proj
# ==============================================================================

class MAM(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=128,       # [v2] Mamba2 标准值, 原 Mamba1=8
            d_conv=4,           # [v2] Mamba2 标准值, 原 Mamba1=3
            expand=2,           # [v2] Mamba2 标准值, 原 Mamba1=1
            headdim=64,         # [v2] 新增: SSD head 维度, 须整除 expand*d_model
            mode='spatial',
            dt_min=0.001,
            dt_max=0.1,
            dt_init_floor=1e-4,
            conv_bias=True,
            bias=False,
            temporal_bidirectional=True,
            temporal_topk=5,
            temporal_topk_causal=False,
            chunk_size=256,
            use_mem_eff_path=True,
            layer_idx=None,
            device=None,
            dtype=None,
            temporal_msm=True,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.mode = mode
        self.temporal_bidirectional = temporal_bidirectional
        self.temporal_topk = temporal_topk
        self.temporal_topk_causal = temporal_topk_causal
        self.temporal_msm = bool(temporal_msm) and mode == "temporal"

        # ── 核心 Mamba2 引擎 ──
        # Mamba2 内部: in_proj → split(z,xBC,dt) → conv1d(xBC) → SSD → y*silu(z) → out_proj
        # 输入输出形状: (batch, seqlen, d_model)
        self.mamba2 = _Mamba2(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            headdim=headdim,
            dt_min=dt_min,
            dt_max=dt_max,
            dt_init_floor=dt_init_floor,
            conv_bias=conv_bias,
            bias=bias,
            chunk_size=chunk_size,
            use_mem_eff_path=use_mem_eff_path,
            layer_idx=layer_idx,
            device=device,
            dtype=dtype,
        )

        # MSM changes only the packed dt logits. The original Mamba2 forward,
        # softplus/dt_bias, convolution and fused SSD kernel remain in control.
        if self.temporal_msm:
            self.mamba2.in_proj = MotionAwareDtProjection.from_linear(
                self.mamba2.in_proj, self.mamba2.nheads
            )

        # ── GCN 辅助模块 (你的核心创新，完整保留) ──
        if self.mode == 'spatial':
            # Spatial: GCN 在 Mamba2 输入侧注入骨骼拓扑信息
            self.gcn = DynamicGCN(
                channels=d_model, num_joints=17, factory_kwargs=factory_kwargs
            )
            self.gate = nn.Parameter(
                torch.full((d_model, 1), -2.0, **factory_kwargs)
            )

        elif self.mode == 'temporal':
            # Temporal: GCN 在 Mamba2 输出侧注入长程动作相似性残差
            self.temporal_gcn = DynamicTemporalGCN(
                channels=d_model,
                k=self.temporal_topk,
                causal=self.temporal_topk_causal,
            )
            self.gate_t = nn.Parameter(
                torch.full((d_model, 1), -3.0, **factory_kwargs)
            )
            self.norm_t = nn.LayerNorm(d_model, **factory_kwargs)

    # ──────────────────────────────────────────────────────────────────
    # forward
    # ──────────────────────────────────────────────────────────────────
    def forward(self, hidden_states):
        """
        hidden_states: [B, T, J, C] (C == d_model)
        返回: [B, T, J, C]
        """
        B, T, J, C = hidden_states.shape

        # ─────────── Spatial Mode ───────────
        if self.mode == 'spatial':
            # 1. 重塑: [B, T, J, C] → [(B*T), J, C]，序列长度 = J = 17
            x = rearrange(hidden_states, 'b t j c -> (b t) j c')  # (B*T, J, C)

            # 2. GCN 骨骼拓扑注入 (预处理)
            # DynamicGCN 期望输入 (B, C, J)，所以 transpose
            x_c = x.transpose(1, 2)               # (B*T, C, J)
            gcn_feat = self.gcn(x_c)              # (B*T, C, J)
            alpha = torch.sigmoid(self.gate)       # (C, 1)
            x_aug = x_c + alpha * gcn_feat        # 残差门控注入
            x_aug = x_aug.transpose(1, 2)         # (B*T, J, C) 回 Mamba2 格式

            # 3. Mamba2 SSD（内置 y*silu(z) 门控）
            out = self.mamba2(x_aug)               # (B*T, J, C)

            # 4. 还原: [(B*T), J, C] → [B, T, J, C]
            out = rearrange(out, '(b t) j c -> b t j c', b=B, t=T)

        # ─────────── Temporal Mode ───────────
        elif self.mode == 'temporal':
            # 1. 重塑: [B, T, J, C] → [(B*J), T, C]，序列长度 = T = 243
            x = rearrange(hidden_states, 'b t j c -> (b j) t c')  # (B*J, T, C)

            # 2. Mamba2 SSD 主路径
            if self.temporal_bidirectional:
                # 双向：同权重，正反各扫一次取平均
                out_fwd = self.mamba2(x)                    # (B*J, T, C)
                x_rev = torch.flip(x, dims=[1])             # 时间维反转
                out_rev = self.mamba2(x_rev)                # 反向扫描
                out_rev = torch.flip(out_rev, dims=[1])     # 反转回正常时序
                out = 0.5 * (out_fwd + out_rev)
            else:
                out = self.mamba2(x)                        # (B*J, T, C)

            # 3. Temporal GCN 长程残差注入 (后处理)
            # DynamicTemporalGCN 期望输入 (B, C, T)
            out_c = out.transpose(1, 2)                     # (B*J, C, T)
            t_feat = self.temporal_gcn(out_c)               # (B*J, C, T)
            t_feat = rearrange(self.norm_t(
                rearrange(t_feat, 'b c t -> b t c')
            ), 'b t c -> b c t')                            # LayerNorm + reshape
            alpha_t = torch.sigmoid(self.gate_t)             # (C, 1)
            out_c = out_c + alpha_t * t_feat                # 门控残差
            out = out_c.transpose(1, 2)                     # (B*J, T, C) 回格式

            # 4. 还原: [(B*J), T, C] → [B, T, J, C]
            out = rearrange(out, '(b j) t c -> b t j c', b=B, j=J)

        else:
            raise ValueError(f"Invalid mode: {self.mode}")

        return out

