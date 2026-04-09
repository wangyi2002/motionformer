
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, repeat
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn


class DynamicGCN(nn.Module):
    def __init__(self, channels, num_joints=17, factory_kwargs=None):
        super().__init__()
        factory_kwargs = factory_kwargs or {}
        
        # 1. 定义 H36M 物理骨架连线 (先验知识)
        h36m_skeleton = [
            (0, 1), (1, 2), (2, 3),  # 右腿
            (0, 4), (4, 5), (5, 6),  # 左腿
            (0, 7), (7, 8), (8, 9), (9, 10),  # 躯干到头
            (8, 11), (11, 12), (12, 13),  # 左臂
            (8, 14), (14, 15), (15, 16)   # 右臂
        ]
        
        # 2. 构建基础拓扑掩码 (0 表示断开，1 表示连接)
        mask = torch.zeros(num_joints, num_joints, **factory_kwargs)
        for i in range(num_joints):
            mask[i, i] = 1  # 允许自连接
        for (i, j) in h36m_skeleton:
            mask[i, j] = 1
            mask[j, i] = 1  # 无向图双向连接
            
        # 3. 转换为 -inf 掩码 (为了加在可学习参数上)
        inf_mask = torch.where(mask == 0, float('-inf'), 0.0)
        self.register_buffer('inf_mask', inf_mask) 
        
       
        init_adj = mask + torch.randn(num_joints, num_joints, **factory_kwargs) * 0.01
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
        masked_adj = self.adj + self.inf_mask 
        adj_normalized = F.softmax(masked_adj, dim=-1)
        
        # 空间路由 (只有物理相连的节点才会交换信息)
        x_mixed = torch.einsum('bcj, jk -> bck', x, adj_normalized)
        x_res = x + x_mixed 

        out = self.conv(x_res)
        return self.act(out)

class DynamicTemporalGCN(nn.Module):
    def __init__(self, channels, k=5):
        """
        k: 稀疏构图参数。每个时间节点只和全序列中最相似的 k 帧进行图卷积交互。
        """
        super().__init__()
        self.k = k
        
        # 降维投影，极大减少计算量，同时剥离冗余信息提取核心“语义”
        self.query = nn.Linear(channels, channels // 4)
        self.key = nn.Linear(channels, channels // 4)
        self.value = nn.Linear(channels, channels)

    def forward(self, x):
        # x 的输入形状: [B*J, Channels, T]
        x_trans = rearrange(x, 'b c t -> b t c')
        
        # 1. 特征投影
        q = self.query(x_trans)  # [B*J, T, C/4]
        k = self.key(x_trans)    # [B*J, T, C/4]
        v = self.value(x_trans)  # [B*J, T, C]
        
        # 2. 动态生成时域图矩阵 (相似性分数图)
        # 结果 attn 形状: [B*J, T, T]，表示 T 帧之间两两的相似度
        attn = torch.einsum('b t c, b s c -> b t s', q, k)
        attn = attn / (q.shape[-1] ** 0.5)
        
        # 3. Top-K 稀疏化掩码 (Hard Mask 去噪)
        # 斩断弱连接，只让最相关的时间切片进行跨帧信息交流
        if self.k is not None and self.k < attn.shape[-1]:
            topk_vals, _ = torch.topk(attn, self.k, dim=-1)
            kth_vals = topk_vals[..., -1:]
            mask = attn < kth_vals
            attn = attn.masked_fill(mask, float('-inf'))
            
        attn = attn.softmax(dim=-1)
        
        # 4. 图卷积特征聚合
        out = torch.einsum('b t s, b s c -> b t c', attn, v)
        
        # 还原回通道在中间的形状: [B*J, Channels, T]
        out = rearrange(out, 'b t c -> b c t')
        return out   

    
# ==========================================================
# Mamba 块：整合了并联 GCN 门控注入与时间维度扫描
# ==========================================================
class MAM(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=4,
            expand=2,
            mode='spatial',
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            conv_bias=True,
            bias=False,
            use_fast_path=True,
            layer_idx=None,
            device=None,
            dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.mode = mode
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx


        self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)
        self.x_proj = nn.Linear(
            self.d_inner // 2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner // 2, bias=True, **factory_kwargs)

        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(self.d_inner // 2, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True

        # 状态转移参数 A, D
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner // 2,
        ).contiguous()
        A_log = torch.log(A)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True

        self.D = nn.Parameter(torch.ones(self.d_inner // 2, device=device))
        self.D._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

        # 1D 卷积 
        self.conv1d_x = nn.Conv1d(
            in_channels=self.d_inner // 2,
            out_channels=self.d_inner // 2,
            bias=conv_bias,  # <--- 已修复
            kernel_size=d_conv,
            groups=self.d_inner // 2,
            **factory_kwargs,
        )
        self.conv1d_z = nn.Conv1d(
            in_channels=self.d_inner // 2,
            out_channels=self.d_inner // 2,
            bias=conv_bias,  # <--- 已修复
            kernel_size=d_conv,
            groups=self.d_inner // 2,
            **factory_kwargs,
        )

     
        if self.mode == 'spatial':
            self.gcn_x = DynamicGCN(channels=self.d_inner // 2, num_joints=17, factory_kwargs=factory_kwargs)
            self.gcn_z = DynamicGCN(channels=self.d_inner // 2, num_joints=17, factory_kwargs=factory_kwargs)
            
           
            channels = self.d_inner // 2
            self.gate_x = nn.Parameter(torch.full((channels, 1), -2.0, **factory_kwargs))
            self.gate_z = nn.Parameter(torch.full((channels, 1), -2.0, **factory_kwargs))

        elif self.mode == 'temporal':
            channels = self.d_inner // 2
            # 引入动态时间图 (默认选取最相似的 5 帧建图)
            self.temporal_gcn_x = DynamicTemporalGCN(channels, k=5)
            self.temporal_gcn_z = DynamicTemporalGCN(channels, k=5)
            
            # 时域门控初始值设为 -3.0 (极其谨慎的初始注入率，保证训练初期 Mamba 稳定)
            self.gate_t_x = nn.Parameter(torch.full((channels, 1), -3.0, **factory_kwargs))
            self.gate_t_z = nn.Parameter(torch.full((channels, 1), -3.0, **factory_kwargs))
            
            # 时域特征稳压器
            self.norm_t_x = nn.LayerNorm(channels, **factory_kwargs)
            self.norm_t_z = nn.LayerNorm(channels, **factory_kwargs)

    def forward(self, hidden_states):
        B, T, J, C = hidden_states.shape

     
        if self.mode == 'spatial':
            hidden_states = rearrange(hidden_states, 'b t j c -> (b t) j c')
            seqlen = J
        elif self.mode == 'temporal':
            hidden_states = rearrange(hidden_states, 'b t j c -> (b j) t c')
            seqlen = T
        else:
            raise ValueError(f"Invalid mode: {self.mode}")
    
        # 2. 初始投影与切分
        xz = self.in_proj(hidden_states)
        xz = rearrange(xz, "b l d -> b d l")
        x, z = xz.chunk(2, dim=1)

        A = -torch.exp(self.A_log.float())
        
        # 3. 根据模式选择特征处理路径
        if self.mode == 'spatial':
            # === 并联门控注入 (Parallel Gated Injection) ===
            # 计算辅助的空间图特征
            gcn_feat_x = self.gcn_x(x)
            gcn_feat_z = self.gcn_z(z)
            
            # 计算门控系数 α
            alpha_x = torch.sigmoid(self.gate_x).unsqueeze(0)
            alpha_z = torch.sigmoid(self.gate_z).unsqueeze(0)
            
            # 主干特征融合
            x = x + alpha_x * gcn_feat_x
            z = z + alpha_z * gcn_feat_z
            
        # elif self.mode == 'temporal':
        #     # 时间模式保持原版的局部 1D 卷积
        #     x = F.silu(F.conv1d(x, self.conv1d_x.weight, self.conv1d_x.bias, padding='same', groups=self.d_inner // 2))
        #     z = F.silu(F.conv1d(z, self.conv1d_z.weight, self.conv1d_z.bias, padding='same', groups=self.d_inner // 2))

        elif self.mode == 'temporal':
            # 主干道：保留原版的局部 1D 卷积，负责高频去噪与短期平滑
            x_conv = F.silu(F.conv1d(x, self.conv1d_x.weight, self.conv1d_x.bias, padding='same', groups=self.d_inner // 2)) 
            z_conv = F.silu(F.conv1d(z, self.conv1d_z.weight, self.conv1d_z.bias, padding='same', groups=self.d_inner // 2)) 
            
            # 辅车道：动态生成长程动作相似性图，提取图特征
            # 输入 shape: [(b j), c, t]
            t_feat_x = self.temporal_gcn_x(x)
            t_feat_z = self.temporal_gcn_z(z)
            
            # 注意：LayerNorm 作用在张量最后维度，因此需要临时重排
            t_feat_x = rearrange(self.norm_t_x(rearrange(t_feat_x, 'b c t -> b t c')), 'b t c -> b c t')
            t_feat_z = rearrange(self.norm_t_z(rearrange(t_feat_z, 'b c t -> b t c')), 'b t c -> b c t')
            
            # 门控结算：通道级路由
            # gate_t_x 形状为 [C, 1]，加 unsqueeze(0) 变为 [1, C, 1] 完美对齐进行广播
            alpha_t_x = torch.sigmoid(self.gate_t_x).unsqueeze(0)
            alpha_t_z = torch.sigmoid(self.gate_t_z).unsqueeze(0)
            
            # 完美融合：主干线索 + 长程相似性动作外挂
            x = x_conv + alpha_t_x * t_feat_x
            z = z_conv + alpha_t_z * t_feat_z  

        # 4. 准备 SSM 的动态参数
        x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
        dt, B_param, C_param = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=seqlen)
        B_param = rearrange(B_param, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C_param = rearrange(C_param, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        
        # 5. Mamba 核心选择性扫描
        y = selective_scan_fn(x, dt, A, B_param, C_param, self.D.float(), z=None,
                              delta_bias=self.dt_proj.bias.float(), delta_softplus=True)

        # 6. Z 门控合并与输出映射
        y = torch.cat([y, z], dim=1)
        y = rearrange(y, "b d l -> b l d")
        out = self.out_proj(y)

        # 7. 恢复至 4D 张量
        if self.mode == 'spatial':
            out = rearrange(out, '(b t) j c -> b t j c', b=B, t=T)
        elif self.mode == 'temporal':
            out = rearrange(out, '(b j) t c -> b t j c', b=B, j=J)

        return out
    
