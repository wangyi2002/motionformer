# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import math
# from einops import rearrange, repeat
# from mamba_ssm.ops.selective_scan_interface import selective_scan_fn


# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class DynamicGCN(nn.Module):
#     def __init__(self, channels, num_joints=17, factory_kwargs=None):
#         super().__init__()
#         factory_kwargs = factory_kwargs or {}
        
#         # h36m_skeleton = [
#         #     (0, 1), (1, 2), (2, 3),  # 右腿
#         #     (0, 4), (4, 5), (5, 6),  # 左腿
#         #     (0, 7), (7, 8), (8, 9), (9, 10),  # 躯干到头
#         #     (8, 11), (11, 12), (12, 13),  # 左臂
#         #     (8, 14), (14, 15), (15, 16)   # 右臂
#         # ]
        
#         # 初始化邻接矩阵 (对角线为1表示自身，有连接的为1)
#         adj_init = torch.eye(num_joints, **factory_kwargs)
        
#         noise = torch.randn(num_joints, num_joints, **factory_kwargs) * 0.01
#         self.adj = nn.Parameter(adj_init + noise)
        
#         # 2. 轻量化特征映射：使用 Depthwise 卷积对齐 Mamba 的参数规模
#         self.conv = nn.Conv1d(
#             in_channels=channels, 
#             out_channels=channels, 
#             kernel_size=1, 
#             groups=channels,  # 关键！深度可分离，严控参数量
#             **factory_kwargs
#         )
#         self.act = nn.SiLU()

#     def forward(self, x):
#         # x shape: [Batch, Channels, Joints]
        
#         # 3. 稳定化操作：Softmax 归一化，防止权重爆炸，变成类似 Attention 的概率分布
#         adj_normalized = F.softmax(self.adj, dim=-1)
        
#         x_mixed = torch.einsum('bcj, jk -> bck', x, adj_normalized)
#         x_res = x + x_mixed 

#         out = self.conv(x_res)
#         return self.act(out)



# class MAM(nn.Module):
#     def __init__(
#             self,

#             d_model,
#             d_state=16,
#             d_conv=4,
#             expand=2,
#             mode='spatial',
#             dt_rank="auto",
#             dt_min=0.001,
#             dt_max=0.1,
#             dt_init="random",
#             dt_scale=1.0,
#             dt_init_floor=1e-4,
#             conv_bias=True,
#             bias=False,
#             use_fast_path=True,
#             layer_idx=None,
#             device=None,
#             dtype=None,
#     ):
#         factory_kwargs = {"device": device, "dtype": dtype}
#         super().__init__()
#         self.d_model = d_model
#         self.d_state = d_state
#         self.d_conv = d_conv
#         self.expand = expand
#         self.mode = mode
#         self.d_inner = int(self.expand * self.d_model)
#         self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
#         self.use_fast_path = use_fast_path
#         self.layer_idx = layer_idx

#         # Projection layers
#         self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)
#         self.x_proj = nn.Linear(
#             self.d_inner // 2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
#         )
#         self.dt_proj = nn.Linear(self.dt_rank, self.d_inner // 2, bias=True, **factory_kwargs)

#         # Initialize dt_proj weights
#         dt_init_std = self.dt_rank ** -0.5 * dt_scale
#         if dt_init == "constant":
#             nn.init.constant_(self.dt_proj.weight, dt_init_std)
#         elif dt_init == "random":
#             nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
#         else:
#             raise NotImplementedError

#         # Initialize dt_proj bias motionagformer-b-h36m.pth.tr
#         dt = torch.exp(
#             torch.rand(self.d_inner // 2, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
#         ).clamp(min=dt_init_floor)
#         inv_dt = dt + torch.log(-torch.expm1(-dt))
#         with torch.no_grad():
#             self.dt_proj.bias.copy_(inv_dt)
#         self.dt_proj.bias._no_reinit = True

#         # State parameters
#         A = repeat(
#             torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
#             "n -> d n",
#             d=self.d_inner // 2,
#         ).contiguous()
#         A_log = torch.log(A)
#         self.A_log = nn.Parameter(A_log)
#         self.A_log._no_weight_decay = True

#         self.D = nn.Parameter(torch.ones(self.d_inner // 2, device=device))
#         self.D._no_weight_decay = True

#         # Output projection
#         self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

#         # 1D Convolutions
#         self.conv1d_x = nn.Conv1d(
#             in_channels=self.d_inner // 2,
#             out_channels=self.d_inner // 2,
#             bias=conv_bias,
#             kernel_size=d_conv,
#             groups=self.d_inner // 2,
#             **factory_kwargs,
#         )
#         self.conv1d_z = nn.Conv1d(
#             in_channels=self.d_inner // 2,
#             out_channels=self.d_inner // 2,
#             bias=conv_bias,
#             kernel_size=d_conv,
#             groups=self.d_inner // 2,
#             **factory_kwargs,
#         )


#         # --- 新增：动态 GCN (专门给 Spatial 模式用) ---
#         self.gcn_x = DynamicGCN(channels=self.d_inner // 2, num_joints=17,factory_kwargs=factory_kwargs)
#         self.gcn_z = DynamicGCN(channels=self.d_inner // 2, num_joints=17,factory_kwargs=factory_kwargs)


#     def forward(self, hidden_states):
#         B, T, J, C = hidden_states.shape

#         # 模式分支处理
#         if self.mode == 'spatial':
#             # 空间模式: 处理每个时间步内的关节关系
#             hidden_states = rearrange(hidden_states, 'b t j c -> (b t) j c')
#             seqlen = J
#         elif self.mode == 'temporal':
#             # 时间模式: 处理每个关节的时间序列
#             hidden_states = rearrange(hidden_states, 'b t j c -> (b j) t c')
#             seqlen = T
#         else:
#             raise ValueError(f"Invalid mode: {self.mode}")

#         # 投影处理
#         xz = self.in_proj(hidden_states)
#         xz = rearrange(xz, "b l d -> b d l")
#         x, z = xz.chunk(2, dim=1)

#         # 卷积处理
#         A = -torch.exp(self.A_log.float())
        
        
#         # 根据模式选择不同的处理路径
#         if self.mode == 'spatial':
#             x = self.gcn_x(x)
#             z = self.gcn_z(z)
#         elif self.mode == 'temporal':
#             x = F.silu(F.conv1d(x, self.conv1d_x.weight, self.conv1d_x.bias, padding='same', groups=self.d_inner // 2))
#             z = F.silu(F.conv1d(z, self.conv1d_z.weight, self.conv1d_z.bias, padding='same', groups=self.d_inner // 2))



#         x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
#         dt, B_param, C_param = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
#         dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=seqlen)
#         B_param = rearrange(B_param, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
#         C_param = rearrange(C_param, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
#         # print(x.shape[-1])
#         # 选择性扫描
#         y = selective_scan_fn(x, dt, A, B_param, C_param, self.D.float(), z=None,
#                               delta_bias=self.dt_proj.bias.float(), delta_softplus=True)

#         # 输出处理
#         y = torch.cat([y, z], dim=1)
#         y = rearrange(y, "b d l -> b l d")
#         out = self.out_proj(y)

#         # 恢复原始维度
#         if self.mode == 'spatial':
#             out = rearrange(out, '(b t) j c -> b t j c', b=B, t=T)
#         elif self.mode == 'temporal':
#             out = rearrange(out, '(b j) t c -> b t j c', b=B, j=J)

#         return out

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, repeat
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

# ==========================================================
# 异构组件 A：动态自适应图卷积 (带物理骨架 Hard Mask)
# ==========================================================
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
        
        # 核心：施加物理先验掩码。不相连的地方变成 -inf
        masked_adj = self.adj + self.inf_mask 
        
        # Softmax 归一化：-inf 的地方概率会被压缩为绝对的 0
        adj_normalized = F.softmax(masked_adj, dim=-1)
        
        # 空间路由 (只有物理相连的节点才会交换信息)
        x_mixed = torch.einsum('bcj, jk -> bck', x, adj_normalized)
        x_res = x + x_mixed 

        out = self.conv(x_res)
        return self.act(out)
    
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

        # 投影层
        self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)
        self.x_proj = nn.Linear(
            self.d_inner // 2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner // 2, bias=True, **factory_kwargs)

        # 初始化 dt_proj 权重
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

        # 1D 卷积 (修复了 GPT 提到的 bias=conv_bias // 2 的 Bug)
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

        # ==========================================================
        # 空间模式专属：并联 GCN 及 可学习门控 (Learnable Gates)
        # ==========================================================
        if self.mode == 'spatial':
            self.gcn_x = DynamicGCN(channels=self.d_inner // 2, num_joints=17, factory_kwargs=factory_kwargs)
            self.gcn_z = DynamicGCN(channels=self.d_inner // 2, num_joints=17, factory_kwargs=factory_kwargs)
            
            # ==========================================
            # 核心升级：通道级可学习门控 (Channel-wise Gate)
            # 形状设为 [Channels, 1, 1]，完美广播到 [B*T, C, J]
            # ==========================================
            channels = self.d_inner // 2
            self.gate_x = nn.Parameter(torch.full((channels, 1, 1), -2.0, **factory_kwargs))
            self.gate_z = nn.Parameter(torch.full((channels, 1, 1), -2.0, **factory_kwargs))

    def forward(self, hidden_states):
        B, T, J, C = hidden_states.shape

        # 1. 维度重排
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
            alpha_x = torch.sigmoid(self.gate_x).unsqueeze(-1).unsqueeze(-1)
            alpha_z = torch.sigmoid(self.gate_z).unsqueeze(-1).unsqueeze(-1)
            
            # 主干特征融合
            x = x + alpha_x * gcn_feat_x
            z = z + alpha_z * gcn_feat_z
            
        elif self.mode == 'temporal':
            # 时间模式保持原版的局部 1D 卷积
            x = F.silu(F.conv1d(x, self.conv1d_x.weight, self.conv1d_x.bias, padding='same', groups=self.d_inner // 2))
            z = F.silu(F.conv1d(z, self.conv1d_z.weight, self.conv1d_z.bias, padding='same', groups=self.d_inner // 2))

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
    
