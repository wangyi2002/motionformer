import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, repeat
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn


import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicGCN(nn.Module):
    def __init__(self, channels, num_joints=17, factory_kwargs=None):
        super().__init__()
        factory_kwargs = factory_kwargs or {}
        
        # h36m_skeleton = [
        #     (0, 1), (1, 2), (2, 3),  # 右腿
        #     (0, 4), (4, 5), (5, 6),  # 左腿
        #     (0, 7), (7, 8), (8, 9), (9, 10),  # 躯干到头
        #     (8, 11), (11, 12), (12, 13),  # 左臂
        #     (8, 14), (14, 15), (15, 16)   # 右臂
        # ]
        
        # 初始化邻接矩阵 (对角线为1表示自身，有连接的为1)
        adj_init = torch.eye(num_joints, **factory_kwargs)
        noise = torch.randn(num_joints, num_joints, **factory_kwargs) * 0.01
        self.adj = nn.Parameter(adj_init + noise)
        
    
        self.conv = nn.Conv1d(
            in_channels=channels, 
            out_channels=channels, 
            kernel_size=1, 
            groups=channels,  
            **factory_kwargs
        )
        self.act = nn.SiLU()


    def forward(self, x):
        # x shape: [Batch, Channels, Joints]
        
        # 3. 稳定化操作：Softmax 归一化，防止权重爆炸，变成类似 Attention 的概率分布
        adj_normalized = F.softmax(self.adj, dim=-1)
        
        x_mixed = torch.einsum('bcj, jk -> bck', x, adj_normalized)
        x_res = x + x_mixed 

        out = self.conv(x_res)
        return self.act(out)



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

        # Projection layers
        self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)
        self.x_proj = nn.Linear(
            self.d_inner // 2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner // 2, bias=True, **factory_kwargs)

        # Initialize dt_proj weights
        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt_proj bias motionagformer-b-h36m.pth.tr
        dt = torch.exp(
            torch.rand(self.d_inner // 2, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True

        # State parameters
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

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

        # 1D Convolutions
        self.conv1d_x = nn.Conv1d(
            in_channels=self.d_inner // 2,
            out_channels=self.d_inner // 2,
            bias=conv_bias // 2,
            kernel_size=d_conv,
            groups=self.d_inner // 2,
            **factory_kwargs,
        )
        self.conv1d_z = nn.Conv1d(
            in_channels=self.d_inner // 2,
            out_channels=self.d_inner // 2,
            bias=conv_bias // 2,
            kernel_size=d_conv,
            groups=self.d_inner // 2,
            **factory_kwargs,
        )


      #动态 GCN Spatial 
        self.gcn_x = DynamicGCN(channels=self.d_inner // 2, num_joints=17,factory_kwargs=factory_kwargs)
        self.gcn_z = DynamicGCN(channels=self.d_inner // 2, num_joints=17,factory_kwargs=factory_kwargs)

        
        # # 权威双向 Mamba (Vision Mamba, Vim) 标准实现: 反向参数组
        # # ==========================================================
        # # 1. 反向的 1D 卷积 (让局部滑窗也能感知时间倒流)
        # self.conv1d_x_bwd = nn.Conv1d(
        #     in_channels=self.d_inner // 2, out_channels=self.d_inner // 2,
        #     bias=conv_bias // 2, kernel_size=d_conv, groups=self.d_inner // 2, **factory_kwargs
        # )
        
        # # 2. 反向的 x_proj 和 dt_proj
        # self.x_proj_bwd = nn.Linear(
        #     self.d_inner // 2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        # )
        # self.dt_proj_bwd = nn.Linear(self.dt_rank, self.d_inner // 2, bias=True, **factory_kwargs)

        # # 3. 反向 dt 的数学初始化 (必须严格遵守，否则 SSM 会爆炸)
        # dt_bwd = torch.exp(
        #     torch.rand(self.d_inner // 2, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        # ).clamp(min=dt_init_floor)
        # inv_dt_bwd = dt_bwd + torch.log(-torch.expm1(-dt_bwd))
        # with torch.no_grad():
        #     self.dt_proj_bwd.bias.copy_(inv_dt_bwd)
        # self.dt_proj_bwd.bias._no_reinit = True

        # # 4. 反向的状态转移矩阵 A 和 D
        # self.A_log_bwd = nn.Parameter(A_log.clone()) # 使用相同初始值起步
        # self.A_log_bwd._no_weight_decay = True
        # self.D_bwd = nn.Parameter(torch.ones(self.d_inner // 2, device=device))
        # self.D_bwd._no_weight_decay = True
        # # ==========================================================

    # def forward(self, hidden_states):
    #     B, T, J, C = hidden_states.shape

    #     # --- 1. 数据重排与模式确认 ---
    #     if self.mode == 'spatial':
    #         hidden_states = rearrange(hidden_states, 'b t j c -> (b t) j c')
    #         seqlen = J
    #     elif self.mode == 'temporal':
    #         hidden_states = rearrange(hidden_states, 'b t j c -> (b j) t c')
    #         seqlen = T
    #     else:
    #         raise ValueError(f"Invalid mode: {self.mode}")

    #     # --- 2. 初始投影与分支切分 ---
    #     xz = self.in_proj(hidden_states)
    #     xz = rearrange(xz, "b l d -> b d l")
    #     x, z = xz.chunk(2, dim=1)

    #     # --- 3. 核心异构处理流 ---
    #     if self.mode == 'spatial':
    #         # ========================================
    #         # 路径 A：Spatial 模式 (GCN + 单向扫描)
    #         # ========================================
    #         x_out = self.gcn_x(x)
    #         z = self.gcn_z(z)
            
    #         x_dbl = self.x_proj(rearrange(x_out, "b d l -> (b l) d"))
    #         dt, B_param, C_param = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
    #         dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=seqlen)
    #         B_param = rearrange(B_param, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
    #         C_param = rearrange(C_param, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
            
    #         A = -torch.exp(self.A_log.float())
    #         y_scan = selective_scan_fn(x_out, dt, A, B_param, C_param, self.D.float(), z=None,
    #                               delta_bias=self.dt_proj.bias.float(), delta_softplus=True)
    #         x_final = y_scan

    #     elif self.mode == 'temporal':
    #         # ========================================
    #         # 路径 B：Temporal 模式 (Vim 标准双向扫描)
    #         # ========================================
    #         # 【正向分支】
    #         x_fwd = F.silu(F.conv1d(x, self.conv1d_x.weight, self.conv1d_x.bias, padding='same', groups=self.d_inner // 2))
    #         x_dbl_fwd = self.x_proj(rearrange(x_fwd, "b d l -> (b l) d"))
    #         dt_fwd, B_fwd, C_fwd = torch.split(x_dbl_fwd, [self.dt_rank, self.d_state, self.d_state], dim=-1)
    #         dt_fwd = rearrange(self.dt_proj(dt_fwd), "(b l) d -> b d l", l=seqlen)
    #         B_fwd = rearrange(B_fwd, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
    #         C_fwd = rearrange(C_fwd, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
    #         A_fwd = -torch.exp(self.A_log.float())
            
    #         y_fwd = selective_scan_fn(x_fwd, dt_fwd, A_fwd, B_fwd, C_fwd, self.D.float(), z=None,
    #                                   delta_bias=self.dt_proj.bias.float(), delta_softplus=True)

    #         # 【反向分支】在进入 1D Conv 前进行翻转
    #         x_bwd_input = torch.flip(x, dims=[-1])
    #         x_bwd = F.silu(F.conv1d(x_bwd_input, self.conv1d_x_bwd.weight, self.conv1d_x_bwd.bias, padding='same', groups=self.d_inner // 2))
            
    #         x_dbl_bwd = self.x_proj_bwd(rearrange(x_bwd, "b d l -> (b l) d"))
    #         dt_bwd, B_bwd, C_bwd = torch.split(x_dbl_bwd, [self.dt_rank, self.d_state, self.d_state], dim=-1)
    #         dt_bwd = rearrange(self.dt_proj_bwd(dt_bwd), "(b l) d -> b d l", l=seqlen)
    #         B_bwd = rearrange(B_bwd, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
    #         C_bwd = rearrange(C_bwd, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
    #         A_bwd = -torch.exp(self.A_log_bwd.float())
            
    #         y_bwd_flipped = selective_scan_fn(x_bwd, dt_bwd, A_bwd, B_bwd, C_bwd, self.D_bwd.float(), z=None,
    #                                           delta_bias=self.dt_proj_bwd.bias.float(), delta_softplus=True)
    #         # 扫描结束后将结果翻转回正常时序
    #         y_bwd = torch.flip(y_bwd_flipped, dims=[-1])

    #         # 【融合】正反向结果相加
    #         x_final = y_fwd + y_bwd
            
    #         # 【Z门控分支】Temporal 下依然使用 1D 卷积处理门控
    #         z = F.silu(F.conv1d(z, self.conv1d_z.weight, self.conv1d_z.bias, padding='same', groups=self.d_inner // 2))

    #     # --- 4. 门控合并与输出映射 ---
    #     y = torch.cat([x_final, z], dim=1)
    #     y = rearrange(y, "b d l -> b l d")
    #     out = self.out_proj(y)

    #     # --- 5. 还原至 4D 张量 ---
    #     if self.mode == 'spatial':
    #         out = rearrange(out, '(b t) j c -> b t j c', b=B, t=T)
    #     elif self.mode == 'temporal':
    #         out = rearrange(out, '(b j) t c -> b t j c', b=B, j=J)

    #     return out
   
    def forward(self, hidden_states):
        B, T, J, C = hidden_states.shape

        # 模式分支处理
        if self.mode == 'spatial':
            # 空间模式: 处理每个时间步内的关节关系
            hidden_states = rearrange(hidden_states, 'b t j c -> (b t) j c')
            seqlen = J
        elif self.mode == 'temporal':
            # 时间模式: 处理每个关节的时间序列
            hidden_states = rearrange(hidden_states, 'b t j c -> (b j) t c')
            seqlen = T
        else:
            raise ValueError(f"Invalid mode: {self.mode}")

        # 投影处理
        xz = self.in_proj(hidden_states)
        xz = rearrange(xz, "b l d -> b d l")
        x, z = xz.chunk(2, dim=1)

        # 卷积处理
        A = -torch.exp(self.A_log.float())
        
        
        # 根据模式选择不同的处理路径
        if self.mode == 'spatial':
            x = self.gcn_x(x)
            z = self.gcn_z(z)
        elif self.mode == 'temporal':
            x = F.silu(F.conv1d(x, self.conv1d_x.weight, self.conv1d_x.bias, padding='same', groups=self.d_inner // 2))
            z = F.silu(F.conv1d(z, self.conv1d_z.weight, self.conv1d_z.bias, padding='same', groups=self.d_inner // 2))



        x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
        dt, B_param, C_param = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=seqlen)
        B_param = rearrange(B_param, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C_param = rearrange(C_param, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        # print(x.shape[-1])
        # 选择性扫描
        y = selective_scan_fn(x, dt, A, B_param, C_param, self.D.float(), z=None,
                              delta_bias=self.dt_proj.bias.float(), delta_softplus=True)

        # 输出处理
        y = torch.cat([y, z], dim=1)
        y = rearrange(y, "b d l -> b l d")
        out = self.out_proj(y)

        # 恢复原始维度
        if self.mode == 'spatial':
            out = rearrange(out, '(b t) j c -> b t j c', b=B, t=T)
        elif self.mode == 'temporal':
            out = rearrange(out, '(b j) t c -> b t j c', b=B, j=J)

        return out



