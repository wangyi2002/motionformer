# mamba-双流并行 空间gcn+时间mamba
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from timm.models.layers import DropPath
import math
from einops import rearrange, repeat


import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange, repeat
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from timm.models.layers import DropPath


class ImprovedDynamicGCN(nn.Module):
    def __init__(self, channels, num_joints=17):
        super().__init__()
        adj_prior = torch.zeros(num_joints, num_joints)
        skeleton = [
            (0, 1), (1, 2), (2, 3),        
            (0, 4), (4, 5), (5, 6),        
            (0, 7), (7, 8), (8, 9), (9, 10),
            (8, 11), (11, 12), (12, 13),   
            (8, 14), (14, 15), (15, 16)    
        ]

        for i, j in skeleton:
            adj_prior[i, j] = 1.0
            adj_prior[j, i] = 1.0
        adj_prior = adj_prior + torch.eye(num_joints)
        
        self.adj_learnable = nn.Parameter(torch.randn(num_joints, num_joints) * 0.01)
        self.register_buffer('adj_prior', adj_prior)
        
        self.fc1 = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.fc2 = nn.Conv1d(channels * 2, channels, kernel_size=1)
        self.act = nn.GELU() 
        

    def forward(self, x):
        adj = self.adj_prior + self.adj_learnable
        adj_normalized = F.softmax(adj, dim=-1)
        
        x_mixed = torch.einsum('bcj, jk -> bck', x, adj_normalized)
        
        # 跨通道高维映射 (恢复你丢失的参数容量)
        out = self.fc1(x_mixed)
        out = self.act(out)
        out = self.fc2(out)
        
        return out + x 


#
class TemporalMamba(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=4,
            expand=2,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            conv_bias=True,
            bias=False,
            device=None,
            dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        # Projection layers
        self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)
        self.x_proj = nn.Linear(
            self.d_inner // 2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner // 2, bias=True, **factory_kwargs)

        # Initialize dt_proj weights (极其关键的数学初始化)
        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt_proj bias (控制 SSM 离散化步长)
        dt = torch.exp(
            torch.rand(self.d_inner // 2, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True

        # State parameters (A 和 D 矩阵的初始化)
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
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner // 2,
            out_channels=self.d_inner // 2,
            bias=conv_bias,
            kernel_size=d_conv,
            padding='same',
            groups=self.d_inner // 2,
            **factory_kwargs,
        )

        
    def forward(self, x):
        # x shape: [B*J, T, C]
        _, seqlen, _ = x.shape
        xz = self.in_proj(x)
        xz = rearrange(xz, "b l d -> b d l")
        x_m, z_m = xz.chunk(2, dim=1)
        
        x_m = F.silu(self.conv1d(x_m))
        
        x_dbl = self.x_proj(rearrange(x_m, "b d l -> (b l) d"))
        dt, B_param, C_param = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=seqlen)
        B_param = rearrange(B_param, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C_param = rearrange(C_param, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        
        A = -torch.exp(self.A_log.float())
        y = selective_scan_fn(x_m, dt, A, B_param, C_param, self.D.float(), z=None, delta_bias=self.dt_proj.bias.float(), delta_softplus=True)
        
        y = torch.cat([y, F.silu(z_m)], dim=1)
        y = rearrange(y, "b d l -> b l d")
        return self.out_proj(y)




class ParallelGraphMambaBlock(nn.Module):
    # 接收了外部传入的超参数，并透传给 Mamba
    def __init__(self, d_model, drop_path=0., d_state=16, d_conv=3, expand=1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.spatial_gcn = ImprovedDynamicGCN(channels=d_model)
       
        self.temporal_mamba = TemporalMamba(
            d_model=d_model, 
            d_state=d_state, 
            d_conv=d_conv, 
            expand=expand
        )
        self.s=nn.Parameter(torch.randn(1,1,1,d_model)*0.5 )
        self.t=nn.Parameter(torch.randn(1,1,1,d_model)*0.5 )
        
        self.fusion_weights = nn.Linear(d_model * 2, 2)
        
        self.norm3 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(0.1)
        )
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        B, T, J, C = x.shape
        
        x_spatial = self.norm1(x)
        x_spatial = rearrange(x_spatial, 'b t j c -> (b t) c j')
        out_spatial = self.spatial_gcn(x_spatial)
        out_spatial = rearrange(out_spatial, '(b t) c j -> b t j c', b=B, t=T)
        
        x_temporal = self.norm2(x)
        x_temporal = rearrange(x_temporal, 'b t j c -> (b j) t c')
        out_temporal = self.temporal_mamba(x_temporal)
        out_temporal = rearrange(out_temporal, '(b j) t c -> b t j c', b=B, j=J)
        
        
        out_fused = self.s* out_spatial + self.t* out_temporal
        
        x = x + self.drop_path(out_fused)
        x = x + self.drop_path(self.mlp(self.norm3(x)))
        
        return x