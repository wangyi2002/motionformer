import torch
import torch.nn as nn
from mamba_ssm import Mamba2


class MAM2(nn.Module):
    def __init__(self, d_model, d_state,d_conv,expand,headdim,mode):
        super().__init__()

        self.mode=mode
        self.mamba= Mamba2(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            headdim=headdim,    
        )

    def forward(self, x):
        b, t, j, c = x.shape
        if self.mode == 'temporal':
            x = x.transpose(1, 2).reshape(b * j, t, c)
        elif self.mode == 'spatial':
            x= x.reshape(b * t, j, c)
        x= self.mamba(x)

        
        if self.mode == 'temporal':
           x=x.reshape(b, j, t, c).transpose(1, 2)
            
        elif self.mode == 'spatial':
            x =x.reshape(b, t, j, c)

        return x