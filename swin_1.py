import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.swin_transformer_v2 import SwinTransformerV2Stage

def tuple_div(x1, x2):
    return tuple([a // b for a, b in zip(x1, x2)])

class ISOX(nn.Module):
    def __init__(
            self,
            input_time: int = 8,
            var_type_num: tuple[int, int, int] = (20, 9, 3),
            output_num: int = 1,
            padded_data_size: tuple[int, int] = (76, 144),
            block_num: tuple[int, int] = (2, 6),
            hidden_dim: int = 256,
            num_heads: tuple[int, int] = (8, 16),
            mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.var_num = sum(var_type_num)
        self.hidden_dim = hidden_dim
        
        # Data dimensions for different stages
        self.size_stage1 = [*padded_data_size]
        self.size_stage2 = [*(tuple_div(padded_data_size, (2, 2)))]

        # Model Components
        self.input_layer = PatchEmbedding(input_time, hidden_dim, self.var_num)
        
        # Backbone (Symmetric U-Net style)
        self.layer1 = SwinTransformerV2Stage(hidden_dim, hidden_dim, self.size_stage1, block_num[0], num_heads[0], 2, mlp_ratio=mlp_ratio)
        self.downsample = DownSample(hidden_dim)
        
        self.layer2 = SwinTransformerV2Stage(hidden_dim * 2, hidden_dim * 2, self.size_stage2, block_num[1], num_heads[1], 2, mlp_ratio=mlp_ratio)
        self.layer3 = SwinTransformerV2Stage(hidden_dim * 2, hidden_dim * 2, self.size_stage2, block_num[1], num_heads[1], 2, mlp_ratio=mlp_ratio)
        
        self.upsample = UpSample(hidden_dim * 2, hidden_dim)
        self.layer4 = SwinTransformerV2Stage(hidden_dim, hidden_dim, self.size_stage1, block_num[0], num_heads[0], 2, mlp_ratio=mlp_ratio)

        self.output_layer = PatchRecovery(output_num, hidden_dim * 2)

    def forward(self, x):
        # Stage 1: Embedding and Initial Processing
        x = self.input_layer(x)
        x = self.layer1(x)
        skip_connection = x

        # Stage 2: Downsample and Bottleneck
        x = self.downsample(x, self.size_stage1)
        x = self.layer2(x)
        x = self.layer3(x)

        # Stage 3: Upsample and Reconstruction
        x = self.upsample(x, self.size_stage2)
        x = self.layer4(x)
        
        # Concatenate skip connection (Channel-wise)
        x = torch.cat([skip_connection, x], dim=3)
        return self.output_layer(x, self.size_stage1)

class PatchEmbedding(nn.Module):
    def __init__(self, input_time, total_dim, var_num):
        super().__init__()
        self.proj = nn.Conv2d(input_time * var_num, total_dim, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.norm = nn.LayerNorm(total_dim)

    def forward(self, x):
        # Pad to be dividable by 4
        x = F.pad(x, (0, 0, 2, 1, 0, 0), mode='constant', value=0)

        # Flatten: [B, T, C, H, W] -> [B, T*C, H, W]
        x = x.reshape(x.shape[0], x.shape[1] * x.shape[2], x.shape[3], x.shape[4])
        x = self.proj(x)
        
        # Flatten for Transformer blocks: [B, D, H, W] -> [B, H*W, D]
        x = x.permute(0, 2, 3, 1)
        return self.norm(x)

class DownSample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.linear = nn.Linear(4 * dim, 2 * dim, bias=False)
    
    def forward(self, x, data_size):
        B, _, _, C = x.shape
        H, W = data_size
        # Spatial merging (Pixel Unshuffle style)
        x = x.view(B, H // 2, 2, W // 2, 2, C)
        x = x.permute(0, 1, 3, 2, 4, 5).flatten(3, 5)
        return self.linear(self.norm(x))

class UpSample(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, output_dim * 4, bias=False)
        self.linear2 = nn.Linear(output_dim, output_dim, bias=False)
        self.norm = nn.LayerNorm(output_dim)
    
    def forward(self, x, data_size_2):
        x = self.linear1(x)
        B, _, _, C = x.shape
        H, W = data_size_2
        
        # Spatial expansion (Pixel Shuffle style)
        x = x.view(B, H, W, 2, 2, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, H * 2, W * 2, C // 4) # Back to seq format
        return self.linear2(self.norm(x))

class PatchRecovery(nn.Module):
    def __init__(self, output_num, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, output_num, kernel_size=1)
      
    def forward(self, x, data_size):
        B, _, _, C = x.shape
        # [B, H, W, C] -> [B, C, H, W]
        x = x.permute(0, 3, 1, 2)
        return self.conv(x)[:, :, 2:-1, :]