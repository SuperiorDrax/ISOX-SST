import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from timm.models.swin_transformer_v2 import SwinTransformerV2Stage
# from var_aggregator import GraphAggregation
from physics_block_2 import BidirectionalPhysicsBlock

def tuple_div(x1, x2):
    return tuple([a // b for a, b in zip(x1, x2)])

class ISOX(nn.Module):
    def __init__(
            self,
            input_time: int = 6,
            var_type_num: tuple[int, int, int] = (20, 9, 3),
            output_num: int = 1,
            padded_data_size: tuple[int, int] = (76, 144),
            block_num: tuple[int, int] = (2, 6),
            hidden_dim: int = 256,
            patch_sizes: tuple[int, ...] = (1, 3, 7, 15),
            num_heads: tuple[int, int] = (8, 16),
            mlp_ratio: float = 4.0,
            f_adj: torch.Tensor = None,
            b_adj: torch.Tensor = None,
            order: int = 2,
            integration_time: float = 0.4,
    ):
        super().__init__()
        self.input_time = input_time
        self.var_num = sum(var_type_num)
        self.hidden_dim = hidden_dim

        # Initialize adjacency matrix
        self.f_adj = torch.eye(self.var_num) if f_adj is None else f_adj
        self.b_adj = torch.eye(self.var_num) if b_adj is None else b_adj
        
        # Data dimensions for different stages
        self.size_stage1 = [*padded_data_size]
        self.size_stage2 = [*(tuple_div(padded_data_size, (2, 2)))]

        # Automatic Patch Dimension Calculation
        patch_dims = [hidden_dim // (2 ** i if i == len(patch_sizes) - 1 else 2 ** (i + 1)) 
                      for i in range(len(patch_sizes))]

        # Model Components
        # self.var_agg = GraphAggregation(self.input_time, self.f_adj, self.b_adj, order=order)
        self.input_layer = PatchEmbedding(patch_sizes, patch_dims, input_time, hidden_dim, var_type_num)
        self.sh_embed = SphericalHarmonicEmbedding(self.size_stage1, hidden_dim)
        self.bi_physics = BidirectionalPhysicsBlock(self.size_stage1, hidden_dim, integration_time=integration_time)
        
        # Backbone (Symmetric U-Net style)
        self.layer1 = SwinTransformerV2Stage(hidden_dim, hidden_dim, self.size_stage1, block_num[0], num_heads[0], 2, mlp_ratio=mlp_ratio)
        self.downsample = DownSample(hidden_dim)
        
        self.layer2 = SwinTransformerV2Stage(hidden_dim * 2, hidden_dim * 2, self.size_stage2, block_num[1], num_heads[1], 2, mlp_ratio=mlp_ratio)
        self.layer3 = SwinTransformerV2Stage(hidden_dim * 2, hidden_dim * 2, self.size_stage2, block_num[1], num_heads[1], 2, mlp_ratio=mlp_ratio)
        
        self.upsample = UpSample(hidden_dim * 2, hidden_dim)
        self.layer4 = SwinTransformerV2Stage(hidden_dim, hidden_dim, self.size_stage1, block_num[0], num_heads[0], 2, mlp_ratio=mlp_ratio)

        self.output_layer = PatchRecovery(output_num, hidden_dim * 2)

    def forward(self, x):
        # Stage 1: Variable aggregation, incoming [B, T, C, H, W]
        B, T, C, H, W = x.shape
        # x = x.flatten(3, 4).permute(0, 3, 2, 1)
        # x = self.var_agg(x)
        # x = x.permute(0, 3, 2, 1).reshape([B, T, C, H, W])

        # Stage 2: Embedding and Initial Processing
        x = self.input_layer(x)
        x = self.sh_embed(x)
        x = self.bi_physics(x)
        x = self.layer1(x)
        skip_connection = x

        # Stage 3: Downsample and Bottleneck
        x = self.downsample(x, self.size_stage1)
        x = self.layer2(x)
        x = self.layer3(x)

        # Stage 4: Upsample and Reconstruction
        x = self.upsample(x, self.size_stage2)
        x = self.layer4(x)
        
        # Concatenate skip connection (Channel-wise)
        x = torch.cat([skip_connection, x], dim=3)
        return self.output_layer(x, self.size_stage1)

class PatchEmbedding(nn.Module):
    def __init__(self, patch_sizes, patch_dims, input_time, total_dim, var_type_num):
        super().__init__()
        self.patch_sizes = patch_sizes
        self.var_type_num = var_type_num
        self.var_num = sum(var_type_num)
        
        # Create convolution projections
        self.projs = nn.ModuleList([
            nn.Conv2d(input_time * self.var_num, dim, kernel_size=(ps, ps), stride=(1, 1))
            for ps, dim in zip(patch_sizes, patch_dims)
        ])
        
        self.norm = nn.LayerNorm(total_dim)

    def _apply_projections(self, x, projs):
        out_list = []
        for i, conv in enumerate(projs):
            # Circular padding for longitude, constant for latitude
            pad_val = self.patch_sizes[i] // 2
            x_padded = F.pad(x, (pad_val, pad_val, 0, 0, 0, 0), mode='circular')
            x_padded = F.pad(x_padded, (0, 0, pad_val + 2, pad_val + 1, 0, 0), mode='constant', value=0)
            out_list.append(conv(x_padded))
        return torch.cat(out_list, dim=1)

    def forward(self, x):
        # Flatten: [B, T, C, H, W] -> [B, T*C, H, W]
        x = self._apply_projections(x.flatten(1, 2), self.projs)
        
        # Flatten for Transformer blocks: [B, D, H, W] -> [B, H, W, D]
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

class SphericalHarmonicEmbedding(nn.Module):
    """
    Transforms the input data into spherical harmonic-inspired coefficients.
    Uses a learnable alternative to explicit spherical harmonics.
    """

    def __init__(self, img_size, embed_dim):
        super().__init__()
        self.img_size = img_size
        self.embed_dim = embed_dim

        # Initialize position encodings non-in-place
        lat_embed = self._init_latitude_embeddings(img_size[0], embed_dim // 2)
        lon_embed = self._init_longitude_embeddings(img_size[1], embed_dim // 2)

        # Register as parameters
        self.lat_embed = nn.Parameter(lat_embed)
        self.lon_embed = nn.Parameter(lon_embed)

    def _init_latitude_embeddings(self, size, dim):
        """Initialize latitude embeddings with sine/cosine values"""
        embeddings = torch.zeros(size, dim)
        lat_values = torch.linspace(math.pi / 2, -math.pi / 2, size)

        for i in range(dim // 2):
            embeddings[:, 2 * i] = torch.sin((i + 1) * lat_values)
            embeddings[:, 2 * i + 1] = torch.cos((i + 1) * lat_values)

        return embeddings

    def _init_longitude_embeddings(self, size, dim):
        """Initialize longitude embeddings with sine/cosine values"""
        embeddings = torch.zeros(size, dim)
        lon_values = torch.linspace(0, math.pi * 2, size)

        for i in range(dim // 2):
            embeddings[:, 2 * i] = torch.sin((i + 1) * lon_values)
            embeddings[:, 2 * i + 1] = torch.cos((i + 1) * lon_values)

        return embeddings

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [B, H, W, D]
        Returns:
            Embedded tensor of shape [B, H, W, D]
        """
        B, H, W, _ = x.shape

        # Add positional information
        # Expand latitude embeddings for batch dimension
        lat_pos = self.lat_embed.unsqueeze(1).expand(-1, W, -1).unsqueeze(0).expand(B, -1, -1, -1)

        # Simple longitude encoding - use global average
        lon_pos = self.lon_embed.unsqueeze(0).expand(H, -1, -1).unsqueeze(0).expand(B, -1, -1, -1)

        # Combine latitude and longitude information
        pos_embed = torch.cat([lat_pos, lon_pos], dim=-1)

        # Add positional embedding and project
        x_embedded = x + 0.1 * pos_embed

        return x_embedded
