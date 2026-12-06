import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionEmbeddings(nn.Module):
    """Encodes scalar timestep t into a vector using Transformer sinusoidal embeddings."""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResConvBlock(nn.Module):
    """DDPM Residual Block with GroupNorm, SiLU, and Timestep Embedding injection."""
    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int, groups: int = 8, dropout: float = 0.1):
        """Initializes the residual convolutional block.

        Args:
            in_ch (int): Number of input channels.
            out_ch (int): Number of output channels.
            time_emb_dim (int): Dimension of the timestep embedding.
            groups (int, optional): Number of groups for GroupNorm. Defaults to 8.
            dropout (float, optional): Dropout rate. Defaults to 0.1.
        """
        super().__init__()

        # First convolutional block with GroupNorm and SiLU activation
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        # Projects timestep embedding to match out_ch
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_ch)
        )

        # Second convolutional block with GroupNorm, SiLU, and Dropout
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        # Residual connection within the block
        # (1x1 conv for skip connection if channel dimensions differ)
        # Note: This is NOT the skip connection between encoder and decoder; it is internal to the block.
        self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """Forward pass for the residual convolutionalblock.

        Args:
            x (torch.Tensor): Input feature map of shape [B, in_ch, H, W].
            t_emb (torch.Tensor): Timestep embedding of shape [B, time_emb_dim].

        Returns:
            torch.Tensor: Output feature map of shape [B, out_ch, H, W].
        """
        # First convolutional block with GroupNorm and SiLU
        h = self.conv1(self.act1(self.norm1(x)))  # [B, out_ch, H, W]
        
        # Add timestep conditioning across spatial dimensions
        t = self.time_mlp(t_emb)[:, :, None, None] # [B, out_ch, 1, 1] for broadcasting across spatial dimensions
        h = h + t  # [B, out_ch, H, W] after broadcasting

        # Second convolutional block with GroupNorm, SiLU, and Dropout
        h = self.conv2(self.dropout(self.act2(self.norm2(h)))) # [B, out_ch, H, W]

        # Apply the internal residual connection
        return h + self.shortcut(x)


class SelfAttention(nn.Module):
    """2D Multi-Head Self-Attention applied at low spatial resolutions (e.g., 16x16, 8x8)."""
    def __init__(self, channels: int, num_heads: int = 4, groups: int = 8):
        """Initialize the self-attention block.

        Args:
            channels (int): Number of input and output channels.
            num_heads (int): Number of attention heads.
            groups (int): Number of groups for GroupNorm.
        """
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the self-attention block.

        Args:
            x (torch.Tensor): Input feature map of shape [B, C, H, W].

        Returns:
            torch.Tensor: Output feature map of shape [B, C, H, W].
        """
        b, c, h, w = x.shape
        x_norm = self.norm(x)
        # Flatten spatial dimensions and transpose: (B, C, H, W) -> (B, H*W, C)
        # Each spatial position is treated as a token with C-dimensional embedding.
        x_flat = x_norm.view(b, c, h * w).transpose(1, 2) # [B, H*W, C] for attention

        # Apply multi-head self-attention
        attn_out, _ = self.attn(x_flat, x_flat, x_flat) # [B, H*W, C] after attention

        # Reshape back to image grid
        attn_out = attn_out.transpose(1, 2).view(b, c, h, w) # [B, C, H, W] after reshaping back to image grid
        return x + attn_out


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Upsample using nearest-neighbor interpolation followed by a convolution
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class DDPMUNet(nn.Module):
    """
    DDPM U-Net for 64x64x3 images.
    Resolution levels: 64x64 -> 32x32 -> 16x16 (Attn) -> 8x8 (Bottleneck + Attn)
    """
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        channel_mults: tuple = (1, 2, 4, 8),
        num_res_blocks: int = 1,
        attn_resolutions: tuple = (16, 8),
        dropout: float = 0.1
    ):
        """
        Initialize the DDPM U-Net model.

        Args:
            in_channels (int): Number of input channels (default: 3 for RGB images).
            base_channels (int): Number of base channels for the model (default: 64).
            channel_mults (tuple): Multipliers for the number of channels at each resolution level.
            num_res_blocks (int): Number of residual conv blocks per resolution level.
            attn_resolutions (tuple): Resolutions at which to apply self-attention.
            dropout (float): Dropout rate for residual blocks.
        """
        super().__init__()
        time_emb_dim = base_channels * 4

        # 1. Timestep Embedding MLP
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(base_channels),
            nn.Linear(base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # 2. Initial Convolution (64x64x3 -> 64x64x64)
        self.init_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        # 3. Encoder / Downsampling Path
        self.downs = nn.ModuleList()
        ch = base_channels
        curr_res = 64
        skip_channels = [ch]

        for level, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                layers = [ResConvBlock(ch, out_ch, time_emb_dim, dropout=dropout)]
                ch = out_ch
                if curr_res in attn_resolutions:
                    layers.append(SelfAttention(ch))
                self.downs.append(nn.ModuleList(layers))
                skip_channels.append(ch)

            if level != len(channel_mults) - 1:
                self.downs.append(nn.ModuleList([Downsample(ch)]))
                curr_res //= 2
                skip_channels.append(ch)

        # 4. Bottleneck (8x8)
        self.mid_block1 = ResConvBlock(ch, ch, time_emb_dim, dropout=dropout)
        self.mid_attn = SelfAttention(ch)
        self.mid_block2 = ResConvBlock(ch, ch, time_emb_dim, dropout=dropout)

        # 5. Decoder / Upsampling Path
        self.ups = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            for i in range(num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                layers = [ResConvBlock(ch + skip_ch, out_ch, time_emb_dim, dropout=dropout)]
                ch = out_ch
                if curr_res in attn_resolutions:
                    layers.append(SelfAttention(ch))
                if level != 0 and i == num_res_blocks:
                    layers.append(Upsample(ch))
                    curr_res *= 2
                self.ups.append(nn.ModuleList(layers))

        # 6. Final Output Projection (64x64x64 -> 64x64x3)
        self.final_norm = nn.GroupNorm(8, ch)
        self.final_act = nn.SiLU()
        self.final_conv = nn.Conv2d(ch, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)
        h = self.init_conv(x)
        skips = [h]

        # Downsample
        for stage in self.downs:
            for layer in stage:
                h = layer(h, t_emb) if isinstance(layer, ResConvBlock) else layer(h)
            skips.append(h)

        # Bottleneck
        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        # Upsample
        for stage in self.ups:
            h = torch.cat([h, skips.pop()], dim=1)
            for layer in stage:
                h = layer(h, t_emb) if isinstance(layer, ResConvBlock) else layer(h)

        return self.final_conv(self.final_act(self.final_norm(h)))


# Quick Verification
if __name__ == "__main__":
    model = DDPMUNet()
    x_t = torch.randn(4, 3, 64, 64)       # Batch of 4 noisy 64x64 RGB images
    t = torch.randint(0, 1000, (4,))      # Random diffusion timesteps
    predicted_noise = model(x_t, t)
    print(f"Input shape:  {x_t.shape}")
    print(f"Output shape: {predicted_noise.shape}")  # -> torch.Size([4, 3, 64, 64])
