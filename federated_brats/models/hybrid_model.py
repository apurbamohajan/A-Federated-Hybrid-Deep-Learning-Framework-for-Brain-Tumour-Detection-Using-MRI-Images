import torch
import torch.nn as nn
from federated_brats.models.baseline_cnn import ConvBlock


class PatchEmbedding3D(nn.Module):
    """Flatten spatial dims of CNN feature map into a token sequence."""

    def forward(self, x):
        B, C, H, W, D = x.shape
        tokens = x.flatten(2).permute(0, 2, 1)   # (B, H*W*D, C)
        return tokens, (H, W, D)


class TransformerBottleneck(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8, depth=4, dropout=0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,          # pre-norm for stability
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm    = nn.LayerNorm(embed_dim)

    def forward(self, tokens):
        return self.norm(self.encoder(tokens))


class HybridSegNet(nn.Module):
    """
    CNN Encoder → Transformer Bottleneck → CNN Decoder
    Proposed model — Experiment E3.
    """

    def __init__(self, in_ch=4, num_classes=4, embed_dim=256, num_heads=8, depth=4):
        super().__init__()
        self.pool = nn.MaxPool3d(2)

        # ── CNN Encoder ────────────────────────────────────────────────────
        self.enc1 = ConvBlock(in_ch, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)
        self.enc4 = ConvBlock(128, embed_dim)

        # ── Transformer Bottleneck ─────────────────────────────────────────
        self.patch_embed = PatchEmbedding3D()
        self.transformer = TransformerBottleneck(embed_dim, num_heads, depth)

        # ── CNN Decoder ────────────────────────────────────────────────────
        self.up3  = nn.ConvTranspose3d(embed_dim, 128, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(256, 128)
        self.up2  = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(128, 64)
        self.up1  = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(64, 32)

        self.out  = nn.Conv3d(32, num_classes, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Transformer
        tokens, (H, W, D) = self.patch_embed(e4)
        tokens = self.transformer(tokens)
        B, C = e4.shape[:2]
        e4t = tokens.permute(0, 2, 1).view(B, C, H, W, D)

        # Decoder with skip connections
        d3 = self.dec3(torch.cat([self.up3(e4t), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3),  e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2),  e1], dim=1))
        return self.out(d1)
