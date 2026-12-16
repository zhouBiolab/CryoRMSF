"""A5 network and pooling. Module names match the bundled checkpoint."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PATCH_SIZE = 8
HALO = 8
PATCH_WIDTH = PATCH_SIZE + 2 * HALO
FEATURE_DIM = 54


class EncoderAdapter3D(nn.Module):
    """
    Residual adapter applied after an encoder convolutional block.

    The 1x1x1 convolutional branch follows the residual adapter idea of
    Rebuffi et al. (NeurIPS 2017). Zero initialization of the up-projection
    makes the adapter an identity mapping at the start of fine-tuning.

    Both input and output have shape (B, C, D, H, W).
    The branch has 2*C*r + r + C parameters; A5 uses rank 16.
    """
    def __init__(self, channels: int, r: int = 4):
        super().__init__()
        self.down = nn.Conv3d(channels, r, kernel_size=1, bias=True)
        self.act  = nn.GELU()
        self.up   = nn.Conv3d(r, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(self.act(self.down(x)))


class SE3D(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        hidden = max(1, ch // r)
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Conv3d(ch, hidden, 1)
        self.fc2 = nn.Conv3d(hidden, ch, 1)
        self.act = nn.Sigmoid()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        w = self.gap(x)
        w = self.relu(self.fc1(w))
        w = self.act(self.fc2(w))
        return x * w


def conv_block(in_ch, out_ch, k=3, p=1, dropout_p=0.0):
    layers = [
        nn.Conv3d(in_ch, out_ch, k, padding=p, bias=False),
        nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
        nn.LeakyReLU(inplace=True),
        nn.Conv3d(out_ch, out_ch, k, padding=p, bias=False),
        nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
        nn.LeakyReLU(inplace=True),
        SE3D(out_ch, r=8),
    ]
    if dropout_p > 0:
        layers.append(nn.Dropout3d(p=dropout_p, inplace=False))
    return nn.Sequential(*layers)


class UpTri(nn.Module):
    """
    U-Net++ upsampling block.

    Upsample the deeper feature map to match the skip map, concatenate
    along the channel axis, and apply a convolutional block.
    """

    def __init__(self, in_ch_down: int, in_ch_skip: int, out_ch: int, dropout_p: float = 0.0):
        super().__init__()
        self.out_ch = out_ch
        self.in_ch_down = in_ch_down
        self.in_ch_skip = in_ch_skip

        # conv_block(in_ch, out_ch, dropout_p=...)
        self.conv = conv_block(in_ch_down + in_ch_skip, out_ch, dropout_p=dropout_p)

    def forward(self, x_down: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        """
        x_down: deeper features of shape (B, C_down, D1, H1, W1).
        x_skip: skip features of shape (B, C_skip, D2, H2, W2).
        """
        # Match the skip map's spatial dimensions.
        if x_down.shape[2:] != x_skip.shape[2:]:
            x_down = F.interpolate(
                x_down,
                size=x_skip.shape[2:],
                mode="trilinear",
                align_corners=False,
            )

        x = torch.cat([x_down, x_skip], dim=1)  # (B, C_down + C_skip, D, H, W)
        x = self.conv(x)
        return x


class StructCond(nn.Module):
    """Map residue features (B, F) to per-channel FiLM scale and shift."""

    def __init__(self, feat_dim: int, out_channels: int, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 2 * out_channels),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, feat: torch.Tensor):
        """
        feat: (B, F)
        Returns:
          gamma: (B, C, 1, 1, 1)
          beta:  (B, C, 1, 1, 1)
        """
        gb = self.mlp(feat)  # (B, 2C)
        gamma, beta = gb.chunk(2, dim=1)  # (B, C), (B, C)

        # Bound both FiLM modulation terms.
        gamma = torch.tanh(gamma)
        beta = torch.tanh(beta)

        gamma = gamma.view(gamma.size(0), gamma.size(1), 1, 1, 1)
        beta = beta.view(beta.size(0), beta.size(1), 1, 1, 1)
        return gamma, beta


class UNetPP3D_DS(nn.Module):
    def __init__(self):
        super().__init__()
        in_ch, dropout_p, up_drop = 2, 0.30, 0.25
        ch1, ch2, ch3, ch4, ch5 = 8, 16, 32, 64, 128
        for i, channels in enumerate((ch1, ch2, ch3, ch4, ch5), 1):
            setattr(self, f"cond_ch{i}", StructCond(FEATURE_DIM, channels))

        # Encoder
        self.conv00 = conv_block(in_ch, ch1, dropout_p=dropout_p * 0.0)
        self.pool0 = nn.MaxPool3d(2)
        self.conv10 = conv_block(ch1, ch2, dropout_p=dropout_p * 0.05)
        self.pool1 = nn.MaxPool3d(2)
        self.conv20 = conv_block(ch2, ch3, dropout_p=dropout_p * 0.10)
        self.pool2 = nn.MaxPool3d(2)
        self.conv30 = conv_block(ch3, ch4, dropout_p=dropout_p)
        self.pool3 = nn.MaxPool3d(2)
        self.conv40_in = conv_block(ch4, ch5, dropout_p=dropout_p)

        # Decoder / UNet++

        # First U-Net++ decoder column.
        self.up01 = UpTri(ch2, ch1, ch1, dropout_p=up_drop)  # x10 -> x01，skip: x00
        self.up11 = UpTri(ch3, ch2, ch2, dropout_p=up_drop)  # x20 -> x11，skip: x10
        self.up21 = UpTri(ch4, ch3, ch3, dropout_p=up_drop)  # x30 -> x21，skip: x20
        self.up31 = UpTri(ch5, ch4, ch4, dropout_p=up_drop)  # x40 -> x31，skip: x30

        # Second U-Net++ decoder column.
        self.up02 = UpTri(ch2, 2 * ch1, ch1, dropout_p=up_drop)  # x11 -> x02，skip: [x00, x01]
        self.up12 = UpTri(ch3, 2 * ch2, ch2, dropout_p=up_drop)  # x21 -> x12，skip: [x10, x11]
        self.up22 = UpTri(ch4, 2 * ch3, ch3, dropout_p=up_drop)  # x31 -> x22，skip: [x20, x21]

        # Third U-Net++ decoder column.
        self.up03 = UpTri(ch2, 3 * ch1, ch1, dropout_p=up_drop)  # x12 -> x03，skip: [x00, x01, x02]
        self.up13 = UpTri(ch3, 3 * ch2, ch2, dropout_p=up_drop)  # x22 -> x13，skip: [x10, x11, x12]

        # Fourth U-Net++ decoder column.
        self.up04 = UpTri(ch2, 4 * ch1, ch1, dropout_p=up_drop)  # x13 -> x04，skip: [x00, x01, x02, x03]

        # Keep the training heads for strict checkpoint loading only.
        self.head01 = nn.Conv3d(ch1, 1, 1)
        self.head02 = nn.Conv3d(ch1, 1, 1)
        self.head03 = nn.Conv3d(ch1, 1, 1)
        self.head04 = nn.Conv3d(ch1, 1, 1)
        self.attn_head = nn.Conv3d(ch1, 1, 1)
        # Preserve the five adapter module names from the A5 state dict.
        for i, channels in enumerate((ch1, ch2, ch3, ch4, ch5)):
            setattr(self, f"_enc_adapter{i}", EncoderAdapter3D(channels, r=16))

    def _apply_film(self, x, cond, struct_feat):
        gamma, beta = cond(struct_feat)
        return x * (1.0 + 0.1 * gamma) + 0.1 * beta

    def forward(self, x: torch.Tensor, struct_feat: torch.Tensor):
        # ----- Encoder -----
        x00 = self._enc_adapter0(self.conv00(x))
        x00 = self._apply_film(x00, self.cond_ch1, struct_feat)

        x10 = self._enc_adapter1(self.conv10(self.pool0(x00)))
        x10 = self._apply_film(x10, self.cond_ch2, struct_feat)

        x20 = self._enc_adapter2(self.conv20(self.pool1(x10)))
        x20 = self._apply_film(x20, self.cond_ch3, struct_feat)

        x30 = self._enc_adapter3(self.conv30(self.pool2(x20)))
        x30 = self._apply_film(x30, self.cond_ch4, struct_feat)

        x40 = self._enc_adapter4(self.conv40_in(self.pool3(x30)))
        x40 = self._apply_film(x40, self.cond_ch5, struct_feat)

        # ----- Decoder / UNet++ -----
        x01 = self.up01(x10, x00)
        x01 = self._apply_film(x01, self.cond_ch1, struct_feat)

        x11 = self.up11(x20, x10)
        x11 = self._apply_film(x11, self.cond_ch2, struct_feat)

        x21 = self.up21(x30, x20)
        x21 = self._apply_film(x21, self.cond_ch3, struct_feat)

        x31 = self.up31(x40, x30)
        x31 = self._apply_film(x31, self.cond_ch4, struct_feat)

        x02 = self.up02(x11, torch.cat([x00, x01], dim=1))
        x02 = self._apply_film(x02, self.cond_ch1, struct_feat)

        x12 = self.up12(x21, torch.cat([x10, x11], dim=1))
        x12 = self._apply_film(x12, self.cond_ch2, struct_feat)

        x22 = self.up22(x31, torch.cat([x20, x21], dim=1))
        x22 = self._apply_film(x22, self.cond_ch3, struct_feat)

        x03 = self.up03(x12, torch.cat([x00, x01, x02], dim=1))
        x03 = self._apply_film(x03, self.cond_ch1, struct_feat)

        x13 = self.up13(x22, torch.cat([x10, x11, x12], dim=1))
        x13 = self._apply_film(x13, self.cond_ch2, struct_feat)

        x04 = self.up04(x13, torch.cat([x00, x01, x02, x03], dim=1))
        x04 = self._apply_film(x04, self.cond_ch1, struct_feat)

        return self.head04(x04), F.softplus(self.attn_head(x04))


def pool(volume, attention, center):
    core = slice(HALO, HALO + PATCH_SIZE)
    weights = (attention * center + 1e-8)[:, :, core, core, core]
    weights = weights / (weights.sum(dim=(2, 3, 4), keepdim=True) + 1e-8)
    return (volume[:, :, core, core, core] * weights).sum(dim=(2, 3, 4))


def up_to_total(x, total_size):
    return F.interpolate(x, size=(total_size, total_size, total_size),
                         mode="trilinear", align_corners=False)


def center_gaussian(size: int = PATCH_SIZE, sigma: float = 1.5):
    z = np.arange(size, dtype=np.float32)
    zz, yy, xx = np.meshgrid(z, z, z, indexing="ij")
    c = (size - 1) / 2.0
    d2 = (xx - c) ** 2 + (yy - c) ** 2 + (zz - c) ** 2
    return np.exp(-0.5 * d2 / (sigma ** 2)).astype(np.float32)


def load_a5(checkpoint_path, device):
    model = UNetPP3D_DS().to(device=device, memory_format=torch.channels_last_3d)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model", state), strict=True)
    return model.eval()
