import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


class ResBlock(nn.Module):
    """Residual block with SE channel attention."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.se = SEBlock(channels, reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.conv1(x))
        out = self.conv2(out)
        out = self.se(out)
        return out + x


class SpectralRefineBlock(nn.Module):
    """1x1 convolutions to learn cross-band correlations."""

    def __init__(self, bands: int = 4, mid: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(bands, mid, 1),
            nn.GELU(),
            nn.Conv2d(mid, bands, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class AdapterNetV2(nn.Module):
    """Enhanced residual adapter with attention and spectral refinement.

    Input: concat(SR_base, LR_up) => 8ch
    Output: residual 4ch
    """

    def __init__(
        self,
        in_ch: int = 8,
        mid: int = 128,
        out_ch: int = 4,
        num_blocks: int = 6,
        se_reduction: int = 8,
        spectral_mid: int = 32,
    ):
        super().__init__()
        self.head = nn.Conv2d(in_ch, mid, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(mid, se_reduction) for _ in range(num_blocks)])
        self.tail = nn.Sequential(
            nn.Conv2d(mid, mid // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(mid // 2, out_ch, 3, padding=1),
        )
        self.spectral = SpectralRefineBlock(bands=out_ch, mid=spectral_mid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        feat = self.body(feat) + feat  # global skip
        residual = self.tail(feat)
        residual = self.spectral(residual)
        return residual
