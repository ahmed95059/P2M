import torch.nn as nn


class AdapterNet(nn.Module):
    """Residual adapter for RGB+NIR.

    Input: concat(SR_base, LR_up) => 8ch
    Output: residual 4ch
    """

    def __init__(self, in_ch: int = 8, mid: int = 96, out_ch: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(mid, mid, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(mid, mid, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(mid, out_ch, 3, padding=1),
        )

    def forward(self, x):
        return self.net(x)
