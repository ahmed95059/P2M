import torch
import torch.nn as nn
import torch.nn.functional as F


class FFTLoss(nn.Module):
    """Frequency-domain L1 loss on magnitude spectrum."""

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        device_type = sr.device.type if sr.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            sr32 = sr.float()
            hr32 = hr.float()
            sr_fft = torch.fft.rfft2(sr32)
            hr_fft = torch.fft.rfft2(hr32)
            return F.l1_loss(sr_fft.abs(), hr_fft.abs())


class GradientLoss(nn.Module):
    """Edge-preservation loss using Sobel gradients."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        ky = kx.T.contiguous()
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        device_type = sr.device.type if sr.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            sr32 = sr.float()
            hr32 = hr.float()
            loss = torch.tensor(0.0, device=sr.device, dtype=torch.float32)
            for c in range(sr32.shape[1]):
                sr_gx = F.conv2d(sr32[:, c : c + 1], self.kx.float(), padding=1)
                sr_gy = F.conv2d(sr32[:, c : c + 1], self.ky.float(), padding=1)
                hr_gx = F.conv2d(hr32[:, c : c + 1], self.kx.float(), padding=1)
                hr_gy = F.conv2d(hr32[:, c : c + 1], self.ky.float(), padding=1)
                loss = loss + F.l1_loss(sr_gx, hr_gx) + F.l1_loss(sr_gy, hr_gy)
            return loss / sr32.shape[1]


class BandCorrelationLoss(nn.Module):
    """Penalise deviation in inter-band correlation structure."""

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        device_type = sr.device.type if sr.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            sr32 = sr.float()
            hr32 = hr.float()
            b, c, h, w = sr32.shape
            n = h * w
            sr_flat = sr32.reshape(b, c, n)
            hr_flat = hr32.reshape(b, c, n)
            sr_corr = torch.bmm(sr_flat, sr_flat.transpose(1, 2)) / float(n)
            hr_corr = torch.bmm(hr_flat, hr_flat.transpose(1, 2)) / float(n)
            return F.mse_loss(sr_corr, hr_corr)
