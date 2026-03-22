import math
import torch


@torch.no_grad()
def psnr(sr, hr, data_range: float = 1.0, eps: float = 1e-12):
    mse = torch.mean((sr - hr) ** 2).clamp_min(eps)
    return 20.0 * torch.log10(torch.tensor(data_range, device=sr.device)) - 10.0 * torch.log10(mse)


@torch.no_grad()
def simple_ssim(x, y, data_range: float = 1.0, K1: float = 0.01, K2: float = 0.03):
    c = x.shape[0]
    vals = []
    for i in range(c):
        xc, yc = x[i], y[i]
        mu_x = xc.mean()
        mu_y = yc.mean()
        var_x = ((xc - mu_x) ** 2).mean()
        var_y = ((yc - mu_y) ** 2).mean()
        cov = ((xc - mu_x) * (yc - mu_y)).mean()
        c1 = (K1 * data_range) ** 2
        c2 = (K2 * data_range) ** 2
        vals.append(((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)))
    return torch.stack(vals).mean()


@torch.no_grad()
def sam_deg(sr, hr, eps: float = 1e-8):
    c, h, w = sr.shape
    sr_ = sr.reshape(c, -1).T
    hr_ = hr.reshape(c, -1).T
    dot = (sr_ * hr_).sum(dim=1)
    ns = sr_.norm(dim=1).clamp_min(eps)
    nh = hr_.norm(dim=1).clamp_min(eps)
    cos = (dot / (ns * nh)).clamp(-1 + 1e-6, 1 - 1e-6)
    return torch.acos(cos).mean() * (180.0 / math.pi)


@torch.no_grad()
def ergas(sr, hr, scale: int, eps: float = 1e-8):
    rmse = torch.sqrt(torch.mean((sr - hr) ** 2, dim=(1, 2)).clamp_min(eps))
    mean_hr = torch.mean(hr, dim=(1, 2)).abs().clamp_min(eps)
    return (100.0 / scale) * torch.sqrt(torch.mean((rmse / mean_hr) ** 2))


# Differentiable versions for loss

def sam_deg_loss(sr, hr, eps: float = 1e-8):
    b, c, h, w = sr.shape
    sr_ = sr.permute(0, 2, 3, 1).reshape(-1, c)
    hr_ = hr.permute(0, 2, 3, 1).reshape(-1, c)
    dot = (sr_ * hr_).sum(dim=1)
    ns = sr_.norm(dim=1).clamp_min(eps)
    nh = hr_.norm(dim=1).clamp_min(eps)
    cos = (dot / (ns * nh)).clamp(-1 + 1e-6, 1 - 1e-6)
    return torch.acos(cos).mean() * (180.0 / math.pi)


def ergas_loss(sr, hr, scale: int, eps: float = 1e-8):
    rmse = torch.sqrt(torch.mean((sr - hr) ** 2, dim=(2, 3)).clamp_min(eps))
    mean_hr = torch.mean(hr, dim=(2, 3)).abs().clamp_min(eps)
    return (100.0 / scale) * torch.sqrt(torch.mean((rmse / mean_hr) ** 2, dim=1)).mean()


# ---------------------------------------------------------------------------
# Extended metrics for comprehensive evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def band_correlation_matrix(img):
    """Compute inter-band Pearson correlation matrix. img: (C, H, W)"""
    c, h, w = img.shape
    flat = img.reshape(c, -1)  # (C, N)
    mean = flat.mean(dim=1, keepdim=True)
    centered = flat - mean
    cov = (centered @ centered.T) / (h * w - 1)
    std = centered.std(dim=1).clamp_min(1e-8)
    corr = cov / (std.unsqueeze(1) * std.unsqueeze(0))
    return corr


@torch.no_grad()
def spectral_distortion_index(sr, hr, eps: float = 1e-8):
    """Per-band RMSE normalised by band mean — scalar summary of spectral shift."""
    c, h, w = sr.shape
    rmse = torch.sqrt(torch.mean((sr - hr) ** 2, dim=(1, 2)).clamp_min(eps))
    mean_hr = torch.mean(hr, dim=(1, 2)).abs().clamp_min(eps)
    return (rmse / mean_hr).mean()


@torch.no_grad()
def psd_ratio(sr, hr):
    """Ratio of azimuthally-averaged Power Spectral Densities.

    Returns mean ratio across bands. Values > 1 indicate the SR has more
    high-frequency content than HR (possible hallucination). Values < 1
    indicate the SR is blurrier than HR.
    """
    def _azimuthal_avg(img_2d):
        f = torch.fft.rfft2(img_2d)
        psd = (f.real ** 2 + f.imag ** 2)
        h, w = psd.shape
        cy, cx = h // 2, 0  # rfft2 already halves the last dim
        y = torch.arange(h, device=psd.device).float() - cy
        x = torch.arange(w, device=psd.device).float() - cx
        r = torch.sqrt(y[:, None] ** 2 + x[None, :] ** 2).long()
        max_r = min(h // 2, w)
        avg = torch.zeros(max_r, device=psd.device)
        count = torch.zeros(max_r, device=psd.device)
        mask = r < max_r
        for ri in range(max_r):
            m = r == ri
            if m.any():
                avg[ri] = psd[m].mean()
                count[ri] = 1.0
        return avg, count

    ratios = []
    for c in range(sr.shape[0]):
        sr_psd, _ = _azimuthal_avg(sr[c])
        hr_psd, _ = _azimuthal_avg(hr[c])
        valid = hr_psd > 1e-12
        if valid.any():
            ratios.append((sr_psd[valid] / hr_psd[valid]).mean())
    if ratios:
        return torch.stack(ratios).mean()
    return torch.tensor(1.0, device=sr.device)
