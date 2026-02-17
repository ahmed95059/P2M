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
