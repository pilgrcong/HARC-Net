"""Texture-Routed Local Compensation (TRLC), independent of its optimizer.

Global normalized linear attention is computed once. A shared per-head MLP
uses global covariance summaries plus regional V gradient energy to route
DWC3/5/7 compensation. Regional probabilities, rather than attention, are
interpolated. Fusion is reduce(cat(x,y)) plus TRLC of that reduced feature.
"""
from contextlib import nullcontext

import torch
from torch import nn
import torch.nn.functional as F


ABLATIONS = ("full", "no_local", "single_scale5", "uniform_scales", "fixed_strength")


def _full_precision_context(x):
    if x.device.type in ("cpu", "cuda"):
        return torch.autocast(device_type=x.device.type, enabled=False)
    return nullcontext()


def _accumulation_tensor(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


class TRLC(nn.Module):
    def __init__(self, dim, num_heads=4, bias=True, regional_grid=None, ablation="full"):
        super().__init__()
        if (isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
                or isinstance(num_heads, bool) or not isinstance(num_heads, int)
                or num_heads <= 0 or dim % num_heads):
            raise ValueError("dim must be positive and divisible by positive integer num_heads")
        if regional_grid is not None and (isinstance(regional_grid, bool)
                or not isinstance(regional_grid, int) or regional_grid <= 0):
            raise ValueError("regional_grid must be None or a positive integer")
        if ablation not in ABLATIONS:
            raise ValueError(f"ablation must be one of {ABLATIONS}")
        self.heads, self.eps = num_heads, 1e-6
        self.regional_grid, self.ablation = regional_grid, ablation
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.proj = nn.Conv2d(dim, dim, 1, bias=bias)
        self.dwc = nn.ModuleList([
            nn.Conv2d(dim, dim, k, padding=k // 2, groups=dim, bias=bias)
            for k in (3, 5, 7)
        ])
        # Preserve the established fresh-initialization RNG sequence. This
        # temporary allocation is immediately replaced, never registered or
        # optimized; provenance records the historical construction sequence.
        nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, 4))
        self.act = nn.ELU()
        self.router = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 4))
        self.router_feature_count = 3
        self.active_kernels = (3, 5, 7)
        if ablation == "no_local":
            del self.router
            del self.dwc
            self.router_feature_count = 0
            self.active_kernels = ()
        elif ablation != "full":
            if ablation == "single_scale5":
                self.dwc = nn.ModuleList([self.dwc[1]])
                self.active_kernels = (5,)
            rows = (0, 1, 2) if ablation == "fixed_strength" else (3,)
            original = self.router[2]
            # Pruning must not perturb the caller's generator relative to full.
            with torch.random.fork_rng(devices=[]):
                head = nn.Linear(original.in_features, len(rows), bias=True)
            with torch.no_grad():
                head.weight.copy_(original.weight[list(rows)])
                head.bias.copy_(original.bias[list(rows)])
            self.router[2] = head

    def _to_heads(self, x):
        b, c, h, w = x.shape
        return x.reshape(b, self.heads, c // self.heads, h * w).transpose(-2, -1)

    def rank_stats(self, x):
        """Global rho/kappa of (B,heads,N,D); kappa is not spectral rank."""
        with _full_precision_context(x):
            x = _accumulation_tensor(x)
            x = x - x.mean(2, keepdim=True)
            cov = x.transpose(-2, -1) @ x / max(x.shape[2] - 1, 1)
            d = torch.diagonal(cov, dim1=-2, dim2=-1).clamp_min(self.eps)
            total = cov.pow(2).sum((-2, -1))
            rho = (total - d.pow(2).sum(-1)) / (total + self.eps)
            p = d / (d.sum(-1, keepdim=True) + self.eps)
            entropy = -(p * torch.log(p + self.eps)).sum(-1)
            if x.shape[-1] == 1:
                kappa = torch.zeros_like(entropy)
            else:
                kappa = 1 - entropy / torch.log(
                    torch.tensor(float(x.shape[-1]), device=x.device))
            return torch.stack([rho, kappa], -1)

    def _global_attention(self, q, k, v_image):
        with _full_precision_context(q):
            q = self.act(_accumulation_tensor(self._to_heads(q))) + 1.0
            k = self.act(_accumulation_tensor(self._to_heads(k))) + 1.0
            v = _accumulation_tensor(self._to_heads(v_image))
            n = v.shape[-2]
            denom = q @ k.mean(dim=-2, keepdim=True).transpose(-2, -1)
            inverse = 1.0 / (denom + self.eps)
            kv = (k.transpose(-2, -1) * n ** -0.5) @ (v * n ** -0.5)
            return (q @ kv) * inverse

    def _routing_features(self, global_features, v_image):
        b, c, h, w = v_image.shape
        gh = 1 if self.regional_grid is None else min(self.regional_grid, h)
        gw = 1 if self.regional_grid is None else min(self.regional_grid, w)
        with _full_precision_context(v_image):
            v = _accumulation_tensor(v_image).reshape(b, self.heads, c // self.heads, h, w)
            energy_map = v.square().mean(2)
            gradient_map = torch.zeros_like(energy_map)
            directions = 0
            if h > 1:
                gradient_map = gradient_map + F.pad(
                    (v[..., 1:, :] - v[..., :-1, :]).square().mean(2), (0, 0, 0, 1))
                directions += 1
            if w > 1:
                gradient_map = gradient_map + F.pad(
                    (v[..., 1:] - v[..., :-1]).square().mean(2), (0, 1, 0, 0))
                directions += 1
            gradient_map = gradient_map / max(directions, 1)
            energy = F.adaptive_avg_pool2d(energy_map, (gh, gw))
            gradient_energy = F.adaptive_avg_pool2d(gradient_map, (gh, gw))
            gradient_ratio = gradient_energy / (gradient_energy + energy + self.eps)
            global_stats = self.rank_stats(global_features)
            global_stats = global_stats[:, :, None, None, :].expand(b, self.heads, gh, gw, 2)
            return torch.cat((global_stats, gradient_ratio.unsqueeze(-1)), -1)

    def forward(self, x, return_details=False):
        if x.ndim != 4 or x.shape[1] != self.qkv.in_channels:
            raise ValueError("x must be NCHW with channels equal to dim")
        b, c, h, w = x.shape
        if b <= 0 or h <= 0 or w <= 0:
            raise ValueError("batch, height and width must be positive")
        q, k, v_image = self.qkv(x).chunk(3, dim=1)
        global_features = self._global_attention(q, k, v_image)
        global_image = global_features.transpose(-2, -1).reshape(b, c, h, w)
        if self.ablation == "no_local":
            out = self.proj(global_image.to(dtype=v_image.dtype))
            if not return_details:
                return out
            return out, dict(global_features=global_image, local_features=None,
                             routing_features=None, router_logits=None,
                             scale_weights_grid=None, strength_grid=None,
                             scale_weights=None, strength=None, active_kernels=())

        features = self._routing_features(global_features, v_image)
        logits = _accumulation_tensor(self.router(features.to(dtype=self.router[0].weight.dtype)))
        if self.ablation == "full":
            weights_grid = logits[..., :3].softmax(-1).permute(0, 1, 4, 2, 3)
            strength_grid = logits[..., 3:].sigmoid().permute(0, 1, 4, 2, 3)
        elif self.ablation == "fixed_strength":
            weights_grid = logits.softmax(-1).permute(0, 1, 4, 2, 3)
            strength_grid = torch.full_like(logits[..., :1], 0.5).permute(0, 1, 4, 2, 3)
        else:
            strength_grid = logits.sigmoid().permute(0, 1, 4, 2, 3)
            scales = len(self.active_kernels)
            weights_grid = torch.full((*logits.shape[:-1], scales), 1.0 / scales,
                                      dtype=logits.dtype, device=logits.device).permute(0, 1, 4, 2, 3)
        gh, gw = weights_grid.shape[-2:]

        def resize(t):
            flat = t.reshape(b * self.heads, t.shape[2], gh, gw)
            flat = F.interpolate(flat, size=(h, w), mode="bilinear", align_corners=False)
            return flat.reshape(b, self.heads, t.shape[2], h, w)

        # Direct broadcast preserves fixed constants exactly on odd shapes.
        weights = (torch.full((b, self.heads, len(self.active_kernels), h, w),
                             1.0 / len(self.active_kernels), dtype=logits.dtype, device=logits.device)
                   if self.ablation in ("single_scale5", "uniform_scales") else resize(weights_grid))
        strength = (torch.full((b, self.heads, 1, h, w), 0.5, dtype=logits.dtype, device=logits.device)
                    if self.ablation == "fixed_strength" else resize(strength_grid))
        local = torch.zeros_like(global_image).reshape(b, self.heads, c // self.heads, h, w)
        for i, conv in enumerate(self.dwc):
            branch = conv(v_image).to(global_image.dtype).reshape_as(local)
            local = local + weights[:, :, i:i + 1] * branch
        fused = global_image + (strength * local).reshape(b, c, h, w)
        out = self.proj(fused.to(dtype=v_image.dtype))
        if not return_details:
            return out
        return out, dict(routing_features=features, router_logits=logits,
                         scale_weights_grid=weights_grid, strength_grid=strength_grid,
                         scale_weights=weights, strength=strength,
                         global_features=global_image,
                         local_features=local.reshape(b, c, h, w), active_kernels=self.active_kernels)


class TRLCFusion(nn.Module):
    def __init__(self, dim, num_heads=4, regional_grid=None, ablation="full"):
        super().__init__()
        self.reduce = nn.Conv2d(2 * dim, dim, 1, bias=True)
        self.trlc = TRLC(dim, num_heads=num_heads, regional_grid=regional_grid, ablation=ablation)

    def forward(self, x, y, return_details=False):
        if x.ndim != 4 or y.ndim != 4 or x.shape != y.shape:
            raise ValueError("fusion expects two equal-shape NCHW tensors")
        if x.shape[1] != self.reduce.out_channels:
            raise ValueError("input channels must match fusion dim")
        if x.dtype != y.dtype or x.device != y.device:
            raise ValueError("fusion inputs must share device and dtype")
        z = self.reduce(torch.cat((x, y), dim=1))
        enhanced = self.trlc(z, return_details=return_details)
        if not return_details:
            return z + enhanced
        enhanced, details = enhanced
        details.update({"fusion_features": z, "enhancement": enhanced})
        return z + enhanced, details
