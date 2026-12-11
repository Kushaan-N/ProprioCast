"""SimVP (gSTA translator) with FiLM conditioning on proprioception.

The SimVP backbone is vendored from OpenSTL (https://github.com/chengtan9907/OpenSTL,
branch OpenSTL-Lightning, Apache-2.0): openstl/models/simvp_model.py and
openstl/modules/simvp_modules.py (BasicConv2d, ConvSC, AttentionModule, SpatialAttention,
GASubBlock) and openstl/modules/layers/van.py (DWConv, MixMlp). Code is copied with only
the unused model types removed and FiLM hooks added.

For pre=10 -> aft=5 frames we follow OpenSTL's SimVP method for aft < pre: the network
predicts T_in frames and the first aft frames are used.

Output: per-pixel log Poisson rate of event counts, shape (B, 5, 2, H, W).

FiLM: an MLP maps the proprio vector to (gamma, beta) for the output channels of every
translator block: h <- h * (1 + gamma) + beta. The final MLP layer is zero-initialised so
the model starts identical to the unconditioned backbone. Run A uses the same module fed
with zeros, so all runs have (nearly) identical parameter counts.
"""
from __future__ import annotations

import math

import torch
from torch import nn

try:
    from timm.layers import DropPath, trunc_normal_
except ImportError:  # minimal fallbacks
    def trunc_normal_(t, std=0.02):
        return nn.init.trunc_normal_(t, std=std)

    class DropPath(nn.Module):
        def __init__(self, p=0.0):
            super().__init__()
            self.p = p

        def forward(self, x):
            if self.p == 0.0 or not self.training:
                return x
            keep = torch.rand(x.shape[0], *([1] * (x.ndim - 1)), device=x.device) >= self.p
            return x * keep / (1 - self.p)


# ----------------------------------------------------------------- OpenSTL modules
class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, dilation=1,
                 upsampling=False, act_norm=False, act_inplace=True):
        super().__init__()
        self.act_norm = act_norm
        if upsampling is True:
            self.conv = nn.Sequential(*[
                nn.Conv2d(in_channels, out_channels * 4, kernel_size=kernel_size, stride=1,
                          padding=padding, dilation=dilation),
                nn.PixelShuffle(2)])
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                                  padding=padding, dilation=dilation)
        self.norm = nn.GroupNorm(2, out_channels)
        self.act = nn.SiLU(inplace=act_inplace)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        y = self.conv(x)
        if self.act_norm:
            y = self.act(self.norm(y))
        return y


class ConvSC(nn.Module):
    def __init__(self, C_in, C_out, kernel_size=3, downsampling=False, upsampling=False,
                 act_norm=True, act_inplace=True):
        super().__init__()
        stride = 2 if downsampling is True else 1
        padding = (kernel_size - stride + 1) // 2
        self.conv = BasicConv2d(C_in, C_out, kernel_size=kernel_size, stride=stride,
                                upsampling=upsampling, padding=padding, act_norm=act_norm,
                                act_inplace=act_inplace)

    def forward(self, x):
        return self.conv(x)


class AttentionModule(nn.Module):
    """Large Kernel Attention for SimVP"""

    def __init__(self, dim, kernel_size, dilation=3):
        super().__init__()
        d_k = 2 * dilation - 1
        d_p = (d_k - 1) // 2
        dd_k = kernel_size // dilation + ((kernel_size // dilation) % 2 - 1)
        dd_p = (dilation * (dd_k - 1) // 2)
        self.conv0 = nn.Conv2d(dim, dim, d_k, padding=d_p, groups=dim)
        self.conv_spatial = nn.Conv2d(dim, dim, dd_k, stride=1, padding=dd_p, groups=dim,
                                      dilation=dilation)
        self.conv1 = nn.Conv2d(dim, 2 * dim, 1)

    def forward(self, x):
        attn = self.conv0(x)
        attn = self.conv_spatial(attn)
        f_g = self.conv1(attn)
        split_dim = f_g.shape[1] // 2
        f_x, g_x = torch.split(f_g, split_dim, dim=1)
        return torch.sigmoid(g_x) * f_x


class SpatialAttention(nn.Module):
    def __init__(self, d_model, kernel_size=21, attn_shortcut=True):
        super().__init__()
        self.proj_1 = nn.Conv2d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = AttentionModule(d_model, kernel_size)
        self.proj_2 = nn.Conv2d(d_model, d_model, 1)
        self.attn_shortcut = attn_shortcut

    def forward(self, x):
        shortcut = x.clone() if self.attn_shortcut else None
        x = self.proj_2(self.spatial_gating_unit(self.activation(self.proj_1(x))))
        return x + shortcut if self.attn_shortcut else x


def _init_conv(m):
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Conv2d):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
        m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
        if m.bias is not None:
            m.bias.data.zero_()


class MixMlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, 3, 1, 1, bias=True, groups=hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)
        self.apply(_init_conv)

    def forward(self, x):
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        return self.drop(self.fc2(x))


class GASubBlock(nn.Module):
    """A GABlock (gSTA) for SimVP"""

    def __init__(self, dim, kernel_size=21, mlp_ratio=4., drop=0., drop_path=0.1, init_value=1e-2,
                 act_layer=nn.GELU):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.attn = SpatialAttention(dim, kernel_size)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.BatchNorm2d(dim)
        self.mlp = MixMlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)
        self.layer_scale_1 = nn.Parameter(init_value * torch.ones((dim)), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(init_value * torch.ones((dim)), requires_grad=True)
        self.apply(_init_conv)

    def forward(self, x):
        x = x + self.drop_path(self.layer_scale_1[:, None, None] * self.attn(self.norm1(x)))
        x = x + self.drop_path(self.layer_scale_2[:, None, None] * self.mlp(self.norm2(x)))
        return x


class MetaBlock(nn.Module):
    def __init__(self, in_channels, out_channels, mlp_ratio=8., drop=0.0, drop_path=0.0):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.block = GASubBlock(in_channels, kernel_size=21, mlp_ratio=mlp_ratio, drop=drop,
                                drop_path=drop_path, act_layer=nn.GELU)
        if in_channels != out_channels:
            self.reduction = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        z = self.block(x)
        return z if self.in_channels == self.out_channels else self.reduction(z)


def sampling_generator(N, reverse=False):
    samplings = [False, True] * (N // 2)
    return list(reversed(samplings[:N])) if reverse else samplings[:N]


class Encoder(nn.Module):
    def __init__(self, C_in, C_hid, N_S, spatio_kernel):
        super().__init__()
        s = sampling_generator(N_S)
        self.enc = nn.Sequential(ConvSC(C_in, C_hid, spatio_kernel, downsampling=s[0], act_inplace=False),
                                 *[ConvSC(C_hid, C_hid, spatio_kernel, downsampling=x, act_inplace=False)
                                   for x in s[1:]])

    def forward(self, x):
        enc1 = self.enc[0](x)
        latent = enc1
        for i in range(1, len(self.enc)):
            latent = self.enc[i](latent)
        return latent, enc1


class Decoder(nn.Module):
    def __init__(self, C_hid, C_out, N_S, spatio_kernel):
        super().__init__()
        s = sampling_generator(N_S, reverse=True)
        self.dec = nn.Sequential(*[ConvSC(C_hid, C_hid, spatio_kernel, upsampling=x, act_inplace=False)
                                   for x in s[:-1]],
                                 ConvSC(C_hid, C_hid, spatio_kernel, upsampling=s[-1], act_inplace=False))
        self.readout = nn.Conv2d(C_hid, C_out, 1)

    def forward(self, hid, enc1):
        for i in range(len(self.dec) - 1):
            hid = self.dec[i](hid)
        return self.readout(self.dec[-1](hid + enc1))


# ----------------------------------------------------------------- ours
class FiLMNet(nn.Module):
    def __init__(self, cond_dim, channels, hidden=128):
        super().__init__()
        self.channels = list(channels)
        self.net = nn.Sequential(nn.Linear(cond_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 2 * sum(self.channels)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, c):
        out = self.net(c)
        res, i = [], 0
        for ch in self.channels:
            g, b = out[:, i:i + ch], out[:, i + ch:i + 2 * ch]
            res.append((g[:, :, None, None], b[:, :, None, None]))
            i += 2 * ch
        return res


class CondEncoder(nn.Module):
    """Per-bin proprio tokens (B, T, F) -> contextualised tokens (B, T, d) + pooled vector (B, d)."""

    def __init__(self, n_tok, feat, d=128, layers=2, heads=4):
        super().__init__()
        self.inp = nn.Linear(feat, d)
        self.pos = nn.Parameter(torch.randn(1, n_tok, d) * 0.02)  # learned time embedding (bin index)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, c):
        t = self.norm(self.tf(self.inp(c) + self.pos))
        return t, t.mean(1)


class CrossAttn(nn.Module):
    """Every latent position attends to the proprio tokens; zero-init output (starts as identity)."""

    def __init__(self, ch, d=128, heads=4):
        super().__init__()
        self.q = nn.Sequential(nn.GroupNorm(1, ch), nn.Conv2d(ch, d, 1))
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Conv2d(d, ch, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z, tok):
        B, _, H, W = z.shape
        q = self.q(z).flatten(2).transpose(1, 2)  # (B, HW, d)
        a, _ = self.attn(q, tok, tok, need_weights=False)
        return z + self.out(a.transpose(1, 2).reshape(B, -1, H, W))


class SimVPFiLM(nn.Module):
    def __init__(self, cond_dim, T_in=10, T_out=5, C=2, H=120, W=160, hid_S=32, hid_T=256, N_S=4,
                 N_T=6, mlp_ratio=8.0, drop_path=0.1, film_hidden=128, base_log_rate=-2.0,
                 cond_tokens=None, cond_d=128):
        """cond_tokens=(n_tok, feat) selects conditioning v2 (token encoder + FiLM from the pooled
        token + cross-attention after every translator block); None = v1 (FiLM from a flat vector)."""
        super().__init__()
        self.T_in, self.T_out, self.C = T_in, T_out, C
        self.enc = Encoder(C, hid_S, N_S, 3)
        self.dec = Decoder(hid_S, C, N_S, 3)
        ch_in = T_in * hid_S
        dpr = [x.item() for x in torch.linspace(1e-2, drop_path, N_T)]
        blocks = [MetaBlock(ch_in, hid_T, mlp_ratio, 0.0, dpr[0])]
        blocks += [MetaBlock(hid_T, hid_T, mlp_ratio, 0.0, dpr[i]) for i in range(1, N_T - 1)]
        blocks += [MetaBlock(hid_T, ch_in, mlp_ratio, 0.0, drop_path)]
        self.blocks = nn.ModuleList(blocks)
        self.v2 = cond_tokens is not None
        if self.v2:
            self.cenc = CondEncoder(*cond_tokens, d=cond_d)
            self.xattn = nn.ModuleList([CrossAttn(b.out_channels, cond_d) for b in blocks])
            cond_dim = cond_d
        self.film = FiLMNet(cond_dim, [b.out_channels for b in blocks], film_hidden)
        nn.init.constant_(self.dec.readout.bias, base_log_rate)

    def forward(self, x, c):
        """x: (B,T_in,2,H,W) float (log1p counts); c: (B,cond_dim) or (B,n_tok,feat) for v2. Returns log-rate (B,T_out,2,H,W)."""
        B, T, C, H, W = x.shape
        embed, skip = self.enc(x.reshape(B * T, C, H, W))
        _, C_, H_, W_ = embed.shape
        z = embed.reshape(B, T * C_, H_, W_)
        if self.v2:
            tok, c = self.cenc(c)
        for i, (blk, (g, b)) in enumerate(zip(self.blocks, self.film(c))):
            z = blk(z)
            z = z * (1 + g) + b
            if self.v2:
                z = self.xattn[i](z, tok)
        y = self.dec(z.reshape(B * T, C_, H_, W_), skip).reshape(B, T, C, H, W)
        return y[:, :self.T_out]


def count_params(m):
    return sum(p.numel() for p in m.parameters())
