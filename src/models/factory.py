"""Factory: construction of the U-Net and SegResNet (ResUNet) architectures.

The goal is to align the structural hyperparameters as much as possible (number of
levels, number of channels per level) so that the U-Net vs ResUNet comparison
is fair.
"""
from __future__ import annotations
import torch.nn as nn
from monai.networks.nets import UNet, SegResNet


def _norm_arg(norm):
    """Converts a norm read from YAML (list) into a MONAI argument (tuple).

    ["GROUP", {"num_groups": 8}] -> ("GROUP", {"num_groups": 8}) ; a string is left unchanged.
    """
    if isinstance(norm, list):
        return tuple(norm)
    return norm


def build_model(name: str, in_channels: int, out_channels: int,
                features=(32, 64, 128, 256, 512),
                segresnet_kwargs: dict | None = None,
                unet_kwargs: dict | None = None):
    """Builds the requested 3D model.

    unet_kwargs (optional, phase 3 ablation): num_res_units, norm, act, dropout,
    out_head. Without unet_kwargs, the U-Net is strictly that of the E1/E3 results
    (plain, InstanceNorm, PReLU). out_head=k: the U-Net outputs k channels, followed by a
    1x1x1 convolution (k -> out_channels); useful when the norm of the output
    layer requires a divisible number of channels (GroupNorm(8) with num_res_units>0).
    """
    name = name.lower()
    if name == "unet":
        uk = dict(unet_kwargs or {})
        out_head = uk.pop("out_head", None)
        unknown = set(uk) - {"num_res_units", "norm", "act", "dropout"}
        if unknown:
            raise ValueError(f"unknown unet_kwargs: {sorted(unknown)}")
        kw = dict(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_head or out_channels,
            channels=tuple(features),
            strides=(2, 2, 2, 2),
            num_res_units=0,
            norm="instance",
        )
        for k, v in uk.items():
            kw[k] = _norm_arg(v) if k in ("norm", "act") else v
        net = UNet(**kw)
        if out_head:
            return nn.Sequential(net, nn.Conv3d(out_head, out_channels, kernel_size=1))
        return net
    elif name == "segresnet":
        # IMPORTANT: for GroupNorm in MONAI a tuple must be passed
        # (norm_name, params_dict). With a plain string "group", MONAI
        # calls GroupNorm() without num_groups -> TypeError.
        # We use GroupNorm with 8 groups (MONAI SegResNet default).
        kw = dict(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            init_filters=32,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
            dropout_prob=0.2,
            norm=("GROUP", {"num_groups": 8}),
        )
        if segresnet_kwargs:
            kw.update(segresnet_kwargs)
        if "norm" in kw:
            kw["norm"] = _norm_arg(kw["norm"])
        return SegResNet(**kw)
    else:
        raise ValueError(f"Unknown model: {name}. Choices: 'unet' | 'segresnet'.")


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
