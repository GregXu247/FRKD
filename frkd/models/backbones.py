"""Dense-prediction backbones for the DSEC transfer tasks."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path

import timm
import torch
import torch.nn as nn


@dataclass(frozen=True)
class DenseBackboneSpec:
    model: nn.Module
    channels: list[int]


def _checkpoint_state(path: str | Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(Path(path).expanduser(), map_location="cpu")
    if isinstance(checkpoint, dict):
        for key in ("model", "state_dict", "model_state", "model_state_dict"):
            if isinstance(checkpoint.get(key), dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint does not contain a state dictionary")
    return {str(key).removeprefix("module."): value for key, value in checkpoint.items()}


def _classification_backbone_state(path: str | Path) -> dict[str, torch.Tensor]:
    source = _checkpoint_state(path)
    prefixes = ("backbone.model.", "backbone.")
    for prefix in prefixes:
        selected = {
            key[len(prefix) :]: value for key, value in source.items() if key.startswith(prefix)
        }
        if selected:
            return selected
    return source


class DenseConvNeXtBackbone(nn.Module):
    def __init__(self, input_channels: int, drop_path_rate: float, pretrained: bool) -> None:
        super().__init__()
        self.model = timm.create_model(
            "convnextv2_nano",
            pretrained=pretrained,
            in_chans=input_channels,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            drop_path_rate=drop_path_rate,
        )
        self.out_channels = list(self.model.feature_info.channels())

    def forward(self, inputs: torch.Tensor) -> list[torch.Tensor]:
        return list(self.model(inputs))


class DenseExternalVMambaBackbone(nn.Module):
    def __init__(
        self,
        input_channels: int,
        drop_path_rate: float,
        module_name: str,
    ) -> None:
        super().__init__()
        try:
            implementation = importlib.import_module(module_name)
            model_class = implementation.Backbone_VSSM
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                f"cannot import Backbone_VSSM from {module_name!r}; install the official "
                "VMamba repository and expose its classification module"
            ) from exc
        self.model = model_class(
            out_indices=(0, 1, 2, 3),
            pretrained=None,
            depths=[2, 2, 8, 2],
            dims=96,
            drop_path_rate=drop_path_rate,
            patch_size=4,
            in_chans=input_channels,
            num_classes=1000,
            ssm_d_state=1,
            ssm_ratio=1.0,
            ssm_dt_rank="auto",
            ssm_act_layer="silu",
            ssm_conv=3,
            ssm_conv_bias=False,
            ssm_drop_rate=0.0,
            ssm_init="v0",
            forward_type="v05_noz",
            mlp_ratio=4.0,
            mlp_act_layer="gelu",
            mlp_drop_rate=0.0,
            gmlp=False,
            patch_norm=True,
            norm_layer="ln2d",
            downsample_version="v3",
            patchembed_version="v2",
            use_checkpoint=False,
            posembed=False,
            imgsize=224,
        )
        self.out_channels = [96, 192, 384, 768]

    def forward(self, inputs: torch.Tensor) -> list[torch.Tensor]:
        return list(self.model(inputs))


def build_dense_backbone(config: dict) -> DenseBackboneSpec:
    architecture = str(config["MODEL_ARCH"]).lower()
    input_channels = int(config.get("INPUT_CHANNELS", 3))
    drop_path_rate = float(config.get("DROP_PATH_RATE", 0.2))
    if architecture == "vmamba_tiny":
        backbone = DenseExternalVMambaBackbone(
            input_channels,
            drop_path_rate,
            str(config.get("VMAMBA_MODULE", "classification.models.vmamba")),
        )
    elif architecture == "convnext_nano":
        backbone = DenseConvNeXtBackbone(
            input_channels,
            drop_path_rate,
            bool(config.get("PRETRAINED", True)),
        )
    else:
        raise ValueError("MODEL_ARCH must be vmamba_tiny or convnext_nano")

    checkpoint = config.get("DENSE_BACKBONE_INIT_CKPT")
    if checkpoint:
        incompatible = backbone.model.load_state_dict(
            _classification_backbone_state(checkpoint), strict=False
        )
        if len(incompatible.missing_keys) == len(backbone.model.state_dict()):
            raise ValueError("initialization checkpoint did not match the dense backbone")
    return DenseBackboneSpec(backbone, list(backbone.out_channels))
