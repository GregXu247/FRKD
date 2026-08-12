"""Student backbones and the FRKD projection head."""

from __future__ import annotations

import importlib
from pathlib import Path

import timm
import torch
import torch.nn as nn


def _load_state(path: str | Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(Path(path).expanduser(), map_location="cpu")
    if isinstance(checkpoint, dict):
        for key in ("model", "state_dict", "model_state", "model_state_dict"):
            if isinstance(checkpoint.get(key), dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint does not contain a state dictionary")
    return {str(key).removeprefix("module."): value for key, value in checkpoint.items()}


class ConvNeXtFeatureBackbone(nn.Module):
    def __init__(
        self,
        input_channels: int,
        drop_path_rate: float,
        pretrained: bool,
        checkpoint: str | Path | None,
    ) -> None:
        super().__init__()
        self.model = timm.create_model(
            "convnextv2_nano",
            pretrained=bool(pretrained and not checkpoint),
            in_chans=input_channels,
            num_classes=0,
            global_pool="avg",
            drop_path_rate=drop_path_rate,
        )
        self.num_features = int(self.model.num_features)
        if checkpoint:
            self.model.load_state_dict(_load_state(checkpoint), strict=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)


class ExternalVMambaFeatureBackbone(nn.Module):
    """VMamba-T wrapper that imports the official implementation at runtime.

    The VMamba source and pretrained weights are intentionally not vendored.
    ``module_name`` must expose the official ``VSSM`` class.
    """

    def __init__(
        self,
        input_channels: int,
        drop_path_rate: float,
        module_name: str,
        checkpoint: str | Path | None,
    ) -> None:
        super().__init__()
        try:
            implementation = importlib.import_module(module_name)
            model_class = implementation.VSSM
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                f"cannot import VSSM from {module_name!r}; install the official VMamba "
                "repository and set VMAMBA_MODULE to its vmamba module"
            ) from exc
        self.model = model_class(
            depths=[2, 2, 8, 2],
            dims=96,
            drop_path_rate=float(drop_path_rate),
            patch_size=4,
            in_chans=int(input_channels),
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
        self.num_features = int(self.model.num_features)
        if checkpoint:
            incompatible = self.model.load_state_dict(_load_state(checkpoint), strict=False)
            if len(incompatible.missing_keys) == len(self.model.state_dict()):
                raise ValueError("VMamba checkpoint did not match any backbone parameters")
        self.model.classifier.head = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = self.model.patch_embed(inputs)
        if self.model.pos_embed is not None:
            position = (
                self.model.pos_embed.permute(0, 2, 3, 1)
                if not self.model.channel_first
                else self.model.pos_embed
            )
            values = values + position
        for layer in self.model.layers:
            values = layer(values)
        values = self.model.classifier.norm(values)
        values = self.model.classifier.permute(values)
        values = self.model.classifier.avgpool(values)
        return self.model.classifier.flatten(values)


class DistillationStudent(nn.Module):
    """Backbone, classifier, and projector used by FRKD."""

    def __init__(
        self,
        backbone: nn.Module,
        backbone_dim: int,
        num_classes: int,
        teacher_feature_dim: int,
        projector_hidden_dim: int = 0,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        hidden_dim = int(projector_hidden_dim) or int(backbone_dim)
        self.projector = nn.Sequential(
            nn.Linear(backbone_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, teacher_feature_dim),
        )
        self.classifier = nn.Linear(backbone_dim, num_classes)

    def forward(
        self, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.backbone(inputs)
        logits = self.classifier(features)
        projected = self.projector(features)
        return logits, projected, features


def build_student(config: dict) -> DistillationStudent:
    architecture = str(config["MODEL_ARCH"]).lower()
    input_channels = int(config.get("INPUT_CHANNELS", 3))
    drop_path_rate = float(config.get("DROP_PATH_RATE", 0.1))
    checkpoint = config.get("BACKBONE_PRETRAINED_CHECKPOINT") or None
    if architecture == "convnext_nano":
        backbone = ConvNeXtFeatureBackbone(
            input_channels=input_channels,
            drop_path_rate=drop_path_rate,
            pretrained=bool(config.get("PRETRAINED", True)),
            checkpoint=checkpoint,
        )
    elif architecture == "vmamba_tiny":
        if bool(config.get("PRETRAINED", True)) and not checkpoint:
            raise ValueError(
                "VMamba pretrained initialization requires BACKBONE_PRETRAINED_CHECKPOINT; "
                "the third-party implementation and weights are not bundled"
            )
        backbone = ExternalVMambaFeatureBackbone(
            input_channels=input_channels,
            drop_path_rate=drop_path_rate,
            module_name=str(config.get("VMAMBA_MODULE", "classification.models.vmamba")),
            checkpoint=checkpoint,
        )
    else:
        raise ValueError("MODEL_ARCH must be convnext_nano or vmamba_tiny")
    return DistillationStudent(
        backbone=backbone,
        backbone_dim=backbone.num_features,
        num_classes=int(config["NUM_CLASSES"]),
        teacher_feature_dim=int(config.get("TEACHER_FEAT_DIM", 8192)),
        projector_hidden_dim=int(config.get("GLOBAL_PROJECTOR_HIDDEN_DIM", 0)),
    )
