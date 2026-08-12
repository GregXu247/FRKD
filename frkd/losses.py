"""Losses used by FRKD.

The teacher and student are mapped independently to probability simplices.  FRKD
matches their within-batch Fisher--Rao relation matrices, so their feature
dimensions do not need to agree.  Only sample correspondence within a batch is
required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def _positive_float(value: float, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite and positive, got {value!r}") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return result


def kl_divergence_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Categorical teacher-to-student KL divergence."""
    temperature = _positive_float(temperature, "temperature")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "KL divergence requires matching student and teacher logit shapes, "
            f"got {tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )
    return F.kl_div(
        F.log_softmax(student_logits.float() / temperature, dim=1),
        F.log_softmax(teacher_logits.detach().float() / temperature, dim=1),
        reduction="batchmean",
        log_target=True,
    )


def bernoulli_kl_divergence_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Per-label Bernoulli KL for multi-label knowledge distillation."""
    temperature = _positive_float(temperature, "temperature")
    if student_logits.ndim != 2 or student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "Bernoulli KL requires matching two-dimensional logits, got "
            f"{tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )
    student = student_logits.float() / temperature
    teacher = teacher_logits.detach().float() / temperature
    teacher_probability = torch.sigmoid(teacher)
    divergence = (
        teacher_probability * (F.logsigmoid(teacher) - F.logsigmoid(student))
        + (1.0 - teacher_probability)
        * (F.logsigmoid(-teacher) - F.logsigmoid(-student))
    )
    return divergence.mean()


def _fisher_rao_map(
    features: torch.Tensor,
    temperature: float,
    standardize: str,
    eps: float,
) -> torch.Tensor:
    if features.ndim != 2:
        raise ValueError(f"FR Map expects [batch, dimension], got {tuple(features.shape)}")
    temperature = _positive_float(temperature, "temperature")
    values = features.float()
    if standardize == "batch_dim":
        values = (values - values.mean(dim=0, keepdim=True)) / values.std(
            dim=0, keepdim=True
        ).clamp_min(eps)
    elif standardize == "batch_dim_detach":
        mean = values.mean(dim=0, keepdim=True).detach()
        std = values.std(dim=0, keepdim=True).detach().clamp_min(eps)
        values = (values - mean) / std
    elif standardize == "layernorm":
        values = (values - values.mean(dim=1, keepdim=True)) / values.std(
            dim=1, keepdim=True
        ).clamp_min(eps)
    elif standardize == "l2":
        values = F.normalize(values, dim=1, eps=eps)
    elif standardize != "none":
        raise ValueError(
            "standardize must be one of batch_dim, batch_dim_detach, layernorm, l2, or none"
        )
    probabilities = torch.softmax(values / temperature, dim=1)
    return probabilities.clamp_min(1e-12).sqrt()


def _off_diagonal(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("relation matrix must be square")
    mask = ~torch.eye(matrix.shape[0], dtype=torch.bool, device=matrix.device)
    return matrix[mask]


def fisher_rao_relation_matrix(
    features: torch.Tensor,
    temperature: float = 1.0,
    standardize: str = "batch_dim",
    distance: str = "geodesic",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Return the within-batch Fisher--Rao relation matrix."""
    mapped = _fisher_rao_map(features, temperature, standardize, eps)
    coefficients = (mapped @ mapped.transpose(0, 1)).clamp(
        -1.0 + 1e-7, 1.0 - 1e-7
    )
    if distance == "geodesic":
        return torch.arccos(coefficients)
    if distance == "sq_chordal":
        return 1.0 - coefficients
    raise ValueError("distance must be geodesic or sq_chordal")


def fisher_rao_relational_loss(
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
    temperature: float = 1.0,
    standardize: str = "batch_dim",
    normalization: str = "teacher_scale",
    distance: str = "geodesic",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Match teacher and student within-batch Fisher--Rao relations.

    Feature dimensions may differ.  The first dimension is the paired sample
    index and must agree.  The canonical configuration uses geodesic distance
    with teacher-scale normalization.
    """
    if student_features.ndim != 2 or teacher_features.ndim != 2:
        raise ValueError(
            "FRKD expects two-dimensional feature tensors, got "
            f"{tuple(student_features.shape)} and {tuple(teacher_features.shape)}"
        )
    if student_features.shape[0] != teacher_features.shape[0]:
        raise ValueError("teacher and student batches must contain paired samples")
    if student_features.shape[0] <= 2:
        return student_features.new_zeros(())

    student_relations = fisher_rao_relation_matrix(
        student_features, temperature, standardize, distance, eps
    )
    teacher_relations = fisher_rao_relation_matrix(
        teacher_features.detach(), temperature, standardize, distance, eps
    )
    student_vector = _off_diagonal(student_relations)
    teacher_vector = _off_diagonal(teacher_relations)

    if normalization == "teacher_scale":
        teacher_scale = teacher_vector.std(unbiased=False).clamp_min(eps).detach()
        student_vector = (student_vector - student_vector.mean()) / teacher_scale
        teacher_vector = (teacher_vector - teacher_vector.mean()) / teacher_scale
    elif normalization == "zscore":
        student_vector = (student_vector - student_vector.mean()) / student_vector.std(
            unbiased=False
        ).clamp_min(eps)
        teacher_vector = (teacher_vector - teacher_vector.mean()) / teacher_vector.std(
            unbiased=False
        ).clamp_min(eps)
    else:
        raise ValueError("normalization must be teacher_scale or zscore")
    return F.mse_loss(student_vector, teacher_vector)


def gather_paired_features(
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Gather a global relation batch while retaining each rank's local gradient path."""
    if not (dist.is_available() and dist.is_initialized()):
        return student_features, teacher_features, 1
    world_size = dist.get_world_size()
    if world_size == 1:
        return student_features, teacher_features, 1
    student_local = student_features.contiguous()
    teacher_local = teacher_features.contiguous()
    student_parts = [torch.empty_like(student_local) for _ in range(world_size)]
    teacher_parts = [torch.empty_like(teacher_local) for _ in range(world_size)]
    dist.all_gather(student_parts, student_local)
    dist.all_gather(teacher_parts, teacher_local)
    student_parts[dist.get_rank()] = student_local
    return torch.cat(student_parts), torch.cat(teacher_parts), world_size


@dataclass(frozen=True)
class FRKDLossConfig:
    task_weight: float = 1.0
    kl_weight: float = 1.0
    fr_weight: float = 1.0
    kd_temperature: float = 2.0
    fr_temperature: float = 1.0
    fr_standardize: str = "batch_dim"
    fr_normalization: str = "teacher_scale"
    fr_distance: str = "geodesic"
    fr_gather: bool = False
    multi_label: bool = False


class FRKDLoss(nn.Module):
    """Canonical task + logit-KD + relational Fisher--Rao objective."""

    def __init__(self, config: FRKDLossConfig | None = None) -> None:
        super().__init__()
        self.config = config or FRKDLossConfig()

    def forward(
        self,
        student_logits: torch.Tensor,
        student_features: torch.Tensor,
        teacher_logits: torch.Tensor,
        teacher_features: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        config = self.config
        if config.multi_label:
            task = F.binary_cross_entropy_with_logits(student_logits, targets.float())
            kd = bernoulli_kl_divergence_loss(
                student_logits, teacher_logits, config.kd_temperature
            )
        else:
            task = F.cross_entropy(student_logits, targets.long())
            kd = kl_divergence_loss(student_logits, teacher_logits, config.kd_temperature)
        kd = kd * (config.kd_temperature**2)
        relation_student = student_features
        relation_teacher = teacher_features
        relation_world_size = 1
        if config.fr_gather:
            relation_student, relation_teacher, relation_world_size = gather_paired_features(
                student_features, teacher_features
            )
        fr = fisher_rao_relational_loss(
            relation_student,
            relation_teacher,
            temperature=config.fr_temperature,
            standardize=config.fr_standardize,
            normalization=config.fr_normalization,
            distance=config.fr_distance,
        ) * relation_world_size
        parts = {
            "task": task,
            "kl": kd,
            "fr": fr,
        }
        total = (
            config.task_weight * task
            + config.kl_weight * kd
            + config.fr_weight * fr
        )
        return total, parts
