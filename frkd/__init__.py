"""Public implementation of Fisher--Rao relational knowledge distillation."""

from .losses import FRKDLoss, fisher_rao_relational_loss, kl_divergence_loss

__all__ = ["FRKDLoss", "fisher_rao_relational_loss", "kl_divergence_loss"]
