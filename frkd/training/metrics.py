from __future__ import annotations

import torch


class SegmentationMetric:
    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.confmat = torch.zeros((self.num_classes, self.num_classes), dtype=torch.float64)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor):
        pred = logits.argmax(dim=1)
        mask = target != self.ignore_index
        if mask.sum() == 0:
            return
        pred = pred[mask].view(-1)
        target = target[mask].view(-1)
        k = target * self.num_classes + pred
        bincount = torch.bincount(k, minlength=self.num_classes ** 2).double()
        self.confmat += bincount.reshape(self.num_classes, self.num_classes).cpu()

    def compute(self) -> dict:
        intersection = self.confmat.diag()
        union = self.confmat.sum(0) + self.confmat.sum(1) - intersection
        present_mask = union > 0
        if int(present_mask.sum().item()) == 0:
            return {"mIoU": 0.0}
        iou = intersection[present_mask] / union[present_mask]
        miou = float(iou.mean().item() * 100.0)
        return {"mIoU": miou}


class DepthMetric:
    def __init__(self):
        self.abs_rel_sum = 0.0
        self.rmse_sum = 0.0
        self.count = 0

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor):
        pred = pred.squeeze(1)
        mask = valid_mask.bool()
        if mask.sum() == 0:
            return
        pred_v = pred[mask]
        target_v = target[mask]
        abs_rel = torch.mean(torch.abs(pred_v - target_v) / target_v.clamp_min(1e-6))
        rmse = torch.sqrt(torch.mean((pred_v - target_v) ** 2))
        self.abs_rel_sum += float(abs_rel.item())
        self.rmse_sum += float(rmse.item())
        self.count += 1

    def compute(self) -> dict:
        if self.count == 0:
            return {"AbsRel": float("nan"), "RMSE": float("nan")}
        return {
            "AbsRel": self.abs_rel_sum / self.count,
            "RMSE": self.rmse_sum / self.count,
        }
