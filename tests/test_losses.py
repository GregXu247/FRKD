from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from frkd.losses import fisher_rao_relational_loss, kl_divergence_loss


def reference_relational_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    def relations(features: torch.Tensor) -> torch.Tensor:
        values = features.float()
        values = (values - values.mean(0, keepdim=True)) / values.std(
            0, keepdim=True
        ).clamp_min(1e-6)
        mapped = torch.softmax(values, dim=1).clamp_min(1e-12).sqrt()
        coefficients = (mapped @ mapped.transpose(0, 1)).clamp(
            -1.0 + 1e-7, 1.0 - 1e-7
        )
        return torch.arccos(coefficients)

    student_relations = relations(student)
    teacher_relations = relations(teacher.detach())
    mask = ~torch.eye(student.shape[0], dtype=torch.bool)
    student_vector = student_relations[mask]
    teacher_vector = teacher_relations[mask]
    scale = teacher_vector.std(unbiased=False).clamp_min(1e-6).detach()
    student_vector = (student_vector - student_vector.mean()) / scale
    teacher_vector = (teacher_vector - teacher_vector.mean()) / scale
    return F.mse_loss(student_vector, teacher_vector)


class LossTest(unittest.TestCase):
    def test_relational_loss_matches_reference_for_different_widths(self) -> None:
        torch.manual_seed(7)
        student = torch.randn(9, 13, requires_grad=True)
        teacher = torch.randn(9, 17, requires_grad=True)
        actual = fisher_rao_relational_loss(student, teacher)
        expected = reference_relational_loss(student, teacher)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
        actual.backward()
        self.assertIsNotNone(student.grad)
        self.assertTrue(bool(torch.isfinite(student.grad).all()))
        self.assertIsNone(teacher.grad)

    def test_small_relation_batch_is_zero(self) -> None:
        student = torch.randn(2, 4, requires_grad=True)
        teacher = torch.randn(2, 5)
        self.assertEqual(float(fisher_rao_relational_loss(student, teacher)), 0.0)

    def test_kl_temperature_validation_and_teacher_detach(self) -> None:
        student = torch.randn(4, 3, requires_grad=True)
        teacher = torch.randn(4, 3, requires_grad=True)
        loss = kl_divergence_loss(student, teacher, temperature=2.0)
        loss.backward()
        self.assertIsNotNone(student.grad)
        self.assertIsNone(teacher.grad)
        with self.assertRaises(ValueError):
            kl_divergence_loss(student, teacher, temperature=0.0)


if __name__ == "__main__":
    unittest.main()
