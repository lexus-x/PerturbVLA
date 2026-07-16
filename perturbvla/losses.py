"""Contrastive robustness loss and perturbation-invariant objectives.

This module provides loss functions designed to learn representations that
are invariant to perturbations while remaining discriminative for the
downstream task.

Loss Functions:
    - ``ContrastiveRobustnessLoss``: Pulls together clean and perturbed
      representations while pushing apart representations from different
      inputs.
    - ``PerturbationInvariantLoss``: Directly minimizes the distance
      between clean and perturbed representations via MSE or cosine
      similarity.
    - ``AdversarialConsistencyLoss``: Ensures that the model's action
      predictions are consistent across perturbations.

Mathematical Formulation:

The contrastive robustness loss for a clean sample $x$ and its perturbed
version $\\pi(x)$ is:

$$\\mathcal{L}_{CR} = -\\log \\frac{\\exp(\\text{sim}(z_x, z_{\\pi(x)}) / \\tau)}{\\sum_{j} \\exp(\\text{sim}(z_x, z_j) / \\tau)}$$

where $z_x = f(x)$ is the representation, $\\text{sim}(\\cdot, \\cdot)$ is
cosine similarity, and $\\tau$ is the temperature parameter.
"""

from __future__ import annotations

from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ContrastiveRobustnessLoss(nn.Module):
    """Contrastive loss for perturbation-invariant representation learning.

    For each anchor (clean representation), the positive is the perturbed
    version of the same input, and negatives are representations from
    other samples in the batch.

    Args:
        temperature: Temperature scaling factor $\\tau$ for the softmax.
        reduction: How to reduce the loss over the batch: ``"mean"``,
            ``"sum"``, or ``"none"``.
    """

    def __init__(self, temperature: float = 0.07, reduction: str = "mean") -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"Temperature must be positive, got {temperature}")
        self.temperature = temperature
        self.reduction = reduction

    def forward(
        self,
        z_clean: Tensor,
        z_perturbed: Tensor,
        negatives: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute the contrastive robustness loss.

        Args:
            z_clean: Clean representations of shape ``(B, D)``.
            z_perturbed: Perturbed representations of shape ``(B, D)``.
            negatives: Optional external negatives of shape ``(N, D)``.
                If ``None``, other samples in the batch serve as negatives.

        Returns:
            Scalar loss tensor (or per-sample if reduction is ``"none"``).
        """
        if z_clean.shape != z_perturbed.shape:
            raise ValueError(
                f"Shape mismatch: clean {z_clean.shape} vs perturbed {z_perturbed.shape}"
            )

        # L2 normalize
        z_clean = F.normalize(z_clean, dim=-1)
        z_perturbed = F.normalize(z_perturbed, dim=-1)

        # Positive similarities: clean ↔ perturbed (same sample)
        pos_sim = (z_clean * z_perturbed).sum(dim=-1) / self.temperature  # (B,)

        if negatives is not None:
            negatives = F.normalize(negatives, dim=-1)
            neg_sim = z_clean @ negatives.T / self.temperature  # (B, N)
            logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)  # (B, 1+N)
        else:
            # Use in-batch negatives
            all_sims = z_clean @ z_perturbed.T / self.temperature  # (B, B)
            # Mask out the diagonal (positive pairs)
            mask = ~torch.eye(z_clean.shape[0], dtype=torch.bool, device=z_clean.device)
            neg_sims = all_sims[mask].view(z_clean.shape[0], -1)  # (B, B-1)
            logits = torch.cat([pos_sim.unsqueeze(1), neg_sims], dim=1)  # (B, B)

        # Cross-entropy with positive at index 0
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits, labels, reduction=self.reduction)
        return loss


class PerturbationInvariantLoss(nn.Module):
    """Direct perturbation-invariance loss.

    Minimizes the distance between representations of clean and
    perturbed inputs. Supports MSE and cosine distance metrics.

    $$\\mathcal{L}_{PI} = d(f(x), f(\\pi(x)))$$

    Args:
        metric: Distance metric — ``"mse"`` for mean squared error,
            ``"cosine"`` for cosine distance.
        reduction: Reduction mode: ``"mean"``, ``"sum"``, or ``"none"``.
    """

    def __init__(self, metric: Literal["mse", "cosine"] = "mse", reduction: str = "mean") -> None:
        super().__init__()
        self.metric = metric
        self.reduction = reduction

    def forward(self, z_clean: Tensor, z_perturbed: Tensor) -> Tensor:
        """Compute the perturbation-invariance loss.

        Args:
            z_clean: Clean representations of shape ``(B, D)``.
            z_perturbed: Perturbed representations of shape ``(B, D)``.

        Returns:
            Scalar loss (or per-sample if reduction is ``"none"``).
        """
        if self.metric == "mse":
            loss = F.mse_loss(z_clean, z_perturbed, reduction="none").mean(dim=-1)
        elif self.metric == "cosine":
            z_clean_n = F.normalize(z_clean, dim=-1)
            z_perturbed_n = F.normalize(z_perturbed, dim=-1)
            cosine_sim = (z_clean_n * z_perturbed_n).sum(dim=-1)
            loss = 1.0 - cosine_sim
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class AdversarialConsistencyLoss(nn.Module):
    """Action prediction consistency under perturbation.

    Ensures that the model's action output is consistent whether
    operating on the clean or perturbed observation:

    $$\\mathcal{L}_{AC} = \\|a_\\theta(x) - a_\\theta(\\pi(x))\\|_2^2$$

    Args:
        weight_mse: Weight for the MSE component.
        weight_cosine: Weight for the cosine similarity component.
        reduction: Reduction mode.
    """

    def __init__(
        self,
        weight_mse: float = 1.0,
        weight_cosine: float = 0.1,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.weight_mse = weight_mse
        self.weight_cosine = weight_cosine
        self.reduction = reduction

    def forward(self, action_clean: Tensor, action_perturbed: Tensor) -> Tensor:
        """Compute the adversarial consistency loss.

        Args:
            action_clean: Action predictions from clean input.
            action_perturbed: Action predictions from perturbed input.

        Returns:
            Scalar loss combining MSE and cosine distance.
        """
        mse = F.mse_loss(action_clean, action_perturbed, reduction="none")
        if mse.dim() > 1:
            mse = mse.mean(dim=-1)
        cos_dist = 1.0 - F.cosine_similarity(action_clean, action_perturbed, dim=-1)
        loss = self.weight_mse * mse + self.weight_cosine * cos_dist
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class RobustnessRegularizer(nn.Module):
    """Gradient-based robustness regularizer.

    Penalizes the gradient norm of the loss with respect to the input,
    encouraging the model to be locally smooth:

    $$\\mathcal{L}_{reg} = \\|\\nabla_x \\mathcal{L}(f(x), y)\\|_2$$

    Args:
        eps: Small epsilon for finite-difference gradient approximation.
        reduction: Reduction mode.
    """

    def __init__(self, eps: float = 1e-3, reduction: str = "mean") -> None:
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, loss_fn: callable, x: Tensor, y: Tensor, model: nn.Module) -> Tensor:
        """Compute the gradient-norm regularizer.

        Args:
            loss_fn: Loss function taking ``(pred, target)``.
            x: Input tensor (must require grad).
            y: Target tensor.
            model: The model to compute predictions.

        Returns:
            Scalar regularizer loss.
        """
        x.requires_grad_(True)
        pred = model(x)
        loss = loss_fn(pred, y)
        grad = torch.autograd.grad(loss, x, create_graph=True, retain_graph=True)[0]
        grad_norm = grad.flatten(1).norm(dim=1)
        if self.reduction == "mean":
            return grad_norm.mean()
        elif self.reduction == "sum":
            return grad_norm.sum()
        return grad_norm


class CombinedRobustnessLoss(nn.Module):
    """Combined loss for robust VLA training.

    Combines task loss, contrastive robustness, perturbation invariance,
    and adversarial consistency:

    $$\\mathcal{L} = \\mathcal{L}_{task} + \\lambda_{cr} \\mathcal{L}_{CR} + \\lambda_{pi} \\mathcal{L}_{PI} + \\lambda_{ac} \\mathcal{L}_{AC}$$

    Args:
        lambda_cr: Weight for contrastive robustness loss.
        lambda_pi: Weight for perturbation-invariant loss.
        lambda_ac: Weight for adversarial consistency loss.
        temperature: Temperature for contrastive loss.
    """

    def __init__(
        self,
        lambda_cr: float = 0.1,
        lambda_pi: float = 0.1,
        lambda_ac: float = 0.5,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.lambda_cr = lambda_cr
        self.lambda_pi = lambda_pi
        self.lambda_ac = lambda_ac
        self.contrastive_loss = ContrastiveRobustnessLoss(temperature=temperature)
        self.invariant_loss = PerturbationInvariantLoss(metric="mse")
        self.consistency_loss = AdversarialConsistencyLoss()

    def forward(
        self,
        task_loss: Tensor,
        z_clean: Tensor,
        z_perturbed: Tensor,
        action_clean: Tensor,
        action_perturbed: Tensor,
    ) -> dict[str, Tensor]:
        """Compute the combined robustness loss.

        Args:
            task_loss: Base task loss (e.g., MSE on actions).
            z_clean: Clean representations from the encoder.
            z_perturbed: Perturbed representations from the encoder.
            action_clean: Action predictions from clean input.
            action_perturbed: Action predictions from perturbed input.

        Returns:
            Dictionary with ``"total"`` loss and individual components.
        """
        cr = self.contrastive_loss(z_clean, z_perturbed)
        pi = self.invariant_loss(z_clean, z_perturbed)
        ac = self.consistency_loss(action_clean, action_perturbed)
        total = task_loss + self.lambda_cr * cr + self.lambda_pi * pi + self.lambda_ac * ac
        return {
            "total": total,
            "task": task_loss,
            "contrastive_robustness": cr,
            "perturbation_invariance": pi,
            "adversarial_consistency": ac,
        }
