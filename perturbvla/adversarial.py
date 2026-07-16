"""Adversarial training loop with PGD-style perturbation generation.

This module implements the adversarial training procedure for VLA models.
At each training step, worst-case perturbations are generated via
Projected Gradient Descent (PGD) and the model is trained on these
adversarial examples.

The adversarial perturbation generation follows:

$$\\pi^* = \\arg\\max_{\\pi \\in \\mathcal{P}_\\epsilon} \\mathcal{L}(f(\\pi(x)), y)$$

using $K$-step PGD:

$$\\pi^{(k+1)} = \\Pi_{\\mathcal{P}_\\epsilon}\\left(\\pi^{(k)} + \\alpha \\cdot \\text{sign}(\\nabla_\\pi \\mathcal{L})\\right)$$

where $\\Pi$ is the projection onto the $\\epsilon$-ball.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional, Protocol

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from perturbvla.losses import CombinedRobustnessLoss
from perturbvla.perturbations import PerturbationComposer, PerturbationTransform

logger = logging.getLogger(__name__)


@dataclass
class AdversarialConfig:
    """Configuration for adversarial training.

    Args:
        pgd_steps: Number of PGD steps for perturbation generation.
        pgd_step_size: Step size (alpha) for each PGD iteration.
        epsilon: L∞ perturbation budget.
        warmup_epochs: Number of epochs with standard training before
            switching to adversarial training.
        mix_ratio: Ratio of adversarial to clean samples per batch.
            1.0 = fully adversarial, 0.0 = fully clean.
        loss_lambda_cr: Weight for contrastive robustness loss.
        loss_lambda_pi: Weight for perturbation-invariant loss.
        loss_lambda_ac: Weight for adversarial consistency loss.
        random_start: Whether to start PGD from a random point.
        norm: Norm constraint for perturbation: ``"linf"`` or ``"l2"``.
    """

    pgd_steps: int = 7
    pgd_step_size: float = 0.01
    epsilon: float = 0.1
    warmup_epochs: int = 5
    mix_ratio: float = 0.5
    loss_lambda_cr: float = 0.1
    loss_lambda_pi: float = 0.1
    loss_lambda_ac: float = 0.5
    random_start: bool = True
    norm: str = "linf"


class VLAModel(Protocol):
    """Protocol for VLA models compatible with adversarial training.

    Any model that implements these methods can be wrapped for
    perturbation-robust training.
    """

    def encode(self, observation: Tensor) -> Tensor:
        """Encode observation into a latent representation."""
        ...

    def predict_action(self, z: Tensor) -> Tensor:
        """Predict action from latent representation."""
        ...

    def forward(self, observation: Tensor) -> tuple[Tensor, Tensor]:
        """Full forward pass returning (representation, action)."""
        ...

    def parameters(self) -> Any:
        """Return model parameters."""
        ...


class PGDPerturbationGenerator:
    """PGD-based adversarial perturbation generator.

    Generates worst-case perturbations by maximizing the task loss
    via projected gradient descent in the perturbation space.

    Args:
        epsilon: L∞ perturbation budget.
        step_size: PGD step size.
        num_steps: Number of PGD iterations.
        random_start: Start from a random perturbation.
        norm: Norm type (``"linf"`` or ``"l2"``).
    """

    def __init__(
        self,
        epsilon: float = 0.1,
        step_size: float = 0.01,
        num_steps: int = 7,
        random_start: bool = True,
        norm: str = "linf",
    ) -> None:
        self.epsilon = epsilon
        self.step_size = step_size
        self.num_steps = num_steps
        self.random_start = random_start
        self.norm = norm

    def generate(
        self,
        model: nn.Module,
        x: Tensor,
        y: Tensor,
        loss_fn: nn.Module,
    ) -> Tensor:
        """Generate adversarial perturbation via PGD.

        Args:
            model: The model to compute gradients through.
            x: Clean input tensor of shape ``(B, ...)``.
            y: Target tensor.
            loss_fn: Loss function for computing gradients.

        Returns:
            Perturbation tensor $\\delta$ such that $x + \\delta$ is adversarial.
        """
        x_adv = x.detach().clone()

        if self.random_start:
            if self.norm == "linf":
                delta = torch.zeros_like(x).uniform_(-self.epsilon, self.epsilon)
            else:  # l2
                delta = torch.randn_like(x)
                delta_flat = delta.flatten(1)
                delta_flat = delta_flat / (delta_flat.norm(dim=1, keepdim=True) + 1e-12)
                delta = delta_flat.view_as(delta) * self.epsilon
            x_adv = x_adv + delta

        for _ in range(self.num_steps):
            x_adv.requires_grad_(True)
            pred = model(x_adv)
            if isinstance(pred, tuple):
                pred = pred[-1]  # action prediction
            loss = loss_fn(pred, y)
            grad = torch.autograd.grad(loss, x_adv)[0]

            if self.norm == "linf":
                x_adv = x_adv.detach() + self.step_size * grad.sign()
                delta = (x_adv - x).clamp(-self.epsilon, self.epsilon)
            else:  # l2
                grad_flat = grad.flatten(1)
                grad_norm = grad_flat.norm(dim=1, keepdim=True) + 1e-12
                grad_normalized = grad_flat / grad_norm
                delta = (x_adv - x).flatten(1) + self.step_size * grad_normalized
                delta_norm = delta.norm(dim=1, keepdim=True)
                delta = delta * torch.min(
                    torch.ones_like(delta_norm), self.epsilon / (delta_norm + 1e-12)
                )
                delta = delta.view_as(x)

            x_adv = (x + delta).detach()

        return x_adv - x


class AdversarialTrainer:
    """Adversarial training loop for robust VLA models.

    Implements the full adversarial training pipeline:
    1. Standard warmup training for ``config.warmup_epochs``.
    2. Adversarial training with PGD-generated perturbations.
    3. Combined loss with robustness objectives.

    Args:
        model: The VLA model to train.
        config: Adversarial training configuration.
        optimizer: PyTorch optimizer.
        device: Training device.
    """

    def __init__(
        self,
        model: nn.Module,
        config: AdversarialConfig,
        optimizer: Optimizer,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.optimizer = optimizer
        self.device = device

        self.pgd_generator = PGDPerturbationGenerator(
            epsilon=config.epsilon,
            step_size=config.pgd_step_size,
            num_steps=config.pgd_steps,
            random_start=config.random_start,
            norm=config.norm,
        )

        self.combined_loss = CombinedRobustnessLoss(
            lambda_cr=config.loss_lambda_cr,
            lambda_pi=config.loss_lambda_pi,
            lambda_ac=config.loss_lambda_ac,
        )

        self.task_loss_fn = nn.MSELoss()
        self.history: list[dict[str, float]] = []

    def _is_adversarial(self, epoch: int) -> bool:
        """Check if adversarial training should be active.

        Args:
            epoch: Current epoch number.

        Returns:
            ``True`` if past the warmup phase.
        """
        return epoch >= self.config.warmup_epochs

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
    ) -> dict[str, float]:
        """Train for one epoch.

        Args:
            dataloader: Training data loader yielding ``(observations, targets)``.
            epoch: Current epoch number.

        Returns:
            Dictionary of average losses for the epoch.
        """
        self.model.train()
        epoch_losses: dict[str, list[float]] = {
            "total": [],
            "task": [],
            "contrastive_robustness": [],
            "perturbation_invariance": [],
            "adversarial_consistency": [],
        }

        use_adv = self._is_adversarial(epoch)

        for batch_idx, (observations, targets) in enumerate(dataloader):
            observations = observations.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()

            if use_adv:
                # Generate adversarial perturbation
                delta = self.pgd_generator.generate(
                    self.model, observations, targets, self.task_loss_fn
                )
                obs_adv = observations + delta

                # Forward pass on both clean and adversarial
                z_clean, action_clean = self.model(observations)
                z_adv, action_adv = self.model(obs_adv)

                # Clean task loss
                task_loss_clean = self.task_loss_fn(action_clean, targets)
                # Adversarial task loss
                task_loss_adv = self.task_loss_fn(action_adv, targets)

                # Mix clean and adversarial
                task_loss = (
                    (1 - self.config.mix_ratio) * task_loss_clean
                    + self.config.mix_ratio * task_loss_adv
                )

                # Combined robustness loss
                loss_dict = self.combined_loss(
                    task_loss=task_loss,
                    z_clean=z_clean,
                    z_perturbed=z_adv,
                    action_clean=action_clean,
                    action_perturbed=action_adv,
                )
            else:
                # Standard training (warmup)
                z_clean, action_clean = self.model(observations)
                task_loss = self.task_loss_fn(action_clean, targets)
                loss_dict = {
                    "total": task_loss,
                    "task": task_loss,
                    "contrastive_robustness": torch.tensor(0.0),
                    "perturbation_invariance": torch.tensor(0.0),
                    "adversarial_consistency": torch.tensor(0.0),
                }

            loss_dict["total"].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            for key in epoch_losses:
                epoch_losses[key].append(loss_dict[key].item())

        avg_losses = {k: sum(v) / max(len(v), 1) for k, v in epoch_losses.items()}
        self.history.append(avg_losses)
        return avg_losses

    def train(
        self,
        train_loader: DataLoader,
        num_epochs: int,
        val_loader: Optional[DataLoader] = None,
        callback: Optional[callable] = None,
    ) -> list[dict[str, float]]:
        """Full training loop.

        Args:
            train_loader: Training data loader.
            num_epochs: Total number of epochs.
            val_loader: Optional validation data loader.
            callback: Optional function called after each epoch with
                ``(epoch, losses)``.

        Returns:
            List of per-epoch loss dictionaries.
        """
        logger.info(
            "Starting adversarial training: %d epochs, warmup=%d, PGD steps=%d, epsilon=%.3f",
            num_epochs,
            self.config.warmup_epochs,
            self.config.pgd_steps,
            self.config.epsilon,
        )

        all_losses = []
        for epoch in range(num_epochs):
            losses = self.train_epoch(train_loader, epoch)
            all_losses.append(losses)

            log_msg = (
                f"Epoch {epoch + 1}/{num_epochs} | "
                f"total={losses['total']:.4f} | "
                f"task={losses['task']:.4f} | "
                f"adv={'ON' if self._is_adversarial(epoch) else 'OFF'}"
            )
            logger.info(log_msg)

            if callback is not None:
                callback(epoch, losses)

        return all_losses

    def save_checkpoint(self, path: str) -> None:
        """Save training checkpoint.

        Args:
            path: File path for the checkpoint.
        """
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.config,
                "history": self.history,
            },
            path,
        )
        logger.info("Checkpoint saved to %s", path)

    def load_checkpoint(self, path: str) -> None:
        """Load training checkpoint.

        Args:
            path: File path to load the checkpoint from.
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.history = checkpoint["history"]
        logger.info("Checkpoint loaded from %s", path)
