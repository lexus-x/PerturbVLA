"""RobustVLA wrapper for perturbation-aware VLA training.

This module provides the ``RobustVLA`` class that wraps any base VLA model
and adds perturbation training capabilities. It implements the full
perturbation-robust forward pass and integrates with the adversarial
training loop.

Architecture:
    Base VLA → Encoder → Latent Representation → Action Head
                  ↑
            Perturbation Layer (during training)
                  ↑
        Perturbation Composer (camera, scene, action)

The ``RobustVLA`` wrapper:
1. Applies perturbations to observations during training.
2. Computes representations for both clean and perturbed inputs.
3. Combines task loss with robustness objectives.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch
import torch.nn as nn
from torch import Tensor

from perturbvla.losses import CombinedRobustnessLoss
from perturbvla.perturbations import (
    PerturbationComposer,
    PerturbationTransform,
    create_default_perturbation_suite,
)

logger = logging.getLogger(__name__)


class SimpleEncoder(nn.Module):
    """Simple CNN encoder for observations.

    A lightweight convolutional encoder that maps image observations
    to a latent representation.

    Args:
        input_channels: Number of input channels (e.g., 3 for RGB).
        latent_dim: Dimensionality of the output latent vector.
    """

    def __init__(self, input_channels: int = 3, latent_dim: int = 256) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, latent_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Encode an observation.

        Args:
            x: Image tensor of shape ``(B, C, H, W)``.

        Returns:
            Latent representation of shape ``(B, latent_dim)``.
        """
        return self.encoder(x)


class ActionHead(nn.Module):
    """MLP action prediction head.

    Maps a latent representation to an action vector.

    Args:
        latent_dim: Input latent dimension.
        action_dim: Output action dimension.
        hidden_dims: List of hidden layer dimensions.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        action_dim: int = 7,
        hidden_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]
        layers: list[nn.Module] = []
        in_dim = latent_dim
        for h_dim in hidden_dims:
            layers.extend([nn.Linear(in_dim, h_dim), nn.ReLU(inplace=True)])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, action_dim))
        self.head = nn.Sequential(*layers)

    def forward(self, z: Tensor) -> Tensor:
        """Predict action from latent representation.

        Args:
            z: Latent tensor of shape ``(B, latent_dim)``.

        Returns:
            Action tensor of shape ``(B, action_dim)``.
        """
        return self.head(z)


class RobustVLA(nn.Module):
    """Robust VLA model with perturbation-aware training.

    Wraps a base encoder and action head with perturbation transforms
    and combined robustness loss. During training, observations are
    perturbed and the model learns to produce consistent representations
    and actions.

    Args:
        encoder: Observation encoder network.
        action_head: Action prediction head.
        perturbations: List of perturbation transforms to apply.
            If ``None``, uses the default perturbation suite.
        composer_mode: How to compose perturbations (``"sequential"`` or
            ``"random_k"``).
        lambda_cr: Contrastive robustness loss weight.
        lambda_pi: Perturbation-invariant loss weight.
        lambda_ac: Adversarial consistency loss weight.
    """

    def __init__(
        self,
        encoder: Optional[nn.Module] = None,
        action_head: Optional[nn.Module] = None,
        perturbations: Optional[list[PerturbationTransform]] = None,
        composer_mode: str = "random_k",
        lambda_cr: float = 0.1,
        lambda_pi: float = 0.1,
        lambda_ac: float = 0.5,
    ) -> None:
        super().__init__()
        self.encoder = encoder or SimpleEncoder()
        self.action_head = action_head or ActionHead()

        if perturbations is not None:
            self.perturbation_list = perturbations
        else:
            suite = create_default_perturbation_suite(epsilon=0.1)
            self.perturbation_list = list(suite.values())

        self.composer = PerturbationComposer(
            self.perturbation_list, mode=composer_mode, k=3
        )
        self.combined_loss = CombinedRobustnessLoss(
            lambda_cr=lambda_cr, lambda_pi=lambda_pi, lambda_ac=lambda_ac
        )
        self._training_perturbation_active = True

    @property
    def latent_dim(self) -> int:
        """Return the encoder's output dimension."""
        # Infer from encoder's last linear layer
        for module in reversed(list(self.encoder.modules())):
            if isinstance(module, nn.Linear):
                return module.out_features
        return 256

    def encode(self, observation: Tensor) -> Tensor:
        """Encode an observation into a latent representation.

        Args:
            observation: Image tensor of shape ``(B, C, H, W)``.

        Returns:
            Latent representation of shape ``(B, latent_dim)``.
        """
        return self.encoder(observation)

    def predict_action(self, z: Tensor) -> Tensor:
        """Predict action from a latent representation.

        Args:
            z: Latent tensor of shape ``(B, latent_dim)``.

        Returns:
            Action tensor of shape ``(B, action_dim)``.
        """
        return self.action_head(z)

    def forward(
        self,
        observation: Tensor,
        return_perturbed: bool = False,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]:
        """Forward pass through the model.

        During training with perturbation active, returns both clean
        and perturbed representations and actions.

        Args:
            observation: Image tensor of shape ``(B, C, H, W)``.
            return_perturbed: Whether to also return perturbed outputs.
                During training, this is automatically set.

        Returns:
            If ``return_perturbed`` is False: ``(z_clean, action_clean)``.
            If True: ``(z_clean, action_clean, z_perturbed, action_perturbed)``.
        """
        z_clean = self.encode(observation)
        action_clean = self.predict_action(z_clean)

        if return_perturbed or (self.training and self._training_perturbation_active):
            obs_perturbed = self.composer(observation)
            z_perturbed = self.encode(obs_perturbed)
            action_perturbed = self.predict_action(z_perturbed)
            return z_clean, action_clean, z_perturbed, action_perturbed

        return z_clean, action_clean

    def compute_loss(
        self,
        observation: Tensor,
        target_action: Tensor,
        task_loss_fn: Optional[nn.Module] = None,
    ) -> dict[str, Tensor]:
        """Compute the full robustness-aware loss.

        Args:
            observation: Input image tensor.
            target_action: Ground truth action.
            task_loss_fn: Task loss function. Defaults to MSE.

        Returns:
            Dictionary of loss components.
        """
        if task_loss_fn is None:
            task_loss_fn = nn.MSELoss()

        z_clean, action_clean, z_perturbed, action_perturbed = self.forward(observation)
        task_loss = task_loss_fn(action_clean, target_action)

        return self.combined_loss(
            task_loss=task_loss,
            z_clean=z_clean,
            z_perturbed=z_perturbed,
            action_clean=action_clean,
            action_perturbed=action_perturbed,
        )

    def set_perturbation_active(self, active: bool) -> None:
        """Enable or disable perturbation during training.

        Args:
            active: ``True`` to enable perturbation, ``False`` to disable.
        """
        self._training_perturbation_active = active

    def get_robustness_params(self) -> dict[str, Any]:
        """Return robustness-relevant hyperparameters.

        Returns:
            Dictionary of robustness configuration.
        """
        return {
            "num_perturbations": len(self.perturbation_list),
            "perturbation_names": [t.__class__.__name__ for t in self.perturbation_list],
            "composer_mode": self.composer.mode,
            "composer_k": self.composer.k,
            "combined_loss_lambda_cr": self.combined_loss.lambda_cr,
            "combined_loss_lambda_pi": self.combined_loss.lambda_pi,
            "combined_loss_lambda_ac": self.combined_loss.lambda_ac,
        }


def create_default_robust_vla(
    input_channels: int = 3,
    latent_dim: int = 256,
    action_dim: int = 7,
    epsilon: float = 0.1,
) -> RobustVLA:
    """Create a RobustVLA with default architecture.

    Args:
        input_channels: Number of image channels.
        latent_dim: Latent space dimensionality.
        action_dim: Action space dimensionality.
        epsilon: Perturbation budget.

    Returns:
        A ``RobustVLA`` instance with default configuration.
    """
    encoder = SimpleEncoder(input_channels=input_channels, latent_dim=latent_dim)
    action_head = ActionHead(latent_dim=latent_dim, action_dim=action_dim)
    suite = create_default_perturbation_suite(epsilon=epsilon)
    return RobustVLA(
        encoder=encoder,
        action_head=action_head,
        perturbations=list(suite.values()),
    )
