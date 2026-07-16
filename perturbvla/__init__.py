"""PerturbVLA: Adversarial Perturbation Training for Robust Vision-Language-Action Models.

This package provides a systematic adversarial perturbation training pipeline
to improve the robustness of Vision-Language-Action (VLA) models against
real-world perturbations including camera noise, lighting changes, and object
displacement.

Modules:
    perturbations: Perturbation transforms for camera, scene, and action domains.
    adversarial: Adversarial training loop with PGD-style perturbation generation.
    losses: Contrastive robustness loss and perturbation-invariant objectives.
    certificates: Conformal prediction for statistical robustness guarantees.
    models: RobustVLA wrapper for perturbation-aware VLA training.
    evaluation: Robustness metrics including SR curves and AUC.
"""

__version__ = "0.1.0"
__author__ = "PerturbVLA Team"

from perturbvla.perturbations import (
    ActionDrift,
    ActionJitter,
    ActionScaling,
    CameraNoise,
    CameraRotation,
    CameraTranslation,
    DistractorObjects,
    LightingChange,
    PerturbationComposer,
    TextureChange,
)
from perturbvla.losses import ContrastiveRobustnessLoss, PerturbationInvariantLoss
from perturbvla.certificates import ConformalRobustnessCertificate
from perturbvla.models import RobustVLA
from perturbvla.evaluation import RobustnessEvaluator

__all__ = [
    "ActionDrift",
    "ActionJitter",
    "ActionScaling",
    "CameraNoise",
    "CameraRotation",
    "CameraTranslation",
    "ContrastiveRobustnessLoss",
    "ConformalRobustnessCertificate",
    "DistractorObjects",
    "LightingChange",
    "PerturbationComposer",
    "PerturbationInvariantLoss",
    "RobustVLA",
    "RobustnessEvaluator",
    "TextureChange",
]
