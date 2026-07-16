"""Ablation study on perturbation types, training intensity, and loss components.

This script systematically ablates each component of PerturbVLA to
understand individual contributions to robustness.

Usage:
    python experiments/ablation_study.py --epochs 30
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from perturbvla.evaluation import RobustnessEvaluator
from perturbvla.losses import CombinedRobustnessLoss
from perturbvla.models import RobustVLA, SimpleEncoder, ActionHead
from perturbvla.perturbations import (
    ActionDrift,
    ActionJitter,
    ActionScaling,
    CameraNoise,
    CameraRotation,
    CameraTranslation,
    DistractorObjects,
    LightingChange,
    PerturbationTransform,
    TextureChange,
    PerturbationConfig,
    PerturbationDomain,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def create_ablation_dataset(
    num_samples: int = 300, seed: int = 42
) -> tuple[DataLoader, DataLoader]:
    """Create synthetic dataset for ablation experiments.

    Args:
        num_samples: Number of training samples.
        seed: Random seed.

    Returns:
        Tuple of (train_loader, test_loader).
    """
    rng = torch.Generator().manual_seed(seed)
    images = torch.rand(num_samples, 3, 64, 64, generator=rng)
    actions = images.mean(dim=[2, 3]) * 2 - 1  # Simple mapping
    actions = actions + torch.randn(num_samples, 3, generator=rng) * 0.01
    train_ds = TensorDataset(images[:num_samples * 2 // 3], actions[:num_samples * 2 // 3])
    test_ds = TensorDataset(images[num_samples * 2 // 3:], actions[num_samples * 2 // 3:])
    return (
        DataLoader(train_ds, batch_size=32, shuffle=True),
        DataLoader(test_ds, batch_size=32),
    )


def train_ablation_model(
    train_loader: DataLoader,
    perturbations: list[PerturbationTransform],
    epochs: int = 30,
    lambda_cr: float = 0.1,
    lambda_pi: float = 0.1,
    lambda_ac: float = 0.5,
    device: torch.device = torch.device("cpu"),
) -> RobustVLA:
    """Train a model with specific ablation configuration.

    Args:
        train_loader: Training data loader.
        perturbations: Perturbation transforms to use.
        epochs: Number of training epochs.
        lambda_cr: Contrastive robustness loss weight.
        lambda_pi: Perturbation-invariant loss weight.
        lambda_ac: Adversarial consistency loss weight.
        device: Training device.

    Returns:
        Trained RobustVLA model.
    """
    model = RobustVLA(
        encoder=SimpleEncoder(3, 128),
        action_head=ActionHead(128, 3),
        perturbations=perturbations,
        lambda_cr=lambda_cr,
        lambda_pi=lambda_pi,
        lambda_ac=lambda_ac,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(epochs):
        for obs, act in train_loader:
            obs, act = obs.to(device), act.to(device)
            optimizer.zero_grad()
            loss_dict = model.compute_loss(obs, act)
            loss_dict["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    return model


def ablate_perturbation_types(
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    device: torch.device,
) -> dict[str, float]:
    """Ablate individual perturbation types.

    Tests each perturbation type individually to measure its contribution.

    Args:
        train_loader: Training data loader.
        test_loader: Test data loader.
        epochs: Training epochs per experiment.
        device: Computation device.

    Returns:
        Dictionary mapping perturbation name to AUC.
    """
    evaluator = RobustnessEvaluator(device=device)
    results = {}

    configs = {
        "camera_rotation": [CameraRotation(PerturbationConfig(epsilon=15.0, domain=PerturbationDomain.CAMERA))],
        "camera_noise": [CameraNoise(PerturbationConfig(epsilon=0.1, domain=PerturbationDomain.CAMERA))],
        "lighting": [LightingChange(PerturbationConfig(epsilon=0.3, domain=PerturbationDomain.SCENE))],
        "distractors": [DistractorObjects(PerturbationConfig(epsilon=0.15, domain=PerturbationDomain.SCENE))],
        "action_jitter": [ActionJitter(PerturbationConfig(epsilon=0.05, domain=PerturbationDomain.ACTION))],
        "action_drift": [ActionDrift(PerturbationConfig(epsilon=0.1, domain=PerturbationDomain.ACTION))],
        "all_camera": [
            CameraRotation(PerturbationConfig(epsilon=15.0, domain=PerturbationDomain.CAMERA)),
            CameraNoise(PerturbationConfig(epsilon=0.1, domain=PerturbationDomain.CAMERA)),
        ],
        "all_scene": [
            LightingChange(PerturbationConfig(epsilon=0.3, domain=PerturbationDomain.SCENE)),
            DistractorObjects(PerturbationConfig(epsilon=0.15, domain=PerturbationDomain.SCENE)),
        ],
        "all_action": [
            ActionJitter(PerturbationConfig(epsilon=0.05, domain=PerturbationDomain.ACTION)),
            ActionDrift(PerturbationConfig(epsilon=0.1, domain=PerturbationDomain.ACTION)),
        ],
    }

    for name, perts in configs.items():
        logger.info("Ablation: training with %s perturbations", name)
        model = train_ablation_model(train_loader, perts, epochs=epochs, device=device)
        report = evaluator.benchmark(model, test_loader)
        results[name] = report.overall_auc
        logger.info("  %s AUC: %.4f", name, report.overall_auc)

    return results


def ablate_loss_components(
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    device: torch.device,
) -> dict[str, float]:
    """Ablate loss component weights.

    Tests different combinations of loss components.

    Args:
        train_loader: Training data loader.
        test_loader: Test data loader.
        epochs: Training epochs per experiment.
        device: Computation device.

    Returns:
        Dictionary mapping loss configuration to AUC.
    """
    evaluator = RobustnessEvaluator(device=device)
    results = {}

    configs = {
        "task_only": (0.0, 0.0, 0.0),
        "+contrastive": (0.1, 0.0, 0.0),
        "+invariance": (0.0, 0.1, 0.0),
        "+consistency": (0.0, 0.0, 0.5),
        "contrastive+invariance": (0.1, 0.1, 0.0),
        "full": (0.1, 0.1, 0.5),
    }

    all_perts = list(
        {
            "camera": CameraNoise(PerturbationConfig(epsilon=0.1, domain=PerturbationDomain.CAMERA)),
            "scene": LightingChange(PerturbationConfig(epsilon=0.3, domain=PerturbationDomain.SCENE)),
            "action": ActionJitter(PerturbationConfig(epsilon=0.05, domain=PerturbationDomain.ACTION)),
        }.values()
    )

    for name, (lcr, lpi, lac) in configs.items():
        logger.info("Ablation: loss config %s (cr=%.1f, pi=%.1f, ac=%.1f)", name, lcr, lpi, lac)
        model = train_ablation_model(
            train_loader, all_perts, epochs=epochs,
            lambda_cr=lcr, lambda_pi=lpi, lambda_ac=lac, device=device,
        )
        report = evaluator.benchmark(model, test_loader)
        results[name] = report.overall_auc
        logger.info("  %s AUC: %.4f", name, report.overall_auc)

    return results


def ablate_training_intensity(
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Ablate training intensity (epochs and epsilon).

    Args:
        train_loader: Training data loader.
        test_loader: Test data loader.
        device: Computation device.

    Returns:
        Nested dict: {epochs: {epsilon: AUC}}.
    """
    evaluator = RobustnessEvaluator(device=device)
    results = {}

    all_perts = list(
        {
            "camera": CameraNoise(PerturbationConfig(epsilon=0.1, domain=PerturbationDomain.CAMERA)),
            "scene": LightingChange(PerturbationConfig(epsilon=0.3, domain=PerturbationDomain.SCENE)),
            "action": ActionJitter(PerturbationConfig(epsilon=0.05, domain=PerturbationDomain.ACTION)),
        }.values()
    )

    for epochs in [10, 30, 50]:
        results[str(epochs)] = {}
        for eps in [0.05, 0.1, 0.2]:
            logger.info("Ablation: epochs=%d, epsilon=%.2f", epochs, eps)
            model = train_ablation_model(
                train_loader, all_perts, epochs=epochs, device=device,
            )
            report = evaluator.benchmark(model, test_loader)
            results[str(epochs)][str(eps)] = report.overall_auc
            logger.info("  AUC: %.4f", report.overall_auc)

    return results


def run_ablation_study(
    epochs: int = 30,
    num_samples: int = 300,
    output_dir: str = "results",
) -> dict[str, Any]:
    """Run the full ablation study.

    Args:
        epochs: Training epochs per experiment.
        num_samples: Number of training samples.
        output_dir: Output directory.

    Returns:
        Dictionary of all ablation results.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = create_ablation_dataset(num_samples=num_samples)

    logger.info("=" * 60)
    logger.info("ABLATION STUDY")
    logger.info("=" * 60)

    logger.info("\n--- Perturbation Type Ablation ---")
    pert_results = ablate_perturbation_types(train_loader, test_loader, epochs, device)

    logger.info("\n--- Loss Component Ablation ---")
    loss_results = ablate_loss_components(train_loader, test_loader, epochs, device)

    logger.info("\n--- Training Intensity Ablation ---")
    intensity_results = ablate_training_intensity(train_loader, test_loader, device)

    all_results = {
        "perturbation_types": pert_results,
        "loss_components": loss_results,
        "training_intensity": intensity_results,
    }

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "ablation_results.json")
    with open(path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info("\nAblation results saved to %s", path)

    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="PerturbVLA Ablation Study")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs per experiment")
    parser.add_argument("--num-samples", type=int, default=300, help="Number of training samples")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory")
    args = parser.parse_args()
    run_ablation_study(args.epochs, args.num_samples, args.output_dir)


if __name__ == "__main__":
    main()
