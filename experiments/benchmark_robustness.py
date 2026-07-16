"""Full robustness benchmark: baseline vs. robust VLA.

This script runs a comprehensive benchmark comparing a standard VLA model
against a perturbation-trained RobustVLA across all perturbation types
and intensities.

Usage:
    python experiments/benchmark_robustness.py --epochs 50 --epsilon 0.1
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from perturbvla.evaluation import RobustnessEvaluator, compute_robustness_auc
from perturbvla.models import RobustVLA, SimpleEncoder, ActionHead, create_default_robust_vla
from perturbvla.perturbations import create_default_perturbation_suite

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def create_synthetic_dataset(
    num_samples: int = 500,
    input_channels: int = 3,
    image_size: int = 64,
    action_dim: int = 7,
    seed: int = 42,
) -> tuple[TensorDataset, TensorDataset, TensorDataset]:
    """Create a synthetic dataset for benchmarking.

    Generates synthetic image-action pairs where the action is a simple
    function of the image content (e.g., mean pixel values).

    Args:
        num_samples: Number of samples per split.
        input_channels: Number of image channels.
        image_size: Spatial dimension of images.
        action_dim: Dimensionality of the action vector.
        seed: Random seed.

    Returns:
        Tuple of (train, calibration, test) TensorDatasets.
    """
    rng = torch.Generator().manual_seed(seed)

    def generate_split(n: int) -> TensorDataset:
        images = torch.rand(n, input_channels, image_size, image_size, generator=rng)
        # Action is a function of image statistics
        actions = torch.zeros(n, action_dim)
        for i in range(action_dim):
            actions[:, i] = images[:, i % input_channels].mean(dim=[1, 2])
        actions = actions + torch.randn(n, action_dim, generator=rng) * 0.01
        return TensorDataset(images, actions)

    return generate_split(num_samples), generate_split(num_samples // 2), generate_split(num_samples // 2)


def train_baseline(
    train_loader: DataLoader,
    epochs: int = 50,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
) -> nn.Module:
    """Train a baseline VLA model without perturbation training.

    Args:
        train_loader: Training data loader.
        epochs: Number of training epochs.
        lr: Learning rate.
        device: Training device.

    Returns:
        Trained baseline model.
    """
    encoder = SimpleEncoder(input_channels=3, latent_dim=128)
    action_head = ActionHead(latent_dim=128, action_dim=7)
    model = nn.Sequential(encoder, action_head).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for obs, act in train_loader:
            obs, act = obs.to(device), act.to(device)
            optimizer.zero_grad()
            z = encoder(obs)
            pred = action_head(z)
            loss = loss_fn(pred, act)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            logger.info("Baseline epoch %d: loss=%.4f", epoch + 1, total_loss / len(train_loader))

    # Wrap to return (z, action) tuple for compatibility
    class BaselineWrapper(nn.Module):
        def __init__(self, enc: nn.Module, head: nn.Module) -> None:
            super().__init__()
            self.enc = enc
            self.head = head

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = self.enc(x)
            return z, self.head(z)

    return BaselineWrapper(encoder, action_head)


def train_robust(
    train_loader: DataLoader,
    epochs: int = 50,
    epsilon: float = 0.1,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
) -> RobustVLA:
    """Train a RobustVLA with perturbation training.

    Args:
        train_loader: Training data loader.
        epochs: Number of training epochs.
        epsilon: Perturbation budget.
        lr: Learning rate.
        device: Training device.

    Returns:
        Trained RobustVLA model.
    """
    model = create_default_robust_vla(
        input_channels=3, latent_dim=128, action_dim=7, epsilon=epsilon
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for obs, act in train_loader:
            obs, act = obs.to(device), act.to(device)
            optimizer.zero_grad()
            loss_dict = model.compute_loss(obs, act)
            loss_dict["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss_dict["total"].item()
        if (epoch + 1) % 10 == 0:
            logger.info("Robust epoch %d: loss=%.4f", epoch + 1, total_loss / len(train_loader))

    return model


def run_benchmark(
    epochs: int = 50,
    epsilon: float = 0.1,
    batch_size: int = 32,
    num_samples: int = 500,
    output_dir: str = "results",
) -> dict:
    """Run the full benchmark.

    Args:
        epochs: Training epochs for both models.
        epsilon: Perturbation budget.
        batch_size: Batch size.
        num_samples: Number of training samples.
        output_dir: Directory for results.

    Returns:
        Dictionary of benchmark results.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # Create datasets
    train_ds, cal_ds, test_ds = create_synthetic_dataset(num_samples=num_samples)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    cal_loader = DataLoader(cal_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    # Train models
    logger.info("Training baseline model...")
    baseline = train_baseline(train_loader, epochs=epochs, device=device)
    logger.info("Training robust model...")
    robust = train_robust(train_loader, epochs=epochs, epsilon=epsilon, device=device)

    # Evaluate
    evaluator = RobustnessEvaluator(
        epsilon_range=[0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5],
        device=device,
    )

    logger.info("Benchmarking baseline...")
    baseline_report = evaluator.benchmark(baseline, test_loader)
    logger.info("Benchmarking robust model...")
    robust_report = evaluator.benchmark(robust, test_loader)

    # Compare
    comparison = RobustnessEvaluator.compare_reports({
        "baseline": baseline_report,
        "robust_vla": robust_report,
    })

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("BENCHMARK RESULTS")
    logger.info("=" * 60)
    logger.info("Baseline SR: %.3f | AUC: %.3f", baseline_report.baseline_sr, baseline_report.overall_auc)
    logger.info("Robust   SR: %.3f | AUC: %.3f", robust_report.baseline_sr, robust_report.overall_auc)
    logger.info("Improvement: AUC +%.3f", robust_report.overall_auc - baseline_report.overall_auc)

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    results = {
        "config": {"epochs": epochs, "epsilon": epsilon, "num_samples": num_samples},
        "baseline": {"auc": baseline_report.overall_auc, "sr": baseline_report.baseline_sr},
        "robust": {"auc": robust_report.overall_auc, "sr": robust_report.baseline_sr},
        "per_perturbation": {},
    }
    for name in baseline_report.curves:
        results["per_perturbation"][name] = {
            "baseline_auc": baseline_report.curves[name].auc,
            "robust_auc": robust_report.curves[name].auc,
        }

    results_path = os.path.join(output_dir, "benchmark_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved to %s", results_path)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="PerturbVLA Robustness Benchmark")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--epsilon", type=float, default=0.1, help="Perturbation budget")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--num-samples", type=int, default=500, help="Number of training samples")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory")
    args = parser.parse_args()
    run_benchmark(
        epochs=args.epochs,
        epsilon=args.epsilon,
        batch_size=args.batch_size,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
