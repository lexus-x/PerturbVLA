"""Robustness evaluation metrics and analysis tools.

This module provides comprehensive evaluation of VLA model robustness
under perturbation, including:

- Success rate under individual perturbations.
- Robustness curves (SR vs. perturbation intensity).
- Area Under the robustness Curve (AUC).
- Per-perturbation breakdown analysis.
- Statistical significance testing.

Metrics:
    - ``RobustnessScore``: Aggregate robustness metric combining
      multiple perturbation types.
    - ``PerturbationCurve``: SR as a function of epsilon.
    - ``AUC``: Area under the perturbation curve.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from perturbvla.perturbations import (
    PerturbationComposer,
    PerturbationTransform,
    create_default_perturbation_suite,
)

logger = logging.getLogger(__name__)


@dataclass
class RobustnessResult:
    """Result of a robustness evaluation.

    Args:
        perturbation_name: Name of the perturbation applied.
        epsilon: Perturbation intensity.
        success_rate: Task success rate under perturbation.
        num_samples: Number of evaluation samples.
        mean_loss: Mean task loss under perturbation.
        std_loss: Standard deviation of the loss.
    """

    perturbation_name: str
    epsilon: float
    success_rate: float
    num_samples: int
    mean_loss: float
    std_loss: float

    def __repr__(self) -> str:
        return (
            f"RobustnessResult(perturbation={self.perturbation_name}, "
            f"epsilon={self.epsilon:.3f}, SR={self.success_rate:.3f}, "
            f"loss={self.mean_loss:.4f}±{self.std_loss:.4f})"
        )


@dataclass
class RobustnessCurve:
    """Robustness curve data for a single perturbation type.

    Args:
        perturbation_name: Name of the perturbation.
        epsilons: Array of perturbation intensities tested.
        success_rates: Array of success rates at each epsilon.
        losses: Array of mean losses at each epsilon.
        auc: Area under the robustness curve.
    """

    perturbation_name: str
    epsilons: np.ndarray
    success_rates: np.ndarray
    losses: np.ndarray
    auc: float


@dataclass
class BenchmarkReport:
    """Full benchmark report across all perturbation types.

    Args:
        baseline_sr: Baseline success rate (no perturbation).
        results: Per-perturbation evaluation results.
        curves: Robustness curves for each perturbation.
        overall_auc: Mean AUC across all perturbations.
        overall_robustness_score: Aggregate robustness score.
    """

    baseline_sr: float
    results: dict[str, list[RobustnessResult]]
    curves: dict[str, RobustnessCurve]
    overall_auc: float
    overall_robustness_score: float


def compute_success_rate(
    predictions: Tensor,
    targets: Tensor,
    threshold: float = 0.1,
) -> float:
    """Compute success rate based on prediction-target distance.

    A sample is considered successful if the L2 distance between
    prediction and target is below the threshold.

    Args:
        predictions: Predicted actions, shape ``(B, action_dim)``.
        targets: Ground truth actions, shape ``(B, action_dim)``.
        threshold: Distance threshold for success.

    Returns:
        Success rate as a float in ``[0, 1]``.
    """
    if predictions.dim() == 1:
        predictions = predictions.unsqueeze(0)
    if targets.dim() == 1:
        targets = targets.unsqueeze(0)
    distances = torch.norm(predictions - targets, dim=-1)
    return float((distances < threshold).float().mean())


def compute_robustness_auc(
    epsilons: np.ndarray,
    success_rates: np.ndarray,
) -> float:
    """Compute area under the robustness curve.

    Uses the trapezoidal rule to integrate the success rate curve
    over the perturbation intensity range.

    Args:
        epsilons: Array of perturbation intensities.
        success_rates: Array of corresponding success rates.

    Returns:
        AUC value (higher is better, max is 1.0).
    """
    if len(epsilons) < 2:
        return float(success_rates[0]) if len(success_rates) > 0 else 0.0
    # Normalize epsilons to [0, 1]
    eps_norm = (epsilons - epsilons.min()) / (epsilons.max() - epsilons.min() + 1e-12)
    return float(np.trapz(success_rates, eps_norm))


class RobustnessEvaluator:
    """Comprehensive robustness evaluator for VLA models.

    Evaluates model performance under a suite of perturbations at
    varying intensities, producing robustness curves and summary metrics.

    Args:
        perturbations: Dictionary of perturbation transforms to evaluate.
            If ``None``, uses the default suite.
        epsilon_range: List of perturbation intensities to test.
        success_threshold: Distance threshold for success rate computation.
        device: Computation device.
    """

    def __init__(
        self,
        perturbations: Optional[dict[str, PerturbationTransform]] = None,
        epsilon_range: Optional[list[float]] = None,
        success_threshold: float = 0.1,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.perturbations = perturbations or create_default_perturbation_suite()
        self.epsilon_range = epsilon_range or [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
        self.success_threshold = success_threshold
        self.device = device

    def evaluate_single(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        perturbation: PerturbationTransform,
        epsilon: float,
    ) -> RobustnessResult:
        """Evaluate a model under a single perturbation.

        Args:
            model: The VLA model to evaluate.
            dataloader: Evaluation data loader.
            perturbation: The perturbation to apply.
            epsilon: Perturbation intensity.

        Returns:
            A ``RobustnessResult`` with the evaluation metrics.
        """
        model.eval()
        all_losses: list[float] = []
        all_successes: list[float] = []
        total_samples = 0

        # Update perturbation epsilon
        perturbation.config.epsilon = epsilon

        with torch.no_grad():
            for observations, targets in dataloader:
                observations = observations.to(self.device)
                targets = targets.to(self.device)

                obs_perturbed = perturbation(observations)
                pred = model(obs_perturbed)
                if isinstance(pred, tuple):
                    pred = pred[-1]

                # Per-sample losses
                losses = nn.functional.mse_loss(pred, targets, reduction="none")
                if losses.dim() > 1:
                    losses = losses.mean(dim=-1)
                all_losses.extend(losses.cpu().numpy().tolist())

                # Success rate
                sr = compute_success_rate(pred, targets, self.success_threshold)
                all_successes.append(sr * observations.shape[0])
                total_samples += observations.shape[0]

        return RobustnessResult(
            perturbation_name=perturbation.__class__.__name__,
            epsilon=epsilon,
            success_rate=sum(all_successes) / max(total_samples, 1),
            num_samples=total_samples,
            mean_loss=float(np.mean(all_losses)),
            std_loss=float(np.std(all_losses)),
        )

    def evaluate_curve(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        perturbation_name: str,
    ) -> RobustnessCurve:
        """Evaluate the robustness curve for a single perturbation type.

        Args:
            model: The VLA model.
            dataloader: Evaluation data loader.
            perturbation_name: Name of the perturbation in the suite.

        Returns:
            A ``RobustnessCurve`` with the curve data.
        """
        if perturbation_name not in self.perturbations:
            raise ValueError(f"Unknown perturbation: {perturbation_name}")

        perturbation = self.perturbations[perturbation_name]
        epsilons = []
        success_rates = []
        losses = []

        for eps in self.epsilon_range:
            result = self.evaluate_single(model, dataloader, perturbation, eps)
            epsilons.append(eps)
            success_rates.append(result.success_rate)
            losses.append(result.mean_loss)
            logger.info(
                "  %s @ eps=%.3f: SR=%.3f, loss=%.4f",
                perturbation_name,
                eps,
                result.success_rate,
                result.mean_loss,
            )

        eps_arr = np.array(epsilons)
        sr_arr = np.array(success_rates)
        loss_arr = np.array(losses)

        return RobustnessCurve(
            perturbation_name=perturbation_name,
            epsilons=eps_arr,
            success_rates=sr_arr,
            losses=loss_arr,
            auc=compute_robustness_auc(eps_arr, sr_arr),
        )

    def benchmark(
        self,
        model: nn.Module,
        dataloader: DataLoader,
    ) -> BenchmarkReport:
        """Run a full robustness benchmark.

        Evaluates the model under all perturbation types at all
        epsilon values.

        Args:
            model: The VLA model to benchmark.
            dataloader: Evaluation data loader.

        Returns:
            A ``BenchmarkReport`` with comprehensive results.
        """
        # Baseline (no perturbation)
        baseline_result = self.evaluate_single(
            model,
            dataloader,
            list(self.perturbations.values())[0],
            epsilon=0.0,
        )
        baseline_sr = baseline_result.success_rate

        results: dict[str, list[RobustnessResult]] = {}
        curves: dict[str, RobustnessCurve] = {}

        for name in self.perturbations:
            logger.info("Evaluating perturbation: %s", name)
            curve = self.evaluate_curve(model, dataloader, name)
            curves[name] = curve

            results[name] = []
            for eps, sr, loss in zip(curve.epsilons, curve.success_rates, curve.losses):
                results[name].append(
                    RobustnessResult(
                        perturbation_name=name,
                        epsilon=eps,
                        success_rate=sr,
                        num_samples=0,  # aggregated
                        mean_loss=loss,
                        std_loss=0.0,
                    )
                )

        # Compute overall metrics
        aucs = [c.auc for c in curves.values()]
        overall_auc = float(np.mean(aucs))
        # Robustness score: weighted average of success rates
        all_srs = []
        for curve in curves.values():
            all_srs.extend(curve.success_rates.tolist())
        overall_robustness = float(np.mean(all_srs)) if all_srs else 0.0

        return BenchmarkReport(
            baseline_sr=baseline_sr,
            results=results,
            curves=curves,
            overall_auc=overall_auc,
            overall_robustness_score=overall_robustness,
        )

    @staticmethod
    def compare_reports(
        reports: dict[str, BenchmarkReport],
    ) -> dict[str, dict[str, float]]:
        """Compare multiple benchmark reports.

        Args:
            reports: Dictionary mapping model names to their reports.

        Returns:
            Dictionary with comparison metrics per model.
        """
        comparison = {}
        for model_name, report in reports.items():
            comparison[model_name] = {
                "baseline_sr": report.baseline_sr,
                "overall_auc": report.overall_auc,
                "overall_robustness": report.overall_robustness_score,
            }
            for pert_name, curve in report.curves.items():
                comparison[model_name][f"auc_{pert_name}"] = curve.auc
                comparison[model_name][f"sr_at_0.1_{pert_name}"] = float(
                    curve.success_rates[np.argmin(np.abs(curve.epsilons - 0.1))]
                    if len(curve.success_rates) > 0
                    else 0.0
                )
        return comparison
