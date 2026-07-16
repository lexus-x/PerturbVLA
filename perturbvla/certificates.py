"""Conformal prediction for statistical robustness guarantees.

This module implements conformal robustness certificates that provide
finite-sample, distribution-free guarantees on model performance under
perturbation.

Theory:
    Given a calibration set $\\{(x_i, y_i)\\}_{i=1}^n$ and a perturbation
    set $\\mathcal{P}$, the conformal robustness certificate guarantees that
    with probability at least $1 - \\alpha$:

    $$P\\left(\\exists \\pi \\in \\mathcal{P} : \\mathcal{L}(f(\\pi(x_{n+1})), y_{n+1}) > \\hat{q}_{1-\\alpha}\\right) \\leq \\alpha$$

    where $\\hat{q}_{1-\\alpha}$ is the $(1-\\alpha)$-quantile of the
    calibration nonconformity scores.

References:
    Romano et al., "Conformalized Quantile Regression", NeurIPS 2019.
    Barber et al., "Conformal Prediction Under Covariate Shift", 2020.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class CertificateResult:
    """Result of a conformal robustness certificate.

    Args:
        alpha: Significance level (1 - coverage).
        quantile_threshold: The nonconformity score threshold.
        coverage_empirical: Empirical coverage on the calibration set.
        robustness_bound: Guaranteed success rate lower bound.
        num_calibration: Number of calibration samples.
        perturbation_budget: The perturbation budget $\\epsilon$ used.
    """

    alpha: float
    quantile_threshold: float
    coverage_empirical: float
    robustness_bound: float
    num_calibration: int
    perturbation_budget: float

    def __repr__(self) -> str:
        return (
            f"CertificateResult(alpha={self.alpha}, "
            f"robustness_bound={self.robustness_bound:.3f}, "
            f"coverage={self.coverage_empirical:.3f}, "
            f"n={self.num_calibration}, "
            f"epsilon={self.perturbation_budget})"
        )


class ConformalRobustnessCertificate:
    """Conformal robustness certificate provider.

    Computes nonconformity scores on a calibration set under perturbation,
    then uses the quantile to certify robustness on new samples.

    Args:
        alpha: Significance level. The certificate guarantees
            coverage $\\geq 1 - \\alpha$.
        score_type: Nonconformity score type:
            - ``"loss"``: Task loss $\\mathcal{L}(f(\\pi(x)), y)$.
            - ``"max_loss"``: Max loss over a perturbation set.
            ``$\\max_{\\pi \\in \\mathcal{P}} \\mathcal{L}(f(\\pi(x)), y)$$.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        score_type: str = "max_loss",
    ) -> None:
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = alpha
        self.score_type = score_type
        self._calibration_scores: Optional[np.ndarray] = None
        self._threshold: Optional[float] = None

    def compute_nonconformity_scores(
        self,
        losses: np.ndarray,
    ) -> np.ndarray:
        """Compute nonconformity scores from per-sample losses.

        Args:
            losses: Array of per-sample losses from the calibration set.

        Returns:
            Array of nonconformity scores.
        """
        if self.score_type == "loss":
            return losses
        elif self.score_type == "max_loss":
            return losses  # Already max over perturbations
        else:
            raise ValueError(f"Unknown score type: {self.score_type}")

    def calibrate(
        self,
        calibration_losses: np.ndarray,
    ) -> float:
        """Calibrate the certificate on a calibration set.

        Args:
            calibration_losses: Per-sample losses on the calibration set,
                shape ``(n,)``.

        Returns:
            The calibrated threshold $\\hat{q}_{1-\\alpha}$.
        """
        scores = self.compute_nonconformity_scores(calibration_losses)
        n = len(scores)
        # Compute the (1-alpha)(1+1/n) quantile for finite-sample validity
        q_level = np.ceil((1 - self.alpha) * (n + 1)) / n
        q_level = min(q_level, 1.0)
        self._threshold = float(np.quantile(scores, q_level))
        self._calibration_scores = scores
        logger.info(
            "Calibrated with n=%d, alpha=%.3f, threshold=%.4f",
            n,
            self.alpha,
            self._threshold,
        )
        return self._threshold

    def certify(
        self,
        test_losses: np.ndarray,
        perturbation_budget: float = 0.0,
    ) -> CertificateResult:
        """Certify robustness on test samples.

        Args:
            test_losses: Per-sample losses on the test set.
            perturbation_budget: The perturbation budget $\\epsilon$.

        Returns:
            A ``CertificateResult`` with the robustness guarantee.

        Raises:
            RuntimeError: If the certificate has not been calibrated.
        """
        if self._threshold is None:
            raise RuntimeError("Must call `calibrate` before `certify`.")

        scores = self.compute_nonconformity_scores(test_losses)
        # Fraction of test samples with score below threshold
        coverage = float(np.mean(scores <= self._threshold))

        return CertificateResult(
            alpha=self.alpha,
            quantile_threshold=self._threshold,
            coverage_empirical=coverage,
            robustness_bound=1 - self.alpha,
            num_calibration=len(self._calibration_scores) if self._calibration_scores is not None else 0,
            perturbation_budget=perturbation_budget,
        )


class AdaptiveConformalCertificate:
    """Adaptive conformal certificate with coverage control.

    Adjusts the significance level online to maintain the desired
    coverage rate under distribution shift, following Gibbs & Candès
    (2021), "Adaptive Conformal Inference Under Distribution Shift".

    Args:
        target_coverage: Desired coverage level (e.g., 0.9).
        gamma: Learning rate for alpha adaptation.
    """

    def __init__(
        self,
        target_coverage: float = 0.9,
        gamma: float = 0.005,
    ) -> None:
        self.target_coverage = target_coverage
        self.gamma = gamma
        self.alpha = 1 - target_coverage
        self._threshold: Optional[float] = None
        self._history: list[float] = []

    def update(self, score: float) -> bool:
        """Update the alpha based on a new sample's coverage.

        Args:
            score: Nonconformity score of the new sample.

        Returns:
            ``True`` if the sample is covered by the current threshold.
        """
        if self._threshold is None:
            raise RuntimeError("Must calibrate before updating.")

        covered = score <= self._threshold
        # Increase alpha (widen interval) if covered, decrease if not
        self.alpha += self.gamma * (int(not covered) - (1 - self.target_coverage))
        self.alpha = np.clip(self.alpha, 0.01, 0.99)
        self._history.append(self.alpha)
        return covered

    def calibrate(self, scores: np.ndarray) -> float:
        """Calibrate with the current alpha.

        Args:
            scores: Calibration nonconformity scores.

        Returns:
            Calibrated threshold.
        """
        n = len(scores)
        q_level = np.ceil((1 - self.alpha) * (n + 1)) / n
        q_level = min(q_level, 1.0)
        self._threshold = float(np.quantile(scores, q_level))
        return self._threshold


class RobustnessCertifier:
    """High-level robustness certification pipeline.

    Combines perturbation generation, evaluation, and conformal
    certification into a single interface.

    Args:
        model: The VLA model to certify.
        alpha: Significance level for the certificate.
    """

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = alpha
        self.certifier = ConformalRobustnessCertificate(alpha=alpha)

    def evaluate_calibration_set(
        self,
        model: torch.nn.Module,
        dataloader: DataLoader,
        perturbations: list,
        loss_fn: torch.nn.Module,
        device: torch.device = torch.device("cpu"),
    ) -> np.ndarray:
        """Evaluate max loss over perturbations on a calibration set.

        Args:
            model: The model to evaluate.
            dataloader: Calibration data loader.
            perturbations: List of perturbation transforms to apply.
            loss_fn: Loss function.
            device: Computation device.

        Returns:
            Array of per-sample max losses, shape ``(n,)``.
        """
        model.eval()
        max_losses = []

        with torch.no_grad():
            for observations, targets in dataloader:
                observations = observations.to(device)
                targets = targets.to(device)

                batch_max = torch.zeros(observations.shape[0], device=device)
                for perturb in perturbations:
                    obs_perturbed = perturb(observations)
                    pred = model(obs_perturbed)
                    if isinstance(pred, tuple):
                        pred = pred[-1]
                    losses = loss_fn(pred, targets)
                    if losses.dim() > 1:
                        losses = losses.mean(dim=-1)
                    batch_max = torch.max(batch_max, losses)

                max_losses.append(batch_max.cpu().numpy())

        return np.concatenate(max_losses)

    def certify(
        self,
        calibration_losses: np.ndarray,
        test_losses: np.ndarray,
        perturbation_budget: float,
    ) -> CertificateResult:
        """Run the full certification pipeline.

        Args:
            calibration_losses: Per-sample max losses on calibration data.
            test_losses: Per-sample max losses on test data.
            perturbation_budget: The epsilon perturbation budget.

        Returns:
            A ``CertificateResult`` with the robustness guarantee.
        """
        self.certifier.calibrate(calibration_losses)
        return self.certifier.certify(test_losses, perturbation_budget)
