"""Tests for the training pipeline and model components.

Validates:
- Model forward pass and loss computation.
- Adversarial training loop executes without errors.
- Conformal certification pipeline.
- Robustness evaluation metrics.
"""

import pytest
import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

from perturbvla.adversarial import AdversarialConfig, AdversarialTrainer, PGDPerturbationGenerator
from perturbvla.certificates import (
    ConformalRobustnessCertificate,
    AdaptiveConformalCertificate,
    RobustnessCertifier,
)
from perturbvla.evaluation import RobustnessEvaluator, compute_success_rate, compute_robustness_auc
from perturbvla.losses import (
    AdversarialConsistencyLoss,
    CombinedRobustnessLoss,
    ContrastiveRobustnessLoss,
    PerturbationInvariantLoss,
)
from perturbvla.models import RobustVLA, SimpleEncoder, ActionHead, create_default_robust_vla
from perturbvla.perturbations import (
    CameraNoise,
    PerturbationConfig,
    PerturbationDomain,
)


@pytest.fixture
def small_model() -> RobustVLA:
    """Create a small RobustVLA for testing."""
    return RobustVLA(
        encoder=SimpleEncoder(input_channels=3, latent_dim=32),
        action_head=ActionHead(latent_dim=32, action_dim=4),
        perturbations=[
            CameraNoise(PerturbationConfig(epsilon=0.1, domain=PerturbationDomain.CAMERA)),
        ],
    )


@pytest.fixture
def dummy_dataloader() -> DataLoader:
    """Create a small dummy dataloader."""
    images = torch.rand(16, 3, 32, 32)
    actions = torch.rand(16, 4)
    ds = TensorDataset(images, actions)
    return DataLoader(ds, batch_size=4)


class TestSimpleEncoder:
    """Tests for the SimpleEncoder."""

    def test_forward_shape(self) -> None:
        encoder = SimpleEncoder(input_channels=3, latent_dim=64)
        x = torch.rand(2, 3, 64, 64)
        z = encoder(x)
        assert z.shape == (2, 64)

    def test_different_sizes(self) -> None:
        encoder = SimpleEncoder(input_channels=3, latent_dim=128)
        for size in [32, 64, 128]:
            x = torch.rand(1, 3, size, size)
            z = encoder(x)
            assert z.shape == (1, 128)


class TestActionHead:
    """Tests for the ActionHead."""

    def test_forward_shape(self) -> None:
        head = ActionHead(latent_dim=64, action_dim=7)
        z = torch.rand(4, 64)
        a = head(z)
        assert a.shape == (4, 7)

    def test_custom_hidden(self) -> None:
        head = ActionHead(latent_dim=32, action_dim=3, hidden_dims=[64, 32])
        z = torch.rand(2, 32)
        a = head(z)
        assert a.shape == (2, 3)


class TestRobustVLA:
    """Tests for the RobustVLA model."""

    def test_forward_train(self, small_model: RobustVLA) -> None:
        small_model.train()
        x = torch.rand(2, 3, 32, 32)
        result = small_model(x)
        # In training mode with perturbation active, returns 4 tensors
        assert len(result) == 4
        z_clean, a_clean, z_pert, a_pert = result
        assert z_clean.shape == (2, 32)
        assert a_clean.shape == (2, 4)

    def test_forward_eval(self, small_model: RobustVLA) -> None:
        small_model.eval()
        x = torch.rand(2, 3, 32, 32)
        result = small_model(x)
        assert len(result) == 2
        z, a = result
        assert z.shape == (2, 32)
        assert a.shape == (2, 4)

    def test_compute_loss(self, small_model: RobustVLA) -> None:
        small_model.train()
        x = torch.rand(2, 3, 32, 32)
        y = torch.rand(2, 4)
        loss_dict = small_model.compute_loss(x, y)
        assert "total" in loss_dict
        assert "task" in loss_dict
        assert "contrastive_robustness" in loss_dict
        assert loss_dict["total"].requires_grad

    def test_set_perturbation_active(self, small_model: RobustVLA) -> None:
        small_model.train()
        small_model.set_perturbation_active(False)
        x = torch.rand(2, 3, 32, 32)
        result = small_model(x)
        assert len(result) == 2  # No perturbed outputs

    def test_get_robustness_params(self, small_model: RobustVLA) -> None:
        params = small_model.get_robustness_params()
        assert "num_perturbations" in params
        assert "perturbation_names" in params
        assert params["num_perturbations"] == 1

    def test_create_default(self) -> None:
        model = create_default_robust_vla(input_channels=3, latent_dim=64, action_dim=5)
        assert isinstance(model, RobustVLA)
        params = model.get_robustness_params()
        assert params["num_perturbations"] == 11


class TestLosses:
    """Tests for loss functions."""

    def test_contrastive_robustness(self) -> None:
        loss_fn = ContrastiveRobustnessLoss(temperature=0.07)
        z_clean = torch.rand(4, 32)
        z_pert = torch.rand(4, 32)
        loss = loss_fn(z_clean, z_pert)
        assert loss.ndim == 0  # scalar
        assert loss.item() > 0

    def test_contrastive_with_negatives(self) -> None:
        loss_fn = ContrastiveRobustnessLoss(temperature=0.07)
        z_clean = torch.rand(4, 32)
        z_pert = torch.rand(4, 32)
        neg = torch.rand(8, 32)
        loss = loss_fn(z_clean, z_pert, negatives=neg)
        assert loss.ndim == 0

    def test_contrastive_invalid_temperature(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            ContrastiveRobustnessLoss(temperature=-1.0)

    def test_perturbation_invariant_mse(self) -> None:
        loss_fn = PerturbationInvariantLoss(metric="mse")
        z = torch.rand(4, 32)
        loss = loss_fn(z, z)  # Same input → loss should be 0
        assert loss.item() < 1e-6

    def test_perturbation_invariant_cosine(self) -> None:
        loss_fn = PerturbationInvariantLoss(metric="cosine")
        z = torch.rand(4, 32)
        loss = loss_fn(z, z)
        assert loss.item() < 1e-6

    def test_adversarial_consistency(self) -> None:
        loss_fn = AdversarialConsistencyLoss()
        a = torch.rand(4, 7)
        loss = loss_fn(a, a)
        assert loss.item() < 1e-6

    def test_combined_loss(self) -> None:
        loss_fn = CombinedRobustnessLoss(lambda_cr=0.1, lambda_pi=0.1, lambda_ac=0.5)
        result = loss_fn(
            task_loss=torch.tensor(1.0),
            z_clean=torch.rand(4, 32),
            z_perturbed=torch.rand(4, 32),
            action_clean=torch.rand(4, 7),
            action_perturbed=torch.rand(4, 7),
        )
        assert "total" in result
        assert result["total"].ndim == 0


class TestAdversarialTraining:
    """Tests for the adversarial training loop."""

    def test_pgd_generator(self, small_model: RobustVLA) -> None:
        gen = PGDPerturbationGenerator(epsilon=0.1, step_size=0.01, num_steps=3)
        x = torch.rand(2, 3, 32, 32)
        y = torch.rand(2, 4)
        loss_fn = torch.nn.MSELoss()
        delta = gen.generate(small_model, x, y, loss_fn)
        assert delta.shape == x.shape
        assert delta.abs().max() <= 0.1 + 1e-6

    def test_pgd_l2(self, small_model: RobustVLA) -> None:
        gen = PGDPerturbationGenerator(epsilon=0.1, step_size=0.01, num_steps=3, norm="l2")
        x = torch.rand(2, 3, 32, 32)
        y = torch.rand(2, 4)
        loss_fn = torch.nn.MSELoss()
        delta = gen.generate(small_model, x, y, loss_fn)
        # L2 norm should be <= epsilon
        flat_delta = delta.flatten(1)
        l2_norms = flat_delta.norm(dim=1)
        assert (l2_norms <= 0.1 + 1e-5).all()

    def test_trainer_runs(self, small_model: RobustVLA, dummy_dataloader: DataLoader) -> None:
        config = AdversarialConfig(
            pgd_steps=2,
            pgd_step_size=0.01,
            epsilon=0.1,
            warmup_epochs=1,
        )
        optimizer = torch.optim.Adam(small_model.parameters(), lr=1e-3)
        trainer = AdversarialTrainer(small_model, config, optimizer)

        losses = trainer.train(dummy_dataloader, num_epochs=3)
        assert len(losses) == 3
        assert all("total" in l for l in losses)

    def test_checkpoint_save_load(
        self, small_model: RobustVLA, dummy_dataloader: DataLoader, tmp_path
    ) -> None:
        config = AdversarialConfig(warmup_epochs=0, pgd_steps=1)
        optimizer = torch.optim.Adam(small_model.parameters(), lr=1e-3)
        trainer = AdversarialTrainer(small_model, config, optimizer)
        trainer.train(dummy_dataloader, num_epochs=1)

        ckpt_path = str(tmp_path / "test_ckpt.pt")
        trainer.save_checkpoint(ckpt_path)

        # Load into a new trainer
        new_model = RobustVLA(
            encoder=SimpleEncoder(3, 32),
            action_head=ActionHead(32, 4),
            perturbations=small_model.perturbation_list,
        )
        new_opt = torch.optim.Adam(new_model.parameters(), lr=1e-3)
        new_trainer = AdversarialTrainer(new_model, config, new_opt)
        new_trainer.load_checkpoint(ckpt_path)
        assert len(new_trainer.history) > 0


class TestCertificates:
    """Tests for conformal robustness certificates."""

    def test_basic_calibration(self) -> None:
        cert = ConformalRobustnessCertificate(alpha=0.1)
        cal_scores = np.random.exponential(1.0, size=100)
        threshold = cert.calibrate(cal_scores)
        assert threshold > 0

    def test_certify(self) -> None:
        cert = ConformalRobustnessCertificate(alpha=0.1)
        cal_scores = np.random.exponential(1.0, size=200)
        cert.calibrate(cal_scores)

        test_scores = np.random.exponential(0.5, size=100)
        result = cert.certify(test_scores, perturbation_budget=0.1)
        assert result.coverage_empirical >= 0
        assert result.coverage_empirical <= 1.0
        assert result.robustness_bound == 0.9

    def test_certify_before_calibrate_raises(self) -> None:
        cert = ConformalRobustnessCertificate(alpha=0.1)
        with pytest.raises(RuntimeError, match="calibrate"):
            cert.certify(np.array([1.0, 2.0]))

    def test_invalid_alpha(self) -> None:
        with pytest.raises(ValueError):
            ConformalRobustnessCertificate(alpha=0.0)
        with pytest.raises(ValueError):
            ConformalRobustnessCertificate(alpha=1.0)

    def test_adaptive_certificate(self) -> None:
        cert = AdaptiveConformalCertificate(target_coverage=0.9, gamma=0.01)
        scores = np.random.exponential(1.0, size=100)
        threshold = cert.calibrate(scores)
        assert threshold > 0

        # Update with new samples
        for s in np.random.exponential(0.5, size=20):
            cert.update(s)
        assert len(cert._history) == 20

    def test_robustness_certifier(self) -> None:
        certifier = RobustnessCertifier(alpha=0.05)
        cal_losses = np.random.exponential(1.0, size=200)
        test_losses = np.random.exponential(0.5, size=100)
        result = certifier.certify(cal_losses, test_losses, perturbation_budget=0.1)
        assert result.robustness_bound == 0.95


class TestEvaluation:
    """Tests for robustness evaluation metrics."""

    def test_compute_success_rate(self) -> None:
        pred = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        target = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        sr = compute_success_rate(pred, target, threshold=0.1)
        assert sr == 1.0

    def test_compute_success_rate_partial(self) -> None:
        pred = torch.tensor([[1.0, 0.0], [5.0, 5.0]])
        target = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        sr = compute_success_rate(pred, target, threshold=0.5)
        assert sr == 0.5

    def test_robustness_auc(self) -> None:
        eps = np.array([0.0, 0.1, 0.2, 0.3, 0.5])
        sr = np.array([1.0, 0.9, 0.7, 0.5, 0.2])
        auc = compute_robustness_auc(eps, sr)
        assert 0 < auc < 1

    def test_robustness_auc_constant(self) -> None:
        eps = np.array([0.0, 0.5])
        sr = np.array([1.0, 1.0])
        auc = compute_robustness_auc(eps, sr)
        assert abs(auc - 1.0) < 1e-6

    def test_evaluator_single(self, small_model: RobustVLA, dummy_dataloader: DataLoader) -> None:
        small_model.eval()
        evaluator = RobustnessEvaluator(device=torch.device("cpu"))
        pert = list(evaluator.perturbations.values())[0]
        result = evaluator.evaluate_single(small_model, dummy_dataloader, pert, epsilon=0.0)
        assert 0 <= result.success_rate <= 1.0
        assert result.mean_loss >= 0

    def test_evaluator_benchmark(self, small_model: RobustVLA, dummy_dataloader: DataLoader) -> None:
        small_model.eval()
        evaluator = RobustnessEvaluator(
            epsilon_range=[0.0, 0.1],
            device=torch.device("cpu"),
        )
        # Use only one perturbation for speed
        evaluator.perturbations = {
            "camera_noise_gaussian": CameraNoise(
                PerturbationConfig(epsilon=0.1, domain=PerturbationDomain.CAMERA)
            )
        }
        report = evaluator.benchmark(small_model, dummy_dataloader)
        assert 0 <= report.baseline_sr <= 1.0
        assert 0 <= report.overall_auc <= 1.0
        assert "camera_noise_gaussian" in report.curves
