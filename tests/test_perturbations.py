"""Tests for perturbation transforms.

Validates that all perturbation types:
- Produce tensors of the correct shape.
- Are deterministic with a fixed seed.
- Respect the perturbation budget (epsilon).
- Work with both batched and unbatched inputs.
"""

import pytest
import torch
import numpy as np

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
    PerturbationConfig,
    PerturbationDomain,
    PerturbationTransform,
    TextureChange,
    create_default_perturbation_suite,
    get_perturbation_by_domain,
)


@pytest.fixture
def image_batch() -> torch.Tensor:
    """Create a batch of test images."""
    torch.manual_seed(0)
    return torch.rand(4, 3, 64, 64)


@pytest.fixture
def image_single() -> torch.Tensor:
    """Create a single test image."""
    torch.manual_seed(0)
    return torch.rand(3, 64, 64)


@pytest.fixture
def action_batch() -> torch.Tensor:
    """Create a batch of test actions."""
    torch.manual_seed(0)
    return torch.rand(8, 7)


@pytest.fixture
def action_sequence() -> torch.Tensor:
    """Create a batch of action sequences."""
    torch.manual_seed(0)
    return torch.rand(4, 20, 7)


class TestCameraPerturbations:
    """Tests for camera perturbation transforms."""

    def test_camera_rotation_shape(self, image_batch: torch.Tensor) -> None:
        pert = CameraRotation(PerturbationConfig(epsilon=15.0, seed=42))
        result = pert(image_batch)
        assert result.shape == image_batch.shape

    def test_camera_rotation_single(self, image_single: torch.Tensor) -> None:
        pert = CameraRotation(PerturbationConfig(epsilon=10.0, seed=42))
        result = pert(image_single)
        assert result.shape == image_single.shape

    def test_camera_rotation_deterministic(self, image_batch: torch.Tensor) -> None:
        pert1 = CameraRotation(PerturbationConfig(epsilon=15.0, seed=42))
        pert2 = CameraRotation(PerturbationConfig(epsilon=15.0, seed=42))
        r1 = pert1(image_batch)
        r2 = pert2(image_batch)
        assert torch.allclose(r1, r2)

    def test_camera_translation_shape(self, image_batch: torch.Tensor) -> None:
        pert = CameraTranslation(PerturbationConfig(epsilon=0.05, seed=42))
        result = pert(image_batch)
        assert result.shape == image_batch.shape

    def test_camera_noise_gaussian(self, image_batch: torch.Tensor) -> None:
        pert = CameraNoise(PerturbationConfig(epsilon=0.1, seed=42), noise_type="gaussian")
        result = pert(image_batch)
        assert result.shape == image_batch.shape
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_camera_noise_salt_pepper(self, image_batch: torch.Tensor) -> None:
        pert = CameraNoise(PerturbationConfig(epsilon=0.1, seed=42), noise_type="salt_pepper")
        result = pert(image_batch)
        assert result.shape == image_batch.shape

    def test_camera_noise_motion_blur(self, image_batch: torch.Tensor) -> None:
        pert = CameraNoise(PerturbationConfig(epsilon=0.1, seed=42), noise_type="motion_blur")
        result = pert(image_batch)
        assert result.shape == image_batch.shape

    def test_camera_noise_invalid_type(self) -> None:
        with pytest.raises(ValueError, match="Unknown noise type"):
            CameraNoise(noise_type="invalid")


class TestScenePerturbations:
    """Tests for scene perturbation transforms."""

    def test_lighting_change_shape(self, image_batch: torch.Tensor) -> None:
        pert = LightingChange(PerturbationConfig(epsilon=0.3, seed=42))
        result = pert(image_batch)
        assert result.shape == image_batch.shape
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_texture_change_perlin(self, image_batch: torch.Tensor) -> None:
        pert = TextureChange(PerturbationConfig(epsilon=0.2, seed=42), pattern="perlin")
        result = pert(image_batch)
        assert result.shape == image_batch.shape

    def test_texture_change_stripes(self, image_batch: torch.Tensor) -> None:
        pert = TextureChange(PerturbationConfig(epsilon=0.2, seed=42), pattern="stripes")
        result = pert(image_batch)
        assert result.shape == image_batch.shape

    def test_texture_change_checkerboard(self, image_batch: torch.Tensor) -> None:
        pert = TextureChange(PerturbationConfig(epsilon=0.2, seed=42), pattern="checkerboard")
        result = pert(image_batch)
        assert result.shape == image_batch.shape

    def test_distractor_objects_shape(self, image_batch: torch.Tensor) -> None:
        pert = DistractorObjects(
            PerturbationConfig(epsilon=0.15, seed=42), num_distractors=3
        )
        result = pert(image_batch)
        assert result.shape == image_batch.shape


class TestActionPerturbations:
    """Tests for action perturbation transforms."""

    def test_action_jitter_shape(self, action_batch: torch.Tensor) -> None:
        pert = ActionJitter(PerturbationConfig(epsilon=0.05, seed=42))
        result = pert(action_batch)
        assert result.shape == action_batch.shape

    def test_action_jitter_budget(self, action_batch: torch.Tensor) -> None:
        eps = 0.05
        pert = ActionJitter(PerturbationConfig(epsilon=eps, seed=42, p=1.0))
        result = pert(action_batch)
        delta = (result - action_batch).abs()
        # With high probability, most deltas should be within 3*epsilon
        assert delta.mean() < eps * 3

    def test_action_scaling_shape(self, action_batch: torch.Tensor) -> None:
        pert = ActionScaling(PerturbationConfig(epsilon=0.2, seed=42))
        result = pert(action_batch)
        assert result.shape == action_batch.shape

    def test_action_drift_shape(self, action_sequence: torch.Tensor) -> None:
        pert = ActionDrift(PerturbationConfig(epsilon=0.1, seed=42))
        result = pert(action_sequence)
        assert result.shape == action_sequence.shape

    def test_action_drift_increases_with_time(self, action_sequence: torch.Tensor) -> None:
        pert = ActionDrift(PerturbationConfig(epsilon=1.0, seed=42))
        result = pert(action_sequence)
        delta = (result - action_sequence).abs()
        # Drift should generally increase over time
        early_delta = delta[:, :5].mean()
        late_delta = delta[:, -5:].mean()
        assert late_delta > early_delta


class TestPerturbationComposer:
    """Tests for perturbation composition."""

    def test_sequential_compose(self, image_batch: torch.Tensor) -> None:
        perts = [
            CameraRotation(PerturbationConfig(epsilon=5.0, seed=42)),
            LightingChange(PerturbationConfig(epsilon=0.1, seed=42)),
        ]
        composer = PerturbationComposer(perts, mode="sequential")
        result = composer(image_batch)
        assert result.shape == image_batch.shape

    def test_random_k_compose(self, image_batch: torch.Tensor) -> None:
        perts = [
            CameraRotation(PerturbationConfig(epsilon=5.0, seed=42)),
            LightingChange(PerturbationConfig(epsilon=0.1, seed=42)),
            TextureChange(PerturbationConfig(epsilon=0.1, seed=42)),
        ]
        composer = PerturbationComposer(perts, mode="random_k", k=2)
        result = composer(image_batch)
        assert result.shape == image_batch.shape

    def test_empty_composer_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            PerturbationComposer([])

    def test_repr(self) -> None:
        perts = [CameraRotation(PerturbationConfig(epsilon=5.0))]
        composer = PerturbationComposer(perts)
        assert "CameraRotation" in repr(composer)


class TestProbabilityGating:
    """Tests for probability-based perturbation application."""

    def test_p_zero_never_applies(self, image_batch: torch.Tensor) -> None:
        pert = CameraRotation(PerturbationConfig(epsilon=15.0, p=0.0, seed=42))
        result = pert(image_batch)
        assert torch.allclose(result, image_batch)

    def test_p_one_always_applies(self, image_batch: torch.Tensor) -> None:
        pert = CameraRotation(PerturbationConfig(epsilon=15.0, p=1.0, seed=42))
        result = pert(image_batch)
        # With p=1.0, the result should differ (with very high probability)
        assert not torch.allclose(result, image_batch)


class TestFactoryFunctions:
    """Tests for factory and utility functions."""

    def test_create_default_suite(self) -> None:
        suite = create_default_perturbation_suite(epsilon=0.1)
        assert len(suite) == 11
        assert "camera_rotation" in suite
        assert "action_jitter" in suite

    def test_get_by_domain(self) -> None:
        camera_perts = get_perturbation_by_domain(PerturbationDomain.CAMERA)
        assert all(p.domain == PerturbationDomain.CAMERA for p in camera_perts)
        assert len(camera_perts) >= 3

    def test_perturbation_config(self) -> None:
        cfg = PerturbationConfig(epsilon=0.5, p=0.8, domain=PerturbationDomain.ACTION, seed=123)
        assert cfg.epsilon == 0.5
        assert cfg.p == 0.8
        assert cfg.domain == PerturbationDomain.ACTION
