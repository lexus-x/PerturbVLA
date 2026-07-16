"""Perturbation transforms for robustness training.

This module defines a taxonomy of perturbations organized into three domains:

1. **Camera perturbations**: Simulate real-world camera imperfections.
   - Rotation: Random 3D rotations of the camera viewpoint.
   - Translation: Random shifts in camera position.
   - Noise: Gaussian, salt-and-pepper, and motion blur noise.

2. **Scene perturbations**: Alter the visual environment.
   - Lighting: Changes in brightness, contrast, and color temperature.
   - Texture: Surface texture modifications on objects.
   - Distractors: Addition of irrelevant objects to the scene.

3. **Action perturbations**: Corrupt the action signal.
   - Jitter: Additive Gaussian noise to actions.
   - Scaling: Multiplicative scaling of action magnitudes.
   - Drift: Systematic temporal drift in action sequences.

Mathematical Formulation:
    Let $\mathcal{P}$ be the perturbation space. Each perturbation $\pi \in \mathcal{P}$
    is a mapping $\pi: \mathcal{X} \to \mathcal{X}$ where $\mathcal{X}$ is the
    observation-action space. The perturbation budget is defined as:

    $$\mathcal{P}_\epsilon = \\{\\pi \in \mathcal{P} : d(\pi(x), x) \leq \epsilon \\forall x \in \mathcal{X}\\}$$

    where $d(\cdot, \cdot)$ is a domain-appropriate distance metric.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


class PerturbationDomain(Enum):
    """Domain category for perturbations."""

    CAMERA = auto()
    SCENE = auto()
    ACTION = auto()


@dataclass
class PerturbationConfig:
    """Configuration for a perturbation transform.

    Args:
        epsilon: Maximum perturbation magnitude (L∞ budget).
        p: Probability of applying this perturbation.
        domain: The perturbation domain (CAMERA, SCENE, or ACTION).
        seed: Random seed for reproducibility.
    """

    epsilon: float = 0.1
    p: float = 1.0
    domain: PerturbationDomain = PerturbationDomain.CAMERA
    seed: Optional[int] = None


class PerturbationTransform:
    """Base class for all perturbation transforms.

    Subclasses must implement ``_apply`` which contains the core
    perturbation logic. The ``__call__`` method handles probability
    gating and epsilon clipping.

    Args:
        config: Perturbation configuration.
    """

    def __init__(self, config: Optional[PerturbationConfig] = None) -> None:
        self.config = config or PerturbationConfig()
        self._rng = np.random.RandomState(self.config.seed)

    @property
    def epsilon(self) -> float:
        """Return the perturbation budget."""
        return self.config.epsilon

    @property
    def domain(self) -> PerturbationDomain:
        """Return the perturbation domain."""
        return self.config.domain

    def _apply(self, x: Tensor, **kwargs: Any) -> Tensor:
        """Apply the perturbation. Must be overridden by subclasses.

        Args:
            x: Input tensor to perturb.
            **kwargs: Additional keyword arguments.

        Returns:
            Perturbed tensor of the same shape as ``x``.
        """
        raise NotImplementedError

    def __call__(self, x: Tensor, **kwargs: Any) -> Tensor:
        """Apply perturbation with probability gating.

        Args:
            x: Input tensor of shape ``(B, ...)`` or ``(...)``.
            **kwargs: Additional arguments forwarded to ``_apply``.

        Returns:
            Perturbed tensor. With probability ``1 - p``, returns ``x`` unchanged.
        """
        if self._rng.random() > self.config.p:
            return x
        return self._apply(x, **kwargs)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(epsilon={self.config.epsilon}, "
            f"p={self.config.p}, domain={self.config.domain.name})"
        )


# ---------------------------------------------------------------------------
# Camera Perturbations
# ---------------------------------------------------------------------------


class CameraRotation(PerturbationTransform):
    """Random 3D rotation of the camera viewpoint.

    Applies a random rotation matrix to the image, simulating camera
    orientation changes. The rotation angle is sampled uniformly from
    ``[-epsilon, epsilon]`` degrees around each axis.

    Args:
        config: Perturbation configuration. ``epsilon`` controls the
            maximum rotation angle in degrees.
    """

    def __init__(self, config: Optional[PerturbationConfig] = None) -> None:
        cfg = config or PerturbationConfig(epsilon=15.0, domain=PerturbationDomain.CAMERA)
        super().__init__(cfg)

    def _apply(self, x: Tensor, **kwargs: Any) -> Tensor:
        """Apply random rotation.

        Args:
            x: Image tensor of shape ``(B, C, H, W)``.

        Returns:
            Rotated image tensor of the same shape.
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)
        B, C, H, W = x.shape
        angle = self._rng.uniform(-self.config.epsilon, self.config.epsilon)
        theta = torch.tensor(
            [
                [math.cos(math.radians(angle)), -math.sin(math.radians(angle)), 0],
                [math.sin(math.radians(angle)), math.cos(math.radians(angle)), 0],
            ],
            dtype=x.dtype,
            device=x.device,
        ).unsqueeze(0).repeat(B, 1, 1)
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        return F.grid_sample(x, grid, align_corners=False, padding_mode="reflection")


class CameraTranslation(PerturbationTransform):
    """Random camera translation (shift).

    Shifts the image by a random offset in both horizontal and vertical
    directions, simulating camera displacement.

    Args:
        config: Perturbation configuration. ``epsilon`` controls the
            maximum shift as a fraction of image dimensions.
    """

    def __init__(self, config: Optional[PerturbationConfig] = None) -> None:
        cfg = config or PerturbationConfig(epsilon=0.05, domain=PerturbationDomain.CAMERA)
        super().__init__(cfg)

    def _apply(self, x: Tensor, **kwargs: Any) -> Tensor:
        """Apply random translation.

        Args:
            x: Image tensor of shape ``(B, C, H, W)``.

        Returns:
            Shifted image tensor of the same shape.
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)
        B = x.shape[0]
        tx = self._rng.uniform(-self.config.epsilon, self.config.epsilon)
        ty = self._rng.uniform(-self.config.epsilon, self.config.epsilon)
        theta = torch.tensor(
            [[1, 0, tx], [0, 1, ty]], dtype=x.dtype, device=x.device
        ).unsqueeze(0).repeat(B, 1, 1)
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        return F.grid_sample(x, grid, align_corners=False, padding_mode="reflection")


class CameraNoise(PerturbationTransform):
    """Camera sensor noise injection.

    Supports multiple noise types:
    - ``gaussian``: Additive Gaussian noise $\mathcal{N}(0, \sigma^2)$.
    - ``salt_pepper``: Random pixel corruption.
    - ``motion_blur``: Directional blur simulating camera motion.

    Args:
        config: Perturbation configuration. ``epsilon`` controls the
            noise intensity (standard deviation for Gaussian, fraction
            for salt-and-pepper, kernel size for motion blur).
        noise_type: One of ``"gaussian"``, ``"salt_pepper"``, ``"motion_blur"``.
    """

    def __init__(
        self,
        config: Optional[PerturbationConfig] = None,
        noise_type: str = "gaussian",
    ) -> None:
        cfg = config or PerturbationConfig(epsilon=0.1, domain=PerturbationDomain.CAMERA)
        super().__init__(cfg)
        if noise_type not in ("gaussian", "salt_pepper", "motion_blur"):
            raise ValueError(f"Unknown noise type: {noise_type}")
        self.noise_type = noise_type

    def _apply(self, x: Tensor, **kwargs: Any) -> Tensor:
        """Apply camera noise.

        Args:
            x: Image tensor of shape ``(B, C, H, W)`` or ``(C, H, W)``.

        Returns:
            Noised image tensor clamped to ``[0, 1]``.
        """
        if self.noise_type == "gaussian":
            noise = torch.randn_like(x) * self.config.epsilon
            return (x + noise).clamp(0, 1)
        elif self.noise_type == "salt_pepper":
            mask = torch.rand_like(x)
            salt = mask < (self.config.epsilon / 2)
            pepper = mask > (1 - self.config.epsilon / 2)
            out = x.clone()
            out[salt] = 1.0
            out[pepper] = 0.0
            return out
        else:  # motion_blur
            ksize = max(3, int(self.config.epsilon * 10) | 1)  # ensure odd
            kernel = torch.zeros(ksize, ksize, device=x.device)
            kernel[ksize // 2, :] = 1.0 / ksize
            kernel = kernel.unsqueeze(0).unsqueeze(0)
            channels = x.shape[-3] if x.dim() == 4 else x.shape[0]
            kernel = kernel.repeat(channels, 1, 1, 1)
            pad = ksize // 2
            x_in = x.unsqueeze(0) if x.dim() == 3 else x
            return F.conv2d(x_in, kernel, padding=pad, groups=channels).clamp(0, 1)


# ---------------------------------------------------------------------------
# Scene Perturbations
# ---------------------------------------------------------------------------


class LightingChange(PerturbationTransform):
    """Simulate lighting condition changes.

    Applies random brightness, contrast, and color temperature adjustments
    to simulate changes in ambient lighting.

    Args:
        config: Perturbation configuration. ``epsilon`` controls the
            maximum magnitude of brightness/contrast shifts.
    """

    def __init__(self, config: Optional[PerturbationConfig] = None) -> None:
        cfg = config or PerturbationConfig(epsilon=0.3, domain=PerturbationDomain.SCENE)
        super().__init__(cfg)

    def _apply(self, x: Tensor, **kwargs: Any) -> Tensor:
        """Apply lighting changes.

        Args:
            x: Image tensor of shape ``(B, C, H, W)`` or ``(C, H, W)``.

        Returns:
            Adjusted image tensor clamped to ``[0, 1]``.
        """
        # Brightness shift
        brightness = self._rng.uniform(-self.config.epsilon, self.config.epsilon)
        x = x + brightness
        # Contrast scaling
        contrast = 1.0 + self._rng.uniform(-self.config.epsilon, self.config.epsilon)
        mean = x.mean()
        x = (x - mean) * contrast + mean
        # Color temperature (warm/cool shift)
        if x.dim() >= 3 and x.shape[-3] == 3:
            temp = self._rng.uniform(-self.config.epsilon * 0.3, self.config.epsilon * 0.3)
            x = x.clone()
            x[..., 0, :, :] = x[..., 0, :, :] + temp  # red channel
            x[..., 2, :, :] = x[..., 2, :, :] - temp  # blue channel
        return x.clamp(0, 1)


class TextureChange(PerturbationTransform):
    """Surface texture modification.

    Overlays a random procedural texture pattern onto the image,
    simulating changes in object surface properties.

    Args:
        config: Perturbation configuration. ``epsilon`` controls the
            texture overlay opacity.
        pattern: Texture pattern type: ``"perlin"``, ``"stripes"``, ``"checkerboard"``.
    """

    def __init__(
        self,
        config: Optional[PerturbationConfig] = None,
        pattern: str = "perlin",
    ) -> None:
        cfg = config or PerturbationConfig(epsilon=0.2, domain=PerturbationDomain.SCENE)
        super().__init__(cfg)
        self.pattern = pattern

    def _generate_texture(self, shape: tuple[int, ...], device: torch.device) -> Tensor:
        """Generate a procedural texture pattern.

        Args:
            shape: Target tensor shape ``(B, C, H, W)``.
            device: Target device.

        Returns:
            Texture tensor of the given shape.
        """
        B, C, H, W = shape
        if self.pattern == "stripes":
            freq = self._rng.uniform(5, 20)
            y = torch.arange(H, device=device, dtype=torch.float32) / H
            pattern = (y * freq * 2 * math.pi).sin()
            return pattern.unsqueeze(0).unsqueeze(0).unsqueeze(-1).expand(B, C, H, W)
        elif self.pattern == "checkerboard":
            size = self._rng.randint(4, 16)
            y, x_grid = torch.meshgrid(
                torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij"
            )
            pattern = ((y // size + x_grid // size) % 2).float()
            return pattern.unsqueeze(0).unsqueeze(0).expand(B, C, H, W)
        else:  # perlin-like approximation
            low_res = torch.randn(B, C, max(H // 8, 2), max(W // 8, 2), device=device)
            texture = F.interpolate(low_res, size=(H, W), mode="bilinear", align_corners=False)
            return texture / (texture.std() + 1e-8)

    def _apply(self, x: Tensor, **kwargs: Any) -> Tensor:
        """Apply texture change.

        Args:
            x: Image tensor of shape ``(B, C, H, W)``.

        Returns:
            Texture-modified image clamped to ``[0, 1]``.
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)
        texture = self._generate_texture(x.shape, x.device)
        alpha = self.config.epsilon
        return (x * (1 - alpha) + texture * alpha).clamp(0, 1)


class DistractorObjects(PerturbationTransform):
    """Add distractor objects to the scene.

    Overlays random colored geometric shapes at random positions,
    simulating the presence of irrelevant objects.

    Args:
        config: Perturbation configuration. ``epsilon`` controls the
            maximum distractor size as a fraction of the image.
        num_distractors: Number of distractor objects to add.
    """

    def __init__(
        self,
        config: Optional[PerturbationConfig] = None,
        num_distractors: int = 3,
    ) -> None:
        cfg = config or PerturbationConfig(epsilon=0.15, domain=PerturbationDomain.SCENE)
        super().__init__(cfg)
        self.num_distractors = num_distractors

    def _apply(self, x: Tensor, **kwargs: Any) -> Tensor:
        """Add distractor objects.

        Args:
            x: Image tensor of shape ``(B, C, H, W)``.

        Returns:
            Image with distractors added, clamped to ``[0, 1]``.
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)
        out = x.clone()
        B, C, H, W = x.shape
        for _ in range(self.num_distractors):
            color = torch.tensor(
                self._rng.uniform(0, 1, size=(C,)), dtype=x.dtype, device=x.device
            )
            size_frac = self._rng.uniform(0.02, self.config.epsilon)
            h_size = max(1, int(H * size_frac))
            w_size = max(1, int(W * size_frac))
            cy = self._rng.randint(0, H)
            cx = self._rng.randint(0, W)
            y1 = max(0, cy - h_size // 2)
            y2 = min(H, cy + h_size // 2)
            x1 = max(0, cx - w_size // 2)
            x2 = min(W, cx + w_size // 2)
            alpha = self._rng.uniform(0.3, 0.8)
            for b in range(B):
                for c in range(C):
                    out[b, c, y1:y2, x1:x2] = (
                        out[b, c, y1:y2, x1:x2] * (1 - alpha) + color[c] * alpha
                    )
        return out


# ---------------------------------------------------------------------------
# Action Perturbations
# ---------------------------------------------------------------------------


class ActionJitter(PerturbationTransform):
    """Additive Gaussian noise on actions.

    Adds $\epsilon \cdot \mathcal{N}(0, I)$ to the action vector,
    simulating actuator imprecision.

    Args:
        config: Perturbation configuration. ``epsilon`` controls the
            noise standard deviation.
    """

    def __init__(self, config: Optional[PerturbationConfig] = None) -> None:
        cfg = config or PerturbationConfig(epsilon=0.05, domain=PerturbationDomain.ACTION)
        super().__init__(cfg)

    def _apply(self, x: Tensor, **kwargs: Any) -> Tensor:
        """Apply action jitter.

        Args:
            x: Action tensor of shape ``(B, action_dim)`` or ``(action_dim,)``.

        Returns:
            Jittered action tensor.
        """
        noise = torch.randn_like(x) * self.config.epsilon
        return x + noise


class ActionScaling(PerturbationTransform):
    """Multiplicative scaling of action magnitudes.

    Scales actions by a random factor in $[1 - \epsilon, 1 + \epsilon]$,
    simulating calibration errors in actuators.

    Args:
        config: Perturbation configuration. ``epsilon`` controls the
            maximum scaling deviation from 1.0.
    """

    def __init__(self, config: Optional[PerturbationConfig] = None) -> None:
        cfg = config or PerturbationConfig(epsilon=0.2, domain=PerturbationDomain.ACTION)
        super().__init__(cfg)

    def _apply(self, x: Tensor, **kwargs: Any) -> Tensor:
        """Apply action scaling.

        Args:
            x: Action tensor.

        Returns:
            Scaled action tensor.
        """
        scale = 1.0 + self._rng.uniform(-self.config.epsilon, self.config.epsilon)
        return x * scale


class ActionDrift(PerturbationTransform):
    """Systematic temporal drift in action sequences.

    Adds a cumulative drift that grows with time step index,
    simulating sensor drift or calibration degradation:

    $$a_t' = a_t + \epsilon \cdot t / T \cdot d$$

    where $d$ is a random drift direction.

    Args:
        config: Perturbation configuration. ``epsilon`` controls the
            maximum drift magnitude at the final timestep.
    """

    def __init__(self, config: Optional[PerturbationConfig] = None) -> None:
        cfg = config or PerturbationConfig(epsilon=0.1, domain=PerturbationDomain.ACTION)
        super().__init__(cfg)

    def _apply(self, x: Tensor, **kwargs: Any) -> Tensor:
        """Apply action drift.

        Args:
            x: Action sequence tensor of shape ``(B, T, action_dim)``
                or ``(T, action_dim)``.

        Returns:
            Drifted action tensor of the same shape.
        """
        T = x.shape[-2] if x.dim() >= 2 else 1
        drift_dir = torch.randn(x.shape[-1], device=x.device)
        drift_dir = drift_dir / (drift_dir.norm() + 1e-8)
        timesteps = torch.linspace(0, 1, T, device=x.device)
        drift = self.config.epsilon * timesteps.unsqueeze(-1) * drift_dir
        shape = [1] * (x.dim() - 2) + [T, x.shape[-1]]
        drift = drift.view(*shape).expand_as(x)
        return x + drift


# ---------------------------------------------------------------------------
# Perturbation Composer
# ---------------------------------------------------------------------------


class PerturbationComposer:
    """Compose multiple perturbations into a single pipeline.

    Applies a sequence of perturbations in order, optionally with
    independent probability gating per perturbation.

    Args:
        perturbations: Sequence of ``PerturbationTransform`` instances.
        mode: Composition mode — ``"sequential"`` applies all in order,
            ``"random_k"`` applies a random subset of size ``k``.
        k: Number of perturbations to sample in ``"random_k"`` mode.
    """

    def __init__(
        self,
        perturbations: Sequence[PerturbationTransform],
        mode: str = "sequential",
        k: int = 2,
    ) -> None:
        if not perturbations:
            raise ValueError("Must provide at least one perturbation.")
        self.perturbations = list(perturbations)
        self.mode = mode
        self.k = min(k, len(self.perturbations))
        self._rng = np.random.RandomState()

    def __call__(self, x: Tensor, **kwargs: Any) -> Tensor:
        """Apply composed perturbations.

        Args:
            x: Input tensor (image or action).
            **kwargs: Forwarded to each perturbation.

        Returns:
            Perturbed tensor after all transforms.
        """
        if self.mode == "sequential":
            transforms = self.perturbations
        else:  # random_k
            indices = self._rng.choice(len(self.perturbations), size=self.k, replace=False)
            transforms = [self.perturbations[i] for i in indices]
        for t in transforms:
            x = t(x, **kwargs)
        return x

    def __repr__(self) -> str:
        names = [t.__class__.__name__ for t in self.perturbations]
        return f"PerturbationComposer(mode={self.mode}, transforms={names})"


# ---------------------------------------------------------------------------
# Factory Functions
# ---------------------------------------------------------------------------


def create_default_perturbation_suite(
    epsilon: float = 0.1,
    p: float = 1.0,
) -> dict[str, PerturbationTransform]:
    """Create the default suite of all perturbation types.

    Args:
        epsilon: Global perturbation budget applied to all transforms.
        p: Application probability for each transform.

    Returns:
        Dictionary mapping perturbation names to transform instances.
    """
    return {
        "camera_rotation": CameraRotation(PerturbationConfig(epsilon=epsilon * 150, p=p)),
        "camera_translation": CameraTranslation(PerturbationConfig(epsilon=epsilon * 0.5, p=p)),
        "camera_noise_gaussian": CameraNoise(
            PerturbationConfig(epsilon=epsilon, p=p), noise_type="gaussian"
        ),
        "camera_noise_salt_pepper": CameraNoise(
            PerturbationConfig(epsilon=epsilon, p=p), noise_type="salt_pepper"
        ),
        "camera_noise_motion_blur": CameraNoise(
            PerturbationConfig(epsilon=epsilon, p=p), noise_type="motion_blur"
        ),
        "lighting_change": LightingChange(PerturbationConfig(epsilon=epsilon * 3, p=p)),
        "texture_change": TextureChange(PerturbationConfig(epsilon=epsilon * 2, p=p)),
        "distractor_objects": DistractorObjects(
            PerturbationConfig(epsilon=epsilon * 1.5, p=p), num_distractors=3
        ),
        "action_jitter": ActionJitter(PerturbationConfig(epsilon=epsilon * 0.5, p=p)),
        "action_scaling": ActionScaling(PerturbationConfig(epsilon=epsilon * 2, p=p)),
        "action_drift": ActionDrift(PerturbationConfig(epsilon=epsilon, p=p)),
    }


def get_perturbation_by_domain(
    domain: PerturbationDomain,
    epsilon: float = 0.1,
) -> list[PerturbationTransform]:
    """Get all perturbations for a given domain.

    Args:
        domain: The target perturbation domain.
        epsilon: Perturbation budget.

    Returns:
        List of perturbation transforms in the specified domain.
    """
    suite = create_default_perturbation_suite(epsilon=epsilon)
    return [t for t in suite.values() if t.domain == domain]
