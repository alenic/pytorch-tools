from pathlib import Path
from typing import Optional, Callable, Union

import torch
import torch.nn.functional as F

from PIL import Image
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as VF


class ExternalMixup(v2.Transform):

    EXTENSIONS = {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".webp", ".tif", ".tiff"
    }

    def __init__(
        self,
        image_dir: Union[str, Path],
        num_classes: int,
        alpha: float = 1.0,
        p: float = 0.5,
        external_transform: Optional[Callable] = None,
    ):
        super().__init__()

        if alpha <= 0:
            raise ValueError("alpha must be positive")

        if not 0 <= p <= 1:
            raise ValueError("p must be between 0 and 1")

        self.image_dir = Path(image_dir)
        self.num_classes = num_classes
        self.alpha = alpha
        self.p = p
        self.external_transform = external_transform

        self.image_paths = sorted([
            path
            for path in self.image_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in self.EXTENSIONS
        ])

        if not self.image_paths:
            raise ValueError(
                f"No images found in {self.image_dir}"
            )

        self.beta = torch.distributions.Beta(
            self.alpha,
            self.alpha,
        )

    def _load_image(
        self,
        index: int,
        size: tuple,
    ) -> torch.Tensor:

        with Image.open(self.image_paths[index]) as image:
            image = image.convert("RGB")
            image = VF.to_image(image)

        image = VF.resize(
            image,
            size=list(size),
            antialias=True,
        )

        image = VF.to_dtype(
            image,
            dtype=torch.float32,
            scale=True,
        )

        if self.external_transform is not None:
            image = self.external_transform(image)

        return image

    def _sample_images(
        self,
        num_samples: int,
        size: tuple,
    ) -> torch.Tensor:

        indices = torch.randint(
            low=0,
            high=len(self.image_paths),
            size=(num_samples,),
        ).tolist()

        return torch.stack([
            self._load_image(index, size)
            for index in indices
        ])

    def forward(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                "Expected images with shape (B, 3, H, W)"
            )

        if not images.is_floating_point():
            raise ValueError(
                "Expected floating-point images"
            )

        batch_size = images.shape[0]
        device = images.device

        # Convert hard labels to soft labels.
        if labels.ndim == 1:
            labels = F.one_hot(
                labels.long(),
                num_classes=self.num_classes,
            ).float()
        else:
            labels = labels.float()

        labels = labels.to(device)

        # Select samples to augment independently.
        mask = torch.rand(batch_size) < self.p
        indices = mask.nonzero(as_tuple=True)[0]

        num_samples = indices.numel()

        if num_samples == 0:
            return images, labels

        # Sample external images.
        external_images = self._sample_images(
            num_samples=num_samples,
            size=images.shape[-2:],
        ).to(
            device=device,
            dtype=images.dtype,
        )

        indices = indices.to(device)

        # Sample an independent lambda per sample.
        lambdas = self.beta.sample(
            (num_samples,)
        ).to(device)

        # Avoid modifying the original inputs.
        mixed_images = images.clone()
        mixed_labels = labels.clone()

        image_lambdas = lambdas.to(
            images.dtype
        ).view(-1, 1, 1, 1)

        # Blend original and external images.
        mixed_images[indices] = (
            image_lambdas * images[indices]
            + (1.0 - image_lambdas) * external_images
        )

        # Scale the confidence of the original class.
        mixed_labels[indices] = (
            lambdas[:, None] * labels[indices]
        )

        return mixed_images, mixed_labels