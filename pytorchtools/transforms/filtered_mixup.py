from typing import Dict, List

import torch
import torch.nn.functional as F

from torchvision.transforms.v2 import MixUp


class FilteredMixup(MixUp):

    def __init__(
        self,
        num_classes: int,
        mix_map: Dict[int, List[int]],
        alpha: float = 1.0,
    ):
        super().__init__(
            alpha=alpha,
            num_classes=num_classes,
        )

        self.mix_map = mix_map

        compatibility = torch.zeros(
            (num_classes, num_classes),
            dtype=torch.bool,
        )

        for source, targets in mix_map.items():
            compatibility[source, targets] = True

        self.register_buffer(
            "compatibility",
            compatibility,
        )

    def forward(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ):
        batch_size = labels.shape[0]
        device = labels.device

        if labels.ndim != 1:
            raise ValueError("Expected labels with shape (B,)")

        if not images.is_floating_point():
            raise ValueError("Expected floating-point images")

        # Class compatibility between samples.
        compatibility = self.compatibility.to(device)

        valid = compatibility[
            labels[:, None],
            labels[None, :],
        ]

        # Prevent mixing a sample with itself.
        valid.fill_diagonal_(False)

        # Identify samples having at least one valid partner.
        has_partner = valid.any(dim=1)

        indices = torch.arange(batch_size, device=device)

        # Randomly select one valid partner per sample.
        scores = torch.rand(
            batch_size,
            batch_size,
            device=device,
        )

        scores.masked_fill_(~valid, -1.0)

        partners = scores.argmax(dim=1)

        # Samples without a valid partner remain unchanged.
        partners = torch.where(
            has_partner,
            partners,
            indices,
        )

        # Sample the MixUp coefficient.
        concentration = torch.tensor(
            self.alpha,
            device=device,
        )

        lam = torch.distributions.Beta(
            concentration,
            concentration,
        ).sample()

        # Disable MixUp for samples without valid partners.
        lambdas = torch.where(
            has_partner,
            lam,
            1.0,
        )

        # Mix images.
        image_lambdas = lambdas.to(images.dtype).view(
            batch_size,
            *([1] * (images.ndim - 1)),
        )

        mixed_images = (
            image_lambdas * images
            + (1.0 - image_lambdas) * images[partners]
        )

        # Convert hard labels to soft labels.
        labels = F.one_hot(
            labels.long(),
            num_classes=self.num_classes,
        ).float()

        label_lambdas = lambdas[:, None]

        mixed_labels = (
            label_lambdas * labels
            + (1.0 - label_lambdas) * labels[partners]
        )

        return mixed_images, mixed_labels