"""Model architectures: ResNet Baseline, Prototypical Network, DINOv2 Feature Extractor, and Prototype Classifier."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ResNetBaseline(nn.Module):
    """
    Branch 1: Pretrained ResNet-18 or ResNet-50 for 200-class supervised fine-tuning
    and feature extraction in Few-Shot evaluation.
    """

    def __init__(
        self,
        arch: str = "resnet18",
        num_classes: int = 200,
        pretrained: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.arch = arch
        if arch == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            backbone = models.resnet18(weights=weights)
        elif arch == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            backbone = models.resnet50(weights=weights)
        else:
            raise ValueError(f"Unsupported ResNet architecture: {arch}")

        self.feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.feature_dim, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.classifier(feats)


class PrototypicalNetwork(nn.Module):
    """
    Branch 2: Prototypical Network (Snell et al., NeurIPS 2017) with shared ResNet encoder.
    Supports both squared Euclidean distance (original paper) and L2-normalized Cosine similarity.
    """

    def __init__(
        self,
        arch: str = "resnet18",
        pretrained: bool = True,
        metric: str = "euclidean",
        temperature: float = 0.1,
    ):
        super().__init__()
        self.arch = arch
        self.metric = metric
        self.temperature = temperature

        if arch == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            encoder = models.resnet18(weights=weights)
        elif arch == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            encoder = models.resnet50(weights=weights)
        else:
            raise ValueError(f"Unsupported encoder architecture: {arch}")

        self.feature_dim = encoder.fc.in_features
        encoder.fc = nn.Identity()
        self.encoder = encoder

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward_episode(
        self,
        batch_images: torch.Tensor,
        n_way: int,
        k_shot: int,
        q_query: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute logits and targets for a single episode ordered as:
        [class_0 (k_shot + q_query), class_1 (k_shot + q_query), ...].
        """
        feats = self.extract_features(batch_images)  # (N*(K+Q), D)
        feats = feats.view(n_way, k_shot + q_query, -1)
        support = feats[:, :k_shot, :]  # (N, K, D)
        query = feats[:, k_shot:, :].reshape(n_way * q_query, -1)  # (N*Q, D)

        if self.metric == "cosine":
            support = F.normalize(support, p=2, dim=-1)
            prototypes = F.normalize(support.mean(dim=1), p=2, dim=-1)  # (N, D)
            query_norm = F.normalize(query, p=2, dim=-1)
            logits = torch.matmul(query_norm, prototypes.T) / self.temperature
        else:
            prototypes = support.mean(dim=1)  # (N, D)
            # Squared Euclidean distance: ||q - p||^2
            dists = torch.cdist(query, prototypes, p=2.0).pow(2)
            logits = -dists

        targets = torch.arange(n_way, device=batch_images.device).repeat_interleave(q_query)
        return logits, targets


class DINOv2FeatureExtractor(nn.Module):
    """
    Frozen Self-Supervised Vision Transformer backbone (Oquab et al., 2023/2024).
    Strictly acts as a Feature Extractor, paired downstream with Linear or Prototype Classifiers.
    """

    def __init__(
        self,
        model_name: str = "facebook/dinov2-small",
        pooling: str = "cls",
    ):
        super().__init__()
        from transformers import AutoModel

        self.model_name = model_name
        self.pooling = pooling  # "cls" or "cls_mean_patch"
        self.backbone = AutoModel.from_pretrained(model_name)
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False

        hidden_size = self.backbone.config.hidden_size
        self.feature_dim = hidden_size * 2 if pooling == "cls_mean_patch" else hidden_size

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(pixel_values=pixel_values)
        last_hidden = outputs.last_hidden_state  # (B, 1 + N_patches, D)
        cls_token = last_hidden[:, 0, :]
        if self.pooling == "cls_mean_patch":
            patch_mean = last_hidden[:, 1:, :].mean(dim=1)
            return torch.cat([cls_token, patch_mean], dim=-1)
        return cls_token


def compute_prototypes(
    support_feats: torch.Tensor,
    support_labels: torch.Tensor,
    num_classes: int,
    use_l2_norm: bool = True,
) -> torch.Tensor:
    """Compute class prototype vectors (Equations 2.8 & 4.2)."""
    feats = F.normalize(support_feats, p=2, dim=-1) if use_l2_norm else support_feats
    protos = []
    for c in range(num_classes):
        mask = support_labels == c
        if mask.sum() == 0:
            raise ValueError(f"Class {c} has 0 support samples!")
        protos.append(feats[mask].mean(dim=0))
    proto_tensor = torch.stack(protos, dim=0)
    if use_l2_norm:
        proto_tensor = F.normalize(proto_tensor, p=2, dim=-1)
    return proto_tensor


def prototype_logits_and_probs(
    query_feats: torch.Tensor,
    prototypes: torch.Tensor,
    metric: str = "cosine",
    use_l2_norm: bool = True,
    temperature: float = 0.07,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute raw similarity/distance scores, scaled logits, and Softmax probabilities (Equation 4.3).
    Returns: (raw_scores, logits, probs)
    """
    q = F.normalize(query_feats, p=2, dim=-1) if use_l2_norm else query_feats
    p = F.normalize(prototypes, p=2, dim=-1) if use_l2_norm else prototypes

    if metric == "cosine":
        raw_scores = torch.matmul(q, p.T)  # Cosine similarity in [-1, 1]
        logits = raw_scores / temperature
    elif metric == "euclidean":
        dists = torch.cdist(q, p, p=2.0).pow(2)
        raw_scores = -dists
        logits = raw_scores
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    probs = F.softmax(logits, dim=-1)
    return raw_scores, logits, probs
