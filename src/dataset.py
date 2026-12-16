"""CUB-200-2011 dataset parser, Standard & Few-Shot datasets, transforms, and Episodic Sampler."""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(image_size: int = 224, is_train: bool = False) -> transforms.Compose:
    """Standardized preprocessing matching ResNet ImageNet and official DINOv2 configs."""
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    resize_dim = int(round(image_size * 256 / 224))
    return transforms.Compose([
        transforms.Resize(resize_dim),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_cub_metadata(cub_root: str) -> Tuple[pd.DataFrame, Dict[int, str]]:
    """
    Parse official CUB-200-2011 metadata files:
      - images.txt
      - image_class_labels.txt
      - train_test_split.txt
      - classes.txt
      - bounding_boxes.txt (optional, used in Ablation Study)
    Returns unified DataFrame with 0-based label [0..199] and class_id -> clean_name dict.
    """
    images_df = pd.read_csv(
        os.path.join(cub_root, "images.txt"),
        sep=" ", names=["image_id", "rel_path"]
    )
    labels_df = pd.read_csv(
        os.path.join(cub_root, "image_class_labels.txt"),
        sep=" ", names=["image_id", "class_id_1based"]
    )
    split_df = pd.read_csv(
        os.path.join(cub_root, "train_test_split.txt"),
        sep=" ", names=["image_id", "is_training"]
    )
    classes_df = pd.read_csv(
        os.path.join(cub_root, "classes.txt"),
        sep=" ", names=["class_id_1based", "raw_class_name"]
    )

    df = images_df.merge(labels_df, on="image_id").merge(split_df, on="image_id").merge(
        classes_df, on="class_id_1based"
    )

    bbox_path = os.path.join(cub_root, "bounding_boxes.txt")
    if os.path.exists(bbox_path):
        bbox_df = pd.read_csv(
            bbox_path, sep=" ", names=["image_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
        )
        df = df.merge(bbox_df, on="image_id")

    # Convert 1-based [1..200] -> 0-based [0..199] for PyTorch CrossEntropyLoss
    df["label"] = df["class_id_1based"] - 1
    assert df["label"].min() == 0 and df["label"].max() == 199, "Invalid class label range!"

    df["class_name"] = df["raw_class_name"].apply(
        lambda s: s.split(".", 1)[1].replace("_", " ") if "." in s else s.replace("_", " ")
    )
    df["abs_path"] = df["rel_path"].apply(lambda p: os.path.join(cub_root, "images", p))

    class_mapping = {
        int(row.class_id_1based - 1): (
            row.raw_class_name.split(".", 1)[1].replace("_", " ")
            if "." in row.raw_class_name else row.raw_class_name.replace("_", " ")
        )
        for row in classes_df.itertuples(index=False)
    }
    return df, class_mapping


def create_few_shot_class_split(
    num_classes: int = 200,
    n_train: int = 100,
    n_val: int = 50,
    n_test: int = 50,
    seed: int = 42,
) -> Dict[str, List[int]]:
    """
    Create strictly disjoint 100 / 50 / 50 class split (Chen et al., ICLR 2019; Hilliard et al., 2018).
    Guarantees zero class leakage across Meta-Train, Meta-Val, and Meta-Test.
    """
    assert n_train + n_val + n_test == num_classes
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_classes).tolist()
    train_cls = sorted(perm[:n_train])
    val_cls = sorted(perm[n_train:n_train + n_val])
    test_cls = sorted(perm[n_train + n_val:])

    assert len(set(train_cls) & set(val_cls)) == 0
    assert len(set(train_cls) & set(test_cls)) == 0
    assert len(set(val_cls) & set(test_cls)) == 0

    return {"train": train_cls, "val": val_cls, "test": test_cls}


def crop_with_bbox(img: Image.Image, row: pd.Series, pad_ratio: float = 0.05) -> Image.Image:
    """Optional bounding-box crop with small margin for Ablation Study."""
    w_img, h_img = img.size
    x, y, w, h = float(row["bbox_x"]), float(row["bbox_y"]), float(row["bbox_w"]), float(row["bbox_h"])
    pad_x, pad_y = w * pad_ratio, h * pad_ratio
    x1 = max(0, int(round(x - pad_x)))
    y1 = max(0, int(round(y - pad_y)))
    x2 = min(w_img, int(round(x + w + pad_x)))
    y2 = min(h_img, int(round(y + h + pad_y)))
    if x2 <= x1 or y2 <= y1:
        return img
    return img.crop((x1, y1, x2, y2))


class CUBDataset(Dataset):
    """Unified PyTorch Dataset supporting both Standard 200-class and Few-Shot subsets."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: Optional[transforms.Compose] = None,
        use_bbox: bool = False,
        remap_labels: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.use_bbox = use_bbox and {"bbox_x", "bbox_y", "bbox_w", "bbox_h"}.issubset(self.df.columns)

        raw_labels = self.df["label"].tolist()
        if remap_labels:
            unique_sorted = sorted(set(raw_labels))
            self.orig_to_local = {c: i for i, c in enumerate(unique_sorted)}
            self.labels = [self.orig_to_local[c] for c in raw_labels]
        else:
            self.orig_to_local = None
            self.labels = raw_labels

        # Index mapping per class for fast episodic sampling
        self.class_to_indices: Dict[int, List[int]] = {}
        for idx, lbl in enumerate(self.labels):
            self.class_to_indices.setdefault(lbl, []).append(idx)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img = Image.open(row["abs_path"]).convert("RGB")
        if self.use_bbox:
            img = crop_with_bbox(img, row)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


class EpisodicBatchSampler(Sampler[List[int]]):
    """
    Yields indices for N-way (K-shot + Q-query) episodes for Prototypical Network training/validation.
    Order within each batch: for each of the N classes, K support samples followed by Q query samples.
    """

    def __init__(
        self,
        labels: List[int],
        n_way: int = 5,
        k_shot: int = 5,
        q_query: int = 15,
        n_episodes: int = 100,
        seed: Optional[int] = None,
    ):
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.n_episodes = n_episodes
        self.seed = seed

        self.class_to_indices: Dict[int, np.ndarray] = {}
        for idx, lbl in enumerate(labels):
            self.class_to_indices.setdefault(lbl, []).append(idx)

        self.valid_classes = sorted([
            c for c, idxs in self.class_to_indices.items()
            if len(idxs) >= (k_shot + q_query)
        ])
        assert len(self.valid_classes) >= n_way, (
            f"Not enough classes ({len(self.valid_classes)}) with >= {k_shot + q_query} samples for {n_way}-way!"
        )
        for c in self.valid_classes:
            self.class_to_indices[c] = np.array(self.class_to_indices[c])

    def __len__(self) -> int:
        return self.n_episodes

    def __iter__(self):
        rng = np.random.default_rng(self.seed) if self.seed is not None else np.random.default_rng()
        for _ in range(self.n_episodes):
            chosen_classes = rng.choice(self.valid_classes, size=self.n_way, replace=False)
            batch = []
            for c in chosen_classes:
                sampled = rng.choice(
                    self.class_to_indices[c],
                    size=self.k_shot + self.q_query,
                    replace=False,
                )
                batch.extend(sampled.tolist())
            yield batch
