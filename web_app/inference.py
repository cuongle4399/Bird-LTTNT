"""Inference backend for the CUB-200-2011 Bird Recognition Streamlit Web Demo."""

import io
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from models import DINOv2FeatureExtractor, ResNetBaseline, compute_prototypes, prototype_logits_and_probs

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_eval_transform(
    image_size: int = 224,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> transforms.Compose:
    mean = mean or IMAGENET_MEAN
    std = std or IMAGENET_STD
    resize_dim = int(round(image_size * 256 / 224))
    return transforms.Compose([
        transforms.Resize(resize_dim),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def safe_load_rgb_image(file_or_path) -> Tuple[Optional[Image.Image], Optional[str]]:
    """
    Safely open uploaded file bytes or disk path and convert to 3-channel RGB.
    Handles Grayscale (L), RGBA (4-channel PNG), and invalid/corrupt files cleanly.
    """
    try:
        if isinstance(file_or_path, (str, os.PathLike)):
            img = Image.open(file_or_path)
        else:
            raw_bytes = file_or_path.getvalue() if hasattr(file_or_path, "getvalue") else file_or_path.read()
            img = Image.open(io.BytesIO(raw_bytes))
        img.load()
        orig_mode = img.mode
        rgb_img = img.convert("RGB")
        info = f"{rgb_img.size[0]}×{rgb_img.size[1]} px | Gốc: {orig_mode} → RGB"
        return rgb_img, info
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"Tệp ảnh không hợp lệ hoặc bị hỏng ({type(exc).__name__}). Vui lòng chọn ảnh JPG/PNG hợp lệ."


def load_class_mapping(ckpt_dir: str, proto_ckpt: Optional[dict] = None) -> Dict[int, str]:
    """Load 200-class ID -> Species Name dictionary from JSON or embedded checkpoint."""
    json_path = os.path.join(ckpt_dir, "class_mapping.json")
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {int(k): str(v) for k, v in raw.items()}
    if proto_ckpt and "class_mapping" in proto_ckpt:
        return {int(k): str(v) for k, v in proto_ckpt["class_mapping"].items()}
    return {i: f"Species #{i + 1:03d}" for i in range(200)}


class BirdInferenceEngine:
    """Unified inference engine for DINOv2 + Prototype Classifier and optional ResNet Baseline."""

    def __init__(
        self,
        dinov2_model_name: str = "facebook/dinov2-small",
        pooling: str = "cls",
        proto_ckpt_path: Optional[str] = None,
        resnet_ckpt_path: Optional[str] = None,
        ckpt_dir: Optional[str] = None,
    ):
        self.device = get_device()
        self.ckpt_dir = ckpt_dir or os.path.join(PROJECT_ROOT, "checkpoints")

        # 1) Load Prototype Bank checkpoint if available
        self.proto_ckpt = None
        self.prototypes_200 = None
        self.default_temperature = 0.07
        self.image_size = 224
        self.mean = IMAGENET_MEAN
        self.std = IMAGENET_STD

        if proto_ckpt_path and os.path.exists(proto_ckpt_path):
            self.proto_ckpt = torch.load(proto_ckpt_path, map_location="cpu", weights_only=False)
            dinov2_model_name = self.proto_ckpt.get("model_name", dinov2_model_name)
            pooling = self.proto_ckpt.get("pooling", pooling)
            self.default_temperature = float(self.proto_ckpt.get("temperature", 0.07))
            pre = self.proto_ckpt.get("preprocess", {})
            self.image_size = int(pre.get("image_size", 224))
            self.mean = pre.get("mean", IMAGENET_MEAN)
            self.std = pre.get("std", IMAGENET_STD)
            self.prototypes_200 = F.normalize(self.proto_ckpt["prototypes"].float(), p=2, dim=-1).to(self.device)

        self.dinov2_model_name = dinov2_model_name
        self.pooling = pooling
        self.transform = build_eval_transform(self.image_size, self.mean, self.std)
        self.class_mapping = load_class_mapping(self.ckpt_dir, self.proto_ckpt)

        # 2) Load Frozen DINOv2 Backbone (works both with 200-class checkpoint & Live Few-Shot mode!)
        self.dinov2 = DINOv2FeatureExtractor(model_name=dinov2_model_name, pooling=pooling).to(self.device)
        self.dinov2.eval()

        # 3) Load Optional ResNet Baseline for Side-by-Side Comparison
        self.resnet_model = None
        self.resnet_arch = None
        if resnet_ckpt_path and os.path.exists(resnet_ckpt_path):
            r_ckpt = torch.load(resnet_ckpt_path, map_location="cpu", weights_only=False)
            arch = r_ckpt.get("arch", "resnet18")
            num_cls = int(r_ckpt.get("num_classes", 200))
            net = ResNetBaseline(arch=arch, num_classes=num_cls, pretrained=False)
            net.load_state_dict(r_ckpt["model_state_dict"])
            net.to(self.device).eval()
            self.resnet_model = net
            self.resnet_arch = arch

    @torch.no_grad()
    def extract_dinov2_embedding(self, pil_img: Image.Image) -> torch.Tensor:
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        feat = self.dinov2(tensor)
        return F.normalize(feat.float(), p=2, dim=-1)

    @torch.no_grad()
    def predict_200_dinov2(
        self,
        pil_img: Image.Image,
        top_k: int = 5,
        temperature: Optional[float] = None,
    ) -> Dict:
        """Predict Top-K species among 200 CUB classes using DINOv2 + Prototype Classifier."""
        if self.prototypes_200 is None:
            raise RuntimeError("Chưa tìm thấy tệp checkpoint `dinov2_cub_prototypes.pt`.")
        temp = self.default_temperature if temperature is None else float(temperature)
        t0 = time.perf_counter()
        q_emb = self.extract_dinov2_embedding(pil_img)
        raw_sim, _, probs = prototype_logits_and_probs(
            q_emb, self.prototypes_200, metric="cosine", use_l2_norm=True, temperature=temp
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        probs_1d = probs.squeeze(0).cpu()
        sim_1d = raw_sim.squeeze(0).cpu()
        k = min(top_k, probs_1d.numel())
        top_probs, top_idx = torch.topk(probs_1d, k=k)

        results = []
        for p_val, idx_val in zip(top_probs.tolist(), top_idx.tolist()):
            results.append({
                "class_id": int(idx_val),
                "species": self.class_mapping.get(int(idx_val), f"Class {idx_val}"),
                "probability": round(p_val * 100.0, 2),
                "cosine_sim": round(float(sim_1d[idx_val].item()), 4),
            })

        return {
            "model_label": f"DINOv2 ({self.dinov2_model_name}) + Prototype Classifier",
            "top_k": results,
            "max_cosine_sim": results[0]["cosine_sim"],
            "latency_ms": round(latency_ms, 1),
            "device": str(self.device).upper(),
        }

    @torch.no_grad()
    def predict_200_resnet(self, pil_img: Image.Image, top_k: int = 5) -> Dict:
        """Predict Top-K species among 200 CUB classes using trained ResNet Baseline."""
        if self.resnet_model is None:
            raise RuntimeError("Chưa tìm thấy tệp checkpoint `resnet_baseline_best.pth`.")
        t0 = time.perf_counter()
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        logits = self.resnet_model(tensor)
        probs_1d = F.softmax(logits.float(), dim=-1).squeeze(0).cpu()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        k = min(top_k, probs_1d.numel())
        top_probs, top_idx = torch.topk(probs_1d, k=k)
        results = [
            {
                "class_id": int(idx_val),
                "species": self.class_mapping.get(int(idx_val), f"Class {idx_val}"),
                "probability": round(p_val * 100.0, 2),
                "cosine_sim": None,
            }
            for p_val, idx_val in zip(top_probs.tolist(), top_idx.tolist())
        ]
        return {
            "model_label": f"ResNet Baseline ({self.resnet_arch})",
            "top_k": results,
            "max_cosine_sim": None,
            "latency_ms": round(latency_ms, 1),
            "device": str(self.device).upper(),
        }

    @torch.no_grad()
    def predict_few_shot_live(
        self,
        support_dict: Dict[str, List[Image.Image]],
        query_img: Image.Image,
        temperature: float = 0.07,
    ) -> Dict:
        """
        Live N-way K-shot Few-Shot classification from user-uploaded support images!
        Works immediately with frozen DINOv2 weights without any retraining.
        """
        class_names = [name for name, imgs in support_dict.items() if len(imgs) > 0]
        if len(class_names) < 2:
            raise ValueError("Cần ít nhất 2 loài chim (mỗi loài có ít nhất 1 ảnh hỗ trợ) để chạy Few-Shot.")

        t0 = time.perf_counter()
        sup_feats, sup_labels = [], []
        for c_idx, name in enumerate(class_names):
            for im in support_dict[name]:
                sup_feats.append(self.extract_dinov2_embedding(im).squeeze(0))
                sup_labels.append(c_idx)

        sup_tensor = torch.stack(sup_feats, dim=0)
        lbl_tensor = torch.tensor(sup_labels, dtype=torch.long, device=self.device)
        protos = compute_prototypes(sup_tensor, lbl_tensor, num_classes=len(class_names), use_l2_norm=True)

        q_emb = self.extract_dinov2_embedding(query_img)
        raw_sim, _, probs = prototype_logits_and_probs(
            q_emb, protos, metric="cosine", use_l2_norm=True, temperature=float(temperature)
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        probs_1d = probs.squeeze(0).cpu().tolist()
        sim_1d = raw_sim.squeeze(0).cpu().tolist()
        ranked = sorted(
            [
                {
                    "species": class_names[i],
                    "support_count": len(support_dict[class_names[i]]),
                    "probability": round(probs_1d[i] * 100.0, 2),
                    "cosine_sim": round(sim_1d[i], 4),
                }
                for i in range(len(class_names))
            ],
            key=lambda x: x["probability"],
            reverse=True,
        )
        return {
            "model_label": f"DINOv2 ({self.dinov2_model_name}) + Live Prototype Classifier",
            "n_way": len(class_names),
            "ranked": ranked,
            "max_cosine_sim": ranked[0]["cosine_sim"],
            "latency_ms": round(latency_ms, 1),
            "device": str(self.device).upper(),
        }
