"""Unified Evaluation Module: Standard 200-class metrics, Few-Shot episodic evaluation (95% CI), and Confusion Analysis."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from models import compute_prototypes, prototype_logits_and_probs


def evaluate_standard_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
) -> Dict[str, float]:
    """Compute Top-1 Acc, Top-5 Acc, Macro Precision, Macro Recall, Macro F1-score (%)."""
    y_pred = np.argmax(probs, axis=1)
    top1 = accuracy_score(y_true, y_pred) * 100.0

    # Top-5 accuracy
    top5_preds = np.argsort(probs, axis=1)[:, -5:]
    top5 = np.mean([y_true[i] in top5_preds[i] for i in range(len(y_true))]) * 100.0

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "top1_acc": round(float(top1), 2),
        "top5_acc": round(float(top5), 2),
        "macro_precision": round(float(prec * 100.0), 2),
        "macro_recall": round(float(rec * 100.0), 2),
        "macro_f1": round(float(f1 * 100.0), 2),
    }


def get_top_confused_subset(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_mapping: Dict[int, str],
    top_n_classes: int = 15,
) -> Tuple[np.ndarray, List[str], List[Tuple[str, str, int]]]:
    """
    Extract interpretable Top-N most confused species sub-matrix and Top-10 misclassified pairs.
    Avoids unreadable 200x200 full confusion matrix plots.
    """
    cm_full = confusion_matrix(y_true, y_pred, labels=list(range(len(class_mapping))))
    errors_per_class = cm_full.sum(axis=1) - np.diag(cm_full)
    hardest_classes = np.argsort(errors_per_class)[::-1][:top_n_classes]
    sub_cm = cm_full[np.ix_(hardest_classes, hardest_classes)]
    sub_names = [class_mapping[int(c)] for c in hardest_classes]

    # Top confused pairs (off-diagonal)
    cm_off = cm_full.copy()
    np.fill_diagonal(cm_off, 0)
    flat_idx = np.argsort(cm_off.ravel())[::-1][:10]
    top_pairs = []
    n_cls = cm_full.shape[0]
    for idx in flat_idx:
        r, c = divmod(int(idx), n_cls)
        cnt = int(cm_off[r, c])
        if cnt > 0:
            top_pairs.append((class_mapping[r], class_mapping[c], cnt))
    return sub_cm, sub_names, top_pairs


def generate_fixed_episodes(
    labels: np.ndarray,
    n_way: int = 5,
    k_shot: int = 5,
    q_query: int = 15,
    n_episodes: int = 600,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Pre-generate a shared list of (support_indices, support_local_y, query_indices, query_local_y)
    so ALL models are evaluated on the EXACT SAME episodes for strict fairness.
    """
    rng = np.random.default_rng(seed)
    unique_classes = sorted(np.unique(labels).tolist())
    class_to_idx = {c: np.where(labels == c)[0] for c in unique_classes}
    valid_classes = [c for c in unique_classes if len(class_to_idx[c]) >= k_shot + q_query]
    assert len(valid_classes) >= n_way, "Not enough valid classes for episode generation."

    episodes = []
    for _ in range(n_episodes):
        chosen = rng.choice(valid_classes, size=n_way, replace=False)
        sup_idx, sup_y, qry_idx, qry_y = [], [], [], []
        for local_c, c in enumerate(chosen):
            pool = rng.choice(class_to_idx[c], size=k_shot + q_query, replace=False)
            sup_idx.extend(pool[:k_shot].tolist())
            sup_y.extend([local_c] * k_shot)
            qry_idx.extend(pool[k_shot:].tolist())
            qry_y.extend([local_c] * q_query)
        episodes.append((
            np.array(sup_idx, dtype=np.int64),
            np.array(sup_y, dtype=np.int64),
            np.array(qry_idx, dtype=np.int64),
            np.array(qry_y, dtype=np.int64),
        ))
    return episodes


def evaluate_few_shot_prototype(
    embeddings: torch.Tensor,
    episodes: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    n_way: int = 5,
    metric: str = "cosine",
    use_l2_norm: bool = True,
    temperature: float = 0.07,
) -> Dict[str, float]:
    """Evaluate any extracted feature embeddings under Prototype Classifier over fixed episodes."""
    device = embeddings.device
    accs = []
    for sup_idx, sup_y, qry_idx, qry_y in episodes:
        s_emb = embeddings[sup_idx]
        q_emb = embeddings[qry_idx]
        s_y = torch.from_numpy(sup_y).to(device)
        q_y = torch.from_numpy(qry_y).to(device)

        protos = compute_prototypes(s_emb, s_y, num_classes=n_way, use_l2_norm=use_l2_norm)
        _, _, probs = prototype_logits_and_probs(
            q_emb, protos, metric=metric, use_l2_norm=use_l2_norm, temperature=temperature
        )
        acc = (probs.argmax(dim=-1) == q_y).float().mean().item() * 100.0
        accs.append(acc)

    mean_acc = float(np.mean(accs))
    std_acc = float(np.std(accs, ddof=1))
    ci95 = 1.96 * std_acc / np.sqrt(len(accs))
    return {
        "mean_acc": round(mean_acc, 2),
        "std_acc": round(std_acc, 2),
        "ci95": round(ci95, 2),
        "n_episodes": len(accs),
    }


def evaluate_few_shot_linear(
    embeddings: torch.Tensor,
    episodes: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    c_reg: float = 1.0,
) -> Dict[str, float]:
    """Evaluate frozen embeddings (e.g., DINOv2) with per-episode L2-normalized Logistic Regression."""
    feats = torch.nn.functional.normalize(embeddings, p=2, dim=-1).cpu().numpy()
    accs = []
    for sup_idx, sup_y, qry_idx, qry_y in episodes:
        clf = LogisticRegression(C=c_reg, max_iter=500, random_state=42)
        clf.fit(feats[sup_idx], sup_y)
        preds = clf.predict(feats[qry_idx])
        accs.append(float(np.mean(preds == qry_y) * 100.0))

    mean_acc = float(np.mean(accs))
    std_acc = float(np.std(accs, ddof=1))
    ci95 = 1.96 * std_acc / np.sqrt(len(accs))
    return {
        "mean_acc": round(mean_acc, 2),
        "std_acc": round(std_acc, 2),
        "ci95": round(ci95, 2),
        "n_episodes": len(accs),
    }


@torch.no_grad()
def extract_all_embeddings(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool = True,
    is_resnet_or_proto: bool = False,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Run batched feature extraction over a DataLoader and return (embeddings_tensor, labels_np)."""
    model.eval()
    all_feats, all_labels = [], []
    for imgs, lbls in dataloader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=(use_amp and device.type == "cuda")):
            if is_resnet_or_proto:
                feats = model.extract_features(imgs)
            else:
                feats = model(imgs)
        all_feats.append(feats.float().cpu())
        all_labels.append(lbls.numpy())
    return torch.cat(all_feats, dim=0), np.concatenate(all_labels, axis=0)
