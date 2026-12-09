"""
new agent/src/model.py
----------------------
Standalone architecture definitions and model loader for the WLASL-100 sign classifier.
Combines the fine-tuned 12-layer SHuBERT motion encoder with the WLASL-100 MLP classification head.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger("signbridge_agent")


class WLASLClassificationHead(nn.Module):
    """
    Temporal pooling + MLP projection head for isolated sign classification.
    Inputs: (B, T, D) sequence features (D=768)
    Outputs: (B, num_classes) logits (num_classes=100)
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_classes: int = 100,
        hidden_dim: int = 512,
        dropout: float = 0.2,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0)

        if mask is not None:
            mask_f = mask.unsqueeze(-1).float()
            x_masked = x * mask_f
            pooled = x_masked.sum(dim=1) / torch.clamp(mask_f.sum(dim=1), min=1.0)
        else:
            pooled = x.mean(dim=1)

        out = self.dropout(pooled)
        logits = self.mlp(out)
        return logits


class EndToEndSHuBERTClassifier(nn.Module):
    """
    End-to-end wrapper combining SHubertModel motion encoder with WLASLClassificationHead.
    Accepts the 4 pre-encoder multi-modal feature streams and produces 100-class logits.
    """

    def __init__(self, encoder: nn.Module, head: WLASLClassificationHead) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(
        self,
        face_list: List[torch.Tensor],
        hand1_list: List[torch.Tensor],
        hand2_list: List[torch.Tensor],
        body_list: List[torch.Tensor],
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        B = len(face_list)
        T = face_list[0].shape[0]

        source = []
        for i in range(B):
            source.append({
                "face": face_list[i],
                "left_hand": hand1_list[i],
                "right_hand": hand2_list[i],
                "body_posture": body_list[i],
                "label_face": torch.zeros((T, 1), device=face_list[i].device),
                "label_left_hand": torch.zeros((T, 1), device=face_list[i].device),
                "label_right_hand": torch.zeros((T, 1), device=face_list[i].device),
                "label_body_posture": torch.zeros((T, 1), device=face_list[i].device),
            })

        res = self.encoder.extract_features(
            source,
            padding_mask=padding_mask,
            kmeans_labels=None,
            mask=False,
            layer=None,
        )
        x = res["x"]  # (B, T, 768)
        valid_mask = ~padding_mask
        logits = self.head(x, mask=valid_mask)
        return logits


def load_agent_models(
    weights_dir: Path | str,
    device: Optional[str] = None,
) -> Tuple[EndToEndSHuBERTClassifier, Dict[int, str]]:
    """
    Loads the verified fine-tuned SHuBERT encoder, WLASL-100 classification head,
    and canonical vocabulary mapping from the specified weights directory.
    """
    weights_path = Path(weights_dir)
    enc_path = weights_path / "best_finetuned_shubert_encoder.pt"
    clf_path = weights_path / "best_classifier.pt"
    map_path = weights_path / "class_mapping.json"

    if not enc_path.is_file():
        raise FileNotFoundError(f"Missing encoder checkpoint: {enc_path}")
    if not clf_path.is_file():
        raise FileNotFoundError(f"Missing classifier checkpoint: {clf_path}")
    if not map_path.is_file():
        raise FileNotFoundError(f"Missing class mapping: {map_path}")

    # Determine device
    if device is None:
        target_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        target_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

    # Load canonical vocabulary mapping
    with open(map_path, "r", encoding="utf-8") as f:
        class_list = json.load(f)
    idx_to_gloss = {item["class_id"]: item["gloss"] for item in class_list}
    num_classes = len(idx_to_gloss)

    # Load encoder
    try:
        from .shubert_model import SHubertModel, SHubertConfig
    except (ImportError, ValueError):
        from src.shubert_model import SHubertModel, SHubertConfig

    logger.info("Loading SHuBERT encoder checkpoint from %s...", enc_path)
    ckpt = torch.load(str(enc_path), map_location="cpu")
    if isinstance(ckpt, dict) and "cfg" in ckpt and ckpt["cfg"] and "model" in ckpt["cfg"]:
        model_cfg_dict = ckpt["cfg"]["model"]
        valid_kwargs = {k: v for k, v in model_cfg_dict.items() if hasattr(SHubertConfig, k)}
        cfg = SHubertConfig(**valid_kwargs)
    else:
        cfg = SHubertConfig(conv_pos=32)

    encoder = SHubertModel(cfg)
    state = ckpt["model"] if (isinstance(ckpt, dict) and "model" in ckpt) else ckpt
    encoder.load_state_dict(state, strict=False)
    encoder.to(target_device)
    encoder.eval()

    # Load classification head
    head = WLASLClassificationHead(
        embed_dim=768,
        num_classes=num_classes,
        hidden_dim=512,
        dropout=0.2,
        pooling="mean",
    )
    clf_state = torch.load(str(clf_path), map_location=target_device)
    if "state_dict" in clf_state:
        head.load_state_dict(clf_state["state_dict"])
    else:
        head.load_state_dict(clf_state)
    head.to(target_device)
    head.eval()

    model = EndToEndSHuBERTClassifier(encoder=encoder, head=head)
    model.to(target_device)
    model.eval()

    logger.info("Successfully loaded WLASL-100 model on device: %s", target_device)
    return model, idx_to_gloss


def predict_sign_features(
    model: EndToEndSHuBERTClassifier,
    features: Dict[str, np.ndarray],
    idx_to_gloss: Dict[int, str],
    device: str,
) -> Dict[str, Any]:
    """
    Executes a forward pass on pre-extracted multi-stream features.
    features: {"face": (T, 384), "hand1": (T, 384), "hand2": (T, 384), "body": (T, 14)}
    """
    t_start = torch.cuda.Event(enable_timing=True) if device == "cuda" else None
    t_end = torch.cuda.Event(enable_timing=True) if device == "cuda" else None

    face_t = torch.from_numpy(features["face"]).float().unsqueeze(0).to(device)
    hand1_t = torch.from_numpy(features["hand1"]).float().unsqueeze(0).to(device)
    hand2_t = torch.from_numpy(features["hand2"]).float().unsqueeze(0).to(device)
    body_t = torch.from_numpy(features["body"]).float().unsqueeze(0).to(device)
    T = face_t.shape[1]
    padding_mask = torch.zeros((1, T), dtype=torch.bool, device=device)

    if t_start:
        t_start.record()

    with torch.inference_mode():
        logits = model(
            face_list=[face_t.squeeze(0)],
            hand1_list=[hand1_t.squeeze(0)],
            hand2_list=[hand2_t.squeeze(0)],
            body_list=[body_t.squeeze(0)],
            padding_mask=padding_mask,
        )
        probs = torch.softmax(logits, dim=-1).squeeze(0)

    if t_end:
        t_end.record()
        torch.cuda.synchronize()
        latency_ms = t_start.elapsed_time(t_end)
    else:
        latency_ms = 0.0

    top5_probs, top5_indices = torch.topk(probs, k=min(5, len(probs)))
    top5_list = []
    for p, idx in zip(top5_probs.tolist(), top5_indices.tolist()):
        top5_list.append({
            "class_id": idx,
            "gloss": idx_to_gloss.get(idx, f"CLASS_{idx}"),
            "score": round(p, 4),
            "percentage": f"{p * 100:.2f}%",
        })

    top1 = top5_list[0]
    return {
        "top1_gloss": top1["gloss"],
        "top1_score": top1["score"],
        "top1_percentage": top1["percentage"],
        "top5": top5_list,
        "latency_ms": round(latency_ms, 2),
    }
