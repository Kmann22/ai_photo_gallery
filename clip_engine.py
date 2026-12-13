"""CLIP model wrapper: lazy loading, image/text encoding."""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
from config import CLIP_MODEL

_model = _preprocess = _device = None


def _load():
    global _model, _preprocess, _device
    if _model is None:
        import torch, clip
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        _model, _preprocess = clip.load(CLIP_MODEL, device=_device)
        _model.eval()
    return _model, _preprocess, _device


def _normalise(t):
    return (t / t.norm(dim=-1, keepdim=True)).cpu().numpy().astype("float32")


def encode_image(pil_img):
    """-> float32 array of shape (512,), L2-normalised."""
    import torch
    model, pre, dev = _load()
    with torch.no_grad():
        return _normalise(model.encode_image(pre(pil_img.convert("RGB")).unsqueeze(0).to(dev)))[0]


def encode_text(texts):
    """-> float32 array (n, 512), L2-normalised."""
    import torch, clip
    model, _, dev = _load()
    with torch.no_grad():
        return _normalise(model.encode_text(clip.tokenize(list(texts), truncate=True).to(dev)))
