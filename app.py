"""FastAPI web server for industrial anomaly detection.

Serves the static HTML/CSS/JS frontend and exposes /api/options and /api/predict
using src/inference/predictor.py and validation-selected thresholds.
"""

from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "frontend"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import load_config
from src.inference.predictor import Predictor
from src.utils.device import get_device
from src.visualization.heatmaps import create_heatmap_overlay

MODEL_OPTIONS = [
    {"id": "ae", "label": "Autoencoder"},
    {"id": "rd4ad", "label": "RD4AD"},
    {"id": "patchcore", "label": "PatchCore (Non-Trained Reference)"},
]
VALID_MODELS = {m["id"]: m["label"] for m in MODEL_OPTIONS}

app = FastAPI(title="MVTec Anomaly Detection API")

_cached_key: Tuple[str, str] | None = None
_cached_predictor: Predictor | None = None


def get_predictor(model_id: str, category: str, config: Dict[str, Any]) -> Predictor:
    """Return a cached Predictor for (model_id, category), swapping safely on 4 GB VRAM."""
    global _cached_key, _cached_predictor

    key = (model_id, category)
    if _cached_key == key and _cached_predictor is not None:
        return _cached_predictor

    ckpt_path = os.path.join(
        config["project"]["checkpoint_dir"],
        model_id,
        category,
        "best.pt",
    )
    if not os.path.exists(ckpt_path):
        raise HTTPException(
            status_code=404,
            detail=f"No checkpoint found for model '{model_id}' and category '{category}'.",
        )

    _cached_predictor = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _cached_predictor = Predictor(
        model_name=model_id,
        checkpoint_path=ckpt_path,
        config=config,
        device=get_device(),
    )
    _cached_key = key
    return _cached_predictor


def encode_png_data_url(rgb_array: np.ndarray) -> str:
    """Encode an RGB uint8 numpy array as a base64 PNG data URL."""
    buf = io.BytesIO()
    Image.fromarray(rgb_array).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@app.get("/api/options")
def api_options() -> Dict[str, Any]:
    """Return available categories and models from the active configuration."""
    config = load_config()
    categories = config["data"]["categories"]
    return {
        "categories": categories,
        "models": MODEL_OPTIONS,
        "default_category": categories[0] if categories else "bottle",
        "default_model": "rd4ad",
    }


@app.post("/api/predict")
async def api_predict(
    file: UploadFile = File(...),
    category: str = Form(...),
    model: str = Form(...),
) -> Dict[str, Any]:
    """Run anomaly prediction on an uploaded image and return score, verdict, and overlay."""
    config = load_config()
    categories = config["data"]["categories"]

    if model not in VALID_MODELS:
        raise HTTPException(status_code=400, detail=f"Unsupported model '{model}'.")
    if category not in categories:
        raise HTTPException(status_code=400, detail=f"Unsupported category '{category}'.")

    raw_bytes = await file.read()
    try:
        pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc

    predictor = get_predictor(model, category, config)
    score, verdict, anomaly_map = predictor.predict(pil_image)

    overlay = create_heatmap_overlay(
        np.array(pil_image),
        anomaly_map,
        alpha=config["visualization"]["heatmap_alpha"],
        colormap=config["visualization"]["colormap"],
    )

    return {
        "model": model,
        "model_label": VALID_MODELS[model],
        "category": category,
        "score": float(score),
        "threshold": float(predictor.threshold),
        "verdict": verdict,
        "overlay_image": encode_png_data_url(overlay),
    }


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


def main() -> None:
    """Start the local FastAPI inspection server."""
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
