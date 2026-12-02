"""Gradio demo app for industrial anomaly detection.

Reuses src/inference/predictor.py and validation-selected thresholds.
"""

from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import load_config
from src.inference.predictor import Predictor
from src.utils.device import get_device
from src.visualization.heatmaps import create_heatmap_overlay

MODEL_NAME_MAP = {
    "Autoencoder": "ae",
    "RD4AD": "rd4ad",
    "PatchCore (Non-Trained Reference)": "patchcore",
}


def load_predictor(model_name: str, category: str, config: dict) -> Predictor | None:
    """Instantiate a Predictor for the selected model and category checkpoint."""
    model_key = MODEL_NAME_MAP[model_name]
    ckpt_path = os.path.join(
        config["project"]["checkpoint_dir"],
        model_key,
        category,
        "best.pt",
    )
    if not os.path.exists(ckpt_path):
        return None

    return Predictor(
        model_name=model_key,
        checkpoint_path=ckpt_path,
        config=config,
        device=get_device(),
    )


def predict(image: Image.Image, category: str, model_name: str):
    """Run defect classification and anomaly localization on an uploaded image."""
    if image is None:
        return "Please upload an image.", None

    config = load_config()
    predictor = load_predictor(model_name, category, config)
    if predictor is None:
        return (
            f"No checkpoint found for **{model_name}** / **{category}**. "
            "Train or build the checkpoint first.",
            None,
        )

    score, verdict, anomaly_map = predictor.predict(image)
    overlay = create_heatmap_overlay(
        np.array(image.convert("RGB")),
        anomaly_map,
        alpha=config["visualization"]["heatmap_alpha"],
        colormap=config["visualization"]["colormap"],
    )

    result_text = (
        f"**Model:** {model_name}\n\n"
        f"**Category:** {category}\n\n"
        f"**Anomaly Score:** `{score:.6f}`\n\n"
        f"**Threshold (Val-chosen):** `{predictor.threshold:.6f}`\n\n"
        f"**Verdict:** **{verdict.upper()}**"
    )
    return result_text, Image.fromarray(overlay)


def main() -> None:
    """Launch the local Gradio inspection interface."""
    import gradio as gr

    config = load_config()
    categories = config["data"]["categories"]

    with gr.Blocks(title="MVTec Anomaly Detection") as demo:
        gr.Markdown("# Industrial Defect Detection & Localization (MVTec AD)")
        gr.Markdown(
            "Upload an inspection image to compute its anomaly score, Normal/Defective "
            "verdict (validation-selected threshold), and pixel-level localization heatmap."
        )

        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="pil", label="Input Image")
                category_input = gr.Dropdown(
                    choices=categories,
                    value=categories[0] if categories else "bottle",
                    label="Category",
                )
                model_input = gr.Dropdown(
                    choices=list(MODEL_NAME_MAP.keys()),
                    value="RD4AD",
                    label="Model",
                )
                predict_btn = gr.Button("Run Inspection", variant="primary")

            with gr.Column():
                result_text = gr.Markdown(label="Inspection Result")
                overlay_output = gr.Image(type="pil", label="Anomaly Heatmap Overlay")

        predict_btn.click(
            fn=predict,
            inputs=[image_input, category_input, model_input],
            outputs=[result_text, overlay_output],
        )

    demo.launch(share=False)


if __name__ == "__main__":
    main()
