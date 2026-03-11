from __future__ import annotations

import io
import json
import os
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
from PIL import Image, UnidentifiedImageError
import streamlit as st

from model_loader import CLASS_LABELS, load_model
from utils import predict_topk, preprocess_image


ASSETS_DIR = "assets"


def _safe_open_image(file_bytes: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.load()
        return img.convert("RGB")
    except UnidentifiedImageError as e:
        raise ValueError("Unsupported or corrupted image file.") from e


def _confidence_figure(topk_df: pd.DataFrame):
    fig = px.bar(
        topk_df.sort_values("probability", ascending=True),
        x="probability",
        y="label",
        orientation="h",
        text=topk_df.sort_values("probability", ascending=True)["probability"].map(lambda v: f"{v:.1f}%"),
        color="probability",
        color_continuous_scale=["#1b1f3a", "#7C5CFF", "#14F1D9"],
    )
    fig.update_layout(
        height=260,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        coloraxis_showscale=False,
        xaxis=dict(range=[0, 100], showgrid=True, gridcolor="rgba(255,255,255,.08)", zeroline=False),
        yaxis=dict(showgrid=False),
        font=dict(color="rgba(255,255,255,.86)"),
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    return fig


def render_home() -> None:
    st.markdown(
        """
        <div class="glass">
          <div style="display:flex; align-items:baseline; justify-content:space-between; gap:14px; flex-wrap:wrap;">
            <div>
              <div class="mono" style="letter-spacing:.10em; color:rgba(255,255,255,.60); font-size:.85rem;">HOME</div>
              <div style="font-size:2.0rem; font-weight:800; line-height:1.15; margin-top:6px;">
                NeuVision AI — CNN Image Classification
              </div>
              <div class="muted" style="margin-top:8px; max-width:70ch;">
                Upload an image, run PyTorch inference, and inspect the confidence distribution.
              </div>
            </div>
            <div style="display:flex; gap:10px; align-items:center;">
              <div style="padding:10px 12px; border:1px solid rgba(255,255,255,.14); border-radius:14px; background:rgba(255,255,255,.05);">
                <div class="mono" style="font-size:.8rem; color:rgba(255,255,255,.65);">Framework</div>
                <div style="font-weight:700;">PyTorch + Streamlit</div>
              </div>
              <div style="padding:10px 12px; border:1px solid rgba(255,255,255,.14); border-radius:14px; background:rgba(255,255,255,.05);">
                <div class="mono" style="font-size:.8rem; color:rgba(255,255,255,.65);">Output</div>
                <div style="font-weight:700;">Top‑K probs</div>
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    model = None
    model_error: Optional[str] = None
    try:
        model = load_model()
    except Exception as e:  # noqa: BLE001
        model_error = str(e)

    left, right = st.columns([1.05, 1.0], gap="large")

    with left:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.markdown("### Upload & Predict")
        st.caption("Supported formats: **jpg, jpeg, png**. Images are resized and optionally normalized before inference.")

        uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        run = st.button("Run prediction", use_container_width=True, disabled=(uploaded is None or model is None))

        if model_error:
            st.error("Model failed to load.")
            st.code(model_error)

        image: Optional[Image.Image] = None
        if uploaded is not None:
            try:
                image = _safe_open_image(uploaded.getvalue())
                st.image(image, caption="Uploaded image", use_container_width=True)
            except ValueError as e:
                st.error(str(e))

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.markdown("### Results")
        if model is None:
            st.info("Waiting for model to load…")
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            if not run:
                st.caption("Click **Run prediction** to generate predictions.")
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                if image is None:
                    st.warning("Please upload a valid image first.")
                    st.markdown("</div>", unsafe_allow_html=True)
                else:
                    progress = st.progress(0, text="Preprocessing image…")
                    try:
                        _ = preprocess_image(image)
                        progress.progress(35, text="Running CNN inference…")

                        with st.spinner("Computing predictions…"):
                            pred_label, pred_prob, topk_df = predict_topk(model, image, topk=5)

                        progress.progress(100, text="Done.")

                        c1, c2 = st.columns([0.9, 1.1], gap="medium")
                        with c1:
                            st.metric("Predicted class", pred_label)
                            st.metric("Confidence", f"{pred_prob:.2f}%")
                        with c2:
                            st.plotly_chart(_confidence_figure(topk_df), use_container_width=True, config={"displayModeBar": False})

                        with st.expander("View raw probabilities", expanded=False):
                            st.dataframe(topk_df, use_container_width=True, hide_index=True)

                    except Exception as e:  # noqa: BLE001
                        st.error("Prediction failed.")
                        st.code(str(e))
                    finally:
                        progress.empty()

                    st.markdown("</div>", unsafe_allow_html=True)


def render_model_overview() -> None:
    st.markdown(
        """
        <div class="glass">
          <div class="mono" style="letter-spacing:.10em; color:rgba(255,255,255,.60); font-size:.85rem;">DOCUMENTATION</div>
          <div style="font-size:1.8rem; font-weight:800; line-height:1.15; margin-top:6px;">
            Model Overview
          </div>
          <div class="muted" style="margin-top:8px; max-width:75ch;">
            CNN architecture summary, training approach, dataset notes, and how inference is run in this app.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.markdown("### CNN architecture (high-level)")
        st.markdown(
            """
            <div class="muted mono" style="white-space:pre-line; line-height:1.6; font-size:0.95rem;">
Input (3×32×32)
  → Conv(32) + ReLU + MaxPool
  → Conv(64) + ReLU + MaxPool
  → Conv(128) + ReLU + MaxPool
  → Flatten
  → FC(256) + ReLU
  → FC(num_classes)
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("If your real training architecture differs, update `CNNModel` in `model_loader.py` to match the saved weights.")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.markdown("### Training approach")
        st.markdown(
            """
            - **Objective**: multi-class classification (cross-entropy loss)
            - **Optimization**: Adam/SGD + learning-rate schedule
            - **Augmentation**: optional (random crops/flips) depending on dataset
            """,
        )
        st.markdown("### Dataset description")
        st.markdown(
            """
            - Add dataset name/source for portfolio clarity.
            - Mention class balance and any preprocessing/cleanup steps.
            """,
        )
        st.markdown("### Inference pipeline")
        st.markdown(
            """
            - Upload image → convert to RGB
            - Resize to **32×32**
            - Convert to tensor (optionally normalize to match training)
            - Forward pass → softmax probabilities → Top‑K classes
            """,
        )
        st.caption(f"Classes ({len(CLASS_LABELS)}): " + ", ".join(CLASS_LABELS))
        st.markdown("</div>", unsafe_allow_html=True)


def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def _confusion_matrix_heatmap(cm: np.ndarray, labels: list[str]):
    df = pd.DataFrame(cm, index=labels, columns=labels)
    fig = px.imshow(
        df,
        text_auto=True,
        color_continuous_scale=["#0B0F1A", "#7C5CFF", "#14F1D9"],
        aspect="auto",
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        coloraxis_showscale=False,
        font=dict(color="rgba(255,255,255,.86)"),
        height=520,
    )
    return fig


def render_performance() -> None:
    st.markdown(
        """
        <div class="glass">
          <div class="mono" style="letter-spacing:.10em; color:rgba(255,255,255,.60); font-size:.85rem;">EVALUATION</div>
          <div style="font-size:1.8rem; font-weight:800; line-height:1.15; margin-top:6px;">
            Model Performance
          </div>
          <div class="muted" style="margin-top:8px; max-width:80ch;">
            Accuracy and diagnostics. This view reads optional evaluation artifacts from <span class="mono">assets/</span>.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    metrics = _load_json(os.path.join(ASSETS_DIR, "metrics.json")) or {}

    accuracy = metrics.get("accuracy")
    f1 = metrics.get("f1")
    precision = metrics.get("precision")
    recall = metrics.get("recall")

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        st.metric("Accuracy", f"{accuracy:.3f}" if isinstance(accuracy, (int, float)) else "—")
    with m2:
        st.metric("F1", f"{f1:.3f}" if isinstance(f1, (int, float)) else "—")
    with m3:
        st.metric("Precision", f"{precision:.3f}" if isinstance(precision, (int, float)) else "—")
    with m4:
        st.metric("Recall", f"{recall:.3f}" if isinstance(recall, (int, float)) else "—")

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.markdown("### Confusion matrix")

        cm_path = os.path.join(ASSETS_DIR, "confusion_matrix.png")
        cm_json_path = os.path.join(ASSETS_DIR, "confusion_matrix.json")
        labels_path = os.path.join(ASSETS_DIR, "class_labels.json")

        labels = _load_json(labels_path)
        labels_list = labels.get("labels") if isinstance(labels, dict) else None

        cm_json = _load_json(cm_json_path)
        if isinstance(cm_json, dict) and "matrix" in cm_json:
            cm = np.array(cm_json["matrix"], dtype=float)
            if not labels_list:
                labels_list = [str(i) for i in range(cm.shape[0])]
            st.plotly_chart(_confusion_matrix_heatmap(cm, labels_list), use_container_width=True, config={"displayModeBar": False})
        elif os.path.exists(cm_path):
            st.image(Image.open(cm_path), caption="Confusion matrix", use_container_width=True)
            st.caption("Tip: provide `assets/confusion_matrix.json` for an interactive heatmap.")
        else:
            st.info(
                "No confusion matrix found. Add one of:\n"
                "- `assets/confusion_matrix.png`\n"
                "- `assets/confusion_matrix.json` with `{ \"matrix\": [[...], ...] }` (recommended)\n"
                "- optional `assets/class_labels.json` with `{ \"labels\": [\"...\"] }`"
            )

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.markdown("### Classification report / notes")

        report = _load_json(os.path.join(ASSETS_DIR, "classification_report.json"))
        if report:
            st.json(report)
        else:
            st.caption("Add `assets/classification_report.json` to display a full report.")
            st.markdown(
                """
                **Recommended artifacts**
                - `metrics.json`: `{ "accuracy": 0.93, "precision": 0.94, "recall": 0.92, "f1": 0.93 }`
                - `confusion_matrix.json`: `{ "matrix": [[...], ...] }`
                - `class_labels.json`: `{ "labels": ["Cat", "Dog", ...] }`
                """,
            )

        st.markdown("</div>", unsafe_allow_html=True)

