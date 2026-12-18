"""3-tab Streamlit web application for DeepDiabetic screening demonstration."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src import config


st.set_page_config(page_title="DeepDiabetic", layout="wide")

_FRIENDLY_MODEL_NAMES: Dict[str, str] = {
    "efficientnetb0": "EfficientNetB0",
    "vgg16": "VGG16",
    "resnet152v2": "ResNet152V2",
}

_CONDITION_DETAILS: Dict[str, str] = {
    "Normal": "No pathological lesions detected in the retinal fundus view.",
    "DR": "Diabetic Retinopathy — retinal microvascular signs such as microaneurysms or hemorrhages.",
    "DME": "Diabetic Macular Edema — fluid/exudate accumulation near the central macula.",
    "Glaucoma": "Optic nerve head excavation / increased cup-to-disc ratio patterns.",
    "Cataract": "Media opacity / lens haze reducing retinal detail sharpness.",
    "AMD": "Age-Related Macular Degeneration — drusen or pigmentary changes in the macula.",
    "Hypertension": "Hypertensive Retinopathy — vascular narrowing, hemorrhages, or cotton-wool spots.",
}


@st.cache_resource(show_spinner="Loading TensorFlow model checkpoint...")
def load_trained_model(checkpoint_path: str):
    """Load TensorFlow runtime and a `.keras` checkpoint once with `compile=False`."""
    import tensorflow as tf
    from src import models as _models  # noqa: F401 - registers BackbonePreprocess

    return tf.keras.models.load_model(checkpoint_path, compile=False)


def list_available_models(models_dir: Path = config.MODELS_DIR) -> List[Path]:
    """Return sorted `.keras` checkpoints available in `models/`."""
    if not models_dir.exists():
        return []
    return sorted(models_dir.glob("*.keras"))


def format_model_label(checkpoint_path: Path) -> str:
    """Format a readable dropdown label for a `.keras` checkpoint."""
    arch_key = checkpoint_path.stem.replace("_best", "").lower()
    friendly = _FRIENDLY_MODEL_NAMES.get(arch_key, checkpoint_path.stem)
    return f"{friendly} ({checkpoint_path.name})"


def list_demo_samples(demo_dir: Path = config.DEMO_SAMPLES_DIR) -> List[Tuple[str, Path]]:
    """Return quick-select `(label, path)` entries from `demo_samples/` (one per class if present)."""
    if not demo_dir.exists():
        return []
    allowed = {".jpg", ".jpeg", ".png"}
    all_images = sorted(
        p for p in demo_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in allowed
    )
    if not all_images:
        return []

    selected: List[Tuple[str, Path]] = []
    used_paths: set[Path] = set()

    for cls_name in config.CLASS_NAMES:
        cls_token = cls_name.lower()
        for img_path in all_images:
            if img_path in used_paths:
                continue
            tokens = img_path.stem.lower() + " " + img_path.parent.name.lower()
            if cls_token in tokens:
                selected.append((f"{cls_name}: {img_path.name}", img_path))
                used_paths.add(img_path)
                break

    if not selected:
        for img_path in all_images[: len(config.CLASS_NAMES)]:
            selected.append((img_path.name, img_path))

    return selected


def load_model_comparison_metrics(
    comparison_csv: Path = config.METRICS_DIR / "model_comparison.csv",
) -> pd.DataFrame:
    """Load `outputs/metrics/model_comparison.csv` if available."""
    if not comparison_csv.exists():
        return pd.DataFrame()
    return pd.read_csv(comparison_csv)


def _match_metrics_row(
    comparison_df: pd.DataFrame,
    checkpoint_path: Path,
) -> Optional[Dict[str, object]]:
    """Find the comparison metrics row corresponding to `checkpoint_path`."""
    if comparison_df.empty or "arch" not in comparison_df.columns:
        return None
    arch_key = checkpoint_path.stem.replace("_best", "").lower()
    matched = comparison_df[comparison_df["arch"].astype(str).str.lower() == arch_key]
    if matched.empty:
        return None
    return matched.iloc[0].to_dict()


def _render_sidebar(
    available_models: List[Path],
    comparison_df: pd.DataFrame,
) -> Optional[Path]:
    """Render sidebar model selector, test metrics, and demo_samples quick-select buttons."""
    st.sidebar.header("Model Selection")
    if not available_models:
        st.sidebar.error(
            f"No `.keras` checkpoints found in `{config.MODELS_DIR}`. "
            "Train a model first before running inference."
        )
        return None

    label_to_path = {format_model_label(p): p for p in available_models}
    selected_label = st.sidebar.selectbox(
        "Trained Checkpoint",
        options=list(label_to_path.keys()),
    )
    selected_path = label_to_path[selected_label]

    size_mb = selected_path.stat().st_size / (1024.0 * 1024.0)
    st.sidebar.metric("Model File Size", f"{size_mb:.2f} MB")

    metrics_row = _match_metrics_row(comparison_df, selected_path)
    if metrics_row is not None:
        st.sidebar.subheader("Internal Test Metrics")
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Accuracy", f"{float(metrics_row['accuracy']) * 100:.1f}%")
        col2.metric("Macro F1", f"{float(metrics_row['macro_f1']):.3f}")
        col3, col4 = st.sidebar.columns(2)
        auc_val = metrics_row.get("roc_auc_ovr_macro", float("nan"))
        auc_text = f"{float(auc_val):.3f}" if pd.notna(auc_val) else "N/A"
        col3.metric("OvR AUC", auc_text)
        col4.metric("Latency", f"{float(metrics_row['inference_latency_ms_per_image']):.1f} ms")
        st.sidebar.caption(
            f"Params: {int(metrics_row['total_params']):,} | "
            f"Test N: {int(metrics_row['num_test_samples'])}"
        )
    else:
        st.sidebar.info("No internal test metrics recorded yet in `outputs/metrics/model_comparison.csv`.")

    st.sidebar.divider()
    st.sidebar.header("Quick-Select Demo Samples")
    demo_samples = list_demo_samples()
    if demo_samples:
        for idx, (btn_label, sample_path) in enumerate(demo_samples):
            if st.sidebar.button(btn_label, key=f"demo_btn_{idx}", width="stretch"):
                st.session_state["selected_demo_path"] = str(sample_path)
                st.session_state["active_input_mode"] = "demo"
                st.session_state.pop("last_analysis", None)
    else:
        st.sidebar.info(
            "No images found in `demo_samples/`. Add held-out `.jpg`, `.jpeg`, or `.png` "
            "samples (e.g., named with class labels) to enable quick-select buttons."
        )

    return selected_path


def _load_rgb_from_input(uploaded_file) -> Tuple[Optional[np.ndarray], str]:
    """Load RGB uint8 array from either an uploaded file or selected demo sample."""
    if uploaded_file is not None:
        upload_sig = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get("last_upload_sig") != upload_sig:
            st.session_state["last_upload_sig"] = upload_sig
            st.session_state["active_input_mode"] = "upload"
            st.session_state.pop("last_analysis", None)

    mode = st.session_state.get("active_input_mode", "upload" if uploaded_file is not None else "demo")

    if mode == "upload" and uploaded_file is not None:
        try:
            with Image.open(uploaded_file) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            return rgb, f"Uploaded Image: {uploaded_file.name}"
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(f"Could not read uploaded image `{uploaded_file.name}`: {exc}")
            return None, ""

    demo_path_str = st.session_state.get("selected_demo_path")
    if demo_path_str:
        demo_path = Path(demo_path_str)
        if demo_path.exists():
            try:
                with Image.open(demo_path) as img:
                    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
                return rgb, f"Demo Sample: {demo_path.name}"
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                st.error(f"Could not read demo sample `{demo_path.name}`: {exc}")
                return None, ""

    return None, ""


def _render_predict_tab(selected_model_path: Optional[Path]) -> None:
    """Render Tab 1: upload, Analyze Image trigger, Grad-CAM, and probability chart."""
    uploaded_file = st.file_uploader(
        "Upload a Retinal Fundus Image (.jpg, .jpeg, .png)",
        type=["jpg", "jpeg", "png"],
    )

    if selected_model_path is None:
        st.error("Cannot run predictions until at least one `.keras` checkpoint is present in `models/`.")
        return

    original_rgb, source_caption = _load_rgb_from_input(uploaded_file)
    if original_rgb is None:
        st.info("Upload a retinal fundus image above or click a quick-select sample in the sidebar.")
        return

    st.caption(source_caption)
    analyze_clicked = st.button("Analyze Image", type="primary", width="stretch")

    if analyze_clicked:
        try:
            with st.spinner("Running retinal preprocessing, inference, and Grad-CAM..."):
                import tensorflow as tf
                from src.gradcam import compute_gradcam_heatmap, overlay_gradcam_jet
                from src.models import infer_arch_from_model
                from src.preprocess import preprocess_fundus

                model = load_trained_model(str(selected_model_path))
                arch_name = infer_arch_from_model(model)

                preprocessed_rgb = preprocess_fundus(
                    original_rgb,
                    mode=config.DEFAULT_PREPROCESS_MODE,
                    img_size=config.IMG_SIZE,
                )
                display_crop_rgb = preprocess_fundus(
                    original_rgb,
                    mode="raw_crop",
                    img_size=config.IMG_SIZE,
                )

                batch_tensor = tf.cast(np.expand_dims(preprocessed_rgb, axis=0), tf.float32)
                probs = model(batch_tensor, training=False).numpy()[0]
                pred_idx = int(np.argmax(probs))

                heatmap, _, _ = compute_gradcam_heatmap(
                    model=model,
                    preprocessed_rgb=preprocessed_rgb,
                    class_idx=pred_idx,
                    arch_name=arch_name,
                )
                gradcam_overlay = overlay_gradcam_jet(display_crop_rgb, heatmap, alpha=0.4)

                st.session_state["last_analysis"] = {
                    "model_name": selected_model_path.name,
                    "arch_name": arch_name,
                    "source_caption": source_caption,
                    "original_rgb": original_rgb,
                    "gradcam_overlay": gradcam_overlay,
                    "probs": probs,
                    "pred_idx": pred_idx,
                }
        except Exception as exc:
            st.error(f"Analysis failed due to invalid input or model error: {exc}")
            return

    analysis = st.session_state.get("last_analysis")
    if analysis is not None and analysis.get("source_caption") == source_caption:
        col_left, col_right = st.columns(2)
        with col_left:
            st.image(
                analysis["original_rgb"],
                caption="Original Fundus Image",
                width="stretch",
            )
        with col_right:
            st.image(
                analysis["gradcam_overlay"],
                caption=f"Grad-CAM Overlay ({analysis['arch_name'].upper()}, jet, alpha=0.4)",
                width="stretch",
            )

        probs = analysis["probs"]
        pred_idx = int(analysis["pred_idx"])
        pred_class = config.CLASS_NAMES[pred_idx]
        pred_conf_pct = float(probs[pred_idx]) * 100.0

        if "Normal" in config.CLASS_TO_IDX:
            normal_prob = float(probs[config.CLASS_TO_IDX["Normal"]])
            affected_pct = max(0.0, min(100.0, (1.0 - normal_prob) * 100.0))
        else:
            affected_pct = pred_conf_pct

        if affected_pct >= 60.0:
            risk_tier = "High Abnormality Signal"
        elif affected_pct >= 25.0:
            risk_tier = "Moderate Abnormality Signal"
        else:
            risk_tier = "Low Abnormality Signal"

        st.divider()
        summary_col, chart_col = st.columns([1, 2])
        with summary_col:
            st.metric("Top Predicted Condition", pred_class)
            st.metric("Confidence", f"{pred_conf_pct:.2f}%")
            st.metric("Affected / Abnormality Score", f"{affected_pct:.2f}%", delta=risk_tier)
            st.progress(min(max(int(round(affected_pct)), 0), 100))

            detail_text = _CONDITION_DETAILS.get(pred_class, "")
            if detail_text:
                st.caption(detail_text)

            if pred_class != "Normal":
                st.info(
                    f"**Screening Notice:** The model flagged potential **{pred_class}** patterns "
                    f"(Affected Score: {affected_pct:.1f}%). This output is non-diagnostic—please "
                    "consult a qualified ophthalmologist or retinal specialist for clinical examination."
                )
            else:
                st.info(
                    f"**Screening Notice:** Predicted **Normal** (Affected Score: {affected_pct:.1f}%). "
                    "Non-diagnostic output—continue routine clinical eye exams."
                )

        with chart_col:
            prob_df = pd.DataFrame(
                {
                    "Condition": config.CLASS_NAMES,
                    "Probability (%)": [round(float(p) * 100.0, 2) for p in probs],
                }
            )
            st.subheader("Full Class Probability Distribution")
            st.bar_chart(prob_df.set_index("Condition")["Probability (%)"])
            st.dataframe(
                prob_df.sort_values("Probability (%)", ascending=False),
                width="stretch",
                hide_index=True,
            )
    else:
        st.image(original_rgb, caption="Selected Image (Click 'Analyze Image' to run screening)", width=360)


def _render_comparison_tab(comparison_df: pd.DataFrame) -> None:
    """Render Tab 2: model_comparison.csv and evaluation PNG figures."""
    st.subheader("Internal Test Benchmark Table")
    if comparison_df.empty:
        st.info(
            "No evaluation results found at `outputs/metrics/model_comparison.csv`. "
            "Run `python src/evaluate.py` after training to populate comparison metrics."
        )
    else:
        st.dataframe(comparison_df, width="stretch")

    st.divider()
    st.subheader("Evaluation Figures")
    figures_dir = config.FIGURES_DIR
    if not figures_dir.exists():
        st.info("No evaluation figures directory found yet.")
        return

    macro_plot = figures_dir / "macro_f1_vs_model_size.png"
    if macro_plot.exists():
        st.image(
            str(macro_plot),
            caption="Macro-F1 vs. Checkpoint File Size (MB)",
            width="stretch",
        )

    arch_prefixes = sorted(
        {
            p.name.split("_")[0]
            for p in figures_dir.glob("*_confusion_matrix*.png")
        }
        | {
            p.name.split("_")[0]
            for p in figures_dir.glob("*_training_curves.png")
        }
    )

    if not arch_prefixes and not macro_plot.exists():
        st.info("No evaluation plots found in `outputs/figures/` yet.")
        return

    for arch in arch_prefixes:
        st.markdown(f"#### {_FRIENDLY_MODEL_NAMES.get(arch, arch.upper())}")
        cols = st.columns(3)
        raw_cm = figures_dir / f"{arch}_confusion_matrix.png"
        norm_cm = figures_dir / f"{arch}_confusion_matrix_normalized.png"
        curves = figures_dir / f"{arch}_training_curves.png"

        if raw_cm.exists():
            cols[0].image(str(raw_cm), caption="Confusion Matrix (Counts)", width="stretch")
        if norm_cm.exists():
            cols[1].image(str(norm_cm), caption="Confusion Matrix (Normalized)", width="stretch")
        if curves.exists():
            cols[2].image(str(curves), caption="Training & Validation Curves", width="stretch")


def _render_about_tab() -> None:
    """Render Tab 3: preprocessing overview, condition summaries, datasets, and SDG 3."""
    st.subheader("Deterministic Retinal Preprocessing Pipeline")
    st.markdown(
        """
        Every fundus image is processed identically across training, evaluation, and live inference:
        1. **Retinal FOV Cropping (threshold = 10):** Removes uninformative black borders surrounding the circular retinal field of view.
        2. **Ben Graham Illumination Normalization (`sigma = 10`):** Subtracts local Gaussian-blurred background illumination to reduce camera exposure and pigmentation variance.
        3. **Green-Channel CLAHE (`clipLimit = 2.0`, `tileGridSize = (8, 8)`):** Enhances contrast specifically in the green channel, where retinal blood vessels, microaneurysms, and exudates exhibit peak contrast.
        4. **Bicubic Resizing (`224 x 224` RGB in `[0, 255]`):** Standardizes input geometry before backbone-specific `preprocess_input` inside the Keras model graph.
        """
    )

    prep_fig = config.PREPROCESSING_COMPARISON_PATH
    if prep_fig.exists():
        st.image(
            str(prep_fig),
            caption="Side-by-Side Comparison: Original vs. raw_crop vs. ben_graham_clahe",
            width="stretch",
        )
    else:
        st.info("Run `python -m src.preprocess` to generate `outputs/figures/preprocessing_comparison.png`.")

    st.divider()
    st.subheader("Target Ocular Conditions")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            - **Diabetic Retinopathy (DR):** Progressive microvascular retinal damage caused by diabetes, marked by microaneurysms, retinal hemorrhages, and neovascularization.
            - **Diabetic Macular Edema (DME):** Fluid accumulation and exudates near the macula that threaten central visual acuity (kept strictly non-overlapping with DR for single-label classification).
            """
        )
    with col2:
        st.markdown(
            """
            - **Glaucoma:** Optic nerve head damage often associated with elevated intraocular pressure and increased cup-to-disc ratio.
            - **Cataract:** Opacification of the crystalline lens that scatters light and blurs fundus visibility.
            """
        )
    st.caption(
        f"Configured model classes (`src/config.py`): {', '.join(config.CLASS_NAMES)}."
    )

    st.divider()
    st.subheader("Dataset Acknowledgments & UN SDG 3 Motivation")
    st.markdown(
        """
        - **Public Retinal Datasets:** Designed for unified, leak-free ingestion across datasets such as **IDRiD**, **ODIR-5K**, **APTOS 2019**, **Messidor-2**, and curated ocular disease fundus collections.
        - **UN Sustainable Development Goal 3 (Good Health and Well-Being):** Early, accessible automated retinal screening supports timely specialist referral for preventable blindness and diabetes-related vision loss, particularly in resource-constrained primary care settings.
        """
    )


def main() -> None:
    """Render the DeepDiabetic 3-tab Streamlit web application."""
    st.title("DeepDiabetic — Retinal Screening & Explainability Demo")
    st.warning(
        "**RESEARCH & EDUCATIONAL SCREENING DEMONSTRATION ONLY:** "
        "DeepDiabetic is an academic prototype for research and educational demonstration only. "
        "It is **NOT** a medical device and is **NOT** a substitute for clinical diagnosis by a qualified healthcare professional.",
        icon="⚠️",
    )

    available_models = list_available_models()
    comparison_df = load_model_comparison_metrics()
    selected_model_path = _render_sidebar(available_models, comparison_df)

    tab_predict, tab_compare, tab_about = st.tabs(
        ["Predict", "Model Comparison", "About & Preprocessing"]
    )
    with tab_predict:
        _render_predict_tab(selected_model_path)
    with tab_compare:
        _render_comparison_tab(comparison_df)
    with tab_about:
        _render_about_tab()


if __name__ == "__main__":
    main()
