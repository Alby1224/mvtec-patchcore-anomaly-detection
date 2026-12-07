from pathlib import Path
import sys
import time
from typing import Dict, Optional, Tuple

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter
from sklearn.metrics import confusion_matrix
import streamlit as st
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

# Anchor project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import compute_bayesian_cost_optimal_threshold
from src.models import ResNet50FeatureExtractor, SwinTransformerFeatureExtractor
from src.patchcore import PatchCore

try:
    from execution.download_models import all_banks_present, download_release_banks
except ImportError:
    from download_models import all_banks_present, download_release_banks


st.set_page_config(
    page_title="Industrial Quality Inspector | PatchCore Anomaly Detection",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.05rem;
        font-weight: 700;
        color: #1a202c;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 0.95rem;
        color: #4a5568;
        margin-bottom: 1.1rem;
    }
    .badge-pass {
        background-color: #2e7d32;
        color: white;
        padding: 8px 16px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.15rem;
        display: inline-block;
        letter-spacing: 0.5px;
    }
    .badge-fail {
        background-color: #c62828;
        color: white;
        padding: 8px 16px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.15rem;
        display: inline-block;
        letter-spacing: 0.5px;
    }
    .metric-box {
        background-color: #f8fafc;
        border-left: 4px solid #2b5c8f;
        padding: 12px 16px;
        border-radius: 4px;
        margin-bottom: 12px;
    }
    .telemetry-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        color: #64748b;
        font-weight: 600;
    }
    .telemetry-val {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0f172a;
    }
</style>
""", unsafe_allow_html=True)

DOMAIN_DESCRIPTIONS = {
    "metal_nut": "Mechanical (Rigid Machined Part)",
    "tile": "Continuous Texture (Planar Ceramic Surface)",
    "transistor": "Electronics (High-Gradient Structural Pins)",
}


# =============================================================================
# Data & Precomputed Benchmark Loaders (Single Source of Truth)
# =============================================================================
@st.cache_data
def load_benchmark_df() -> Optional[pd.DataFrame]:
    csv_path = PROJECT_ROOT / "deliverables" / "benchmarks" / "benchmark_summary.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return None


@st.cache_data
def load_ablation_df() -> Optional[pd.DataFrame]:
    csv_path = PROJECT_ROOT / "deliverables" / "benchmarks" / "ablation_summary.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return None


@st.cache_resource
def load_eval_cache() -> Dict[Tuple[str, str], Dict]:
    """Load exact Kaggle GPU test-set scores, labels, and 28x28 patch distance grids."""
    npz_path = PROJECT_ROOT / "deliverables" / "benchmarks" / "kaggle_eval_cache.npz"
    cache: Dict[Tuple[str, str], Dict] = {}
    if not npz_path.exists():
        return cache

    with np.load(npz_path, allow_pickle=False) as data:
        keys = set(data.files)
        for cat in ("metal_nut", "tile", "transistor"):
            for m_tag, m_label in (("resnet", "ResNet-50 (CNN)"), ("swin", "Swin-T (Transformer)")):
                prefix = f"{cat}__{m_tag}"
                if f"{prefix}__y_score" not in keys:
                    continue
                rel_paths = [str(x) for x in data[f"{prefix}__rel_paths"]]
                path_to_idx = {rp: idx for idx, rp in enumerate(rel_paths)}
                cache[(cat, m_label)] = {
                    "y_true": data[f"{prefix}__y_true"].astype(int),
                    "y_score": data[f"{prefix}__y_score"].astype(float),
                    "defects": [str(x) for x in data[f"{prefix}__defects"]],
                    "rel_paths": rel_paths,
                    "path_to_idx": path_to_idx,
                    "raw_grids": data[f"{prefix}__raw_grids"],
                }
    return cache


def get_model_metrics_row(df_bench: Optional[pd.DataFrame], cat: str, model_name: str) -> Dict:
    if df_bench is not None:
        sub = df_bench[(df_bench["Category"] == cat) & (df_bench["Model"] == model_name)]
        if not sub.empty:
            return sub.iloc[0].to_dict()
    return {}


def resolve_threshold(row: Dict, strategy: str, manual_val: float = 14.0) -> float:
    if not row:
        return manual_val
    if strategy.startswith("🏭 Unsupervised"):
        return float(row.get("Unsupervised Tau (99.5%)", row.get("Oracle Tau", manual_val)))
    if strategy.startswith("🎯 Oracle"):
        return float(row.get("Oracle Tau", manual_val))
    if strategy.startswith("⚖️ Bayesian"):
        return float(row.get("Bayes Tau", row.get("Oracle Tau", manual_val)))
    return manual_val


# =============================================================================
# Header & Sidebar Controls
# =============================================================================
st.markdown('<div class="main-header">🏭 Industrial Visual Anomaly Detection & Defect Localization</div>', unsafe_allow_html=True)
st.markdown("""
<div class="sub-header">
<b>Framework:</b> PatchCore with Greedy Coreset Subsampling &nbsp;|&nbsp;
<b>Backbones:</b> ResNet-50 vs. Swin Transformer (Swin-T) &nbsp;|&nbsp;
<b>Dataset:</b> MVTec Anomaly Detection (MVTec AD) &nbsp;|&nbsp;
<b>Author:</b> Alberto Mergoni (VR542261) — MSc in Data Science (UniVR)
</div>
""", unsafe_allow_html=True)

df_bench = load_benchmark_df()
df_ablation = load_ablation_df()
eval_cache = load_eval_cache()

st.sidebar.header("🎛️ Operational Controls")

category = st.sidebar.selectbox(
    "1. Industrial Category",
    options=["metal_nut", "tile", "transistor"],
    format_func=lambda x: f"{x.upper()} — {DOMAIN_DESCRIPTIONS[x]}",
)

model_choice = st.sidebar.radio(
    "2. Backbone Architecture",
    options=["Swin-T (Transformer)", "ResNet-50 (CNN)"],
    index=0,
)

engine_mode = st.sidebar.radio(
    "3. Inference Engine",
    options=[
        "⚡ Precomputed Kaggle Benchmark (Exact 10% Coreset)",
        "🧠 Live Neural Inference (Local PyTorch CPU)",
    ],
    index=0,
    help="Precomputed Benchmark renders exact outputs exported from the Tesla T4 GPU run. Live Neural Inference executes PyTorch + PatchCore on CPU in real time.",
)

st.sidebar.markdown("---")
st.sidebar.subheader("📷 Image Source")
source_mode = st.sidebar.radio("Input Mode", ["Curated MVTec Test Catalog", "Custom Upload (Drag & Drop)"])

is_live = engine_mode.startswith("🧠") or (source_mode == "Custom Upload (Drag & Drop)")
if source_mode == "Custom Upload (Drag & Drop)" and engine_mode.startswith("⚡"):
    st.sidebar.info("Custom uploads automatically switch to **Live Neural Inference (CPU)**.")

if is_live:
    strategy = st.sidebar.radio(
        "4. Decision Threshold Strategy",
        options=["🏭 Unsupervised Industrial (5-Fold OOF 99.5%)"],
        index=0,
        disabled=True,
        key="strategy_live",
        help="Threshold selection & manual tuning are disabled in Live mode to enforce strictly zero-leakage operation.",
    )
    active_row = get_model_metrics_row(df_bench, category, model_choice)
    tau = resolve_threshold(active_row, strategy)
    st.sidebar.number_input("Live Operating Threshold (tau, Zero-Leakage)", value=float(tau), format="%.4f", disabled=True)
    st.sidebar.caption("Manual slider & Oracle bounds disabled in Live mode (locked to 5-Fold OOF Unsupervised Quantile).")
else:
    strategy = st.sidebar.radio(
        "4. Decision Threshold Strategy",
        options=[
            "🏭 Unsupervised Industrial (5-Fold OOF 99.5%)",
            "🎯 Oracle Geometric F1 (Test Upper Bound)",
            "⚖️ Bayesian Factory Risk (CFN=100, pi1=2%)",
            "🎛️ Manual Custom Slider",
        ],
        index=0,
        key="strategy_bench",
        help="Unsupervised Industrial: 5-Fold Out-of-Fold 99.5th quantile on nominal training images. Oracle F1 / Bayesian Risk: benchmark thresholds computed on test distributions.",
    )

    active_row = get_model_metrics_row(df_bench, category, model_choice)
    if strategy.startswith("🎛️ Manual"):
        default_manual = float(active_row.get("Oracle Tau", 14.0)) if active_row else 14.0
        tau = st.sidebar.slider("Manual Threshold (tau)", min_value=5.0, max_value=30.0, value=default_manual, step=0.1)
    else:
        tau = resolve_threshold(active_row, strategy)
        st.sidebar.number_input("Operating Threshold (tau)", value=float(tau), format="%.4f", disabled=True)

st.sidebar.markdown("---")
st.sidebar.subheader("🎨 Heatmap Rendering")
gaussian_sigma = st.sidebar.slider("Spatial Smoothing (Gaussian sigma)", min_value=0.0, max_value=8.0, value=4.0, step=0.5)
colormap_name = st.sidebar.selectbox("Colormap Palette", ["jet", "inferno", "turbo", "viridis"], index=0)
overlay_alpha = st.sidebar.slider("Overlay Transparency (alpha)", min_value=0.1, max_value=0.9, value=0.45, step=0.05)


# =============================================================================
# Sample Catalog Loader
# =============================================================================
@st.cache_data
def load_curated_samples(cat_name: str) -> Dict[str, Dict]:
    catalog = {}
    candidate_dirs = [
        PROJECT_ROOT / "data" / "industrial_test_gallery" / cat_name,
        PROJECT_ROOT / "data" / "sample_images" / cat_name,
    ]
    for cat_dir in candidate_dirs:
        test_dir = cat_dir / "test"
        gt_dir = cat_dir / "ground_truth"
        if test_dir.exists():
            for sub in sorted(test_dir.iterdir()):
                if sub.is_dir():
                    for p in sorted(sub.glob("*.png")):
                        lbl_type = "Nominal (Conforming)" if sub.name == "good" else f"Defect: {sub.name.replace('_', ' ').title()}"
                        mask_path = gt_dir / sub.name / f"{p.stem}_mask.png"
                        rel_key = f"{cat_name}/test/{sub.name}/{p.name}"
                        item_key = f"{lbl_type} [{sub.name}/{p.name}]"
                        if item_key not in catalog:
                            catalog[item_key] = {
                                "img_path": p,
                                "rel_key": rel_key,
                                "mask_path": mask_path if mask_path.exists() else None,
                                "is_anomaly": sub.name != "good",
                                "subtype": sub.name,
                            }
    return catalog


selected_img: Optional[Image.Image] = None
selected_mask: Optional[Image.Image] = None
sample_meta: Dict = {}

if source_mode == "Curated MVTec Test Catalog":
    samples = load_curated_samples(category)
    if samples:
        choice = st.sidebar.selectbox("Select Sample Image", options=list(samples.keys()))
        sample_meta = samples[choice]
        with Image.open(sample_meta["img_path"]) as im_f:
            selected_img = im_f.convert("RGB")
        if sample_meta["mask_path"]:
            with Image.open(sample_meta["mask_path"]) as mk_f:
                selected_mask = mk_f.convert("L")
    else:
        st.sidebar.warning("No local samples found. Please upload an image.")
else:
    uploaded = st.sidebar.file_uploader(
        "Upload Inspection Image",
        type=["png", "jpg", "jpeg", "jfif", "webp", "bmp", "tiff", "tif"],
        help="Supports PNG, JPG, JPEG, WEBP, BMP, TIFF.",
    )
    if uploaded:
        try:
            with Image.open(uploaded) as raw_img:
                selected_img = ImageOps.exif_transpose(raw_img).convert("RGB")
            sample_meta = {
                "is_anomaly": None,
                "subtype": f"Custom: {uploaded.name}",
                "img_path": f"custom_{uploaded.name}_{uploaded.size}",
                "rel_key": None,
            }
        except Exception as exc:
            st.sidebar.error(f"Could not read uploaded image: {exc}")
            selected_img = None


# =============================================================================
# Real PyTorch / PatchCore Inference & Precomputed Cache Lookup
# =============================================================================
@st.cache_resource
def get_patchcore_engine(cat: str, model_name: str) -> Tuple[Optional[PatchCore], str, int]:
    """Load PatchCore with serialized FP16 Release Coreset bank or explicit 3-image fallback."""
    device = "cpu"
    model_tag = "swin" if "Swin" in model_name else "resnet"
    models_dir = PROJECT_ROOT / "models"
    bank_path = models_dir / f"coreset_{model_tag}_{cat}.pt"

    backbone = SwinTransformerFeatureExtractor() if model_tag == "swin" else ResNet50FeatureExtractor()
    engine = PatchCore(backbone=backbone, coreset_ratio=0.10, device=device, gaussian_sigma=4.0)

    if not bank_path.exists():
        download_release_banks(models_dir=models_dir)

    if bank_path.exists():
        try:
            try:
                bank_tensor = torch.load(bank_path, map_location=device, weights_only=True)
            except TypeError:
                bank_tensor = torch.load(bank_path, map_location=device)
            engine.memory_bank = bank_tensor.float().to(device)
            return engine, "release_fp16", int(engine.memory_bank.shape[0])
        except Exception as exc:
            st.sidebar.error(f"Failed loading {bank_path.name}: {exc}")

    # Explicit degraded fallback using local sample_images train/good
    train_dir = PROJECT_ROOT / "data" / "sample_images" / cat / "train" / "good"
    imgs = sorted(train_dir.glob("*.png"))
    if imgs:
        tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        feats_list = []
        with torch.no_grad():
            for p in imgs[:30]:
                with Image.open(p) as im_f:
                    t = tf(im_f.convert("RGB")).unsqueeze(0)
                f = engine.backbone(t)
                feats_list.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]).cpu())
        if feats_list:
            engine.memory_bank = torch.cat(feats_list, dim=0)
            return engine, "sample_fallback", int(engine.memory_bank.shape[0])

    return None, "unavailable", 0


if is_live:
    if all_banks_present(PROJECT_ROOT / "models"):
        st.sidebar.caption("Live CPU inference active (`models/*.pt` FP16 Coreset).")
    else:
        st.sidebar.warning("Prebuilt `models/coreset_*.pt` files are missing locally.")
        if st.sidebar.button("📥 Download FP16 Coreset Bundle"):
            with st.sidebar:
                with st.spinner("Downloading coreset_banks_fp16.zip from GitHub Release..."):
                    if download_release_banks(models_dir=PROJECT_ROOT / "models"):
                        st.cache_resource.clear()
                        st.success("Download complete.")
                        st.rerun()
                    else:
                        st.error("Release unreachable; falling back to local sample images.")


def run_live_cpu_inference(img: Image.Image, model_name: str, cat: str) -> Tuple[float, np.ndarray, float, str, int]:
    engine, bank_source, n_patches = get_patchcore_engine(cat, model_name)
    if engine is None:
        raise RuntimeError(f"No Coreset memory bank or training fallback available for {cat}/{model_name}.")

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    t_img = tf(img).unsqueeze(0)
    t0 = time.time()
    engine.gaussian_sigma = 0.0  # Apply slider Gaussian smoothing post-cache
    score, _, raw_grid = engine.predict_with_grid(t_img, original_size=(224, 224), reweight=True)
    elapsed_ms = (time.time() - t0) * 1000.0
    return score, raw_grid, elapsed_ms, bank_source, n_patches


def lookup_precomputed_inference(rel_key: Optional[str], cat: str, model_name: str, row_metrics: Dict) -> Optional[Tuple[float, np.ndarray, float, str, int]]:
    if not rel_key or (cat, model_name) not in eval_cache:
        return None
    entry = eval_cache[(cat, model_name)]
    idx = entry["path_to_idx"].get(rel_key)
    if idx is None:
        return None
    score = float(entry["y_score"][idx])
    raw_grid = entry["raw_grids"][idx].astype(np.float32)
    lat_ms = float(row_metrics.get("Compute Latency (ms)", row_metrics.get("Latency (ms)", 0.0)))
    n_patches = int(row_metrics.get("Coreset Patches", 0))
    return score, raw_grid, lat_ms, "kaggle_cache", n_patches


def postprocess_raw_grid(raw_grid: np.ndarray, sigma: float) -> np.ndarray:
    grid_t = torch.from_numpy(raw_grid.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    amap = F.interpolate(grid_t, size=(224, 224), mode="bilinear", align_corners=False).squeeze(0).squeeze(0).numpy()
    if sigma > 0:
        amap = gaussian_filter(amap, sigma=sigma)
    return (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)


def generate_overlay(
    rgb_img: Image.Image,
    amap_norm: np.ndarray,
    colormap: str,
    alpha: float,
    score: Optional[float] = None,
    tau_val: Optional[float] = None,
) -> Image.Image:
    img_rgb = rgb_img.convert("RGB").resize((224, 224))
    try:
        import matplotlib
        cmap = matplotlib.colormaps[colormap]
    except Exception:
        cmap = cm.get_cmap(colormap)

    heat_rgba = cmap(amap_norm)
    heat_rgb = (heat_rgba[:, :, :3] * 255).astype(np.uint8)
    base_np = np.array(img_rgb).astype(np.float32)
    heat_np = heat_rgb.astype(np.float32)

    alpha_mask = np.where(amap_norm > 0.35, alpha * np.clip((amap_norm - 0.25) / 0.75, 0.2, 1.0), 0.08 * alpha)
    if score is not None and tau_val is not None and score < tau_val:
        alpha_mask *= max(0.2, float(score / (tau_val + 1e-6)))

    alpha_3d = np.expand_dims(alpha_mask, axis=2)
    blended = (base_np * (1.0 - alpha_3d) + heat_np * alpha_3d).astype(np.uint8)
    return Image.fromarray(blended)


# =============================================================================
# Dashboard Tabs
# =============================================================================
tab_inspect, tab_arena, tab_bayes, tab_analytics = st.tabs([
    "🔍 Live Quality Inspector & Defect Heatmap",
    "⚖️ Comparative Model Arena (ResNet-50 vs. Swin-T)",
    "🏭 Bayesian Risk & Threshold Simulator",
    "📊 Benchmark Analytics & Latency Metrics",
])


# =============================================================================
# TAB 1: Quality Inspector
# =============================================================================
with tab_inspect:
    if selected_img is None:
        st.info("Please select an image from the sidebar catalog or upload an image.")
    else:
        img_id = str(sample_meta.get("img_path", "unknown"))
        cache_key = f"{category}|{model_choice}|{int(is_live)}|{img_id}"

        if "inference_cache" not in st.session_state:
            st.session_state["inference_cache"] = {}

        if cache_key not in st.session_state["inference_cache"]:
            if not is_live:
                precomp = lookup_precomputed_inference(sample_meta.get("rel_key"), category, model_choice, active_row)
                if precomp is not None:
                    st.session_state["inference_cache"][cache_key] = precomp
                else:
                    st.warning("Selected image is not in `kaggle_eval_cache.npz`. Executing Live PyTorch CPU inference instead.")
                    st.session_state["inference_cache"][cache_key] = run_live_cpu_inference(selected_img, model_choice, category)
            else:
                st.session_state["inference_cache"][cache_key] = run_live_cpu_inference(selected_img, model_choice, category)

        score, raw_grid, latency_ms, bank_source, n_bank_patches = st.session_state["inference_cache"][cache_key]
        amap = postprocess_raw_grid(raw_grid, gaussian_sigma)

        if bank_source == "sample_fallback":
            st.warning(
                f"Degraded 3-image fallback bank active ({n_bank_patches:,} patches from `data/sample_images/`). "
                "Download the full FP16 release banks or rebuild from MVTec AD for calibrated threshold parity."
            )

        is_defective = score >= tau
        delta = score - tau

        col_status, col_score, col_tau, col_lat = st.columns([1.4, 1, 1, 1])
        with col_status:
            if is_defective:
                st.markdown('<div class="badge-fail">❌ REJECT — DEFECT DETECTED</div>', unsafe_allow_html=True)
                st.caption(f"Exceeds operating threshold by **+{abs(delta):.3f}**")
            else:
                st.markdown('<div class="badge-pass">✅ PASS — PART CONFORMING</div>', unsafe_allow_html=True)
                st.caption(f"Safety margin below threshold: **-{abs(delta):.3f}**")

        with col_score:
            st.metric("Anomaly Score S(X)", f"{score:.3f}")
        with col_tau:
            st.metric("Decision Threshold (tau)", f"{tau:.3f}")
        with col_lat:
            lat_caption = "Pure GPU Compute" if bank_source == "kaggle_cache" else "Live CPU Time"
            other_model = "ResNet-50 (CNN)" if model_choice.startswith("Swin") else "Swin-T (Transformer)"
            other_row = get_model_metrics_row(df_bench, category, other_model)
            delta_str = None
            if bank_source == "kaggle_cache" and other_row and latency_ms > 0:
                other_lat = float(other_row.get("Compute Latency (ms)", other_row.get("Latency (ms)", 0.0)))
                if other_lat > 0:
                    pct_diff = ((latency_ms - other_lat) / other_lat) * 100.0
                    delta_str = f"{pct_diff:+.1f}% vs {other_model.split()[0]}"
            st.metric(f"Latency ({lat_caption})", f"{latency_ms:.1f} ms", delta=delta_str, delta_color="inverse")

        st.markdown("---")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown("#### 1. Input Optical Image")
            st.image(selected_img.resize((224, 224)), width="stretch")
            st.caption(f"Category: `{category.upper()}` | Sample: `{sample_meta.get('subtype', 'Custom')}`")

        with c2:
            st.markdown("#### 2. Ground-Truth Mask")
            if selected_mask is not None:
                st.image(selected_mask.resize((224, 224), Image.NEAREST), width="stretch")
                st.caption(f"Annotated Defect: `{sample_meta.get('subtype')}`")
            else:
                black_mask = Image.new("L", (224, 224), 0)
                st.image(black_mask, width="stretch")
                st.caption("Conforming Nominal Part (Zero Defect)" if sample_meta.get("is_anomaly") is False else "No GT mask for custom upload")

        with c3:
            st.markdown("#### 3. Predicted Anomaly Map")
            fig_h, ax_h = plt.subplots(figsize=(3.5, 3.5))
            im = ax_h.imshow(amap, cmap=colormap_name, vmin=0.0, vmax=1.0)
            ax_h.axis("off")
            fig_h.colorbar(im, ax=ax_h, fraction=0.046, pad=0.04)
            fig_h.tight_layout()
            st.pyplot(fig_h, width="stretch")
            plt.close(fig_h)
            st.caption(f"Normalized Patch Distance Map (`{colormap_name}`)")

        with c4:
            st.markdown("#### 4. Defect Overlay")
            overlay = generate_overlay(selected_img, amap, colormap_name, overlay_alpha, score=score, tau_val=tau)
            st.image(overlay, width="stretch")
            st.caption(f"Alpha Blending: {int(overlay_alpha*100)}% Heatmap Overlay")

        st.markdown("### 🔍 Spatial Metrology Telemetry")
        max_y, max_x = np.unravel_index(np.argmax(amap), amap.shape)
        defect_area_pct = float(np.mean(amap > 0.65) * 100.0)
        total_train_p = int(active_row.get("Total Train Patches", 0)) if active_row else 0
        if total_train_p > 0 and n_bank_patches > 0:
            red_pct = (1.0 - (n_bank_patches / total_train_p)) * 100.0
            coreset_text = f"{red_pct:.1f}% Reduction | {total_train_p:,} -> {n_bank_patches:,} Patches"
        else:
            coreset_text = f"{n_bank_patches:,} Patches ({bank_source})"

        t_col1, t_col2, t_col3 = st.columns(3)
        with t_col1:
            st.markdown(f"""
            <div class="metric-box">
                <div class="telemetry-title">Peak Anomaly Coordinate</div>
                <div class="telemetry-val">(X={max_x}, Y={max_y})</div>
            </div>
            """, unsafe_allow_html=True)
        with t_col2:
            st.markdown(f"""
            <div class="metric-box">
                <div class="telemetry-title">Estimated Defect Area (norm > 0.65)</div>
                <div class="telemetry-val">{defect_area_pct:.2f}% of frame</div>
            </div>
            """, unsafe_allow_html=True)
        with t_col3:
            st.markdown(f"""
            <div class="metric-box">
                <div class="telemetry-title">Memory Bank Source</div>
                <div class="telemetry-val">{coreset_text}</div>
            </div>
            """, unsafe_allow_html=True)


# =============================================================================
# TAB 2: Comparative Model Arena
# =============================================================================
with tab_arena:
    st.subheader("⚖️ Side-by-Side Architectural Arena: CNN vs. Vision Transformer")
    st.markdown(
        "Evaluating the same physical part under both backbones contrasts **localized convolutional filters** "
        "(ResNet-50, 1536-d) against **shifted-window self-attention tokens** (Swin-T, 576-d) using the selected threshold strategy."
    )

    if selected_img is None:
        st.info("Please select an image in the sidebar.")
    else:
        row_cnn = get_model_metrics_row(df_bench, category, "ResNet-50 (CNN)")
        row_swin = get_model_metrics_row(df_bench, category, "Swin-T (Transformer)")

        if strategy.startswith("🎛️ Manual"):
            tau_cnn, tau_swin = tau, tau
        else:
            tau_cnn = resolve_threshold(row_cnn, strategy, tau)
            tau_swin = resolve_threshold(row_swin, strategy, tau)

        img_id_arena = str(sample_meta.get("img_path", "unknown"))
        arena_key = f"arena|{category}|{int(is_live)}|{img_id_arena}"

        if "arena_cache" not in st.session_state:
            st.session_state["arena_cache"] = {}

        if not is_live:
            pre_cnn = lookup_precomputed_inference(sample_meta.get("rel_key"), category, "ResNet-50 (CNN)", row_cnn)
            pre_swin = lookup_precomputed_inference(sample_meta.get("rel_key"), category, "Swin-T (Transformer)", row_swin)
            if pre_cnn is not None and pre_swin is not None:
                st.session_state["arena_cache"][arena_key] = (pre_cnn, pre_swin)

        need_button = is_live or (arena_key not in st.session_state["arena_cache"])
        if need_button:
            if st.button("🚀 Run Live Side-by-Side CPU Arena", type="primary"):
                with st.spinner("Executing ResNet-50 and Swin-T on CPU..."):
                    res_cnn = run_live_cpu_inference(selected_img, "ResNet-50 (CNN)", category)
                    res_swin = run_live_cpu_inference(selected_img, "Swin-T (Transformer)", category)
                    st.session_state["arena_cache"][arena_key] = (res_cnn, res_swin)

        if arena_key in st.session_state["arena_cache"]:
            (sc_cnn, rg_cnn, lat_cnn, src_cnn, _), (sc_swin, rg_swin, lat_swin, src_swin, _) = st.session_state["arena_cache"][arena_key]
            amap_cnn = postprocess_raw_grid(rg_cnn, gaussian_sigma)
            amap_swin = postprocess_raw_grid(rg_swin, gaussian_sigma)

            col_cnn, col_swin = st.columns(2)

            with col_cnn:
                st.markdown("### 🔵 Convolutional Baseline: ResNet-50 (1536-d)")
                m1, m2 = st.columns(2)
                m1.metric("Anomaly Score", f"{sc_cnn:.3f}", f"Tau: {tau_cnn:.3f}", delta_color="off")
                m2.metric("Inference Latency", f"{lat_cnn:.1f} ms")
                if sc_cnn >= tau_cnn:
                    st.error("Verdict: DEFECT DETECTED (REJECT)")
                else:
                    st.success("Verdict: CONFORMING (PASS)")
                st.image(generate_overlay(selected_img, amap_cnn, colormap_name, overlay_alpha, score=sc_cnn, tau_val=tau_cnn), width="stretch")

            with col_swin:
                st.markdown("### 🟠 Vision Transformer: Swin-T (576-d)")
                m3, m4 = st.columns(2)
                m3.metric("Anomaly Score", f"{sc_swin:.3f}", f"Tau: {tau_swin:.3f}", delta_color="off")
                lat_diff_pct = ((lat_swin - lat_cnn) / max(lat_cnn, 1e-6)) * 100.0
                m4.metric("Inference Latency", f"{lat_swin:.1f} ms", f"{lat_diff_pct:+.1f}% vs CNN", delta_color="inverse")
                if sc_swin >= tau_swin:
                    st.error("Verdict: DEFECT DETECTED (REJECT)")
                else:
                    st.success("Verdict: CONFORMING (PASS)")
                st.image(generate_overlay(selected_img, amap_swin, colormap_name, overlay_alpha, score=sc_swin, tau_val=tau_swin), width="stretch")

            speedup = lat_cnn / max(lat_swin, 1e-6)
            src_label = "Precomputed Kaggle GPU Outputs" if src_cnn == "kaggle_cache" else "Live PyTorch CPU Execution"
            st.info(
                f"**Measured Comparison ({src_label}):** Swin-T achieved a **{speedup:.2f}x** latency ratio "
                f"({lat_swin:.1f} ms vs. {lat_cnn:.1f} ms) using 2.67x more compact 576-d embeddings."
            )
        else:
            st.info("Click **Run Live Side-by-Side CPU Arena** above to execute both backbones on this image.")


# =============================================================================
# TAB 3: Bayesian Risk & Threshold Simulator (Grounded in Real Kaggle Scores)
# =============================================================================
with tab_bayes:
    st.subheader("🏭 Bayesian Decision Theory & Factory Prior Risk Optimization")
    st.markdown(r"""
    Under realistic production base rates ($\pi_0 = P(\text{nominal})$, $\pi_1 = P(\text{defect}) = 1 - \pi_0$)
    and asymmetric error costs ($C_{\text{FN}} \gg C_{\text{FP}}$), expected factory loss per inspected part is:
    $$\mathcal{R}_{\text{factory}}(\tau) = C_{\text{FP}} \cdot \pi_0 \cdot \text{FPR}(\tau) + C_{\text{FN}} \cdot \pi_1 \cdot \text{FNR}(\tau)$$
    """)

    if (category, model_choice) not in eval_cache:
        st.warning("Real evaluation scores (`deliverables/benchmarks/kaggle_eval_cache.npz`) not found. Run the Kaggle notebook to populate exact test distributions.")
    else:
        real_eval = eval_cache[(category, model_choice)]
        y_true_real = real_eval["y_true"]
        y_score_real = real_eval["y_score"]
        n_nom_real = int(np.sum(y_true_real == 0))
        n_anom_real = int(np.sum(y_true_real == 1))

        ref_f1_tau = float(active_row.get("Oracle Tau", np.median(y_score_real))) if active_row else float(np.median(y_score_real))

        col_ctrl, col_plot = st.columns([1, 2])
        with col_ctrl:
            st.markdown("#### Loss & Prior Calibration")
            c_fp = st.slider("False Positive Cost (C_FP)", min_value=0.5, max_value=10.0, value=1.0, step=0.5)
            c_fn = st.slider("False Negative Escape Cost (C_FN)", min_value=5.0, max_value=250.0, value=100.0, step=5.0)
            pi1_pct = st.slider("Factory Defect Base Rate pi_1 (%)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)

            pi_1 = pi1_pct / 100.0
            pi_0 = 1.0 - pi_1
            eff_ratio = (c_fn * pi_1) / max(c_fp * pi_0, 1e-8)

            tau_bayes_opt, min_risk, bayes_details = compute_bayesian_cost_optimal_threshold(
                y_true_real, y_score_real, cost_fp=c_fp, cost_fn=c_fn, pi_0=pi_0, pi_1=pi_1, num_thresholds=250
            )
            st.metric("Effective Penalty Ratio (C_FN·pi_1 / C_FP·pi_0)", f"{eff_ratio:.2f} : 1")
            st.success(f"**Bayesian Optimal Threshold:** `tau* = {tau_bayes_opt:.3f}` (vs. Geometric F1: `tau = {ref_f1_tau:.3f}`)")
            st.caption(f"Evaluated on real `{category.upper()}` MVTec test split: **{n_nom_real} Conforming / {n_anom_real} Defective** ({model_choice}).")

        with col_plot:
            st.markdown("#### Empirical Factory Expected Risk vs. Operating Threshold")
            tau_grid = np.linspace(float(y_score_real.min()), float(y_score_real.max()), 250)
            fp_risk_curve, fn_risk_curve, total_risk_curve = [], [], []
            for t in tau_grid:
                pred_t = (y_score_real >= t).astype(int)
                _, fp_t, fn_t, _ = confusion_matrix(y_true_real, pred_t, labels=[0, 1]).ravel()
                r_fp = c_fp * pi_0 * (fp_t / max(1, n_nom_real))
                r_fn = c_fn * pi_1 * (fn_t / max(1, n_anom_real))
                fp_risk_curve.append(r_fp)
                fn_risk_curve.append(r_fn)
                total_risk_curve.append(r_fp + r_fn)

            fig_risk, ax_r = plt.subplots(figsize=(9.5, 4.4))
            ax_r.plot(tau_grid, total_risk_curve, "k-", lw=2.4, label="Total Factory Risk R_factory(tau)")
            ax_r.plot(tau_grid, fn_risk_curve, "r--", lw=1.6, alpha=0.85, label="Escape Penalty (C_FN · pi_1 · FNR)")
            ax_r.plot(tau_grid, fp_risk_curve, "b:", lw=1.6, alpha=0.85, label="Overkill Penalty (C_FP · pi_0 · FPR)")
            ax_r.axvline(ref_f1_tau, color="orange", linestyle="--", lw=1.8, label=f"Oracle Geometric F1 (tau={ref_f1_tau:.2f})")
            ax_r.axvline(tau_bayes_opt, color="green", linestyle="-", lw=2.2, label=f"Bayes Optimal (tau*={tau_bayes_opt:.2f})")
            ax_r.set_title(f"{category.upper()} ({model_choice.split()[0]}) — Real Empirical Loss Curve", pad=10, weight="bold")
            ax_r.set_xlabel("Operating Threshold (tau)", labelpad=6)
            ax_r.set_ylabel("Expected Factory Loss / Part", labelpad=6)
            ax_r.grid(True, linestyle="--", alpha=0.4)
            ax_r.legend(loc="best", fontsize=8.3)
            fig_risk.tight_layout()
            st.pyplot(fig_risk, width="stretch")
            plt.close(fig_risk)

        st.markdown("### Real Confusion Matrix Comparison (MVTec Test Split)")
        pred_f1 = (y_score_real >= ref_f1_tau).astype(int)
        tn_f1, fp_f1, fn_f1, tp_f1 = confusion_matrix(y_true_real, pred_f1, labels=[0, 1]).ravel()
        tn_by, fp_by, fn_by, tp_by = bayes_details["tn"], bayes_details["fp"], bayes_details["fn"], bayes_details["tp"]

        cm_col1, cm_col2 = st.columns(2)
        with cm_col1:
            st.markdown(f"**Oracle Geometric F1 (`tau = {ref_f1_tau:.3f}`)**")
            df_cm_f1 = pd.DataFrame(
                [[tn_f1, fp_f1], [fn_f1, tp_f1]],
                index=["Actual Conforming", "Actual Defective"],
                columns=["Pred Conforming", "Pred Defective"],
            )
            st.table(df_cm_f1)
            st.caption(f"FPR = {fp_f1 / max(1, n_nom_real):.1%} | FNR (Escapes) = {fn_f1 / max(1, n_anom_real):.1%}")

        with cm_col2:
            st.markdown(f"**Bayesian Cost-Optimal (`tau* = {tau_bayes_opt:.3f}`)**")
            df_cm_b = pd.DataFrame(
                [[tn_by, fp_by], [fn_by, tp_by]],
                index=["Actual Conforming", "Actual Defective"],
                columns=["Pred Conforming", "Pred Defective"],
            )
            st.table(df_cm_b)
            st.caption(f"FPR = {fp_by / max(1, n_nom_real):.1%} | FNR (Escapes) = {fn_by / max(1, n_anom_real):.1%}")


# =============================================================================
# TAB 4: Benchmark & Ablation Analytics
# =============================================================================
with tab_analytics:
    st.subheader("📊 Comparative Benchmark Analytics: ResNet-50 vs. Swin-T")

    if df_bench is None:
        st.warning("`deliverables/benchmarks/benchmark_summary.csv` not found. Run the notebook benchmark to generate metrics.")
    else:
        st.markdown("Metrics exported directly from full-dataset Kaggle GPU runs (`Tesla T4`, 10% sequential greedy coreset per category):")
        format_dict = {}
        for col in df_bench.columns:
            if "AUC" in col:
                format_dict[col] = "{:.2f}%"
            elif "F1" in col:
                format_dict[col] = "{:.3f}"
            elif "Tau" in col:
                format_dict[col] = "{:.4f}"
            elif "Fit" in col:
                format_dict[col] = "{:.2f} s"
            elif "Latency" in col:
                format_dict[col] = "{:.1f} ms"
            elif "Patches" in col:
                format_dict[col] = "{:,}"

        st.dataframe(df_bench.style.format(format_dict), width="stretch")

        fig_bar, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.4))
        cats = df_bench["Category"].unique()
        x = np.arange(len(cats))
        bar_w = 0.35

        df_cnn = df_bench[df_bench["Model"].str.contains("ResNet")].set_index("Category").loc[cats]
        df_swin = df_bench[df_bench["Model"].str.contains("Swin")].set_index("Category").loc[cats]

        for ax, col_name, title_txt, floor in (
            (ax1, "Image ROC-AUC (%)", "Image Detection ROC-AUC", 80.0),
            (ax2, "Pixel ROC-AUC (%)", "Pixel Localization ROC-AUC", 80.0),
            (ax3, "PRO AUC (%)", "Per-Region Overlap (PRO AUC)", 70.0),
        ):
            if col_name not in df_bench.columns:
                ax.axis("off")
                continue
            r1 = ax.bar(x - bar_w / 2, df_cnn[col_name], bar_w, label="ResNet-50 (CNN)", color="#2b5c8f")
            r2 = ax.bar(x + bar_w / 2, df_swin[col_name], bar_w, label="Swin-T (Transformer)", color="#d95f02")
            y_low = max(0.0, min(floor, float(df_bench[col_name].min()) - 4.0))
            ax.set_ylabel(col_name)
            ax.set_title(title_txt, pad=10, weight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels([c.upper() for c in cats])
            ax.set_ylim(y_low, 102.5)
            ax.bar_label(r1, padding=2, fmt="%.1f%%", fontsize=8)
            ax.bar_label(r2, padding=2, fmt="%.1f%%", fontsize=8)
            ax.legend(loc="lower right", fontsize=8)

        fig_bar.tight_layout()
        st.pyplot(fig_bar, width="stretch")
        plt.close(fig_bar)

    st.divider()
    st.subheader("🧪 Extended Hyperparameter Ablation Study: Coreset Subsampling Ratio")
    st.markdown(
        "Sensitivity analysis over compression ratio $\\alpha \\in \\{1\\%, 5\\%, 10\\%\\}$ across "
        "**`metal_nut` (ResNet-50)** and **`tile` (Swin-T)**, isolating pure **Compute Latency (ms)** with RAM pre-loading and CUDA warm-up."
    )

    if df_ablation is not None:
        ab_fmt = {}
        for col in df_ablation.columns:
            if "AUC" in col:
                ab_fmt[col] = "{:.2f}%"
            elif "VRAM" in col:
                ab_fmt[col] = "{:.2f} MB"
            elif "Fit" in col:
                ab_fmt[col] = "{:.1f} s"
            elif "Latency" in col:
                ab_fmt[col] = "{:.1f} ms"
        st.dataframe(df_ablation.style.format(ab_fmt), width="stretch")

        lat_col = "Compute Latency (ms)" if "Compute Latency (ms)" in df_ablation.columns else "Latency (ms)"
        fig_ab, axes_ab = plt.subplots(2, 2, figsize=(15, 8.8))

        if "Category" in df_ablation.columns and "Model" in df_ablation.columns:
            groups = df_ablation.groupby(["Category", "Model"], sort=False)
        else:
            groups = [(("metal_nut", "ResNet-50 (CNN)"), df_ablation)]

        palette = [("#2b5c8f", "o", "-"), ("#d95f02", "D", "--")]
        for idx, ((g_cat, g_mod), sub) in enumerate(groups):
            col, mkr, ls = palette[idx % len(palette)]
            lbl = f"{g_cat} ({str(g_mod).split()[0]})"
            axes_ab[0, 0].plot(sub["Coreset Ratio"], sub["Image ROC-AUC"], color=col, marker=mkr, ls=ls, lw=2, ms=7, label=f"{lbl} Image")
            axes_ab[0, 0].plot(sub["Coreset Ratio"], sub["Pixel ROC-AUC"], color=col, marker="s", ls=":", lw=1.8, ms=6, alpha=0.8, label=f"{lbl} Pixel")
            if "PRO AUC" in sub.columns:
                axes_ab[0, 1].plot(sub["Coreset Ratio"], sub["PRO AUC"], color=col, marker=mkr, ls=ls, lw=2.2, ms=7, label=lbl)
            axes_ab[1, 0].plot(sub["Coreset Ratio"], sub[lat_col], color=col, marker=mkr, ls=ls, lw=2, ms=7, label=lbl)
            axes_ab[1, 1].plot(sub["Coreset Ratio"], sub["VRAM (MB)"], color=col, marker=mkr, ls=ls, lw=2, ms=7, label=lbl)

        axes_ab[0, 0].set_title("Detection & Pixel ROC-AUC vs. Ratio", pad=10, weight="bold")
        axes_ab[0, 0].set_ylabel("ROC-AUC (%)")
        axes_ab[0, 0].set_ylim(max(0.0, float(df_ablation[["Image ROC-AUC", "Pixel ROC-AUC"]].min().min()) - 1.5), 100.8)
        axes_ab[0, 0].legend(loc="lower right", fontsize=8, ncol=2)

        if "PRO AUC" in df_ablation.columns:
            axes_ab[0, 1].set_title("Per-Region Overlap (PRO AUC) vs. Ratio", pad=10, weight="bold")
            axes_ab[0, 1].set_ylabel("PRO AUC (%)")
            axes_ab[0, 1].set_ylim(max(0.0, float(df_ablation["PRO AUC"].min()) - 3.0), min(100.5, float(df_ablation["PRO AUC"].max()) + 3.0))
            axes_ab[0, 1].legend(loc="lower right", fontsize=8.5)
        else:
            axes_ab[0, 1].axis("off")

        axes_ab[1, 0].set_title("Pure GPU Compute Latency vs. Ratio", pad=10, weight="bold")
        axes_ab[1, 0].set_ylabel("Compute Latency (ms/sample)")
        axes_ab[1, 0].set_ylim(0, float(df_ablation[lat_col].max()) * 1.25)
        axes_ab[1, 0].legend(loc="upper left", fontsize=8.5)

        axes_ab[1, 1].set_title("Memory Bank Footprint vs. Ratio", pad=10, weight="bold")
        axes_ab[1, 1].set_ylabel("VRAM Footprint (MB)")
        axes_ab[1, 1].set_ylim(0, float(df_ablation["VRAM (MB)"].max()) * 1.2)
        axes_ab[1, 1].legend(loc="upper left", fontsize=8.5)

        for ax in axes_ab.flat:
            ax.set_xlabel("Coreset Subsampling Ratio")
            ax.grid(True, linestyle="--", alpha=0.4)

        fig_ab.suptitle("Hyperparameter Sensitivity: Coreset Subsampling Ratio Trade-offs", y=0.99, fontsize=13, weight="bold")
        fig_ab.tight_layout(rect=[0, 0, 1, 0.96])
        st.pyplot(fig_ab, width="stretch")
        plt.close(fig_ab)
    else:
        st.info("`deliverables/benchmarks/ablation_summary.csv` not found.")
