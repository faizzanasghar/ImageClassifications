import os
import time
from PIL import Image
import numpy as np
import pandas as pd
import torch
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt

from models import (
    load_model,
    predict_image,
    CIFAR10_CLASSES,
    CIFAR10_CLASS_EMOJIS,
    CIFAR10_MEAN,
    CIFAR10_STD
)

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="CIFAR-10 Image Classifier | ResNet-20 vs Plain-20",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-Contrast CSS Styling (Ensures ZERO color mismatch and smooth UI)
CUSTOM_CSS = """
<style>
    /* Google Web Fonts import */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Outfit:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main Container Background */
    .stApp {
        background: linear-gradient(135deg, #0b0f19 0%, #111827 50%, #0f172a 100%);
        color: #f8fafc;
    }

    /* Header Banner Styling */
    .main-header {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.15) 0%, rgba(139, 92, 246, 0.15) 100%);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 28px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
    }
    
    .main-title {
        font-family: 'Outfit', sans-serif;
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #818cf8 0%, #c084fc 50%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }
    
    .subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-bottom: 0px;
    }

    /* Card Containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: rgba(30, 41, 59, 0.7) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 16px !important;
        padding: 20px !important;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25) !important;
        backdrop-filter: blur(10px) !important;
        transition: all 0.3s ease-in-out !important;
        color: #e2e8f0 !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: rgba(99, 102, 241, 0.4) !important;
        box-shadow: 0 12px 35px rgba(99, 102, 241, 0.2) !important;
    }

    /* Prediction Result Badges */
    .pred-badge-resnet {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: #ffffff;
        padding: 12px 20px;
        border-radius: 12px;
        font-size: 1.2rem;
        font-weight: 700;
        text-align: center;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3);
        margin-bottom: 15px;
    }

    .pred-badge-plain {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        color: #ffffff;
        padding: 12px 20px;
        border-radius: 12px;
        font-size: 1.2rem;
        font-weight: 700;
        text-align: center;
        box-shadow: 0 4px 15px rgba(245, 158, 11, 0.3);
        margin-bottom: 15px;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    
    /* Button Styling */
    div.stButton > button {
        background: linear-gradient(135deg, #1e293b 0%, #334155 100%) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 12px !important;
        padding: 8px 10px !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
        width: 100% !important;
    }
    div.stButton > button:hover {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
        color: #ffffff !important;
        border-color: #818cf8 !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45) !important;
        transform: translateY(-2px) !important;
    }
    div.stButton > button p, div.stButton > button span {
        color: #ffffff !important;
        white-space: nowrap !important;
    }

    /* Ensure Streamlit Text Visibility & High Contrast */
    .stMarkdown, p, span, label, h1, h2, h3, h4, h5, h6 {
        color: #f8fafc !important;
    }
    
    .stSelectbox label, .stRadio label, .stFileUploader label {
        color: #cbd5e1 !important;
        font-weight: 600;
    }
    
    /* Smooth Tab Navigation */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        background-color: rgba(30, 41, 59, 0.5);
        border-radius: 10px 10px 0px 0px;
        color: #94a3b8 !important;
        font-weight: 600;
        padding: 0px 20px;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3);
    }
    
    /* Stat Metric Boxes */
    .metric-box {
        background-color: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 14px;
        text-align: center;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Load Models with Caching for High Performance
@st.cache_resource
def load_all_models():
    import importlib
    import models
    importlib.reload(models)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    resnet20_path = "best_resnet20.pt" if os.path.exists("best_resnet20.pt") else "resnet20_cifar10.pth"
    plain20_path = "plain20_cifar10.pth"
    
    resnet20_model = models.load_model("resnet20", checkpoint_path=resnet20_path, device=device)
    plain20_model = models.load_model("plain20", checkpoint_path=plain20_path, device=device)
    
    return resnet20_model, plain20_model, device

# Header Section
st.markdown("""
<div class="main-header">
    <div class="main-title">CIFAR-10 Image Classification</div>
    <div class="subtitle">Deep Residual Learning (He et al., 2015) — ResNet-20 vs. Plain-20 Empirical Showcase</div>
</div>
""", unsafe_allow_html=True)

# Load Models
try:
    resnet20_model, plain20_model, device = load_all_models()
    models_loaded = True
except Exception as e:
    st.error(f"Error loading models: {e}")
    models_loaded = False

# Sidebar Setup
with st.sidebar:
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 12px; padding: 14px; background: linear-gradient(135deg, rgba(30, 41, 59, 0.8) 0%, rgba(15, 23, 42, 0.9) 100%); border: 1px solid rgba(129, 140, 248, 0.3); border-radius: 14px; margin-bottom: 20px; box-shadow: 0 4px 20px rgba(0,0,0,0.3);">
        <div style="font-size: 2.2rem; line-height: 1;">🔬</div>
        <div>
            <div style="font-family: 'Outfit', sans-serif; font-weight: 700; font-size: 1.15rem; background: linear-gradient(90deg, #818cf8, #38bdf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">Deep Learning Lab</div>
            <div style="font-size: 0.78rem; color: #94a3b8; font-weight: 500;">Vision Model Benchmarks</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("### ⚙️ Controls & Specs")
    
    inference_mode = st.radio(
        "Select Model Mode:",
        ["⚡ Side-by-Side Comparison", "🟢 ResNet-20 Only", "🟠 Plain-20 Only"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### 📐 Model Architecture Specs")
    st.info(
        "**Paper:** *Deep Residual Learning for Image Recognition* (He et al., 2015)\n\n"
        "**Dataset:** CIFAR-10 (10 Classes, 32x32 RGB)\n\n"
        "**Depth:** 20 Weighted Layers ($6n+2, n=3$)\n\n"
        "**Parameters:** ~269,722 per model\n\n"
        "**ResNet Shortcut:** Option-A (Zero-padded identity)"
    )
    
    st.markdown("---")
    st.caption(f"Hardware Accelerator: **{device.upper()}**")


# App Tabs
tab1, tab2, tab3 = st.tabs(["🔬 Model Inference & Comparison", "🧠 Intermediate Activation Maps", "📊 Paper & Benchmark Insights"])

with tab1:
    col_input, col_output = st.columns([1, 1.4], gap="large")
    
    selected_image = None
    input_source_type = None
    
    with col_input:
        with st.container(border=True):
            st.markdown("### 📸 Choose or Upload Image")
            
            upload_type = st.radio("Input Source:", ["📁 Upload Custom Image", "🖼️ Choose Sample CIFAR-10 Image"], horizontal=True)
            
            if upload_type == "📁 Upload Custom Image":
                uploaded_file = st.file_uploader("Upload an image (JPG, PNG, WEBP):", type=["jpg", "jpeg", "png", "webp"])
                if uploaded_file is not None:
                    try:
                        selected_image = Image.open(uploaded_file).convert("RGB")
                        input_source_type = "uploaded"
                    except Exception as ex:
                        st.error(f"Invalid image file: {ex}")
            else:
                st.markdown("#### Click a sample image:")
                samples_dir = "samples"
                sample_files = sorted([f for f in os.listdir(samples_dir) if f.endswith(".png")]) if os.path.exists(samples_dir) else []
                
                if sample_files:
                    # Row 1 (first 5 samples)
                    row1_cols = st.columns(5)
                    for idx, sample_name in enumerate(sample_files[:5]):
                        cls_name = os.path.splitext(sample_name)[0]
                        emoji = CIFAR10_CLASS_EMOJIS.get(cls_name, "📷")
                        img_path = os.path.join(samples_dir, sample_name)
                        with row1_cols[idx]:
                            if st.button(f"{emoji} {cls_name.capitalize()}", key=f"btn_{cls_name}"):
                                st.session_state["selected_sample"] = img_path
                    
                    # Row 2 (next 5 samples)
                    if len(sample_files) > 5:
                        row2_cols = st.columns(5)
                        for idx, sample_name in enumerate(sample_files[5:]):
                            cls_name = os.path.splitext(sample_name)[0]
                            emoji = CIFAR10_CLASS_EMOJIS.get(cls_name, "📷")
                            img_path = os.path.join(samples_dir, sample_name)
                            with row2_cols[idx]:
                                if st.button(f"{emoji} {cls_name.capitalize()}", key=f"btn_{cls_name}"):
                                    st.session_state["selected_sample"] = img_path
                    
                    if "selected_sample" in st.session_state and os.path.exists(st.session_state["selected_sample"]):
                        selected_image = Image.open(st.session_state["selected_sample"]).convert("RGB")
                        input_source_type = "sample"
                else:
                    st.warning("No sample images found. Please run sample generator script.")
                    
            if selected_image is not None:
                st.markdown("---")
                st.markdown("#### Input Image Preview:")
                st.image(selected_image, width=220, caption="Input Image (Resized to 32x32 for Model Inference)")

    with col_output:
        if selected_image is not None and models_loaded:
            # Perform Predictions
            res_results = predict_image(resnet20_model, selected_image, device=device)
            plain_results = predict_image(plain20_model, selected_image, device=device)
            
            with st.container(border=True):
                st.markdown("### 🚀 Inference Results")
                
                if inference_mode == "⚡ Side-by-Side Comparison":
                    c1, c2 = st.columns(2)
                    
                    with c1:
                        st.markdown("#### 🟢 ResNet-20 Prediction")
                        res_emoji = CIFAR10_CLASS_EMOJIS.get(res_results['top_class'], '')
                        st.markdown(f'<div class="pred-badge-resnet">{res_emoji} {res_results["top_class"].upper()} ({res_results["top_confidence"]*100:.1f}%)</div>', unsafe_allow_html=True)
                        
                    with c2:
                        st.markdown("#### 🟠 Plain-20 Prediction")
                        plain_emoji = CIFAR10_CLASS_EMOJIS.get(plain_results['top_class'], '')
                        st.markdown(f'<div class="pred-badge-plain">{plain_emoji} {plain_results["top_class"].upper()} ({plain_results["top_confidence"]*100:.1f}%)</div>', unsafe_allow_html=True)
                    
                    # Check Agreement
                    if res_results['top_class'] == plain_results['top_class']:
                        st.success(f"🤝 **Both models agree:** Classified as **{res_results['top_class'].upper()}**")
                    else:
                        st.warning(f"⚠️ **Model Disagreement:** ResNet-20 predicts **{res_results['top_class'].upper()}** while Plain-20 predicts **{plain_results['top_class'].upper()}**.")
                    
                    st.markdown("---")
                    st.markdown("#### 📊 Confidence Score Comparison Across All 10 Classes")
                    
                    # Create Plotly Comparison Bar Chart
                    df_comp = pd.DataFrame({
                        "Class": [c.capitalize() for c in CIFAR10_CLASSES],
                        "ResNet-20 Probability (%)": [res_results['class_probs'][c] * 100 for c in CIFAR10_CLASSES],
                        "Plain-20 Probability (%)": [plain_results['class_probs'][c] * 100 for c in CIFAR10_CLASSES]
                    })
                    
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        y=df_comp["Class"],
                        x=df_comp["ResNet-20 Probability (%)"],
                        name="ResNet-20",
                        orientation='h',
                        marker=dict(color='#10b981')
                    ))
                    fig.add_trace(go.Bar(
                        y=df_comp["Class"],
                        x=df_comp["Plain-20 Probability (%)"],
                        name="Plain-20",
                        orientation='h',
                        marker=dict(color='#f59e0b')
                    ))
                    fig.update_layout(
                        barmode='group',
                        height=420,
                        margin=dict(l=20, r=20, t=30, b=20),
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(15, 23, 42, 0.5)',
                        font=dict(color='#f8fafc'),
                        xaxis=dict(title="Probability (%)", range=[0, 100], gridcolor='rgba(255,255,255,0.1)'),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                    )
                    st.plotly_chart(fig, width="stretch")
                    
                elif inference_mode == "🟢 ResNet-20 Only":
                    res_emoji = CIFAR10_CLASS_EMOJIS.get(res_results['top_class'], '')
                    st.markdown(f'<div class="pred-badge-resnet">{res_emoji} Predicted: {res_results["top_class"].upper()} ({res_results["top_confidence"]*100:.2f}%)</div>', unsafe_allow_html=True)
                    
                    df_res = pd.DataFrame({
                        "Class": [c.capitalize() for c in CIFAR10_CLASSES],
                        "Confidence (%)": [res_results['class_probs'][c] * 100 for c in CIFAR10_CLASSES]
                    }).sort_values(by="Confidence (%)", ascending=True)
                    
                    fig = px.bar(df_res, x="Confidence (%)", y="Class", orientation='h', text_auto='.1f',
                                 color="Confidence (%)", color_continuous_scale="Viridis")
                    fig.update_layout(height=400, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15, 23, 42, 0.5)', font=dict(color='#f8fafc'))
                    st.plotly_chart(fig, width="stretch")
                    
                else: # Plain-20 Only
                    plain_emoji = CIFAR10_CLASS_EMOJIS.get(plain_results['top_class'], '')
                    st.markdown(f'<div class="pred-badge-plain">{plain_emoji} Predicted: {plain_results["top_class"].upper()} ({plain_results["top_confidence"]*100:.2f}%)</div>', unsafe_allow_html=True)
                    
                    df_plain = pd.DataFrame({
                        "Class": [c.capitalize() for c in CIFAR10_CLASSES],
                        "Confidence (%)": [plain_results['class_probs'][c] * 100 for c in CIFAR10_CLASSES]
                    }).sort_values(by="Confidence (%)", ascending=True)
                    
                    fig = px.bar(df_plain, x="Confidence (%)", y="Class", orientation='h', text_auto='.1f',
                                 color="Confidence (%)", color_continuous_scale="Cividis")
                    fig.update_layout(height=400, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15, 23, 42, 0.5)', font=dict(color='#f8fafc'))
                    st.plotly_chart(fig, width="stretch")
        else:
            st.info("👈 Please upload an image or select a sample image from the left panel to run predictions.")

with tab2:
    with st.container(border=True):
        st.markdown("### 🧠 Intermediate Layer Activation Visualizer")
        st.markdown(
            "Inspect how feature representation evolves through the Stem convolution, Stage 1 (32x32), Stage 2 (16x16), and Stage 3 (8x8) layers. "
            "Notice how residual connections allow high-frequency visual details and gradients to pass through without vanishing."
        )
        
        if selected_image is not None and models_loaded:
            vis_model_choice = st.radio("Select Model to Inspect:", ["ResNet-20", "Plain-20"], horizontal=True)
            target_res = res_results if vis_model_choice == "ResNet-20" else plain_results
            
            feature_maps = target_res["feature_maps"]
            
            for stage_name, fmap in feature_maps.items():
                st.markdown(f"#### Layer: `{stage_name}`")
                # fmap is 1 x C x H x W
                num_channels = fmap.shape[1]
                num_show = min(8, num_channels)
                
                cols = st.columns(num_show)
                for i in range(num_show):
                    ch_map = fmap[0, i].detach().cpu().numpy()
                    # Normalize for display
                    ch_map_norm = (ch_map - ch_map.min()) / (ch_map.max() - ch_map.min() + 1e-8)
                    
                    with cols[i]:
                        st.image(ch_map_norm, width=80, caption=f"Ch {i+1}")
                st.markdown("---")
        else:
            st.info("👈 Please upload an image or choose a sample in Tab 1 first to visualize feature maps.")

with tab3:
    with st.container(border=True):
        st.markdown("### 📄 Paper Reproduction & Architectural Analysis")
        
        c_arch1, c_arch2 = st.columns(2)
        
        with c_arch1:
            st.markdown("#### 📖 Deep Residual Learning (He et al., 2015)")
            st.markdown(
                "- **The Degradation Problem:** As network depth increases, accuracy saturates and then degrades rapidly. "
                "Counter-intuitively, this is NOT caused by overfitting (training error also increases).\n"
                "- **Residual Solution:** Instead of fitting $H(x)$, residual blocks fit $F(x) = H(x) - x$, making the layer learn residual mapping $F(x) + x$.\n"
                "- **Fair Comparison:** Plain-20 and ResNet-20 have **identical parameter counts (~0.27M)** and identical FLOPs, isolating the exact impact of residual shortcuts."
            )
            
        with c_arch2:
            st.markdown("#### ⚙️ Architecture Specs (CIFAR-10)")
            specs_df = pd.DataFrame({
                "Layer Stage": ["Input Stem", "Stage 1", "Stage 2", "Stage 3", "Output Head"],
                "Output Resolution": ["32x32", "32x32", "16x16", "8x8", "1x1"],
                "Channels": [16, 16, 32, 64, 10],
                "Blocks": ["1 Conv 3x3", "3 Blocks", "3 Blocks (s=2)", "3 Blocks (s=2)", "Global AvgPool + FC"]
            })
            st.dataframe(specs_df, hide_index=True, width="stretch")
            
        st.markdown("---")
        st.markdown("#### 📊 Empirical Training & Test Performance")
        
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown('<div class="metric-box"><div class="metric-value">91.13%</div><div class="metric-label">ResNet-20 Test Acc</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown('<div class="metric-box"><div class="metric-value">~90.2%</div><div class="metric-label">Plain-20 Test Acc</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown('<div class="metric-box"><div class="metric-value">269,722</div><div class="metric-label">Total Parameters</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown('<div class="metric-box"><div class="metric-value">20 Layers</div><div class="metric-label">Network Depth (6n+2)</div></div>', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.caption("CIFAR-10 Deep Residual Learning (He et al., 2015) Reproduction | PyTorch & Streamlit")
