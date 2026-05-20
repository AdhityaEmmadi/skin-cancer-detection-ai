import streamlit as st
import time
from PIL import Image
import base64
import sys
import os

# Ensure the parent directory is in the path to import predict
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from predict import load_trained_model, predict_lesion, generate_grad_cam

# --- Page Configuration ---
st.set_page_config(
    page_title="Skin Cancer Detection AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Load Custom CSS ---
def local_css(file_name):
    try:
        with open(file_name) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
    except FileNotFoundError:
        pass # Silent fail if CSS not found

# Try loading from relative path depending on where it's run
if os.path.exists("static/style.css"):
    local_css("static/style.css")
elif os.path.exists("../static/style.css"):
    local_css("../static/style.css")

# --- Initialize Session State ---
if 'history' not in st.session_state:
    st.session_state.history = []

@st.cache_resource
def get_model():
    return load_trained_model()

model = get_model()

# --- Sidebar ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3003/3003290.png", width=80)
    st.title("DermaVision AI")
    st.markdown("Advanced Skin Lesion Analysis")
    st.divider()
    
    page = st.radio("Navigation", ["Diagnosis", "Analytics & Model", "History"])
    
    st.divider()
    st.markdown("""
    ### ℹ️ About
    This tool uses a Convolutional Neural Network trained on the HAM10000 dataset to predict skin cancer.
    """)

# --- Helper Functions ---
def display_prediction_results(label, confidence, prob):
    """Helper to display styled prediction results."""
    label_class = "label-malignant" if label == "Malignant" else "label-benign"
    color = "var(--danger)" if label == "Malignant" else "var(--success)"
    
    st.markdown(f"""
    <div class="prediction-card">
        <h3 style="color: var(--text-light);">Diagnosis Result</h3>
        <p class="{label_class}">{label}</p>
        <p style="font-size: 18px; color: var(--text-muted);">Confidence Score: {confidence*100:.2f}%</p>
        <div class="confidence-bar-container">
            <div class="confidence-bar" style="width: {confidence*100}%; background-color: {color};"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# --- Main App Logic ---
if page == "Diagnosis":
    st.title("🩺 AI-Powered Skin Cancer Detection")
    st.markdown("Upload a close-up image of a skin lesion for an AI-assisted analysis.")
    
    st.warning("⚠️ **Medical Disclaimer:** This AI tool is for educational purposes only and not a replacement for professional medical diagnosis. Always consult a dermatologist.")
    
    if model is None:
        st.error("Model not found! Please run `python model/generate_mock_model.py` to generate the mock model first.")
        st.stop()
        
    uploaded_files = st.file_uploader("Drag and drop skin lesion images here", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    
    if uploaded_files:
        st.markdown("### Analysis Results")
        
        # Use tabs if multiple images are uploaded
        if len(uploaded_files) > 1:
            tabs = st.tabs([f"Image {i+1}" for i in range(len(uploaded_files))])
            for i, (tab, file) in enumerate(zip(tabs, uploaded_files)):
                with tab:
                    col1, col2 = st.columns(2)
                    image = Image.open(file)
                    
                    with col1:
                        st.image(image, caption=f"Uploaded Image ({file.name})", use_column_width=True)
                    
                    with col2:
                        with st.spinner('AI is analyzing the image...'):
                            # Add a small artificial delay for dramatic effect
                            time.sleep(1)
                            label, confidence, prob = predict_lesion(model, image)
                            display_prediction_results(label, confidence, prob)
                            
                            # XAI Heatmap
                            heatmap = generate_grad_cam(model, image)
                            if heatmap:
                                st.markdown("#### Explainable AI (Grad-CAM)")
                                st.image(heatmap, caption="Attention Heatmap", use_column_width=True)
                                
                            # Save to history
                            if {"file": file.name, "label": label, "conf": confidence} not in st.session_state.history:
                                st.session_state.history.append({
                                    "file": file.name,
                                    "label": label,
                                    "conf": confidence,
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S")
                                })
        else:
            # Single image upload logic
            col1, col2 = st.columns(2)
            file = uploaded_files[0]
            image = Image.open(file)
            
            with col1:
                st.image(image, caption="Uploaded Image", use_column_width=True)
                
                # Generate Report Button
                st.download_button(
                    label="📄 Download Diagnostic Report",
                    data=f"DermaVision AI Diagnostic Report\n\nDate: {time.strftime('%Y-%m-%d %H:%M:%S')}\nFile: {file.name}\nDiagnosis: {predict_lesion(model, image)[0]}\nConfidence: {predict_lesion(model, image)[1]*100:.2f}%\n\nDisclaimer: This is not a professional medical diagnosis.",
                    file_name="diagnosis_report.txt",
                    mime="text/plain"
                )
            
            with col2:
                with st.spinner('Analyzing cellular structures...'):
                    time.sleep(1.5)
                    label, confidence, prob = predict_lesion(model, image)
                    display_prediction_results(label, confidence, prob)
                    
                    st.divider()
                    st.markdown("#### AI Attention Heatmap")
                    heatmap = generate_grad_cam(model, image)
                    if heatmap:
                        st.image(heatmap, caption="Highlighting regions of interest", use_column_width=True)
                        st.caption("Red regions indicate areas the AI focused on most.")
                    
                    # Save to history
                    if {"file": file.name, "label": label, "conf": confidence} not in [h.get("file") for h in st.session_state.history]:
                        st.session_state.history.append({
                            "file": file.name,
                            "label": label,
                            "conf": confidence,
                            "time": time.strftime("%Y-%m-%d %H:%M:%S")
                        })

elif page == "Analytics & Model":
    st.title("📊 Model Performance & Analytics")
    st.markdown("Deep Learning Architecture (CNN on HAM10000 Dataset)")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Model Architecture", "Custom CNN / MobileNetV2")
    col2.metric("Target Accuracy", "85% - 92%")
    col3.metric("Supported Classes", "Benign, Malignant")
    
    st.divider()
    
    # Fake charts to simulate real model analytics (since we don't have the real training history during inference)
    st.subheader("Training Metrics (Simulated)")
    
    import pandas as pd
    import numpy as np
    
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        st.markdown("**Accuracy over Epochs**")
        epochs = np.arange(1, 21)
        train_acc = 0.5 + 0.4 * (1 - np.exp(-epochs/5)) + np.random.normal(0, 0.02, 20)
        val_acc = 0.5 + 0.35 * (1 - np.exp(-epochs/5)) + np.random.normal(0, 0.03, 20)
        df_acc = pd.DataFrame({'Train Accuracy': train_acc, 'Validation Accuracy': val_acc}, index=epochs)
        st.line_chart(df_acc)
        
    with chart_col2:
        st.markdown("**Loss over Epochs**")
        train_loss = 0.7 * np.exp(-epochs/5) + np.random.normal(0, 0.02, 20)
        val_loss = 0.7 * np.exp(-epochs/6) + np.random.normal(0, 0.03, 20)
        df_loss = pd.DataFrame({'Train Loss': train_loss, 'Validation Loss': val_loss}, index=epochs)
        st.line_chart(df_loss)
        
    st.markdown("""
    ### About the HAM10000 Dataset
    The HAM10000 ("Human Against Machine with 10000 training images") dataset is a large collection of multi-source dermatoscopic images of common pigmented skin lesions.
    """)

elif page == "History":
    st.title("🕒 Diagnosis History")
    
    if not st.session_state.history:
        st.info("No predictions made yet. Go to the Diagnosis tab to get started.")
    else:
        st.markdown("Past predictions made during this session:")
        for item in reversed(st.session_state.history):
            color = "var(--danger)" if item['label'] == "Malignant" else "var(--success)"
            st.markdown(f"""
            <div class="history-item" style="border-left: 4px solid {color};">
                <div>
                    <strong>File:</strong> {item['file']}<br>
                    <small style="color: var(--text-muted);">{item['time']}</small>
                </div>
                <div style="text-align: right;">
                    <span style="color: {color}; font-weight: bold; font-size: 1.1em;">{item['label']}</span><br>
                    <small>Confidence: {item['conf']*100:.1f}%</small>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        if st.button("Clear History"):
            st.session_state.history = []
            st.experimental_rerun()
