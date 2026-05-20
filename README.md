# Skin Cancer Detection Using Image Analysis

A complete AI-powered web application that predicts whether a skin lesion image is **Benign** or **Malignant** using a Convolutional Neural Network (CNN) trained on the HAM10000 dataset.

## Features
- **Modern Medical Dashboard UI**: Built with Streamlit, featuring a dark/light responsive design.
- **Deep Learning Model**: Uses a CNN architecture (and optionally MobileNetV2 transfer learning) to achieve high accuracy.
- **Explainable AI (XAI)**: Generates Grad-CAM heatmaps to show which regions of the image the model focused on.
- **Robust Image Processing**: Handles various image sizes and formats seamlessly.

## Folder Structure
```
/
├── app/
│   ├── app.py             # Main Streamlit web application
│   └── predict.py         # Prediction logic, image processing, Grad-CAM
├── dataset/               # Place HAM10000 images and metadata here
├── model/
│   ├── train.py           # Script to train the model from scratch
│   ├── generate_mock_model.py # Generates a dummy .h5 model for immediate testing
│   └── skin_cancer_model.h5 # Saved trained model (or mock model)
├── static/
│   └── style.css          # Custom styling for Streamlit UI
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate a Model for Testing
To quickly test the application interface without waiting for a lengthy training process, generate a mock model:
```bash
python model/generate_mock_model.py
```
*(Note: Predictions from the mock model are random and for demonstration purposes only).*

### 3. Run the Web Application
```bash
streamlit run app/app.py
```

### 4. Train a Real Model (Optional)
If you have the HAM10000 dataset:
1. Place the dataset files inside the `/dataset` folder.
2. Run the training script:
```bash
python model/train.py
```

## Deployment
This project is ready to be deployed on platforms like **Streamlit Cloud**, **Hugging Face Spaces**, or **Render**.
1. Push the code to a GitHub repository.
2. Connect the repository to your chosen platform.
3. Ensure `requirements.txt` is in the root directory.
4. Set the entry point to `app/app.py` if requested.

## Disclaimer
> **Medical Disclaimer**: This AI tool is for educational and demonstrational purposes only. It is **not** a replacement for professional medical diagnosis. Always consult a healthcare professional for medical advice.
