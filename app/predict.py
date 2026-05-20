import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

# Model configuration
MODEL_PATH = 'model/skin_cancer_model.h5'
IMG_SIZE = (224, 224)

# Cache the model so we don't load it for every prediction
@tf.keras.utils.register_keras_serializable()
def load_trained_model():
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def preprocess_image(image):
    """Preprocesses the PIL Image to match model requirements."""
    # Convert PIL image to RGB if it isn't
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    # Resize image
    image = image.resize(IMG_SIZE)
    
    # Convert to array and normalize (0-1)
    img_array = np.array(image) / 255.0
    
    # Expand dimensions to match batch format (1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

def predict_lesion(model, image):
    """Makes a prediction and returns the label and confidence."""
    processed_img = preprocess_image(image)
    
    # Model returns probability of being Malignant (since it's sigmoid, 0=Benign, 1=Malignant)
    prediction_prob = model.predict(processed_img)[0][0]
    
    is_malignant = prediction_prob > 0.5
    
    label = "Malignant" if is_malignant else "Benign"
    confidence = prediction_prob if is_malignant else (1 - prediction_prob)
    
    return label, confidence, prediction_prob

def generate_grad_cam(model, image, layer_name=None):
    """
    Generates a Grad-CAM heatmap to provide Explainable AI (XAI).
    Note: For the mock model, this might not produce meaningful results, 
    but it will demonstrate the functionality.
    """
    try:
        processed_img = preprocess_image(image)
        
        # If layer name is not provided, find the last Conv2D layer
        if layer_name is None:
            for layer in reversed(model.layers):
                if isinstance(layer, tf.keras.layers.Conv2D):
                    layer_name = layer.name
                    break
        
        if layer_name is None:
            return None # No conv layer found
            
        grad_model = tf.keras.models.Model(
            [model.inputs], [model.get_layer(layer_name).output, model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(processed_img)
            loss = predictions[:, 0]

        output = conv_outputs[0]
        grads = tape.gradient(loss, conv_outputs)[0]

        weights = tf.reduce_mean(grads, axis=(0, 1))
        cam = np.ones(output.shape[0:2], dtype=np.float32)

        for i, w in enumerate(weights):
            cam += w * output[:, :, i]

        cam = cv2.resize(cam.numpy(), IMG_SIZE)
        cam = np.maximum(cam, 0)
        heatmap = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        # Apply colormap
        heatmap_cv = np.uint8(255 * heatmap)
        jet_heatmap = cv2.applyColorMap(heatmap_cv, cv2.COLORMAP_JET)
        
        # Superimpose
        original_img = np.array(image.resize(IMG_SIZE).convert("RGB"))
        superimposed_img = cv2.addWeighted(original_img, 0.6, jet_heatmap, 0.4, 0)
        
        return Image.fromarray(superimposed_img)
    except Exception as e:
        print(f"Error generating Grad-CAM: {e}")
        return None
