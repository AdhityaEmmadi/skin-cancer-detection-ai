import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, BatchNormalization, Dropout
import numpy as np

def create_mock_model(save_path='model/skin_cancer_model.h5'):
    """
    Creates a small, untrained CNN model to simulate a real trained model.
    This allows the Streamlit app to run immediately without needing the full dataset.
    """
    print("Generating mock CNN model...")
    
    # We must match the input shape expected by the app (224, 224, 3)
    model = Sequential([
        Conv2D(8, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid') # Binary output for Benign/Malignant
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    # Optional: We could do a dummy train step to initialize weights, but compiling is enough
    # Create the directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    model.save(save_path)
    print(f"Mock model saved successfully to {save_path}!")
    print("You can now run the Streamlit app to test the UI.")

if __name__ == '__main__':
    # Since this is likely run from the project root, save to model/
    save_path = os.path.join(os.path.dirname(__file__), 'skin_cancer_model.h5')
    create_mock_model(save_path)
