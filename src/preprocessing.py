import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

def load_and_preprocess_data(data_dir, img_size=(64, 64)):
    """Loads images, resizes, converts to grayscale, and normalizes."""
    X = []
    y = []
    classes = ['Cat', 'Dog']
    
    print(f"Loading data from {data_dir}...")
    for label, category in enumerate(classes):
        path = os.path.join(data_dir, category)
        if not os.path.exists(path):
            print(f"Warning: Path {path} does not exist.")
            continue
            
        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)
                # Load image in grayscale
                img_array = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img_array is not None:
                    # Resize
                    img_resized = cv2.resize(img_array, img_size)
                    # Normalize pixel values
                    img_normalized = img_resized / 255.0
                    
                    X.append(img_normalized)
                    y.append(label)
            except Exception as e:
                print(f"Error loading {img_name}: {e}")
                pass
                
    X = np.array(X)
    y = np.array(y)
    
    if len(X) == 0:
        return X, X, y
        
    # Flatten images to 1D arrays for SVM
    X_flatten = X.reshape(len(X), -1)
    print(f"Loaded {len(X)} images.")
    return X, X_flatten, y

def get_train_test_split(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
