import cv2
import numpy as np
import joblib

def predict_image(image_bytes, model_path='models/svm_model.joblib', img_size=(64, 64)):
    try:
        # Load model and PCA
        data = joblib.load(model_path)
        model = data['model']
        pca = data['pca']
        
        # Process image bytes
        nparr = np.frombuffer(image_bytes, np.uint8)
        img_array = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        
        if img_array is None:
            return None, "Invalid image"
            
        # Resize and normalize
        img_resized = cv2.resize(img_array, img_size)
        img_normalized = img_resized / 255.0
        
        # Flatten
        X = img_normalized.reshape(1, -1)
        
        # Apply PCA if used during training
        if pca is not None:
            X = pca.transform(X)
            
        # Predict
        prediction = model.predict(X)[0]
        probabilities = model.predict_proba(X)[0]
        
        class_name = 'Dog' if prediction == 1 else 'Cat'
        confidence = probabilities[prediction]
        
        return class_name, confidence
    except Exception as e:
        return None, str(e)
