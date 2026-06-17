# Cats vs Dogs Image Classification using Support Vector Machine (SVM)

This project provides a complete Machine Learning pipeline and Streamlit dashboard for classifying images as either Cat or Dog using a Support Vector Machine (SVM).

## Features

- **End-to-End Pipeline**: Includes data loading, preprocessing, feature engineering (PCA), model training with hyperparameter tuning, and evaluation.
- **Premium UI Dashboard**: A sleek, dark-themed Streamlit application featuring glassmorphism cards and smooth interactions.
- **Live Predictions**: Upload an image and get real-time classification results along with confidence scores.
- **Scalable Architecture**: Code is structured into modular Python files under the `src/` directory for maintainability.

## Project Structure

```
cats-vs-dogs-svm/
│
├── app.py                     # Main Streamlit application
├── requirements.txt           # Dependencies
├── generate_sample_data.py    # Script to download synthetic sample images
├── data/                      # Dataset folder
│   ├── raw/                   # Raw images organized by class (Cat/Dog)
│   └── processed/             # Preprocessed data (if saved)
├── models/                    # Saved models (joblib)
├── assets/                    # UI assets
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # Data loading, resizing, grayscaling, normalization
│   ├── feature_engineering.py # PCA
│   ├── train.py               # Model training and hyperparameter tuning (GridSearchCV)
│   ├── predict.py             # Inference pipeline
│   ├── evaluate.py            # Metrics calculation (accuracy, precision, confusion matrix, etc.)
│   └── visualization.py       # Matplotlib/Seaborn plotting functions
│
└── README.md                  # Comprehensive project documentation
```

## Setup Instructions

1. **Install Dependencies**
   Make sure you have Python 3.8+ installed. Run the following command:
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate Sample Data (Optional)**
   If you don't have the Kaggle dataset downloaded, you can generate a small sample dataset to test the pipeline:
   ```bash
   python generate_sample_data.py
   ```

3. **Train the Model**
   Train the SVM model on the downloaded data. This will run a GridSearchCV to find the best hyperparameters and save the model to the `models/` directory:
   ```bash
   python src/train.py
   ```

4. **Run the Dashboard**
   Launch the Streamlit app to explore the dataset and perform live predictions:
   ```bash
   streamlit run app.py
   ```

## Tech Stack
- **Python**
- **OpenCV**: Image preprocessing
- **NumPy & Pandas**: Data manipulation
- **Scikit-learn**: SVM, PCA, Evaluation Metrics
- **Matplotlib & Seaborn**: Data Visualization
- **Streamlit**: Interactive Web Dashboard

## Notes
Due to the large size of the Kaggle dataset, an automated download script generates sample data. For production, please download the full Kaggle Dogs vs. Cats dataset and extract the `Cat` and `Dog` folders into `data/raw/`.
