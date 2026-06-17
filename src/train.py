import os
import joblib
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from .preprocessing import load_and_preprocess_data, get_train_test_split
from .feature_engineering import apply_pca

def train_model(data_dir, model_save_path, use_pca=True):
    # Load data
    _, X_flatten, y = load_and_preprocess_data(data_dir)
    
    if len(y) == 0:
        raise ValueError("No data found to train the model!")
        
    X_train, X_test, y_train, y_test = get_train_test_split(X_flatten, y)
    
    pca_model = None
    if use_pca:
        pca_model, X_train, X_test = apply_pca(X_train, X_test)
        
    # SVM Parameter Grid
    param_grid = {
        'C': [0.1, 1, 10],
        'kernel': ['linear', 'rbf', 'poly'],
        'gamma': ['scale', 'auto']
    }
    
    print("Training SVM with GridSearchCV...")
    svc = SVC(probability=True, random_state=42)
    grid = GridSearchCV(svc, param_grid, cv=3, verbose=2, n_jobs=-1)
    grid.fit(X_train, y_train)
    
    print(f"Best Parameters: {grid.best_params_}")
    print(f"Best Cross-validation score: {grid.best_score_}")
    
    # Evaluate on test set
    test_accuracy = grid.score(X_test, y_test)
    print(f"Test Set Accuracy: {test_accuracy}")
    
    # Save the model
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    joblib.dump({'model': grid.best_estimator_, 'pca': pca_model}, model_save_path)
    print(f"Model saved to {model_save_path}")
    
    return grid.best_estimator_, pca_model, test_accuracy

if __name__ == "__main__":
    data_directory = os.path.join('data', 'raw')
    model_path = os.path.join('models', 'svm_model.joblib')
    train_model(data_directory, model_path)
