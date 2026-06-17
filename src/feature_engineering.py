from sklearn.decomposition import PCA

def apply_pca(X_train, X_test, n_components=0.95):
    """
    Applies PCA to retain specified variance or number of components.
    """
    print(f"Applying PCA (n_components={n_components})...")
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    print(f"Original features: {X_train.shape[1]}, Reduced features: {X_train_pca.shape[1]}")
    return pca, X_train_pca, X_test_pca
