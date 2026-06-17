import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import io

def plot_class_distribution(y, classes=['Cat', 'Dog']):
    unique, counts = np.unique(y, return_counts=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=classes, y=counts, ax=ax, palette=['#4e54c8', '#8f94fb'])
    ax.set_title('Class Distribution', color='white')
    ax.set_ylabel('Count', color='white')
    ax.tick_params(colors='white')
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    return fig

def plot_confusion_matrix(cm, classes=['Cat', 'Dog']):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_title('Confusion Matrix', color='white')
    ax.set_xlabel('Predicted', color='white')
    ax.set_ylabel('True', color='white')
    ax.tick_params(colors='white')
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    return fig
