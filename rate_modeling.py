# rate_modeling.py
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

class PovertyRateModel:
    def __init__(self, n_components=2):
        self.pca = PCA(n_components=n_components)
        self.reg = make_pipeline(StandardScaler(), LinearRegression())
        self.feature_cols = ['mean', 'median', 'max', 'skewness'] # Based on your selection
        
    def fit(self, X_stats, Y_rates):
        self.pca.fit(Y_rates)
        Y_pca = self.pca.transform(Y_rates)
        
        X_selected = X_stats[self.feature_cols].values
        
        self.reg.fit(X_selected, Y_pca)
        
        return self

    def predict(self, X_stats):
        X_selected = X_stats[self.feature_cols].values
        
        Y_pca_pred = self.reg.predict(X_selected)
        
        Y_rates_pred = self.pca.inverse_transform(Y_pca_pred)
        
        Y_rates_pred = np.clip(Y_rates_pred, 0, 1)
        
        return Y_rates_pred

def evaluate_reconstruction(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))
