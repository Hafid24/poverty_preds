# modeling.py
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.preprocessing import QuantileTransformer, PolynomialFeatures
from config import Config

def train_evaluate_predict(X, y_raw, weights, X_test):
  
    print(f"\nStarting training & inference with {Config.N_FOLDS} folds...")
    
    y_log = np.log1p(y_raw)
    qt = QuantileTransformer(
        output_distribution="normal",
        n_quantiles=min(1000, len(y_log)),
        random_state=Config.RANDOM_STATE
    )
    y_trans = qt.fit_transform(y_log.reshape(-1, 1)).ravel()
    
    kf = KFold(n_splits=Config.N_FOLDS, shuffle=True, random_state=Config.RANDOM_STATE)
    
    oof_preds = {q: np.empty(len(y_trans)) for q in Config.QUANTILES}
    
    test_preds_accum = {q: np.zeros(len(X_test)) for q in Config.QUANTILES}
    
  
  
    X_test_poly = X_test

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train = y_trans[train_idx]
        
        # Poly transform #removed
        X_train_poly = X_train
        X_val_poly = X_val
        
        for q in Config.QUANTILES:
            # weighted loss setup
            sample_weights = 1.0 / (y_train + 1e-9)
            
            params = Config.LGBM_PARAMS.copy()
            params['alpha'] = q
            
            model = lgb.LGBMRegressor(**params)
            model.fit(X_train_poly, y_train)
            
            oof_preds[q][val_idx] = model.predict(X_val_poly)
            
            pred_trans = model.predict(X_test_poly)
            pred_inv = np.expm1(qt.inverse_transform(pred_trans.reshape(-1, 1)).ravel())
            
            test_preds_accum[q] += pred_inv / Config.N_FOLDS
        

        
        
        print(f"Fold {fold+1}/{Config.N_FOLDS} complete.")


    def inverse(arr):
        return np.expm1(qt.inverse_transform(arr.reshape(-1, 1)).ravel())
    rmse = np.sqrt(np.mean((inverse(oof_preds[0.5]*0.9) - y_raw) ** 2))
    rel_err = np.mean(np.abs(inverse(oof_preds[0.5]*0.9) - y_raw) / (np.abs(y_raw) + 1e-9))

    print(f"RMSE (median): {rmse:.4f}")
    print(f"Relative error: {rel_err:.4f}")
    oof_final = {q: inverse(oof_preds[q]) for q in Config.QUANTILES}
    test_final = {q: test_preds_accum[q]*0.9 for q in Config.QUANTILES}
        
    return oof_final, test_final

def get_metrics(oof_preds, y_true):
    """Calculates RMSE on the OOF predictions."""
    q50 = oof_preds[0.5]
    rmse = np.sqrt(np.mean((q50 - y_true) ** 2))
    return rmse
