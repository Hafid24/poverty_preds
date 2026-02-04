# config.py
import os

class Config:

    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    
   
    PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
    

    DATA_DIR = PROJECT_ROOT  
    TRAIN_PATH = os.path.join(DATA_DIR, "train_hh_features.csv")
    TEST_PATH = os.path.join(DATA_DIR, "test_hh_features.csv")
    TRAIN_GT_PATH = os.path.join(DATA_DIR, "train_hh_gt.csv")
    RATES_GT_PATH = os.path.join(DATA_DIR, "train_rates_gt.csv")
    
    RANDOM_STATE = 42
    N_FOLDS = 10
    QUANTILES = [0.05, 0.5, 0.95]
    
    LGBM_PARAMS = {
        "objective": "quantile",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.9,
    
        "random_state": 42,
        "verbosity": -1
    }