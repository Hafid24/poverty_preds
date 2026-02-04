# feature_engineering.py
import pandas as pd
import numpy as np
from scipy.stats import skew

def p10(x): return x.quantile(0.10)
def p25(x): return x.quantile(0.25)
def p75(x): return x.quantile(0.75)
def p90(x): return x.quantile(0.95)
def cv(x): return x.std() / (x.mean() + 1e-9)

def aggregate_survey_stats(df, value_col='cons_ppp17', id_col='survey_id'):
    
    #Max and mix makes CV unstable for target variable stats 
    agg_funcs = [
        'mean', 'median', 'std', 'min', 'max', 
        'count', skew, 
        p10, p25, p75, p90, cv
    ]
    
    stats_df = df.groupby(id_col, sort=False)[value_col].agg(agg_funcs)
    
    stats_df.columns = [
        'mean', 'median', 'std', 'min', 'max', 
        'n_samples', 'skewness', 
        'p10', 'p25', 'p75', 'p90', 
        'coeff_variation'
    ]
    
    stats_df = stats_df.fillna(0)
    
    return stats_df
