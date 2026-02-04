# feature_engineering.py
import pandas as pd
import numpy as np
from scipy.stats import skew

def p05(x): return x.quantile(0.05)-x.mean()

def p10(x): return x.quantile(0.10)-x.mean()
def p15(x): return x.quantile(0.15)-x.mean()
def p20(x): return x.quantile(0.20)-x.mean()
def p25(x): return x.quantile(0.25)-x.mean()
def p30(x): return x.quantile(0.30)-x.mean()

def p35(x): return x.quantile(0.35)-x.mean()
def p40(x): return x.quantile(0.40)-x.mean()
def p45(x): return x.quantile(0.45)-x.mean()
def p50(x): return x.quantile(0.50)-x.mean()
def p55(x): return x.quantile(0.55)-x.mean()
def p60(x): return x.quantile(0.60)-x.mean()
def p65(x): return x.quantile(0.65)-x.mean()
def p70(x): return x.quantile(0.70)-x.mean()

def p75(x): return x.quantile(0.75)-x.mean()
def p80(x): return x.quantile(0.80)-x.mean()
def p85(x): return x.quantile(0.85)-x.mean()
def p90(x): return x.quantile(0.90)-x.mean()
def p95(x): return x.quantile(0.95)-x.mean()


def cv(x): 
    # Coefficient of Variation (Inequality proxy)
    # Added safety for division by zero
    m = x.mean()
    return x.std() / m if m != 0 else 0

# 2. Use a list of aggregation functions

def aggregate_survey_stats(df, value_col='cons_ppp17', id_col='survey_id'):
    
    #Max and mix makes CV unstable for target variable stats 
    agg_funcs = [
       p05,p10,p15,p20,p25,p30,p35, p40,p45,p50,p55,p60,p65, p70,p75,p80,p85,p90,p95,
                 'mean'                    # Sample size
                 # Inequality
    ]

    # CDF preds 
    csv=   """ssurvey_id,pct_hh_below_3.17,pct_hh_below_3.94,pct_hh_below_4.60,pct_hh_below_5.26,pct_hh_below_5.88,pct_hh_below_6.47,pct_hh_below_7.06,pct_hh_below_7.70,pct_hh_below_8.40,pct_hh_below_9.13,pct_hh_below_9.87,pct_hh_below_10.70,pct_hh_below_11.62,pct_hh_below_12.69,pct_hh_below_14.03,pct_hh_below_15.64,pct_hh_below_17.76,pct_hh_below_20.99,pct_hh_below_27.37
100000,0.04267657,0.09789223,0.13907889,0.1954789,0.25046036,0.29804628,0.33573938,0.38375704,0.45224602,0.49763265,0.53426501,0.58591832,0.63766144,0.68385692,0.7406841,0.78850082,0.84847927,0.89179295,0.93489049
200000,0.03417558,0.09339647,0.12304196,0.18429054,0.24538207,0.29282583,0.32062938,0.36182207,0.44929521,0.48631356,0.50685593,0.56212342,0.61830989,0.65997781,0.722138,0.77208997,0.84963894,0.89327948,0.93487797
300000,0.03283087,0.091145,0.12262182,0.18275219,0.24276863,0.29057099,0.32064799,0.36258189,0.44624772,0.48444214,0.50789151,0.56268273,0.6183762,0.66079439,0.72175756,0.77186313,0.84692189,0.89148972,0.93417316
"""
      
    stats_df = df.groupby(id_col, sort=False)[value_col].agg(agg_funcs)
    
    stats_df.columns = [
        'mean', 'median', 'std', 'min', 'max', 
        'n_samples', 'skewness', 
        'p10', 'p25', 'p75', 'p90', 
        'coeff_variation'
    ]
    
    stats_df = stats_df.fillna(0)
    
    return stats_df
