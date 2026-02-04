# preprocessing.py
import pandas as pd
import numpy as np
from config import Config

def load_data():
    """Loads datasets and merges target variables."""
    print("Loading data...")
    train_X = pd.read_csv(Config.TRAIN_PATH)
    test_X = pd.read_csv(Config.TEST_PATH)
    train_y = pd.read_csv(Config.TRAIN_GT_PATH)
    
    # Merge targets into train
    train = train_X.merge(
        train_y,
        on=["survey_id", "hhid"],
        how="left"
    )
    return train, test_X

def clean_data(df):
    df = df.copy()
    
    # --- Numeric Conversions ---
    binary_map = {
        "yes": 1, "no": 0, "Yes": 1, "No": 0, "Y": 1, "N": 0, 
        "urban": 1, "rural": 0, True: 1, False: 0
    }
    
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].map(binary_map).fillna(0)
        elif df[col].dtype == bool:
            df[col] = df[col].astype(int)

    # --- Null Handling ---
    if "hsize" in df.columns:
        df["hsize"] = df["hsize"].replace(0, 1).fillna(1)
        
    if "utl_exp_ppp17" in df.columns:
        df["utl_exp_ppp17"] = df["utl_exp_ppp17"].fillna(0)

    num_cols = ["num_children5", "num_children10", "num_children18", "num_elderly"]
    for c in num_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0).clip(lower=0)
            
    return df

def prepare_features(df, drop_cols=None, target_col="cons_ppp17"):
    if drop_cols is None:
        drop_cols = ['cons_ridge_poly_cv', 'cons_q50_cv', 'cat_head_profile']
   
    df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
   
    if target_col in df_clean.columns:
        df_clean = df_clean.drop(columns=[target_col])
        
   
    weights = df["weight"].values if "weight" in df.columns else np.ones(len(df))
    

    df_clean = engineer_poverty_features(df_clean)
    cols = ['strata', 'utl_exp_ppp17', 'male', 'hsize', 'num_children5',
        'num_children10', 'age', 'owner', 'water', 'toilet', 'sewer', 'elect',
        'water_source', 'sanitation_source', 'dweltyp', 'num_adult_female',
        'num_adult_male', 'num_elderly', 'employed', 'sworkershh',
        'share_secondary', 'educ_max', 'any_nonagric', 'sector1d', 'region1',
        'region2', 'region3', 'region5', 'region6', 'region7', 'urban',
        'consumed100', 'consumed300', 'consumed400', 'consumed500',
        'consumed600', 'consumed700', 'consumed800', 'consumed900',
        'consumed1000', 'consumed1100', 'consumed1200', 'consumed1300',
        'consumed1400', 'consumed1500', 'consumed1600', 'consumed1700',
        'consumed1800', 'consumed1900', 'consumed2000', 'consumed2300',
        'consumed2400', 'consumed2500', 'consumed2600', 'consumed2800',
        'consumed2900', 'consumed3000', 'consumed3100', 'consumed3200',
        'consumed3300', 'consumed3400', 'consumed3500', 'consumed3600',
        'consumed3700', 'consumed3800', 'consumed3900', 'consumed4000',
        'consumed4100', 'consumed4200', 'consumed4300', 'consumed4400',
        'consumed4500', 'consumed4600', 'consumed4700', 'consumed4800',
        'consumed4900', 'survey_id', 'utl_percap_daily',
        'FEAT_Tail_Consumption_Sum', 'INTERACT_Utl_x_Workers',
        'INTERACT_Utl_x_NonAgric', 'inflation_mean',
        'FEAT_Formal_Utility_Inter', 'FEAT_Income_Stability',
        'FEAT_Luxury_Score', 'FEAT_Edu_Power', 'FEAT_Crowding_Index',
        'FEAT_Extreme_Poverty_Flag', 'FEAT_Region7_Utl_Slope']



    X = df_clean.fillna(0)[cols].astype(float).values
    return X, weights


#df.drop(columns=['weight'], inplace=True)
def engineer_poverty_features(df):
   


   
    df['hsize_safe'] = df['hsize'].replace({0: np.nan})

    df['utl_percap_daily'] = df['utl_exp_ppp17'] / df['hsize_safe']


    tail_fixer_cols = [
        'consumed4700', 'consumed4600', 'consumed2700', 
        'consumed2600', 'consumed4300', 'consumed1100'
    ]

    df['FEAT_Tail_Consumption_Sum'] = df[tail_fixer_cols].sum(axis=1)

    df['FEAT_Has_Tail_Consumption'] = (df['FEAT_Tail_Consumption_Sum'] > 0).astype(int)
    # Keep these from before - they are excellent
    df['INTERACT_Utl_x_Workers'] = df['utl_exp_ppp17'] * df['sfworkershh']
    df['INTERACT_Utl_x_NonAgric'] = df['utl_exp_ppp17'] * df['any_nonagric']
    final_features = [
    
        'FEAT_Tail_Consumption_Sum',
        
    
        'INTERACT_Utl_x_Workers',
        'INTERACT_Utl_x_NonAgric',

    
    ]


    df['inflation_mean'] = df.groupby('survey_id')['utl_exp_ppp17'].transform('mean')
    df['inflation_median'] = df.groupby('survey_id')['utl_exp_ppp17'].transform('median')
    df['inflation_'] = df['utl_exp_ppp17'] - df.groupby('survey_id')['utl_exp_ppp17'].transform('mean')

    df['FEAT_Formal_Utility_Inter'] = df['utl_percap_daily'] * df['sfworkershh']
    df['FEAT_Income_Stability'] = df['sfworkershh'] * df['any_nonagric']

    luxury_items = ['consumed2600', 'consumed4400', 'consumed2200', 'consumed4700', 'consumed2100']
    df['FEAT_Luxury_Score'] = df[luxury_items].sum(axis=1)
    
    df['FEAT_Edu_Power'] = df['share_secondary'] * df['educ_max']
    df['FEAT_Crowding_Index'] = df['hsize'] / (df['num_adult_female'] + df['num_adult_male'] + 1)

    df['FEAT_Extreme_Poverty_Flag'] = (
        (df['sanitation_source'] >= 10).astype(int) + 
        (df['dweltyp'] == 8).astype(int) + 
        (df['water'] == 0).astype(int)
    )
    

    df['FEAT_Region7_Utl_Slope'] = df['utl_percap_daily'] * df['region7']
    
    return df
