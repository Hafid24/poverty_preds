# main.py
import pandas as pd
import numpy as np
import warnings
import preprocessing as pp
import modeling as md
import feature_engineering as fe
import rate_modeling as rm
from config import Config

# Suppress warnings
warnings.filterwarnings('ignore')

def main():

    print("Loading Data...")
    train_df, test_df = pp.load_data()
    
    train_rates_true = pd.read_csv(Config.RATES_GT_PATH).set_index("survey_id")
    
    print("Cleaning Data...")
    train_cleaned = pp.clean_data(train_df)
    test_cleaned = pp.clean_data(test_df)
    
    print("\n--- Step 1: Predicting Household Consumption ---")
    
    mask = train_cleaned["cons_ppp17"].notna()
    train_valid = train_cleaned.loc[mask].reset_index(drop=True)
    y_raw = train_valid["cons_ppp17"].values
    
    X_train, weights = pp.prepare_features(train_valid)
    
    X_test, _ = pp.prepare_features(test_cleaned, target_col="cons_ppp17")
    
    _, test_preds_dict = md.train_evaluate_predict(X_train, y_raw, weights, X_test)
    
    final_cons_preds = test_preds_dict[0.5]
    
    print("Generating 'submission_consumption.csv'...")
    sub_cons = pd.DataFrame({
        "survey_id": test_cleaned["survey_id"],
        "hhid": test_cleaned["hhid"],
        "cons_ppp17_pred": final_cons_preds # Matches your required column name
    })
    
    sub_cons["cons_ppp17_pred"] = sub_cons["cons_ppp17_pred"].clip(lower=0)
    
    # Save to CSV
    sub_cons.to_csv("submission_consumption.csv", index=False)
    print("✓ Saved submission_consumption.csv")


    print("\n--- Step 2: Aggregating & Predicting Poverty Rates ---")
    
    test_cleaned["cons_ppp17_pred"] = final_cons_preds
    
    test_stats = fe.aggregate_survey_stats(
        test_cleaned, 
        value_col="cons_ppp17_pred", 
        id_col="survey_id"
    )
    
    train_cleaned_valid = train_cleaned[train_cleaned["cons_ppp17"].notna()].copy()
    train_stats = fe.aggregate_survey_stats(
        train_cleaned_valid, 
        value_col="utl_exp_ppp17", ## We cannot rely on 'cons_ppp17' for CDF
        id_col="survey_id"
    )
    
    # Align Train Stats with Train Rates (Intersection of survey_ids)
    common_surveys = train_stats.index.intersection(train_rates_true.index)
    X_rates_train = train_stats.loc[common_surveys]
    Y_rates_train = train_rates_true.loc[common_surveys]
    
    # Initialize and Train the Rate Model (PCA + Linear Regression)
    rate_model = rm.PovertyRateModel(n_components=2)
    rate_model.fit(X_rates_train, Y_rates_train)
    
    # Predict Rates for Test Surveys
    test_rates_pred = rate_model.predict(test_stats)
    
    # --- SAVE FILE 2: POVERTY SUBMISSION ---
    print("Generating 'submission_poverty.csv'...")
    
    sub_poverty = pd.DataFrame(
        test_rates_pred, 
        index=test_stats.index, 
        columns=Y_rates_train.columns # Uses exact columns from your GT file
    )
    
    # Reset index to make 'survey_id' the first column
    sub_poverty.reset_index(inplace=True)
    
    # Save to CSV
    sub_poverty.to_csv("submission_poverty.csv", index=False)
    print("✓ Saved submission_poverty.csv")
    
    print("\nAll pipeline steps completed successfully.")

if __name__ == "__main__":
    main()
