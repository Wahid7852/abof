import os
import pandas as pd
import joblib
from src.data_loader import DataLoader
from src.preprocessing import DataProcessor
from src.baseline import BaselineModeler
from src.anomaly_detection import AnomalyDetector
from src.analytics import AdvancedAnalytics

def main():
    base_path = os.path.join(os.getcwd(), 'datasets')
    output_path = os.path.join(os.getcwd(), 'output')
    
    # 1. Load Data
    loader = DataLoader(base_path)
    datasets = loader.load_all_datasets()
    
    if not datasets:
        print("No datasets loaded. Exiting.")
        return

    # 2. Process Data
    processor = DataProcessor()
    processed_datasets = processor.process_pipeline(datasets)
    
    # Initialize Models
    baseline_model = BaselineModeler(window=30)
    anomaly_detector = AnomalyDetector()
    analytics = AdvancedAnalytics()
    
    # --- Individual Dataset Processing (Legacy Support / Drill-down) ---
    for name, df in processed_datasets.items():
        print(f"Processing individual dataset: {name}...")
        
        # Calculate total_count if not present (handled in preprocessing but good to ensure)
        age_cols = [c for c in df.columns if ('age' in c or 'demo' in c or 'bio' in c) and df[c].dtype in [float, int] and 'rolling' not in c and 'anomaly' not in c and 'prop' not in c]
        if 'total_count' not in df.columns:
             df['total_count'] = df[age_cols].sum(axis=1)
        
        # Save individual processed files
        save_file = os.path.join(output_path, f'{name}_processed.csv')
        df.to_csv(save_file, index=False)
        print(f"Saved {name} to {save_file}")

    # --- Unified ABOF Pipeline (Mandatory Requirement) ---
    print("Creating Unified Master Dataset...")
    unified_df = processor.create_unified_dataset(processed_datasets)
    
    if unified_df.empty:
        print("Error: Unified dataset is empty.")
        return

    print("Running Analysis on Unified Dataset...")
    
    # 1. Compute System-Level Metrics (Rolling, Volatility)
    # We need to compute metrics for 'system_total_volume' since it was just created
    unified_df = processor.compute_derived_metrics(unified_df, ['system_total_volume'], window=7)
    
    # 2. Baseline Modeling on System Volume
    baseline_model.fit(unified_df, 'system_total_volume')
    unified_df = baseline_model.predict_expected_range(unified_df, 'system_total_volume')
    
    # 3. Anomaly Detection (Multi-Layer)
    # Layer 1: Statistical (Z-Score) on System Volume
    unified_df = anomaly_detector.detect_statistical(unified_df, 'system_total_volume')
    
    # Layer 2: Isolation Forest (Multivariate)
    # Combine signals from all 3 datasets + system volume + consistency ratios
    ml_features = [
        'system_total_volume', 
        'system_total_volume_rolling_mean_7d', 
        'system_total_volume_volatility_7d',
    ]
    # Add individual totals if they exist
    for col in ['enrolment_total_count', 'demographic_total_count', 'biometric_total_count', 'bio_demo_ratio']:
        if col in unified_df.columns:
            ml_features.append(col)
            
    unified_df, _ = anomaly_detector.detect_isolation_forest(unified_df, ml_features)
    
    # Layer 3: LOF (Local Density)
    unified_df, _ = anomaly_detector.detect_lof(unified_df, ml_features)
    
    # Combine Anomalies
    unified_df = anomaly_detector.combine_anomalies(unified_df)
    
    # 4. Advanced Analytics
    unified_df = analytics.compute_stability_score(unified_df, 'system_total_volume')
    unified_df = analytics.peer_comparison(unified_df, 'system_total_volume')
    unified_df = analytics.detect_fraud_risk(unified_df)
    
    # Save Unified Master Dataset
    unified_file = os.path.join(output_path, 'unified_processed.csv')
    unified_df.to_csv(unified_file, index=False)
    print(f"Saved Unified ABOF Dataset to {unified_file}")
    
    print("Pipeline Completed Successfully.")


if __name__ == "__main__":
    main()
