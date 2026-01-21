import pandas as pd
import numpy as np

class DataProcessor:
    def __init__(self):
        pass

    def clean_and_standardize(self, df, dataset_type):
        """
        Cleans and standardizes the dataframe.
        dataset_type: 'enrolment', 'demographic', 'biometric'
        """
        if df.empty:
            return df
            
        # Standardize Date
        if 'date' in df.columns:
            # Assumes DD-MM-YYYY format based on sample
            df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='coerce')
            
        # Standardize Geo (Strip whitespace, Title case)
        for col in ['state', 'district']:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.title()
                
        # Fill NaNs in numeric columns with 0 and replace Inf
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], 0).fillna(0)
        
        # Add dataset type
        df['dataset_type'] = dataset_type
        
        return df

    def aggregate_data(self, df, freq='D', levels=['state', 'district']):
        """
        Aggregates data by time frequency and geographic levels.
        freq: 'D' for daily, 'M' for monthly
        levels: list of columns to group by (e.g., ['state', 'district'])
        """
        if df.empty:
            return df
            
        group_cols = levels + [pd.Grouper(key='date', freq=freq)]
        
        # Select numeric columns for aggregation
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        # Exclude pincode if we are aggregating up
        if 'pincode' in numeric_cols and 'pincode' not in levels:
            numeric_cols = numeric_cols.drop('pincode')
            
        agg_df = df.groupby(group_cols)[numeric_cols].sum().reset_index()
        
        return agg_df

    def compute_derived_metrics(self, df, metrics_cols, window=7):
        """
        Computes rolling averages, volatility, and age-group proportions.
        """
        df = df.sort_values('date')
        
        # Calculate Total Count first if not present
        # Identify age columns based on common patterns
        # Exclude already calculated props or derived metrics to avoid recursion
        age_cols = [c for c in df.columns if ('age' in c or 'demo' in c or 'bio' in c) 
                    and df[c].dtype in [float, int, np.float64, np.int64]
                    and '_prop' not in c 
                    and '_rolling' not in c 
                    and '_volatility' not in c
                    and '_pct_change' not in c
                    and 'total_count' not in c]
        if age_cols:
             df['total_count'] = df[age_cols].sum(axis=1)
        
        # Compute Age Proportions
        if 'total_count' in df.columns:
             for col in age_cols:
                 df[f'{col}_prop'] = (df[col] / df['total_count']).replace([np.inf, -np.inf], 0).fillna(0)

        for col in metrics_cols:
            if col not in df.columns:
                continue
                
            # Rolling Mean
            df[f'{col}_rolling_mean_{window}d'] = df.groupby(['state', 'district'])[col].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            
            # Rolling Std Dev (Volatility)
            df[f'{col}_volatility_{window}d'] = df.groupby(['state', 'district'])[col].transform(
                lambda x: x.rolling(window=window, min_periods=1).std().fillna(0)
            )
            
            # Month-over-Month growth (if monthly) or Day-over-Day
            df[f'{col}_pct_change'] = df.groupby(['state', 'district'])[col].transform(
                lambda x: x.pct_change().replace([np.inf, -np.inf], 0).fillna(0)
            )
            
        return df

    def create_unified_dataset(self, processed_datasets):
        """
        Merges all processed datasets into a single unified master dataset.
        """
        dfs = []
        for name, df in processed_datasets.items():
            # Rename columns to avoid collisions (except keys)
            rename_map = {}
            for col in df.columns:
                if col not in ['date', 'state', 'district']:
                    rename_map[col] = f"{name}_{col}"
            
            df_renamed = df.rename(columns=rename_map)
            dfs.append(df_renamed)
        
        if not dfs:
            return pd.DataFrame()
            
        # Merge all on date, state, district
        unified_df = dfs[0]
        for i in range(1, len(dfs)):
            unified_df = pd.merge(unified_df, dfs[i], on=['date', 'state', 'district'], how='outer')
            
        # Fill NaNs (missing dates in some datasets)
        numeric_cols = unified_df.select_dtypes(include=[np.number]).columns
        unified_df[numeric_cols] = unified_df[numeric_cols].fillna(0)
        
        # Create Unified Total Volume
        vol_cols = [c for c in unified_df.columns if 'total_count' in c and 'rolling' not in c and 'volatility' not in c]
        unified_df['system_total_volume'] = unified_df[vol_cols].sum(axis=1)
        
        # Cross-Dataset Consistency Indicators
        # Example: Ratio of Biometric Updates to Demographic Updates
        if 'biometric_total_count' in unified_df.columns and 'demographic_total_count' in unified_df.columns:
            unified_df['bio_demo_ratio'] = (unified_df['biometric_total_count'] / unified_df['demographic_total_count']).replace([np.inf, -np.inf], 0).fillna(0)
            
        return unified_df


    def process_pipeline(self, datasets):
        """
        Runs the full processing pipeline on the dictionary of datasets.
        """
        processed_datasets = {}
        
        for name, df in datasets.items():
            print(f"Processing {name}...")
            # 1. Clean
            df_clean = self.clean_and_standardize(df, name)
            
            # 2. Aggregate (Daily, District level for base analysis)
            # We assume the raw data might be at pincode level, so we aggregate to district first
            df_agg = self.aggregate_data(df_clean, freq='D', levels=['state', 'district'])
            
            # 3. Compute Metrics
            # Identify count columns (exclude date, state, district, pincode)
            count_cols = [c for c in df_agg.columns if c not in ['date', 'state', 'district', 'dataset_type']]
            df_metrics = self.compute_derived_metrics(df_agg, count_cols)
            
            processed_datasets[name] = df_metrics
            
        return processed_datasets
