import pandas as pd
import numpy as np
try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False

class BaselineModeler:
    def __init__(self, window=30):
        self.window = window
        self.baselines = {}

    def fit(self, df, target_col, group_cols=['state', 'district']):
        """
        Calculates baseline statistics (mean, std) for the target column.
        """
        # We use a rolling window approach effectively as the baseline for time-series
        # But here we can also calculate static baselines or seasonal baselines
        
        # Calculate global stats per region
        stats = df.groupby(group_cols)[target_col].agg(['mean', 'std', 'median']).reset_index()
        self.baselines[target_col] = stats
        return stats

    def decompose_signal(self, df, target_col, period=7):
        """
        Decomposes the time series into trend, seasonal, and residual components.
        Returns the dataframe with added component columns.
        """
        if not STATSMODELS_AVAILABLE:
            return df
            
        # We need a continuous time series for decomposition.
        # This is best done at an aggregated level (e.g., State or System total)
        # We will try to decompose for the entire dataset (system level) if applicable
        
        # Check if df is aggregated by date
        if 'date' in df.columns and len(df['date'].unique()) == len(df):
            df = df.sort_values('date').set_index('date')
            try:
                decomposition = seasonal_decompose(df[target_col], model='additive', period=period)
                df[f'{target_col}_trend'] = decomposition.trend
                df[f'{target_col}_seasonal'] = decomposition.seasonal
                df[f'{target_col}_residual'] = decomposition.resid
            except Exception as e:
                print(f"Decomposition failed: {e}")
            df = df.reset_index()
            
        return df

    def predict_expected_range(self, df, target_col, z_threshold=2.0):
        """
        Adds expected_min and expected_max columns to the dataframe based on rolling stats.
        Assumes rolling_mean and volatility are already computed or computes them.
        """
        
        # If rolling metrics exist, use them for dynamic baseline
        mean_col = f'{target_col}_rolling_mean_{self.window}d'
        std_col = f'{target_col}_volatility_{self.window}d'
        
        if mean_col not in df.columns:
            # Compute on the fly if needed (though pipeline does it)
            df[mean_col] = df.groupby(['state', 'district'])[target_col].transform(
                lambda x: x.rolling(window=self.window, min_periods=1).mean()
            )
            df[std_col] = df.groupby(['state', 'district'])[target_col].transform(
                lambda x: x.rolling(window=self.window, min_periods=1).std().fillna(0)
            )
            
        df[f'{target_col}_expected_min'] = df[mean_col] - (z_threshold * df[std_col])
        df[f'{target_col}_expected_max'] = df[mean_col] + (z_threshold * df[std_col])
        
        # Ensure non-negative counts
        df[f'{target_col}_expected_min'] = df[f'{target_col}_expected_min'].clip(lower=0)
        
        return df
