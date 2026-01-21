import pandas as pd
import numpy as np

class AdvancedAnalytics:
    def __init__(self):
        pass

    def compute_stability_score(self, df, target_col, window=30):
        vol_col = f'{target_col}_volatility_{window}d'
        if vol_col not in df.columns:
             df[vol_col] = df.groupby(['state', 'district'])[target_col].transform(
                lambda x: x.rolling(window=window, min_periods=1).std().fillna(0)
            )
            
        vol_p95 = df[vol_col].quantile(0.95)
        
        if vol_p95 == 0:
            df[f'{target_col}_stability_score'] = 100
        else:
            normalized_vol = (df[vol_col] / (vol_p95 * 1.5)).clip(upper=1)
            df[f'{target_col}_stability_score'] = 100 * (1 - normalized_vol)
            
        return df

    def predict_future_volume(self, df, target_col, days=14, volatility_scale=1.0, growth_scenario=0.0):
        freq = 'D'
        periods = days
        
        daily_ts = df.groupby('date')[target_col].sum().sort_index()
        
        # Ensure complete date range (handle gaps in data)
        if not daily_ts.empty:
            full_range = pd.date_range(start=daily_ts.index.min(), end=daily_ts.index.max(), freq='D')
            daily_ts = daily_ts.reindex(full_range).fillna(0)
        
        if len(daily_ts) < 14:
            return pd.DataFrame(), {'error': 'Insufficient data points (less than 14 days)'}

        if days > 365:
            try:
                ts_resampled = daily_ts.resample('ME').sum()
                freq = 'M' 
            except ValueError:
                ts_resampled = daily_ts.resample('M').sum()
                freq = 'M'
            
            periods = int(days / 30)
        elif days > 60:
            ts_resampled = daily_ts.resample('W').sum()
            freq = 'W'
            periods = int(days / 7)
        else:
            ts_resampled = daily_ts
        
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
        
            seasonal_periods = None
            if freq == 'D':
                seasonal_periods = 7 
            elif freq == 'W':
                seasonal_periods = 52 
            elif freq == 'M':
                seasonal_periods = 12 
        
            if len(ts_resampled) > 2 * (seasonal_periods or 1):
                model = ExponentialSmoothing(
                    ts_resampled, 
                    trend='add', 
                    seasonal='add', 
                    seasonal_periods=seasonal_periods, 
                    damped_trend=True, 
                    initialization_method="estimated"
                )
            else:
                model = ExponentialSmoothing(
                    ts_resampled, 
                    trend='add', 
                    damped_trend=True, 
                    initialization_method="estimated"
                )
        
            fit = model.fit()
            forecast = fit.forecast(periods)
            
            if growth_scenario != 0:
                growth_factors = np.linspace(1, 1 + growth_scenario, len(forecast))
                forecast = forecast * growth_factors

            resid_std = fit.resid.std()
            mean_vol = ts_resampled.mean()
            vol_pct = (resid_std / mean_vol * 100) if mean_vol != 0 else 0
            
            np.random.seed(42)
            noise = np.random.normal(0, resid_std * 0.5 * volatility_scale, size=len(forecast))
            forecast = forecast + noise
            
            forecast = forecast.clip(lower=0)
            
            lower_series = []
            upper_series = []
            
            for h in range(1, periods + 1):
                # Simple confidence interval estimation
                sigma_h = resid_std * np.sqrt(h)
                lower_series.append(max(0, forecast[h-1] - 1.96 * sigma_h))
                upper_series.append(forecast[h-1] + 1.96 * sigma_h)
                
            forecast_df = pd.DataFrame({
                'forecast': forecast,
                'lower_ci': lower_series,
                'upper_ci': upper_series
            }, index=pd.date_range(start=daily_ts.index.max() + pd.Timedelta(days=1), periods=periods, freq=freq))
            
            metrics = {
                'aic': fit.aic,
                'bic': fit.bic,
                'resid_std': resid_std,
                'volatility_pct': vol_pct,
                'model_type': 'Holt-Winters Exponential Smoothing'
            }
            
            return forecast_df, metrics
        except ImportError:
            print("Statsmodels not found, using simple extrapolation.")
            return pd.DataFrame(), {'error': 'Statsmodels library not found'}
        except Exception as e:
            print(f"Forecasting failed: {e}")
            return pd.DataFrame(), {'error': str(e)}

    def detect_fraud_risk(self, df):
        if 'demographic_total_count' in df.columns and 'enrolment_total_count' in df.columns:
            df['risk_high_demo_update'] = (df['demographic_total_count'] > 50) & \
                                          (df['demographic_total_count'] > 3 * df['enrolment_total_count'])
        
        if 'biometric_total_count' in df.columns and 'demographic_total_count' in df.columns:
            df['risk_bio_mismatch'] = (df['biometric_total_count'] > 50) & \
                                      (df['biometric_total_count'] > 5 * df['demographic_total_count'])
                                      
        return df

    def peer_comparison(self, df, target_col):
        state_avg = df.groupby(['date', 'state'])[target_col].mean().reset_index()
        state_avg.rename(columns={target_col: f'{target_col}_state_avg'}, inplace=True)
        
        df = pd.merge(df, state_avg, on=['date', 'state'], how='left')
        
        df[f'{target_col}_peer_deviation'] = df[target_col] - df[f'{target_col}_state_avg']
        
        return df

    def cross_dataset_correlation(self, datasets):
        merged_df = None
        
        for name, df in datasets.items():
            base_cols = ['date', 'state', 'district']
            count_cols = [c for c in df.columns if c not in base_cols and 'rolling' not in c and 'anomaly' not in c and 'dataset_type' not in c and df[c].dtype in [np.float64, np.int64]]
            
            daily_total = df.groupby(base_cols)[count_cols].sum().sum(axis=1).reset_index(name=f'{name}_total')
            
            if merged_df is None:
                merged_df = daily_total
            else:
                merged_df = pd.merge(merged_df, daily_total, on=base_cols, how='outer')
                
        correlations = merged_df.groupby('state').apply(lambda x: x[[c for c in x.columns if '_total' in c]].corr())
        
        return merged_df, correlations
