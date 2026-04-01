# Codebase Explanation Report

This document provides a detailed, snippet-by-snippet explanation of the core source code for the Aadhaar Behavioural Oversight Framework (ABOF).

---

## 1. src/analytics.py

This module handles advanced analytical tasks such as stability scoring, predictive modelling, and peer comparison.

### Snippet 1: Stability Score Computation
```python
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
```
**Explanation:**
This function calculates a "Stability Score" (0-100) for every district.
1.  It first checks for (or calculates) the volatility (Standard Deviation) over a 30-day window.
2.  It finds the 95th percentile of volatility across the entire dataset to establish a "high volatility" benchmark.
3.  It normalizes each district's volatility against this benchmark.
4.  The final score is inverted: Low Volatility = High Stability (closer to 100).

### Snippet 2: Predictive Forecasting (Holt-Winters)
```python
    def predict_future_volume(self, df, target_col, days=14, volatility_scale=1.0, growth_scenario=0.0):
        # ... (Resampling logic omitted for brevity) ...
        
            if len(ts_resampled) > 2 * (seasonal_periods or 1):
                model = ExponentialSmoothing(
                    ts_resampled, 
                    trend='add', 
                    seasonal='add', 
                    seasonal_periods=seasonal_periods, 
                    damped_trend=True, 
                    initialization_method="estimated"
                )
            # ...
            fit = model.fit()
            forecast = fit.forecast(periods)
```
**Explanation:**
This function forecasts future transaction volumes using the **Holt-Winters Exponential Smoothing** method.
1.  It handles data resampling (Daily/Weekly/Monthly) based on the input range.
2.  It initializes an `ExponentialSmoothing` model with additive trend and seasonality.
3.  It fits the model to historical data and generates a forecast for the specified number of `days` (default 14).
4.  It also calculates confidence intervals (lower/upper bounds) to visualize uncertainty.

### Snippet 3: Fraud Risk Heuristics
```python
    def detect_fraud_risk(self, df):
        if 'demographic_total_count' in df.columns and 'enrolment_total_count' in df.columns:
            df['risk_high_demo_update'] = (df['demographic_total_count'] > 50) & \
                                          (df['demographic_total_count'] > 3 * df['enrolment_total_count'])
        
        if 'biometric_total_count' in df.columns and 'demographic_total_count' in df.columns:
            df['risk_bio_mismatch'] = (df['biometric_total_count'] > 50) & \
                                      (df['biometric_total_count'] > 5 * df['demographic_total_count'])
                                      
        return df
```
**Explanation:**
This function applies simple rule-based heuristics to flag potentially risky patterns.
1.  `risk_high_demo_update`: Flags districts where demographic updates are >3x higher than new enrolments (unusual ratio).
2.  `risk_bio_mismatch`: Flags districts where biometric updates are >5x higher than demographic updates.
These binary flags serve as quick "sanity checks" alongside the complex anomaly models.

---

## 2. src/anomaly_detection.py

This module contains the core logic for identifying statistical deviations and outliers.

### Snippet 1: Z-Score Detection
```python
    def detect_statistical(self, df, target_col, threshold=3.0):
        mean_col = [c for c in df.columns if c.startswith(f'{target_col}_rolling_mean')][0]
        std_col = [c for c in df.columns if c.startswith(f'{target_col}_volatility')][0]
        
        z_score = (df[target_col] - df[mean_col]) / (df[std_col] + 1e-6)
        
        df[f'{target_col}_zscore'] = z_score
        df[f'{target_col}_is_anomaly_stat'] = abs(z_score) > threshold
        
        return df
```
**Explanation:**
This implements the standard **Z-Score** method.
1.  It retrieves the rolling mean and volatility (standard deviation) calculated earlier.
2.  It calculates how many standard deviations the current value is away from the mean: `(Value - Mean) / StdDev`.
3.  If the absolute Z-Score exceeds the `threshold` (default 3.0), it is flagged as a statistical anomaly.

### Snippet 2: Isolation Forest (Machine Learning)
```python
    def detect_isolation_forest(self, df, feature_cols, contamination=0.05):
        data_for_model = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(data_for_model)
        
        clf = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
        preds = clf.fit_predict(X_scaled)
        
        df['anomaly_iforest'] = preds
        df['anomaly_iforest'] = df['anomaly_iforest'].apply(lambda x: 1 if x == -1 else 0)
        
        return df, clf
```
**Explanation:**
This uses the **Isolation Forest** algorithm (Unsupervised Learning) to detect complex anomalies.
1.  It prepares and scales the input features (e.g., age proportions, volume counts).
2.  It fits the `IsolationForest` model, which attempts to isolate data points by randomly splitting features.
3.  Points that are "easier" to isolate (require fewer splits) are considered anomalies and labeled with `1`.

### Snippet 3: Anomaly Scoring and Explanation Logic
```python
    def combine_anomalies(self, df, target_col='total_count'):
        # ...
        if z_col in df.columns:
            mask_extreme_high = df[z_col] > 3.5 
            df.loc[mask_extreme_high, 'anomaly_score'] += 85
            df.loc[mask_extreme_high, 'anomaly_type'] = 'Critical Volume Spike'
            df.loc[mask_extreme_high, 'explanation'] += df.loc[mask_extreme_high, z_col].apply(lambda x: f"Volume is extremely high ({x:.1f}x std deviations). Immediate review recommended. ")

        # ... (similar logic for drops and other models) ...

        # 1. Multi-Model Consensus Boost
        if 'anomaly_iforest' in df.columns and 'anomaly_lof' in df.columns:
            mask_consensus = (df['anomaly_iforest'] == 1) & (df['anomaly_lof'] == 1)
            df.loc[mask_consensus, 'anomaly_score'] += 30
            df.loc[mask_consensus, 'explanation'] += "Confirmed by multiple detection algorithms. High confidence. "
```
**Explanation:**
This function aggregates results from all detection methods into a single actionable score.
1.  It assigns base scores (e.g., 85 points) for Critical Spikes detected by Z-Score.
2.  It generates natural language explanations (e.g., "Volume is extremely high...").
3.  It implements **Risk Boosters**: If multiple models (Isolation Forest + Local Outlier Factor) agree, the anomaly score is boosted, increasing the confidence level.

---

## 3. src/baseline.py

This module establishes the "normal" behaviour of the system using historical data.

### Snippet 1: Dynamic Range Prediction
```python
    def predict_expected_range(self, df, target_col, z_threshold=2.0):
        mean_col = f'{target_col}_rolling_mean_{self.window}d'
        std_col = f'{target_col}_volatility_{self.window}d'
        
        # ... (computation logic) ...
            
        df[f'{target_col}_expected_min'] = df[mean_col] - (z_threshold * df[std_col])
        df[f'{target_col}_expected_max'] = df[mean_col] + (z_threshold * df[std_col])
        
        # Ensure non-negative counts
        df[f'{target_col}_expected_min'] = df[f'{target_col}_expected_min'].clip(lower=0)
        
        return df
```
**Explanation:**
This function defines the "Expected Corridor" for system activity.
1.  It uses the rolling mean as the center line.
2.  It creates an upper and lower bound by adding/subtracting `z_threshold` (usually 2.0) times the volatility.
3.  This creates a dynamic envelope that expands during volatile periods and contracts during stable periods.

### Snippet 2: Seasonal Decomposition
```python
    def decompose_signal(self, df, target_col, period=7):
        # ...
        if 'date' in df.columns and len(df['date'].unique()) == len(df):
            df = df.sort_values('date').set_index('date')
            try:
                decomposition = seasonal_decompose(df[target_col], model='additive', period=period)
                df[f'{target_col}_trend'] = decomposition.trend
                df[f'{target_col}_seasonal'] = decomposition.seasonal
                df[f'{target_col}_residual'] = decomposition.resid
            except Exception as e:
                # ...
```
**Explanation:**
This function breaks down a time-series signal into three distinct components:
1.  **Trend:** The long-term direction (increasing/decreasing).
2.  **Seasonal:** Repeating patterns (e.g., weekly cycles).
3.  **Residual:** The random noise left over.
This helps analysts understand if a rise in volume is just a weekly pattern or a true trend change.

---

## 4. src/preprocessing.py

This module cleans, standardizes, and prepares raw data for analysis.

### Snippet 1: Standardization
```python
    def clean_and_standardize(self, df, dataset_type):
        # ...
        # Standardize Date
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='coerce')
            
        # Standardize Geo (Strip whitespace, Title case)
        for col in ['state', 'district']:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.title()
        
        # Fill NaNs
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], 0).fillna(0)
```
**Explanation:**
This function ensures data hygiene.
1.  **Date Parsing:** Converts string dates to Python datetime objects.
2.  **Geo Normalization:** Fixes common casing issues (e.g., "DELHI" -> "Delhi") to ensure districts match across datasets.
3.  **Numeric Cleaning:** Replaces infinite values and NaNs with 0 to prevent calculation errors later.

### Snippet 2: Feature Engineering (Rolling Metrics)
```python
    def compute_derived_metrics(self, df, metrics_cols, window=7):
        # ...
        for col in metrics_cols:
            # Rolling Mean
            df[f'{col}_rolling_mean_{window}d'] = df.groupby(['state', 'district'])[col].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            
            # Rolling Std Dev (Volatility)
            df[f'{col}_volatility_{window}d'] = df.groupby(['state', 'district'])[col].transform(
                lambda x: x.rolling(window=window, min_periods=1).std().fillna(0)
            )
```
**Explanation:**
This creates the derived features needed for the baseline model.
1.  It groups data by `state` and `district` to ensure calculations are local.
2.  It computes the **Rolling Mean** (7-day average) to smooth out daily noise.
3.  It computes the **Rolling Volatility** (Std Dev) to measure how erratic the data is.

---

## 5. src/data_loader.py

This module handles the ingestion of raw CSV files from the file system.

### Snippet 1: Pattern-Based Loading
```python
    def load_csvs(self, folder_name):
        """Loads all CSVs from a specific folder pattern."""
        path_pattern = os.path.join(self.base_path, folder_name, "*.csv")
        files = glob.glob(path_pattern)
        
        # ...
        dfs = []
        for file in files:
            try:
                df = pd.read_csv(file)
                dfs.append(df)
            except Exception as e:
                print(f"Error reading {file}: {e}")
        
        if dfs:
            return pd.concat(dfs, ignore_index=True)
```
**Explanation:**
This function is designed to handle split datasets (e.g., `data_part1.csv`, `data_part2.csv`).
1.  It uses `glob` to find all files matching the pattern `*.csv` in the target folder.
2.  It iterates through them, reading each into a DataFrame.
3.  Finally, it uses `pd.concat` to merge them into a single massive DataFrame for that category.

### Snippet 2: Unified Loading
```python
    def load_all_datasets(self):
        """Loads enrolment, demographic, and biometric datasets."""
        datasets = {}
        
        # Enrolment
        print("Loading Enrolment Data...")
        enrolment_df = self.load_csvs("api_data_aadhar_enrolment")
        datasets['enrolment'] = enrolment_df
        
        # Demographic Update
        print("Loading Demographic Update Data...")
        demo_df = self.load_csvs("api_data_aadhar_demographic")
        datasets['demographic'] = demo_df
        
        # ... (Biometric loading) ...
        
        return datasets
```
**Explanation:**
This high-level function acts as the entry point for data ingestion.
1.  It calls `load_csvs` for each of the three specific data folders.
2.  It packages them into a dictionary (`datasets`) which is then passed to the processing pipeline.
