# Aadhaar Governance & Oversight Analytics System

A professional-grade analytical framework for monitoring Aadhaar ecosystem behaviour, detecting irregularities, and ensuring data integrity.

## Overview

This system processes anonymised Aadhaar datasets (Enrolment, Demographic Updates, Biometric Updates) to provide:
- **Behavioural Baselines**: Modeling normal system behaviour using historical trends.
- **Anomaly Detection**: Multi-layered detection using Statistical Z-scores, Isolation Forest, and Local Outlier Factor (LOF).
- **Advanced Analytics**: Stability scoring, peer-group comparisons, and cross-dataset triangulation.
- **Interactive Dashboard**: A governance-focused UI for administrative decision support.

## Project Structure

```
aadhar/
├── datasets/               # Raw data folders
├── output/                 # Processed data and results
├── src/                    # Source code
│   ├── data_loader.py      # Data ingestion
│   ├── preprocessing.py    # Cleaning and feature engineering
│   ├── baseline.py         # Baseline modeling
│   ├── anomaly_detection.py# ML and Statistical detection
│   └── analytics.py        # Advanced metrics
├── ui/                     # User Interface
│   └── app.py              # Streamlit dashboard
├── run_pipeline.py         # Main execution script
├── requirements.txt        # Dependencies
└── README.md               # Documentation
```

## Installation

1.  Ensure Python 3.8+ is installed.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Run the Data Pipeline
Process the raw data, train models, and generate analytical outputs:
```bash
python run_pipeline.py
```
This will create processed CSV files in the `output/` directory.

### 2. Launch the Dashboard
Start the interactive governance dashboard:
```bash
streamlit run ui/app.py
```
Open the provided local URL (usually `http://localhost:8501`) in your browser.

## Methodology

-   **Baselines**: Calculated using a 30-day rolling window to account for local trends.
-   **Anomaly Severity**: derived from a consensus of Z-score (magnitude) and ML outlier scores.
-   **Stability Score**: 0-100 metric indicating the volatility of a region's operations (Higher = More Stable).

## Disclaimer
This tool is for analytical support only. Flags indicate statistical deviations, not necessarily fraud. All findings require on-ground verification.
