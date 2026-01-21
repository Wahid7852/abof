import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    import src.analytics
    import importlib
    importlib.reload(src.analytics)
    from src.analytics import AdvancedAnalytics
    ANALYTICS_AVAILABLE = True
except ImportError:
    ANALYTICS_AVAILABLE = False

try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False

st.set_page_config(
    page_title="ABOF View",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_data():
    path = os.path.join(os.getcwd(), 'output', 'unified_processed.csv')
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    
    # Pre-cleaning: Remove commas from numeric columns if they were read as strings
    # This fixes the ArrowInvalid error when Streamlit tries to serialize '2,601' as a number
    for col in df.columns:
        if df[col].dtype == 'object':
            # Check if column is likely numeric but has commas (e.g. "1,234")
            # We skip known text columns
            if col not in ['state', 'district', 'anomaly_type', 'explanation', 'confidence_level', 'action_recommendation', 'date', 'day_name']:
                try:
                    # Attempt to clean and convert to float
                    # We check a sample value first to avoid unnecessary operations
                    sample = df[col].dropna().iloc[0] if not df[col].dropna().empty else ""
                    if isinstance(sample, str) and (sample.replace(',', '').replace('.', '').isdigit()):
                        df[col] = df[col].astype(str).str.replace(',', '').astype(float)
                except (ValueError, IndexError):
                    pass

    df['date'] = pd.to_datetime(df['date'])
    return df

def filter_data(df, state, date_range):
    filtered = df.copy()
    if state != 'All':
        filtered = filtered[filtered['state'] == state]
    
    if date_range:
        filtered = filtered[(filtered['date'].dt.date >= date_range[0]) & (filtered['date'].dt.date <= date_range[1])]
        
    return filtered

def main():
    st.title("Aadhaar Behavioural Oversight Framework (ABOF)")
    st.markdown("### ABOF View: Behavioural Analytics & Oversight Dashboard")
    
    df = load_data()
    if df is None:
        st.error("Unified dataset not found. Please run 'run_pipeline.py' first.")
        return

    with st.expander("ℹ️ About & Methodology", expanded=False):
        st.markdown("""
        **Purpose:** This dashboard provides oversight on Aadhaar enrolment, update, and biometric data to detect irregularities and ensure system integrity.
        
        **Data Sources:**
        - Enrolment Data
        - Demographic Update Data
        - Biometric Update Data
        
        **How it works:**
        - **Data Pipeline:** We clean and combine data from all sources into a unified view.
        - **Detection Methods:** 
            - *Statistical Checks*: Detects deviations from normal averages (e.g., sudden spikes).
            - *Pattern Recognition*: Uses advanced algorithms to find strange combinations of activities.
            - *Local Irregularity*: Identifies districts that are behaving very differently from their usual patterns.
        - **Explainability:** We analyze why an issue was flagged to provide you with a clear reason and recommended action.
        """)

    st.sidebar.header("Dashboard Controls")
    st.sidebar.info("Dataset selection is disabled. Unified analysis active.")
    
    st.sidebar.markdown("### 🤖 System Status")
    st.sidebar.success("✅ Active Monitoring: Statistical & Pattern Recognition")
    
    states = ['All'] + sorted(df['state'].unique().tolist())
    selected_state = st.sidebar.selectbox("Region (State)", states)
    
    min_date = df['date'].min().date()
    max_date = df['date'].max().date()

    st.sidebar.markdown("### 📊 Dataset Info")
    st.sidebar.info(
        f"**Range:** {min_date} to {max_date}\n\n"
        f"**Total Records:** {len(df):,}"
    )
    
    use_all_time = st.sidebar.checkbox("Include All Time", value=True)
    
    if use_all_time:
        date_range = (min_date, max_date)
    else:
        date_range = st.sidebar.date_input("Time Window", [min_date, max_date], min_value=min_date, max_value=max_date)
    
    age_cols = [c for c in df.columns if 'age' in c 
                and 'prop' not in c 
                and 'rolling' not in c 
                and 'volatility' not in c
                and 'pct_change' not in c
                and 'zscore' not in c
                and 'expected' not in c]
    
    age_suffixes = set()
    label_map = {
        '0_5': '0-5 Years',
        '5_17': '5-17 Years',
        '18_greater': '18+ Years',
        '17_': '18+ Years'
    }
    
    for c in age_cols:
        parts = c.split('_age_')
        if len(parts) > 1:
            raw_suffix = parts[1]
            age_suffixes.add(raw_suffix)
            
    def format_age_label(val):
        return label_map.get(val, val)

    selected_ages_raw = st.sidebar.multiselect("Age Group (View Filter)", sorted(list(age_suffixes)), 
                                           default=sorted(list(age_suffixes)),
                                           format_func=format_age_label)
    
    selected_age_cols = []
    for c in age_cols:
        parts = c.split('_age_')
        if len(parts) > 1 and parts[1] in selected_ages_raw:
            selected_age_cols.append(c)
    
    age_cols = selected_age_cols
    
    st.sidebar.subheader("Anomaly Filters")
    all_types = sorted(df['anomaly_type'].unique().tolist()) if 'anomaly_type' in df.columns else []
    default_types = [t for t in all_types if t != 'Normal']
    # Added key to force reset when types change
    selected_types = st.sidebar.multiselect("Anomaly Type", all_types, default=default_types if default_types else all_types, key='anom_type_selector_v2')
    
    confidence_levels = ['High', 'Medium', 'Low']
    # Added key to force reset
    selected_conf = st.sidebar.multiselect("Confidence Level", confidence_levels, default=['High', 'Medium', 'Low'], key='conf_level_selector_v2')

    if len(date_range) == 2:
        df_filtered = filter_data(df, selected_state, date_range)
    else:
        df_filtered = df.copy()
        
    tabs = st.tabs([
        "System Overview", 
        "Behavioural Trends", 
        "Anomaly Monitor", 
        "Stability Analysis", 
        "Demographic Behaviour", 
        "Cross-Dataset Consistency",
        "Explainability",
        "Predictive Analytics"
    ])
    
    with tabs[0]:
        st.subheader("System Overview")
        
        total_vol = df_filtered['system_total_volume'].sum()
        avg_daily = df_filtered.groupby('date')['system_total_volume'].sum().mean()
        
        anom_subset = df_filtered[
            (df_filtered['is_anomaly'] == True) & 
            (df_filtered['anomaly_type'].isin(selected_types)) &
            (df_filtered['confidence_level'].isin(selected_conf))
        ].copy()
        active_anomalies = len(anom_subset)
        
        avg_stability = df_filtered['system_total_volume_stability_score'].mean() if 'system_total_volume_stability_score' in df_filtered.columns else 0
        
        st.markdown("### 📋 Daily Executive Briefing")
        
        last_date = df_filtered['date'].max()
        last_day_vol = df_filtered[df_filtered['date'] == last_date]['system_total_volume'].sum() if not df_filtered.empty else 0
        
        trend_arrow = "⬆️" if last_day_vol > avg_daily else "⬇️"
        trend_pct = ((last_day_vol - avg_daily) / avg_daily * 100) if avg_daily > 0 else 0
        
        if not df_filtered.empty:
            top_state_row = df_filtered.groupby('state')['system_total_volume'].sum().sort_values(ascending=False).head(1)
            top_state_name = top_state_row.index[0] if not top_state_row.empty else "N/A"
        else:
            top_state_name = "N/A"
            
        critical_count = len(anom_subset[anom_subset['confidence_level'] == 'High'])
        
        briefing_text = f"""
        **Status Report:**
        - **Activity Trend:** Activity on **{last_date.date()}** is **{trend_arrow} {abs(trend_pct):.1f}%** compared to the average.
        - **Key Driver:** **{top_state_name}** is contributing the highest volume in this period.
        - **Attention Needed:** There are **{critical_count}** High-Severity irregularities detected that require immediate review.
        """
        st.info(briefing_text)
        
        st.markdown("---")
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Activity Volume", f"{total_vol:,.0f}")
        c2.metric("Avg Daily Volume", f"{avg_daily:,.0f}")
        c3.metric("Active Irregularities", f"{active_anomalies}", delta_color="inverse")
        c4.metric("Stability Index", f"{avg_stability:.1f}%")
        
        col_chart, col_risk = st.columns([2, 1])
        
        with col_chart:
            st.markdown("#### Active Irregularity Counts by Severity")
            if not anom_subset.empty:
                severity_counts = anom_subset['confidence_level'].value_counts().reset_index()
                severity_counts.columns = ['Severity', 'Count']
                fig_sev = px.bar(severity_counts, x='Severity', y='Count', color='Severity', 
                                 color_discrete_map={'High': 'red', 'Medium': 'orange', 'Low': 'blue'})
                st.plotly_chart(fig_sev, width="stretch")
                st.caption("High severity requires immediate attention.")
            else:
                st.info("No active irregularities matching criteria.")

        with col_risk:
            st.markdown("#### 🚨 Top Districts Needing Attention")
            if not anom_subset.empty:
                risky_districts = anom_subset.groupby(['state', 'district']).agg({
                    'anomaly_score': 'max',
                    'confidence_level': lambda x: 'High' if 'High' in x.values else 'Medium'
                }).reset_index().sort_values('anomaly_score', ascending=False).head(5)
                st.dataframe(risky_districts, hide_index=True, width="stretch")
            else:
                st.success("No risky districts identified.")

    with tabs[1]:
        st.subheader("Behavioural Trends")
        
        daily_agg = df_filtered.groupby('date').agg({
            'system_total_volume': 'sum',
            'enrolment_total_count': 'sum',
            'demographic_total_count': 'sum',
            'biometric_total_count': 'sum',
            'system_total_volume_expected_min': 'sum',
            'system_total_volume_expected_max': 'sum'
        }).reset_index()
        
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(x=daily_agg['date'], y=daily_agg['enrolment_total_count'], name='Enrolment'))
        fig_trend.add_trace(go.Scatter(x=daily_agg['date'], y=daily_agg['demographic_total_count'], name='Demographic Update'))
        fig_trend.add_trace(go.Scatter(x=daily_agg['date'], y=daily_agg['biometric_total_count'], name='Biometric Update'))
        fig_trend.update_layout(title="Activity Volume by Type", xaxis_title="Date", yaxis_title="Volume")
        st.plotly_chart(fig_trend, width="stretch")
        st.info("""
        **What this shows:** Daily volume of Enrolments, Demographic Updates, and Biometric Updates over time.
        **Interpretation:** Look for sudden spikes or drops in specific activity types. Correlated movements (all moving together) are usually normal, while divergent movements (e.g., only Biometric spikes) may indicate specific campaign effects or data issues.
        """)
        
        st.markdown("#### Baseline vs. Observed (System Total)")
        fig_base = go.Figure()
        fig_base.add_trace(go.Scatter(
            x=daily_agg['date'], y=daily_agg['system_total_volume_expected_max'],
            mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip'
        ))
        fig_base.add_trace(go.Scatter(
            x=daily_agg['date'], y=daily_agg['system_total_volume_expected_min'],
            mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(0,100,80,0.2)',
            name='Expected Range'
        ))
        fig_base.add_trace(go.Scatter(
            x=daily_agg['date'], y=daily_agg['system_total_volume'],
            mode='lines+markers', name='Observed Volume', line=dict(color='black')
        ))
        st.plotly_chart(fig_base, width="stretch")
        st.info("""
        **What this shows:** The actual observed total volume (black line) compared against the expected normal range (green shaded area).
        **Interpretation:** Points falling outside the green shaded area are statistical anomalies. If the black line consistently stays above the green area, it suggests a sustained surge in activity beyond historical norms.
        """)

        if STATSMODELS_AVAILABLE and len(daily_agg) > 14:
            st.markdown("#### Trend & Seasonality")
            try:
                ts_df = daily_agg.set_index('date').sort_index()
                result = seasonal_decompose(ts_df['system_total_volume'], model='additive', period=7)
                
                fig_decomp = go.Figure()
                fig_decomp.add_trace(go.Scatter(x=result.trend.index, y=result.trend, name='Trend'))
                fig_decomp.add_trace(go.Scatter(x=result.seasonal.index, y=result.seasonal, name='Seasonality'))
                fig_decomp.add_trace(go.Scatter(x=result.resid.index, y=result.resid, name='Residuals'))
                fig_decomp.update_layout(title="Behavioural Components (Trend, Seasonality, Residuals)", xaxis_title="Date")
                st.plotly_chart(fig_decomp, width="stretch")
            except Exception as e:
                st.info(f"Could not perform decomposition: {e}")

        st.markdown("#### Operational Patterns (Day of Week)")
        df_filtered['day_name'] = df_filtered['date'].dt.day_name()
        days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        dow_agg = df_filtered.groupby('day_name')['system_total_volume'].mean().reindex(days_order).reset_index()
        
        fig_dow = px.bar(dow_agg, x='day_name', y='system_total_volume', title="Average Volume by Day of Week")
        st.plotly_chart(fig_dow, width="stretch")
        st.info("**What this shows:** Average activity level for each day of the week. Helps identify weekend spikes or unusual working day drops.")

    with tabs[2]:
        st.subheader("Irregularity Monitor")
        
        st.markdown("#### Regional Activity Heatmap")
        heatmap_data = df_filtered.groupby(['state', 'date'])['system_total_volume'].sum().reset_index()
        fig_heat = px.density_heatmap(heatmap_data, x='date', y='state', z='system_total_volume',
                                      title="Activity Heatmap (Brighter = More Activity)", color_continuous_scale='Viridis')
        st.plotly_chart(fig_heat, width="stretch")
        st.info("""
        **What this shows:** A heatmap of activity volume across different states (y-axis) over time (x-axis). Brighter/Yellower colors indicate higher volume.
        **Interpretation:** Use this to spot regional hotspots. If one state suddenly lights up yellow/green while others remain dark blue/purple, it indicates a localized surge in activity.
        """)
        
        st.markdown("#### Detected Irregularities")
        
        df_anomalies = anom_subset.copy()
        df_anomalies.rename(columns={
            'anomaly_type': 'Irregularity Type',
            'confidence_level': 'Severity',
            'anomaly_score': 'Risk Score',
            'date': 'Date'
        }, inplace=True)

        if 'Irregularity Type' in df_anomalies.columns:
            df_anomalies['Irregularity Type'] = df_anomalies['Irregularity Type'].replace({
                'Local Deviation': 'Detected by Local Outlier Factor',
                'Pattern Irregularity': 'Detected by Isolation Forest'
            })

        # Filter by risk severity if needed
        severity_filter = st.multiselect("Filter by Severity", ['High', 'Medium', 'Low'], default=['High', 'Medium', 'Low'], key="severity_filter_tab2")
        
        if not df_anomalies.empty:
            # Map internal severity to display severity if columns differ
            if 'Severity' in df_anomalies.columns:
                 df_display = df_anomalies[df_anomalies['Severity'].isin(severity_filter)].copy()
            else:
                 df_display = df_anomalies.copy()

            # Format large numbers for better readability
            # numeric_cols = df_display.select_dtypes(include=['float', 'int']).columns
            # for col in numeric_cols:
            #      if 'ID' not in col and 'Year' not in col and 'Risk Score' not in col:
            #          df_display[col] = df_display[col].apply(lambda x: f"{x:,.0f}" if x > 1000 else x)

            st.dataframe(
                df_display, 
                width="stretch", 
                height=400,
                column_config={
                    "Date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                    "Risk Score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=100, format="%d"),
                    "System Total Volume": st.column_config.NumberColumn("System Total Volume", format="%d"),
                    "Enrolment": st.column_config.NumberColumn("Enrolment", format="%d"),
                    "Update": st.column_config.NumberColumn("Update", format="%d"),
                }
            )
        else:
            st.info("No irregularities found matching the criteria.")

    with tabs[3]:
        st.subheader("Stability & Consistency")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Regional Stability Scores")
            if 'system_total_volume_stability_score' in df_filtered.columns:
                stability = df_filtered.groupby('state')['system_total_volume_stability_score'].mean().sort_values().reset_index()
                fig_stab = px.bar(stability, x='state', y='system_total_volume_stability_score', 
                                  title="Average Stability Score by State (Higher is Better)")
                st.plotly_chart(fig_stab, width="stretch")
                st.info("States with lower scores have erratic, unpredictable activity patterns.")
        
        with col2:
            st.markdown("#### Fluctuation Trends")
            if 'system_total_volume_volatility_7d' in df_filtered.columns:
                vol_trend = df_filtered.groupby('date')['system_total_volume_volatility_7d'].mean().reset_index()
                fig_vol = px.line(vol_trend, x='date', y='system_total_volume_volatility_7d', 
                                  title="System-wide Fluctuation Level (7-day)")
                st.plotly_chart(fig_vol, width="stretch")
                st.info("Spikes in this chart indicate periods where daily volumes were fluctuating wildly.")

    with tabs[4]:
        st.subheader("Demographic Behaviour Analysis")
        
        age_sums = {}
        for col in age_cols:
            age_sums[col] = df_filtered[col].sum()
            
        if age_sums:
            st.markdown("#### Age-wise Distributions")
            c1, c2 = st.columns(2)
            with c1:
                age_df = pd.DataFrame(list(age_sums.items()), columns=['Feature', 'Volume'])
                age_df['Group'] = age_df['Feature'].apply(lambda x: x.split('_age_')[-1] if '_age_' in x else x)
                
                fig_age = px.pie(age_df, values='Volume', names='Group', title="Aggregate Age Distribution")
                st.plotly_chart(fig_age, width="stretch")
                st.info("Breakdown of total volume by age group across all selected datasets.")
            
            with c2:
                st.markdown("#### Composition Shifts over Time")
                prop_cols = [c for c in df_filtered.columns if '_prop' in c and 'rolling' not in c and 'volatility' not in c]
                prop_trend = df_filtered.groupby('date')[prop_cols].mean().reset_index()
                
                rename_map = {}
                for c in prop_cols:
                    if '_age_' in c:
                        age_part = c.split('_age_')[-1].replace('_prop', '')
                        
                        if age_part in label_map:
                            age_part = label_map[age_part]
                            
                        if 'enrolment' in c:
                            prefix = 'Enrolment'
                        elif 'demographic' in c:
                            prefix = 'Demo'
                        elif 'biometric' in c:
                            prefix = 'Bio'
                        else:
                            prefix = 'Other'
                        
                        base_name = f"{prefix} {age_part}"
                        new_name = base_name
                        counter = 1
                        while new_name in rename_map.values():
                            new_name = f"{base_name} ({counter})"
                            counter += 1
                        
                        rename_map[c] = new_name
                    else:
                        rename_map[c] = c
                
                prop_trend = prop_trend.rename(columns=rename_map)
                
                fig_area = px.area(prop_trend, x='date', y=list(rename_map.values()), 
                                   title="Demographic Composition Evolution (Average Proportion)",
                                   labels={'value': 'Proportion', 'variable': 'Dataset & Group'})
                st.plotly_chart(fig_area, width="stretch")
                st.info("Shows how the mix of age groups and transaction types changes over time. Sudden widenings in one color band indicate a shift in user demographics.")
        else:
            st.info("No demographic breakdown available.")

    with tabs[5]:
        st.subheader("Dataset Alignment Check")
        
        st.markdown("#### Enrolment vs. Demographic vs. Biometric Alignment")
        cols_to_compare = ['enrolment_total_count', 'demographic_total_count', 'biometric_total_count']
        valid_cols = [c for c in cols_to_compare if c in df_filtered.columns]
        
        if len(valid_cols) > 1:
            fig_matrix = px.scatter_matrix(df_filtered, dimensions=valid_cols, color='state',
                                           title="Dataset Correlation Matrix", height=800)
            st.plotly_chart(fig_matrix, width="stretch")
            st.info("""
            **What this shows:** Scatter plots comparing different datasets against each other.
            **Interpretation:** 
            - **Diagonal Line:** If points form a straight diagonal line, it means the two datasets are highly correlated (e.g., as Enrolment goes up, Biometric also goes up).
            - **Scattered Cloud:** If points are all over the place, there is no relationship.
            - **Clusters:** Distinct groups of dots suggest different behavior patterns for different states (colors).
            """)
            
        st.markdown("#### Consistency Indicators")
        if 'bio_demo_ratio' in df_filtered.columns:
            p95 = df_filtered['bio_demo_ratio'].quantile(0.95)
            filtered_ratio = df_filtered[df_filtered['bio_demo_ratio'] <= p95]
            
            fig_ratio = px.histogram(filtered_ratio, x='bio_demo_ratio', nbins=50, 
                                     title=f"Distribution of Biometric vs Demographic Balance (Outliers > {p95:.1f} excluded)",
                                     marginal="box")
            st.plotly_chart(fig_ratio, width="stretch")
            st.info("The ratio of Biometric updates to Demographic updates. A very high or low ratio compared to the bell curve indicates an anomaly.")

    with tabs[6]:
        st.subheader("Irregularity Details & Risk")
        
        if anom_subset.empty:
            st.info("No irregularities to explain.")
        else:
            st.markdown("##### 🕵️ Drill-Down Filters")
            col_filter_1, col_filter_2 = st.columns(2)
            
            # 1. State Filter
            available_states = ['All'] + sorted(anom_subset['state'].unique().tolist())
            selected_drill_state = col_filter_1.selectbox("Filter by State", available_states, key="dd_state")
            
            # Filter subset by state
            if selected_drill_state != 'All':
                drill_subset = anom_subset[anom_subset['state'] == selected_drill_state].copy()
            else:
                drill_subset = anom_subset.copy()
            
            # 2. District Filter
            available_districts = ['All'] + sorted(drill_subset['district'].unique().tolist())
            selected_drill_district = col_filter_2.selectbox("Filter by District", available_districts, key="dd_dist")
            
            # Filter subset by district
            if selected_drill_district != 'All':
                drill_subset = drill_subset[drill_subset['district'] == selected_drill_district]
            
            # Sort for better UX (High Severity first, then Newest Date)
            severity_map = {'High': 0, 'Medium': 1, 'Low': 2}
            drill_subset['severity_rank'] = drill_subset['confidence_level'].map(severity_map)
            drill_subset = drill_subset.sort_values(['severity_rank', 'date'], ascending=[True, False])
            
            # Check if empty after filters
            if drill_subset.empty:
                 st.warning("No anomalies match the selected filters.")
                 # Stop execution for this tab if empty
                 row = None
            else:
                # Limit list size for performance and UX
                if len(drill_subset) > 500:
                    st.caption(f"⚠️ Showing top 500 priority issues out of {len(drill_subset)} matches. Refine filters to see others.")
                    drill_subset = drill_subset.head(500)
                
                # Create readable labels
                drill_subset['label'] = drill_subset.apply(
                    lambda x: f"[{x['confidence_level'].upper()}] {x['date'].date()} | {x['district']} | {x['anomaly_type']}", axis=1
                )
                
                selected_anom_label = st.selectbox(
                    f"Select Issue to Investigate ({len(drill_subset)} found)", 
                    drill_subset['label'],
                    key="dd_issue_select"
                )
                
                # Find the selected row
                row = drill_subset[drill_subset['label'] == selected_anom_label].iloc[0]
            
            if row is not None:
                st.markdown("---")
            
            st.markdown(f"### Issue Report: {row['district']}, {row['state']}")
            st.markdown(f"**Date:** {row['date'].date()}")
            
            c1, c2, c3 = st.columns(3)
            c1.metric("Severity", row['confidence_level'])
            c2.metric("Type", row['anomaly_type'])
            c3.metric("Deviation Score", f"{row['anomaly_score']:.1f}")
            
            st.markdown("#### 🔍 Why this happened")
            st.error(f"**Explanation:** {row['explanation']}")
            
            st.markdown("#### 🛡️ Recommended Action")
            action = row.get('action_recommendation')
            if pd.isna(action) or not action:
                sev = row['confidence_level']
                atype = row['anomaly_type']
                if sev == 'High':
                    action = f"URGENT: Immediate audit required for this {atype}."
                elif sev == 'Medium':
                    action = f"Investigate: Review operator logs for this {atype}."
                else:
                    action = "Monitor: Keep under observation for persistence."
            
            st.success(f"**Action:** {action}")

            st.markdown("#### ⚠️ Risk Assessment")
            risks = []
            if 'risk_high_demo_update' in row and row['risk_high_demo_update']:
                risks.append("⚠️ **High Demographic Updates:** Potential mass correction or fraud ring.")
            if 'risk_bio_mismatch' in row and row['risk_bio_mismatch']:
                risks.append("⚠️ **Biometric Mismatch:** Biometric updates disproportionately high compared to demographic updates.")
                
            if risks:
                for r in risks:
                    st.markdown(r)
            else:
                sev = row['confidence_level']
                if sev == 'High':
                    st.warning("⚠️ **High Risk:** Significant deviation suggests potential system misuse or data integrity failure.")
                elif sev == 'Medium':
                    st.info("⚠️ **Moderate Risk:** Irregular patterns detected. May indicate procedural errors.")
                else:
                    st.info("ℹ️ **Low Risk:** Minor statistical deviation. Likely operational noise.")
                
    with tabs[7]:
        st.subheader("Predictive Analytics & Forecasting")
        
        st.markdown("#### Future Volume Forecast")
        st.markdown("Predicts future system volume using **Holt-Winters Exponential Smoothing**. This helps in anticipating spikes.")
        
        forecast_options = {
            "1 Month": 30,
            "3 Months": 90,
            "6 Months": 180,
            "1 Year": 365
        }
        
        selected_period = st.select_slider(
            "Forecast Horizon", 
            options=list(forecast_options.keys()), 
            value="1 Month"
        )
        forecast_days = forecast_options[selected_period]

        col_vol, col_growth = st.columns(2)
        with col_vol:
            volatility = st.slider("Uncertainty Projection (Model Volatility Scale)", 0.0, 3.0, 1.0, 0.1, help="Scales the historical volatility found in the real data. 1.0 = Exact historical noise match.")
        with col_growth:
            growth_pct = st.slider("Stress Test: Growth Scenario (%)", -50, 50, 0, 5, help="Simulates 'What-If' scenarios on top of the data-driven baseline forecast.")
            growth = growth_pct / 100.0
        
        st.caption("Note: Forecasts longer than 60 days use weekly aggregation; longer than 1 year use monthly aggregation.")
        
        if st.button("Generate Data-Driven Forecast"):
            if ANALYTICS_AVAILABLE:
                analytics = AdvancedAnalytics()
                
                df_history = filter_data(df, selected_state, None)
                
                with st.spinner("Calibrating model on historical data..."):
                    forecast_df, metrics = analytics.predict_future_volume(
                        df_history, 
                        'system_total_volume', 
                        days=forecast_days,
                        volatility_scale=volatility,
                        growth_scenario=growth
                    )
                    
                if not forecast_df.empty:
                    if metrics:
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Model AIC (Goodness of Fit)", f"{metrics.get('aic', 0):.0f}", help="Lower is better. Measures how well the model fits the real historical data.")
                        
                        # Smart Volatility Formatting
                        resid_std = metrics.get('resid_std', 0)
                        vol_pct = metrics.get('volatility_pct', 0)
                        
                        if resid_std >= 1_000_000:
                            vol_str = f"±{resid_std/1_000_000:.2f}M"
                        elif resid_std >= 1_000:
                            vol_str = f"±{resid_std/1_000:.1f}K"
                        else:
                            vol_str = f"±{resid_std:.0f}"
                            
                        m2.metric("Historical Volatility", f"{vol_str} ({vol_pct:.1f}%)", help="Standard deviation of the residuals (noise) vs average volume.")
                        m3.metric("Model Type", metrics.get('model_type', 'Unknown'))
                    
                    hist_data = df_history.groupby('date')['system_total_volume'].sum().reset_index()
                    
                    fig_cast = go.Figure()
                    
                    fig_cast.add_trace(go.Scatter(x=hist_data['date'], y=hist_data['system_total_volume'], name='Historical Data', line=dict(color='blue')))
                    
                    if 'lower_ci' in forecast_df.columns and 'upper_ci' in forecast_df.columns:
                        fig_cast.add_trace(go.Scatter(
                            x=forecast_df.index.tolist() + forecast_df.index.tolist()[::-1],
                            y=forecast_df['upper_ci'].tolist() + forecast_df['lower_ci'].tolist()[::-1],
                            fill='toself',
                            fillcolor='rgba(255, 165, 0, 0.2)',
                            line=dict(color='rgba(255,165,0,0)'),
                            hoverinfo="skip",
                            showlegend=True,
                            name='95% Confidence Interval'
                        ))
                    
                    fig_cast.add_trace(go.Scatter(x=forecast_df.index, y=forecast_df['forecast'], name='Forecast', line=dict(dash='dash', color='orange', width=3)))
                    
                    fig_cast.update_layout(title=f"System Volume Forecast ({forecast_days} days ahead)", xaxis_title="Date", yaxis_title="Projected Volume")
                    st.plotly_chart(fig_cast, width="stretch")                    
                else:
                    days_found = df_history['date'].nunique()
                    error_msg = metrics.get('error', 'Unknown model error')
                    
                    if days_found < 14:
                        st.error(f"Insufficient data for forecasting. Found {days_found} days for '{selected_state}', but need at least 14 days of history.")
                    else:
                        st.error(f"Forecasting failed despite having {days_found} days of data. Technical Error: {error_msg}")
                        st.info("Try adjusting the 'Forecast Horizon' or selecting a different state.")
            else:
                st.error("Analytics module not loaded. Please check if 'statsmodels' is installed.")

if __name__ == "__main__":
    main()
