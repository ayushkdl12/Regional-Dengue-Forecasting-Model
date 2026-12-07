"""
Nepal Dengue Outbreak Prediction System - Streamlit Dashboard
==============================================================

A comprehensive interactive dashboard for monitoring, predicting, and
forecasting dengue outbreaks across all 77 districts of Nepal.

Features:
    - Home page with key metrics and overview
    - Dataset viewer with filtering
    - Weather trends visualizations
    - Prediction results display
    - Interactive risk map (choropleth)
    - Feature importance chart
    - Forecasting display
    - Download results (CSV, Excel)
    - Dark mode toggle
    - Responsive UI

Usage:
    streamlit run src/dashboard/app.py
"""

import os
import json
import pickle
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import folium
from streamlit_folium import st_folium

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

# Nepal district coordinates (approximate centroids)
DISTRICT_COORDS = {
    "Ilam": (26.9333, 87.9333), "Jhapa": (26.6333, 87.7333),
    "Morang": (26.5333, 87.3333), "Sunsari": (26.7333, 87.3333),
    "Dhankuta": (27.0333, 87.3333), "Terhathum": (27.1333, 87.1333),
    "Sankhuwasabha": (27.2333, 87.2333), "Bhojpur": (27.0333, 87.0333),
    "Khotang": (27.0333, 86.7333), "Okhaldhunga": (27.1333, 86.4333),
    "Udayapur": (27.2333, 86.7333), "Solukhumbu": (27.3333, 86.5333),
    "Saptari": (26.5333, 86.4333), "Siraha": (26.4333, 86.2333),
    "Dhanusa": (26.4333, 85.9333), "Mahottari": (26.5333, 85.7333),
    "Sarlahi": (26.6333, 85.5333), "Rautahat": (26.7333, 85.3333),
    "Bara": (26.8333, 85.1333), "Parsa": (26.9333, 85.0333),
    "Kathmandu": (27.7172, 85.3240), "Lalitpur": (27.6667, 85.3167),
    "Bhaktapur": (27.6667, 85.4167), "Nuwakot": (27.7333, 85.5333),
    "Kavrepalanchok": (27.6333, 85.6333), "Rasuwa": (27.8333, 85.3333),
    "Dhading": (27.8333, 85.1333), "Makwanpur": (27.5333, 85.1333),
    "Chitwan": (27.4333, 84.3333), "Nawalparasi": (27.5333, 84.1333),
    "Rupandehi": (27.5333, 83.4333), "Palpa": (27.4333, 83.2333),
    "Gorkha": (28.0333, 84.6333), "Lamjung": (28.1333, 84.3333),
    "Tanahu": (28.0333, 84.1333), "Kaski": (28.2333, 83.9333),
    "Syangja": (28.1333, 83.7333), "Parbat": (28.0333, 83.5333),
    "Baglung": (28.0333, 83.3333), "Myagdi": (28.0333, 83.1333),
    "Nawalpur": (28.1333, 83.0333), "Rolpa": (28.1333, 82.8333),
    "Rukum": (28.2333, 82.6333), "Pyuthan": (28.1333, 82.4333),
    "Arghakhanchi": (27.9333, 83.1333), "Gulmi": (27.9333, 83.3333),
    "Kapilvastu": (27.5333, 83.0333), "Lumbini": (27.4333, 83.2333),
    "Banke": (27.6333, 81.6333), "Bardiya": (27.7333, 81.4333),
    "Dang": (27.8333, 81.7333), "Surkhet": (28.6333, 81.6333),
    "Dailekh": (28.7333, 81.8333), "Jajarkot": (28.7333, 82.1333),
    "Salyan": (28.5333, 82.3333), "Kalikot": (28.8333, 82.0333),
    "Jumla": (29.0333, 82.2333), "Mugu": (29.3333, 81.8333),
    "Humla": (29.5333, 81.5333), "Dolpa": (28.9333, 82.8333),
    "Doti": (29.0333, 80.6333), "Achham": (29.1333, 80.8333),
    "Bajura": (29.2333, 81.1333), "Baitadi": (29.2333, 80.5333),
    "Darchula": (29.3333, 80.3333), "Kanchanpur": (28.9333, 80.1333),
    "Kailali": (28.8333, 80.4333), "Bajhang": (29.3333, 81.3333),
}

PROVINCE_NAMES = {
    1: "Province 1 (Koshi)", 2: "Province 2 (Madhesh)", 3: "Province 3 (Bagmati)",
    4: "Province 4 (Gandaki)", 5: "Province 5 (Lumbini)", 6: "Province 6 (Karnali)",
    7: "Province 7 (Sudurpashchim)",
}

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
def set_page_config():
    """Configure the Streamlit page settings."""
    st.set_page_config(
        page_title="Nepal Dengue Outbreak Prediction",
        page_icon="🦟",
        layout="wide",
        initial_sidebar_state="expanded",
    )


# ---------------------------------------------------------------------------
# Dark Mode Toggle
# ---------------------------------------------------------------------------
def toggle_dark_mode():
    """Add a dark mode toggle in the sidebar and return the current state."""
    dark_mode = st.sidebar.checkbox("🌙 Dark Mode", value=False)
    if dark_mode:
        st.markdown(
            """
            <style>
            .stApp { background-color: #1a1a2e; color: #e0e0e0; }
            .stMarkdown { color: #e0e0e0; }
            .stDataFrame { background-color: #16213e; color: #e0e0e0; }
            .stPlotlyChart { background-color: #16213e; }
            .stBokehChart { background-color: #16213e; }
            section[data-testid="stSidebar"] { background-color: #1a1a2e; }
            .css-1d391kg { background-color: #1a1a2e; }
            .stMetric { background-color: #16213e; }
            .stAlert { background-color: #16213e; }
            </style>
            """,
            unsafe_allow_html=True,
        )
    return dark_mode


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600)
def load_data():
    """Load all processed data files from data/processed/."""
    cases = pd.read_csv(DATA_DIR / "dengue_cases.csv")
    weather = pd.read_csv(DATA_DIR / "weather_data.csv")
    merged = pd.read_csv(DATA_DIR / "merged_data.csv")
    feature_importance = pd.read_csv(DATA_DIR / "feature_importance.csv")
    predictions = pd.read_csv(DATA_DIR / "predictions.csv")
    forecast = pd.read_csv(DATA_DIR / "forecast.csv")

    # Parse dates
    for df in [cases, weather, merged, predictions, forecast]:
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")

    return cases, weather, merged, feature_importance, predictions, forecast


@st.cache_data(ttl=3600)
def load_model():
    """Load the trained model and metadata."""
    model_path = MODELS_DIR / "sklearn_model.pkl"
    metadata_path = MODELS_DIR / "model_metadata.json"

    model = None
    metadata = {}

    if model_path.exists():
        with open(model_path, "rb") as f:
            model = pickle.load(f)

    if metadata_path.exists():
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

    return model, metadata


# ---------------------------------------------------------------------------
# Sidebar Filters
# ---------------------------------------------------------------------------
def render_filters(cases_df):
    """Render filter widgets in the sidebar and return selected filter values."""
    st.sidebar.header("🔍 Filters")

    provinces = sorted(cases_df["province"].unique())
    province_names = [PROVINCE_NAMES.get(p, f"Province {p}") for p in provinces]
    province_map = dict(zip(province_names, provinces))

    selected_province_names = st.sidebar.multiselect(
        "Province",
        options=province_names,
        default=province_names,
    )
    selected_provinces = [province_map[n] for n in selected_province_names]

    filtered = cases_df[cases_df["province"].isin(selected_provinces)]
    districts = sorted(filtered["district"].unique())
    selected_districts = st.sidebar.multiselect(
        "District",
        options=districts,
        default=districts,
    )

    if filtered["date"].notna().any():
        min_date = filtered["date"].min()
        max_date = filtered["date"].max()
        date_range = st.sidebar.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
    else:
        date_range = (dt.date(2018, 1, 1), dt.date(2025, 7, 1))

    return selected_provinces, selected_districts, date_range


# ---------------------------------------------------------------------------
# Home Page
# ---------------------------------------------------------------------------
def render_home(cases, weather, merged):
    """Render the home/overview page with key metrics and summary."""
    st.title("🦟 Nepal Dengue Outbreak Prediction System")
    st.markdown(
        "**A research-grade machine learning pipeline for predicting dengue outbreaks "
        "across all 77 districts of Nepal using historical case data, weather, "
        "population, and environmental factors.**"
    )
    st.divider()

    # Key Metrics
    total_cases = int(cases["cases"].sum()) if "cases" in cases.columns else 0
    total_deaths = int(cases["deaths"].sum()) if "deaths" in cases.columns else 0
    total_districts = cases["district"].nunique() if "district" in cases.columns else 0
    date_range_str = f"{cases['date'].min().strftime('%Y-%m')} to {cases['date'].max().strftime('%Y-%m')}" if cases["date"].notna().any() else "N/A"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Cases", f"{total_cases:,}")
    col2.metric("Total Deaths", f"{total_deaths:,}")
    col3.metric("Districts Covered", total_districts)
    col4.metric("Data Period", date_range_str)

    st.divider()

    # Overview tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📈 Trends", "🗺️ Map", "⚙️ About"])

    with tab1:
        st.subheader("System Overview")
        st.markdown(
            """
            This dashboard provides an interactive interface for exploring dengue
            outbreak data across Nepal, visualizing weather trends, running
            predictions, and downloading results.

            **Data Sources:**
            - Processed dengue case data (2018-2025)
            - Weather data (temperature, humidity, rainfall)
            - ML/DL model predictions and forecasts

            **Navigation:** Use the sidebar to switch between pages.
            """
        )

        # Province summary table
        if "province" in cases.columns:
            prov_summary = (
                cases.groupby("province")
                .agg(
                    total_cases=("cases", "sum"),
                    total_deaths=("deaths", "sum"),
                    avg_cases=("cases", "mean"),
                    districts=("district", "nunique"),
                )
                .reset_index()
            )
            prov_summary["province_name"] = prov_summary["province"].map(PROVINCE_NAMES)
            prov_summary = prov_summary.sort_values("total_cases", ascending=False)
            st.dataframe(prov_summary, use_container_width=True)

    with tab2:
        st.subheader("Monthly Case Trends")
        if "date" in cases.columns and cases["date"].notna().any():
            monthly = (
                cases.groupby(cases["date"].dt.to_period("M"))["cases"]
                .sum()
                .reset_index()
            )
            monthly.columns = ["month", "total_cases"]
            monthly["month"] = monthly["month"].astype(str)
            fig = px.line(
                monthly,
                x="month",
                y="total_cases",
                title="Monthly Dengue Cases Over Time",
                labels={"total_cases": "Total Cases", "month": "Month"},
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("District Risk Overview")
        if "district" in cases.columns:
            district_summary = (
                cases.groupby("district")["cases"]
                .sum()
                .reset_index()
                .sort_values("cases", ascending=False)
            )
            fig = px.bar(
                district_summary.head(20),
                x="district",
                y="cases",
                title="Top 20 Districts by Total Cases",
                labels={"cases": "Total Cases", "district": "District"},
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.subheader("About This System")
        st.markdown(
            """
            ### Nepal Dengue Outbreak Prediction System

            **Purpose:** Predict and forecast dengue outbreaks across Nepal's 77 districts
            to enable proactive public health interventions.

            **Technologies:**
            - Machine Learning: Random Forest, XGBoost
            - Deep Learning: LSTM, Transformers
            - Weather Integration: ECMWF, Open-Meteo
            - Geospatial: Folium, GeoJSON

            **Pipeline Stages:**
            1. Data Collection (weather, cases, population)
            2. Preprocessing & Feature Engineering
            3. Model Training & Evaluation
            4. Prediction & Forecasting
            5. Dashboard Visualization

            **Version:** 1.0.0
            """
        )


# ---------------------------------------------------------------------------
# Dataset Viewer Page
# ---------------------------------------------------------------------------
def render_dataset_viewer(merged_df):
    """Render the dataset viewer page with pagination and column selection."""
    st.title("📋 Dataset Viewer")
    st.markdown("Explore the processed dengue dataset with filtering and pagination.")

    st.sidebar.header("Dataset Options")
    page_size = st.sidebar.selectbox("Rows per page", [10, 25, 50, 100], index=1)
    columns_to_show = st.sidebar.multiselect(
        "Columns",
        options=merged_df.columns.tolist(),
        default=merged_df.columns.tolist()[:8],
    )

    if columns_to_show:
        display_df = merged_df[columns_to_show]
    else:
        display_df = merged_df

    st.dataframe(display_df, use_container_width=True)

    # Download buttons
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="📥 Download CSV",
            data=display_df.to_csv(index=False),
            file_name="dataset_view.csv",
            mime="text/csv",
        )
    with col2:
        st.download_button(
            label="📥 Download Excel",
            data=display_df.to_excel(index=False, engine="openpyxl"),
            file_name="dataset_view.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


# ---------------------------------------------------------------------------
# Weather Trends Page
# ---------------------------------------------------------------------------
def render_weather_trends(weather_df):
    """Render weather trends visualizations."""
    st.title("🌤️ Weather Trends")

    if weather_df.empty or "date" not in weather_df.columns:
        st.warning("No weather data available.")
        return

    st.sidebar.header("Weather Options")
    metric = st.sidebar.selectbox(
        "Weather Metric",
        ["temperature", "humidity", "rainfall_mm", "wind_speed"],
        index=0,
    )

    provinces = sorted(weather_df["province"].unique()) if "province" in weather_df.columns else []
    selected_provinces = st.sidebar.multiselect(
        "Provinces",
        options=provinces,
        default=provinces[:3] if len(provinces) >= 3 else provinces,
    )

    filtered = weather_df[weather_df["province"].isin(selected_provinces)]

    # Time series plot
    if "date" in filtered.columns and not filtered.empty:
        monthly_weather = (
            filtered.groupby([filtered["date"].dt.to_period("M"), "province"])[metric]
            .mean()
            .reset_index()
        )
        monthly_weather.columns = ["month", "province", "value"]
        monthly_weather["month"] = monthly_weather["month"].astype(str)

        fig = px.line(
            monthly_weather,
            x="month",
            y="value",
            color="province",
            title=f"Monthly {metric.replace('_', ' ').title()} Trends",
            labels={"value": metric.replace("_", " ").title(), "month": "Month"},
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Distribution plot
    st.subheader(f"{metric.replace('_', ' ').title()} Distribution")
    fig2 = px.histogram(
        filtered,
        x=metric,
        nbins=50,
        title=f"Distribution of {metric.replace('_', ' ').title()}",
        template="plotly_white",
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Heatmap by month
    if "month" in filtered.columns:
        monthly_avg = (
            filtered.groupby(["province", "month"])[metric]
            .mean()
            .reset_index()
        )
        pivot = monthly_avg.pivot(index="province", columns="month", values="value")
        fig3 = px.imshow(
            pivot,
            title=f"{metric.replace('_', ' ').title()} Heatmap by Province and Month",
            labels=dict(color=metric.replace("_", " ").title()),
            template="plotly_white",
        )
        st.plotly_chart(fig3, use_container_width=True)


# ---------------------------------------------------------------------------
# Prediction Page
# ---------------------------------------------------------------------------
def render_predictions(predictions_df):
    """Render the prediction results page."""
    st.title("🎯 Prediction Results")

    if predictions_df.empty:
        st.warning("No prediction data available.")
        return

    st.sidebar.header("Prediction Options")
    risk_levels = predictions_df["risk_level"].unique().tolist() if "risk_level" in predictions_df.columns else []
    selected_risks = st.sidebar.multiselect("Risk Level", risk_levels, default=risk_levels)

    filtered = predictions_df
    if selected_risks:
        filtered = filtered[filtered["risk_level"].isin(selected_risks)]

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Predicted Cases", f"{int(filtered['predicted_cases'].sum()):,}")
    col2.metric("Avg Predicted Cases", f"{filtered['predicted_cases'].mean():.1f}")
    col3.metric("High Risk Districts", len(filtered[filtered["risk_level"] == "High"]))
    col4.metric("Critical Risk Districts", len(filtered[filtered["risk_level"] == "Critical"]))

    st.divider()

    # Prediction table
    st.subheader("Prediction Details")
    st.dataframe(filtered, use_container_width=True)

    # Prediction by province
    if "province" in filtered.columns:
        st.subheader("Predictions by Province")
        prov_pred = (
            filtered.groupby("province")
            .agg(
                total_predicted=("predicted_cases", "sum"),
                avg_predicted=("predicted_cases", "mean"),
                max_predicted=("predicted_cases", "max"),
            )
            .reset_index()
        )
        prov_pred["province_name"] = prov_pred["province"].map(PROVINCE_NAMES)
        fig = px.bar(
            prov_pred,
            x="province_name",
            y="total_predicted",
            title="Total Predicted Cases by Province",
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Prediction by risk level
    if "risk_level" in filtered.columns:
        st.subheader("Risk Level Distribution")
        risk_counts = filtered["risk_level"].value_counts().reset_index()
        risk_counts.columns = ["risk_level", "count"]
        fig2 = px.pie(
            risk_counts,
            values="count",
            names="risk_level",
            title="Prediction Risk Level Distribution",
            color="risk_level",
            color_discrete_map={
                "Low": "#2ecc71",
                "Medium": "#f39c12",
                "High": "#e74c3c",
                "Critical": "#8e44ad",
            },
        )
        st.plotly_chart(fig2, use_container_width=True)


# ---------------------------------------------------------------------------
# Risk Map Page
# ---------------------------------------------------------------------------
def render_risk_map(cases_df):
    """Render an interactive choropleth risk map using folium."""
    st.title("🗺️ Risk Map")

    if cases_df.empty or "district" not in cases_df.columns:
        st.warning("No case data available for the map.")
        return

    st.sidebar.header("Map Options")
    map_metric = st.sidebar.selectbox(
        "Map Metric",
        ["cases", "deaths", "active"],
        index=0,
    )

    # Aggregate by district
    district_agg = (
        cases_df.groupby("district")[map_metric]
        .sum()
        .reset_index()
        .sort_values(map_metric, ascending=False)
    )

    # Create folium map
    m = folium.Map(
        location=[28.3949, 84.1240],
        zoom_start=7,
        tiles="CartoDB dark_matter",
    )

    # Add district markers
    for _, row in district_agg.iterrows():
        district_name = row["district"]
        value = row[map_metric]
        coords = DISTRICT_COORDS.get(district_name)

        if coords is not None:
            # Color based on value
            if value == 0:
                color = "green"
            elif value < district_agg[map_metric].quantile(0.25):
                color = "blue"
            elif value < district_agg[map_metric].quantile(0.5):
                color = "orange"
            elif value < district_agg[map_metric].quantile(0.75):
                color = "red"
            else:
                color = "darkred"

            folium.CircleMarker(
                location=coords,
                radius=max(3, min(15, value / 50)),
                popup=f"<b>{district_name}</b><br>{map_metric}: {int(value)}",
                tooltip=f"{district_name}: {int(value)}",
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.7,
            ).add_to(m)

    # Add a legend
    legend_html = """
    <div style="position: fixed; bottom: 50px; left: 50px; z-index:1000; 
         background-color: white; padding: 10px; border-radius: 5px;
         border: 2px solid grey; font-size: 14px;">
    <b>Risk Level</b><br>
    <i style="background: green; width: 12px; height: 12px; display: inline-block; border-radius: 50%;"></i> No cases<br>
    <i style="background: blue; width: 12px; height: 12px; display: inline-block; border-radius: 50%;"></i> Low<br>
    <i style="background: orange; width: 12px; height: 12px; display: inline-block; border-radius: 50%;"></i> Medium<br>
    <i style="background: red; width: 12px; height: 12px; display: inline-block; border-radius: 50%;"></i> High<br>
    <i style="background: darkred; width: 12px; height: 12px; display: inline-block; border-radius: 50%;"></i> Critical<br>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    st_folium(m, width=None, height=600)

    # District ranking table
    st.subheader("District Risk Ranking")
    st.dataframe(district_agg, use_container_width=True)


# ---------------------------------------------------------------------------
# Feature Importance Page
# ---------------------------------------------------------------------------
def render_feature_importance(fi_df):
    """Render the feature importance chart."""
    st.title("📊 Feature Importance")

    if fi_df.empty:
        st.warning("No feature importance data available.")
        return

    st.markdown("Feature importance scores from the trained model.")

    # Horizontal bar chart
    fig = px.bar(
        fi_df,
        x="importance",
        y="feature",
        orientation="h",
        title="Feature Importance Ranking",
        labels={"importance": "Importance Score", "feature": "Feature"},
        color="importance",
        color_continuous_scale="Viridis",
        template="plotly_white",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    # Top features table
    st.subheader("Top 10 Features")
    st.dataframe(fi_df.head(10), use_container_width=True)

    # Download
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="📥 Download Feature Importance (CSV)",
            data=fi_df.to_csv(index=False),
            file_name="feature_importance.csv",
            mime="text/csv",
        )
    with col2:
        st.download_button(
            label="📥 Download Feature Importance (Excel)",
            data=fi_df.to_excel(index=False, engine="openpyxl"),
            file_name="feature_importance.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


# ---------------------------------------------------------------------------
# Forecasting Page
# ---------------------------------------------------------------------------
def render_forecast(forecast_df):
    """Render the forecasting display page."""
    st.title("📅 Forecasting")

    if forecast_df.empty:
        st.warning("No forecast data available.")
        return

    st.sidebar.header("Forecast Options")
    districts = sorted(forecast_df["district"].unique()) if "district" in forecast_df.columns else []
    selected_districts = st.sidebar.multiselect(
        "Districts",
        options=districts,
        default=districts[:5] if len(districts) >= 5 else districts,
    )

    filtered = forecast_df[forecast_df["district"].isin(selected_districts)]

    # Forecast time series
    if "date" in filtered.columns and not filtered.empty:
        fig = go.Figure()
        for district in selected_districts:
            district_data = filtered[filtered["district"] == district].sort_values("date")
            fig.add_trace(
                go.Scatter(
                    x=district_data["date"],
                    y=district_data["forecast_cases"],
                    mode="lines+markers",
                    name=district,
                )
            )
            # Add confidence interval
            fig.add_trace(
                go.Scatter(
                    x=district_data["date"],
                    y=district_data["forecast_upper"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=district_data["date"],
                    y=district_data["forecast_lower"],
                    mode="lines",
                    line=dict(width=0),
                    fillcolor="rgba(0,0,0,0.1)",
                    fill="tonexty",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        fig.update_layout(
            title="Forecasted Cases with Confidence Intervals",
            xaxis_title="Date",
            yaxis_title="Forecasted Cases",
            template="plotly_white",
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Forecast summary table
    st.subheader("Forecast Data")
    st.dataframe(filtered, use_container_width=True)

    # Download
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="📥 Download Forecast (CSV)",
            data=filtered.to_csv(index=False),
            file_name="forecast.csv",
            mime="text/csv",
        )
    with col2:
        st.download_button(
            label="📥 Download Forecast (Excel)",
            data=filtered.to_excel(index=False, engine="openpyxl"),
            file_name="forecast.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


# ---------------------------------------------------------------------------
# Download Results Page
# ---------------------------------------------------------------------------
def render_download(cases, weather, merged, predictions, forecast, fi):
    """Render the download results page."""
    st.title("📥 Download Results")
    st.markdown("Download processed data, predictions, and forecasts in CSV or Excel format.")

    datasets = {
        "Dengue Cases": cases,
        "Weather Data": weather,
        "Merged Data": merged,
        "Predictions": predictions,
        "Forecast": forecast,
        "Feature Importance": fi,
    }

    for name, df in datasets.items():
        if df is not None and not df.empty:
            st.subheader(f"{name}")
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label=f"📥 Download {name} as CSV",
                    data=df.to_csv(index=False),
                    file_name=f"{name.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                )
            with col2:
                st.download_button(
                    label=f"📥 Download {name} as Excel",
                    data=df.to_excel(index=False, engine="openpyxl"),
                    file_name=f"{name.lower().replace(' ', '_')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main():
    """Main entry point for the Streamlit dashboard application."""
    set_page_config()
    is_dark = toggle_dark_mode()

    st.sidebar.title("🦟 Dengue Dashboard")
    page = st.sidebar.radio(
        "Navigation",
        [
            "🏠 Home",
            "📋 Dataset Viewer",
            "🌤️ Weather Trends",
            "🎯 Predictions",
            "🗺️ Risk Map",
            "📊 Feature Importance",
            "📅 Forecasting",
            "📥 Download Results",
        ],
        index=0,
    )

    # Load data
    with st.spinner("Loading data..."):
        cases, weather, merged, fi, predictions, forecast = load_data()

    # Render selected page
    if page == "🏠 Home":
        render_home(cases, weather, merged)
    elif page == "📋 Dataset Viewer":
        render_dataset_viewer(merged)
    elif page == "🌤️ Weather Trends":
        render_weather_trends(weather)
    elif page == "🎯 Predictions":
        render_predictions(predictions)
    elif page == "🗺️ Risk Map":
        render_risk_map(cases)
    elif page == "📊 Feature Importance":
        render_feature_importance(fi)
    elif page == "📅 Forecasting":
        render_forecast(forecast)
    elif page == "📥 Download Results":
        render_download(cases, weather, merged, predictions, forecast, fi)


if __name__ == "__main__":
    main()
