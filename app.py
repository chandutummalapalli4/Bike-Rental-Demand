"""
app.py
------
BoomBikes Demand Prediction — Streamlit web app.

Pages:
  - Home              : project overview
  - Explore Data      : interactive EDA charts
  - Predict Demand    : live prediction form
  - Model Insights     : model comparison + feature importance
  - About             : project / team info

Run with: streamlit run app.py
"""

import json
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="BoomBikes Demand Prediction",
    page_icon="🚲",
    layout="wide",
)

# ============================================================
# LOAD ARTIFACTS (cached so they only load once)
# ============================================================
@st.cache_resource
def load_model():
    model = joblib.load("models/bike_model.pkl")
    feature_columns = joblib.load("models/features.pkl")
    with open("models/metrics.json") as f:
        metrics = json.load(f)
    return model, feature_columns, metrics


@st.cache_data
def load_data():
    df = pd.read_csv("data/BoomBikes.csv")
    df["dteday"] = pd.to_datetime(df["dteday"], format="%d-%m-%Y")
    df["season_label"] = df["season"].map(
        {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
    )
    df["weather_label"] = df["weathersit"].map(
        {1: "Clear / Partly Cloudy", 2: "Mist / Cloudy",
         3: "Light Rain / Snow", 4: "Heavy Rain / Snow"}
    )
    df["weekday_label"] = df["weekday"].map(
        {0: "Sunday", 1: "Monday", 2: "Tuesday", 3: "Wednesday",
         4: "Thursday", 5: "Friday", 6: "Saturday"}
    )
    df["year_label"] = df["yr"].map({0: "2018", 1: "2019"})
    return df


model, feature_columns, metrics = load_model()
df = load_data()

SEASON_OPTIONS = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
WEATHER_OPTIONS = {
    1: "Clear / Partly Cloudy",
    2: "Mist / Cloudy",
    3: "Light Rain / Snow",
    4: "Heavy Rain / Snow",
}
WEEKDAY_OPTIONS = {0: "Sunday", 1: "Monday", 2: "Tuesday", 3: "Wednesday",
                   4: "Thursday", 5: "Friday", 6: "Saturday"}
MONTH_OPTIONS = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
                  7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
st.sidebar.title("🚲 BoomBikes")
st.sidebar.caption("Bike Demand Prediction System")

page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "📊 Explore Data", "🔮 Predict Demand", "🧠 Model Insights", "ℹ️ About"],
)

st.sidebar.markdown("---")
st.sidebar.metric("Model", metrics["best_model"])
st.sidebar.metric("Accuracy (R²)", f"{metrics['comparison'][metrics['best_model']]['r2']:.3f}")

# ============================================================
# HOME PAGE
# ============================================================
if page == "🏠 Home":
    st.title("🚲 BoomBikes — Bike Rental Demand Prediction")
    st.markdown(
        "A machine learning web app that predicts daily bike rental demand "
        "based on weather and seasonal conditions, built for **BoomBikes**, "
        "a bike-sharing company looking to plan inventory and operations."
    )

    st.markdown("### Business Problem")
    st.info(
        "BoomBikes wants to understand which factors drive bike rental "
        "demand so they can prepare supply ahead of seasonal and weather "
        "changes, and recover post-pandemic revenue."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{df.shape[0]}")
    col2.metric("Date Range", "2018 – 2019")
    col3.metric("Avg. Daily Rentals", f"{int(df['cnt'].mean())}")
    col4.metric("Peak Day Rentals", f"{int(df['cnt'].max())}")

    st.markdown("### How this app works")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**1. Explore Data**")
        st.write("Visualize seasonal trends, weather impact, and correlations in the historical dataset.")
    with c2:
        st.markdown("**2. Predict Demand**")
        st.write("Enter weather and date conditions to get an instant rental demand forecast.")
    with c3:
        st.markdown("**3. Model Insights**")
        st.write("Compare model performance and see which features matter most.")

    st.markdown("### Tech Stack")
    st.write("Python · Pandas · Scikit-Learn (Random Forest) · Streamlit · Plotly")

# ============================================================
# EXPLORE DATA PAGE
# ============================================================
elif page == "📊 Explore Data":
    st.title("📊 Explore the Dataset")
    st.caption("Interactive charts built from 2 years of BoomBikes rental history")

    with st.expander("Preview raw data"):
        st.dataframe(df.drop(columns=["season_label", "weather_label", "weekday_label", "year_label"]).head(10))
        st.caption(f"{df.shape[0]} rows × {df.shape[1] - 4} columns")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📈 Trend", "🍂 Season & Weather", "🌡️ Weather Factors", "🔗 Correlations"]
    )

    with tab1:
        st.subheader("Daily Rentals Over Time")
        fig = px.line(df, x="dteday", y="cnt", labels={"dteday": "Date", "cnt": "Total Rentals"})
        fig.update_traces(line_color="#2E86AB")
        st.plotly_chart(fig, use_container_width=True)

        colA, colB = st.columns(2)
        with colA:
            yearly = df.groupby("year_label")["cnt"].sum().reset_index()
            fig2 = px.bar(yearly, x="year_label", y="cnt", color="year_label",
                          labels={"year_label": "Year", "cnt": "Total Rentals"},
                          title="Total Rentals by Year")
            st.plotly_chart(fig2, use_container_width=True)
        with colB:
            monthly = df.groupby(df["dteday"].dt.month)["cnt"].mean().reset_index()
            monthly["month_name"] = monthly["dteday"].map(MONTH_OPTIONS)
            fig3 = px.bar(monthly, x="month_name", y="cnt",
                          labels={"month_name": "Month", "cnt": "Avg. Rentals"},
                          title="Average Rentals by Month")
            st.plotly_chart(fig3, use_container_width=True)

    with tab2:
        colA, colB = st.columns(2)
        with colA:
            fig = px.box(df, x="season_label", y="cnt", color="season_label",
                        category_orders={"season_label": ["Spring", "Summer", "Fall", "Winter"]},
                        labels={"season_label": "Season", "cnt": "Total Rentals"},
                        title="Rentals by Season")
            st.plotly_chart(fig, use_container_width=True)
        with colB:
            fig = px.box(df, x="weather_label", y="cnt", color="weather_label",
                        labels={"weather_label": "Weather", "cnt": "Total Rentals"},
                        title="Rentals by Weather Situation")
            st.plotly_chart(fig, use_container_width=True)

        colC, colD = st.columns(2)
        with colC:
            fig = px.box(df, x="workingday", y="cnt", color="workingday",
                        labels={"workingday": "Working Day (1=Yes)", "cnt": "Total Rentals"},
                        title="Working Day vs Non-Working Day")
            st.plotly_chart(fig, use_container_width=True)
        with colD:
            wk_order = ["Sunday","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday"]
            fig = px.box(df, x="weekday_label", y="cnt", category_orders={"weekday_label": wk_order},
                        labels={"weekday_label": "Day of Week", "cnt": "Total Rentals"},
                        title="Rentals by Day of Week")
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        colA, colB = st.columns(2)
        with colA:
            fig = px.scatter(df, x="temp", y="cnt", color="season_label",
                            labels={"temp": "Temperature (°C)", "cnt": "Total Rentals"},
                            title="Temperature vs Rentals")
            st.plotly_chart(fig, use_container_width=True)
        with colB:
            fig = px.scatter(df, x="hum", y="cnt", color="season_label",
                            labels={"hum": "Humidity (%)", "cnt": "Total Rentals"},
                            title="Humidity vs Rentals")
            st.plotly_chart(fig, use_container_width=True)

        fig = px.scatter(df, x="windspeed", y="cnt", color="weather_label",
                        labels={"windspeed": "Wind Speed", "cnt": "Total Rentals"},
                        title="Wind Speed vs Rentals")
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.subheader("Correlation Heatmap")
        numeric_cols = ["temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt"]
        corr = df[numeric_cols].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                        title="Correlation Between Numeric Features")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "`registered` riders correlate most strongly with total demand, "
            "and temperature shows a clear positive relationship with rentals."
        )

# ============================================================
# PREDICTION PAGE
# ============================================================
elif page == "🔮 Predict Demand":
    st.title("🔮 Predict Bike Rental Demand")
    st.caption("Set the conditions below and get an instant demand forecast")

    with st.form("prediction_form"):
        st.markdown("#### Date Information")
        c1, c2, c3 = st.columns(3)
        with c1:
            year_label = st.selectbox("Year", ["2018", "2019"])
            yr = 0 if year_label == "2018" else 1
        with c2:
            mnth_label = st.selectbox("Month", list(MONTH_OPTIONS.values()))
            mnth = [k for k, v in MONTH_OPTIONS.items() if v == mnth_label][0]
        with c3:
            weekday_label = st.selectbox("Day of Week", list(WEEKDAY_OPTIONS.values()))
            weekday = [k for k, v in WEEKDAY_OPTIONS.items() if v == weekday_label][0]

        c4, c5, c6 = st.columns(3)
        with c4:
            season_label = st.selectbox("Season", list(SEASON_OPTIONS.values()))
            season = [k for k, v in SEASON_OPTIONS.items() if v == season_label][0]
        with c5:
            holiday = st.selectbox("Holiday?", ["No", "Yes"])
            holiday = 0 if holiday == "No" else 1
        with c6:
            workingday = st.selectbox("Working Day?", ["No", "Yes"])
            workingday = 0 if workingday == "No" else 1

        st.markdown("#### Weather Conditions")
        c7, c8, c9, c10 = st.columns(4)
        with c7:
            weather_label = st.selectbox("Weather Situation", list(WEATHER_OPTIONS.values()))
            weathersit = [k for k, v in WEATHER_OPTIONS.items() if v == weather_label][0]
        with c8:
            temp = st.slider("Temperature (°C)", 0.0, 40.0, 20.0, 0.5)
        with c9:
            hum = st.slider("Humidity (%)", 0.0, 100.0, 60.0, 1.0)
        with c10:
            windspeed = st.slider("Wind Speed", 0.0, 35.0, 12.0, 0.5)

        # atemp ("feels like" temp) is in the training data — approximate it from temp
        atemp = round(temp * 1.18, 2)

        submitted = st.form_submit_button("🔮 Predict Demand", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame({
            "yr": [yr],
            "holiday": [holiday],
            "workingday": [workingday],
            "temp": [temp],
            "atemp": [atemp],
            "hum": [hum],
            "windspeed": [windspeed],
            "season": [season],
            "mnth": [mnth],
            "weekday": [weekday],
            "weathersit": [weathersit],
        })

        input_encoded = pd.get_dummies(
            input_df, columns=["season", "mnth", "weekday", "weathersit"], drop_first=True
        )
        input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)

        prediction = int(model.predict(input_encoded)[0])

        st.markdown("---")
        st.markdown("### Prediction Result")

        col1, col2, col3 = st.columns(3)
        col1.metric("Predicted Rentals", f"{prediction:,}")
        avg = int(df["cnt"].mean())
        diff_pct = round((prediction - avg) / avg * 100, 1)
        col2.metric("vs. Historical Average", f"{avg:,}", f"{diff_pct}%")

        if prediction < df["cnt"].quantile(0.33):
            demand_level, color = "Low Demand", "🔴"
        elif prediction < df["cnt"].quantile(0.66):
            demand_level, color = "Moderate Demand", "🟡"
        else:
            demand_level, color = "High Demand", "🟢"
        col3.metric("Demand Level", f"{color} {demand_level}")

        st.success(f"Estimated **{prediction:,} bike rentals** for these conditions.")

        st.markdown("#### Where this prediction sits historically")
        fig = px.histogram(df, x="cnt", nbins=40, labels={"cnt": "Total Rentals"},
                           title="Distribution of Historical Daily Rentals")
        fig.add_vline(x=prediction, line_color="red", line_width=3,
                     annotation_text="Your Prediction", annotation_position="top")
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# MODEL INSIGHTS PAGE
# ============================================================
elif page == "🧠 Model Insights":
    st.title("🧠 Model Insights")
    st.caption("How the prediction model was built and evaluated")

    st.markdown("### Model Comparison")
    comp_df = pd.DataFrame(metrics["comparison"]).T.reset_index()
    comp_df.columns = ["Model", "R² Score", "MAE", "RMSE"]
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    fig = px.bar(comp_df, x="Model", y="R² Score", color="Model",
                title="R² Score Comparison (higher is better)",
                text="R² Score")
    st.plotly_chart(fig, use_container_width=True)

    st.success(
        f"**{metrics['best_model']}** was selected as the final model with an "
        f"R² of **{metrics['comparison'][metrics['best_model']]['r2']}** — meaning it explains "
        f"about **{int(metrics['comparison'][metrics['best_model']]['r2']*100)}%** of the variation in daily rental demand."
    )

    st.markdown("### Feature Importance")
    st.caption("Which factors influence the model's predictions the most")
    fi = metrics["feature_importance"]
    fi_df = pd.DataFrame(list(fi.items()), columns=["Feature", "Importance"]).head(12)
    fig = px.bar(fi_df.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                title="Top Feature Importances")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Methodology")
    st.markdown(
        f"""
        - **Dataset:** {metrics['n_rows']} days of bike rental records (2018–2019)
        - **Features used:** {metrics['n_features']} (after one-hot encoding season, month, weekday, weather)
        - **Train/Test split:** 80% / 20%
        - **Models tried:** Linear Regression, Decision Tree, Random Forest
        - **Selection metric:** R² score on held-out test data
        """
    )

# ============================================================
# ABOUT PAGE
# ============================================================
else:
    st.title("ℹ️ About This Project")

    st.markdown("""
    ### Project Overview
    This project predicts daily bike rental demand for **BoomBikes**, using
    historical weather and calendar data. It was built as a complete
    end-to-end machine learning workflow: data cleaning, exploratory data
    analysis, model training and comparison, and deployment as an
    interactive web app.

    ### Workflow
    1. **Data Cleaning** — removed irrelevant ID/date columns, encoded categorical features
    2. **EDA** — analyzed seasonal, weather, and time-based demand patterns
    3. **Modeling** — trained and compared Linear Regression, Decision Tree, and Random Forest
    4. **Evaluation** — selected the best model using R², MAE, and RMSE
    5. **Deployment** — built this Streamlit app for interactive predictions

    ### Team
    """)

    st.table({
        "Member": ["Member 1", "Member 2", "Member 3", "Member 4"],
        "Responsibility": ["Data Collection & Cleaning", "Exploratory Data Analysis",
                            "Model Development", "App Development & Deployment"],
    })

    st.markdown("### Tech Stack")
    st.write("Python, Pandas, NumPy, Scikit-Learn, Streamlit, Plotly, Joblib")
