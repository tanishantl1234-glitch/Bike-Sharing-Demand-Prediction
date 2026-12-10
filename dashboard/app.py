

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Bike Sharing Demand Analysis",
    page_icon="🚲",
    layout="wide"
)

# Load model and features
BASE_DIR = Path(__file__).resolve().parent.parent

model = joblib.load(BASE_DIR / "models" / "bike_sharing_model.pkl")
features = joblib.load(BASE_DIR / "models" / "feature_columns.pkl")
# Load original dataset for historical analysis
df = pd.read_csv(BASE_DIR / "data" / "hour.csv")

# Sidebar
st.sidebar.title("🚲 Project Information")

st.sidebar.write(
    "Bike Sharing Demand Analysis"
)

st.sidebar.markdown("---")

st.sidebar.subheader("About the Project")

st.sidebar.write(
    "This project uses machine learning "
    "to predict hourly bike rental demand."
)

st.sidebar.subheader("Machine Learning Model")

st.sidebar.write("Random Forest Regression")

st.sidebar.subheader("Dataset")

st.sidebar.write("UCI Bike Sharing Dataset")

st.sidebar.markdown("---")

st.sidebar.caption(
    "Developed as a Data Science Project"
)

# Title
st.title("🚲 Bike Sharing Demand Analysis")
st.write(
    "A Machine Learning application to predict hourly "
    "bike rental demand using the Random Forest algorithm."
)

st.divider()

# Model Performance
st.header("📊 Machine Learning Model Performance")

metric1, metric2, metric3 = st.columns(3)

metric1.metric("MAE", "48.44")
metric2.metric("RMSE", "73.74")
metric3.metric("R² Score", "0.8852")

st.caption(
    "Model: Random Forest Regression | "
    "Evaluation on held-out test data"
)

st.divider()

# Model Performance
st.header("📊 Machine Learning Model Performance")

metric1, metric2, metric3 = st.columns(3)

metric1.metric("MAE", "48.44")
metric2.metric("RMSE", "73.74")
metric3.metric("R² Score", "0.8852")

st.caption(
    "Model: Random Forest Regression | "
    "Evaluation on held-out test data"
)

st.divider()

# Input section
st.header("🔍 Enter Prediction Details")

col1, col2 = st.columns(2)

with col1:
    season = st.selectbox("Season", [1, 2, 3, 4])
    year = st.selectbox("Year", [0, 1])
    month = st.slider("Month", 1, 12, 6)
    hour = st.slider("Hour", 0, 23, 17)
    holiday = st.selectbox("Holiday", [0, 1])

with col2:
    weekday = st.slider("Weekday", 0, 6, 2)
    workingday = st.selectbox("Working day", [0, 1])
    weather = st.selectbox("Weather condition", [1, 2, 3, 4])
    temperature = st.slider("Temperature", 0.0, 1.0, 0.5)
    humidity = st.slider("Humidity", 0.0, 1.0, 0.5)
    windspeed = st.slider("Windspeed", 0.0, 1.0, 0.2)

# Prepare input
input_data = pd.DataFrame([{
    "season": season,
    "yr": year,
    "mnth": month,
    "hr": hour,
    "holiday": holiday,
    "weekday": weekday,
    "workingday": workingday,
    "weathersit": weather,
    "temp": temperature,
    "hum": humidity,
    "windspeed": windspeed
}])

input_data = input_data[features]

st.divider()

# Prediction
if st.button("🚀 Predict Bike Demand", type="primary"):

    prediction = model.predict(input_data)[0]
    prediction = max(0, round(prediction))

    st.header("📊 Prediction Results")

    st.metric(
        label="Predicted Bike Rentals",
        value=f"{prediction} bikes"
    )

    if prediction < 100:
        st.info("Low demand: Fewer people are expected to rent bikes.")
    elif prediction < 300:
        st.warning("Moderate demand: A reasonable number of rentals are expected.")
    else:
        st.success("High demand: More bikes may be required.")

    # Display prediction chart
    fig, ax = plt.subplots()
    ax.bar(["Predicted Demand"], [prediction])
    ax.set_ylabel("Number of Bike Rentals")
    ax.set_title("Hourly Bike Rental Demand")
    st.pyplot(fig)

st.divider()

st.caption(
    "Project: Bike Sharing Demand Prediction | "
    "Algorithm: Random Forest Regression"
)
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Bike Sharing Demand Predictor",
    page_icon="🚲",
    layout="wide"
)

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
model = joblib.load(BASE_DIR / "models" / "bike_sharing_model.pkl")
features = joblib.load(BASE_DIR / "models" / "feature_columns.pkl")

st.title("🚲 Bike Sharing Demand Prediction")
st.write("Predict hourly bike rental demand using machine learning.")


 
# Historical Hourly Demand Analysis
st.header("📈 Historical Hourly Bike Rental Demand")

hourly_demand = df.groupby("hr")["cnt"].mean()

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(hourly_demand.index, hourly_demand.values, marker="o")

ax.set_xlabel("Hour of the Day")
ax.set_ylabel("Average Bike Rentals")
ax.set_title("Average Bike Rental Demand by Hour")
ax.set_xticks(range(24))
ax.grid(True)

st.pyplot(fig)


st.pyplot(fig)

# Seasonal Bike Rental Demand Analysis
st.header("🌦️ Seasonal Bike Rental Demand")

seasonal_demand = df.groupby("season")["cnt"].mean()

fig2, ax2 = plt.subplots(figsize=(8, 5))

ax2.bar(
    ["Spring", "Summer", "Fall", "Winter"],
    seasonal_demand.values
)

ax2.set_xlabel("Season")
ax2.set_ylabel("Average Bike Rentals")
ax2.set_title("Average Bike Rental Demand by Season")

st.pyplot(fig2)



# Weather vs Bike Rental Demand
st.header("🌧️ Weather vs Bike Rental Demand")

weather_demand = df.groupby("weathersit")["cnt"].mean()

fig3, ax3 = plt.subplots(figsize=(8, 5))

ax3.bar(
    ["Clear", "Mist / Cloudy", "Light Rain / Snow", "Heavy Rain / Snow"],
    weather_demand.values
)

ax3.set_xlabel("Weather Condition")
ax3.set_ylabel("Average Bike Rentals")
ax3.set_title("Effect of Weather on Bike Rental Demand")

plt.xticks(rotation=15)
st.pyplot(fig3)



# Model Comparison
st.header("🤖 Machine Learning Model Comparison")

comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [136.42, 48.44],
    "RMSE": [181.77, 73.74],
    "R2 Score": [0.3026, 0.8852]
})

st.dataframe(comparison, use_container_width=True)

st.write(
    "Random Forest performed better than Linear Regression "
    "on our held-out test dataset."
)
