# 🚲 Bike Sharing Demand Analysis and Forecasting Using Machine Learning

## 1. Project Overview

This project focuses on analyzing and predicting bike rental demand using machine learning techniques.

The project uses historical bike-sharing data to understand how factors such as time, season, temperature and weather conditions influence bike rental demand.

A Random Forest Regression model is developed to predict hourly bike rental demand.

## 2. Objectives

- Analyze historical bike rental data.
- Identify hourly and seasonal rental patterns.
- Study the influence of weather conditions.
- Develop machine learning models.
- Compare Linear Regression and Random Forest.
- Build an interactive prediction dashboard.

## 3. Dataset

**Source:** UCI Bike Sharing Dataset

**File:** hour.csv

- Total records: 17,379
- Total features: 17
- Target variable: cnt (total bike rentals)

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Streamlit
- Joblib

## 5. Machine Learning Algorithms

### Linear Regression
Used as a baseline model for predicting bike rental demand.

### Random Forest Regression
Used as the final prediction model because it achieved better testing performance.

## 6. Model Performance

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 136.42 | 181.77 | 0.3026 |
| Random Forest | 48.44 | 73.74 | 0.8852 |

Random Forest achieved the best performance on the testing dataset.

## 7. Project Structure

```text
Bike_Sharing_Demand_Project/
│
├── data/
│   └── hour.csv
│
├── notebooks/
│   └── bike_sharing_analysis.ipynb
│
    models/
    feature_columns.pkl
    bike_sharing_model.pkl (stored locally; excluded from GitHub due to file size) 
│
├── dashboard/
│   └── app.py
│
├── reports/
│   ├── hourly_demand.png
│   ├── seasonal_demand.png
│   ├── weather_demand.png
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   ├── model_performance.csv
│   ├── Bike_Sharing_Demand_Project_Report.md
│   └── Bike_Sharing_Demand_Project_Report.docx
│
└── README.md
```

## 8. How to Run the Project

### Step 1: Install required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib streamlit jupyter
```

### Step 2: Run the Jupyter Notebook

Open the notebook:

`notebooks/bike_sharing_analysis.ipynb`

### Step 3: Run the Streamlit Dashboard

From the main project folder, execute:

```bash
python -m streamlit run dashboard/app.py
```

The dashboard will open in your web browser.

## 9. Results

The Random Forest model achieved an R² Score of 0.8852 on the testing dataset.

The project also provides visualizations of hourly demand, seasonal demand, weather-related demand, actual versus predicted values and feature importance.

## 10. Future Scope

- Improve prediction performance through hyperparameter tuning.
- Implement advanced machine learning algorithms.
- Include real-time weather information.
- Develop station-level demand forecasting.
- Deploy the dashboard online.

## 11. Conclusion

This project demonstrates how data analysis and machine learning can be applied to understand and forecast bike-sharing demand.

Random Forest Regression performed better than Linear Regression and was integrated into an interactive Streamlit dashboard.