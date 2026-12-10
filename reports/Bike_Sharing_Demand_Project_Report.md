# BIKE SHARING DEMAND ANALYSIS AND FORECASTING USING MACHINE LEARNING

## PROJECT REPORT

**Project Domain:** Data Science and Machine Learning  
**Dataset:** UCI Bike Sharing Dataset  
**Programming Language:** Python  
**Development Environment:** Visual Studio Code and Jupyter Notebook  
**Machine Learning Algorithms:** Linear Regression and Random Forest Regression

---

# 1. ABSTRACT

Bike-sharing systems provide an affordable and convenient transportation option in urban areas. However, the demand for rental bikes changes depending on several factors, including time, season, weather conditions and working days.

The main objective of this project is to analyze bike-sharing demand and develop a machine learning model to predict the number of bike rentals based on different environmental and time-related features.

The UCI Bike Sharing Dataset is used for this analysis. Data preprocessing, exploratory data analysis and visualization are performed using Python libraries such as Pandas, NumPy, Matplotlib and Seaborn.

Two machine learning algorithms, Linear Regression and Random Forest Regression, are implemented and evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE) and R² Score.

Among the two models, Random Forest Regression achieved better performance, with a testing MAE of 48.44, RMSE of 73.74 and R² Score of 0.8852.

The project demonstrates how machine learning can be used to understand and forecast bike rental demand, which may help improve bike availability and resource management.

# 2. INTRODUCTION

Bike-sharing systems are increasingly used in urban areas as an alternative mode of transportation. These systems allow users to rent bicycles for short periods and return them to designated stations.

However, the number of bikes rented is not constant. Demand can increase during commuting hours and decrease during unfavorable weather conditions.

Understanding these variations is important for managing bike-sharing services efficiently.

Machine learning provides an effective approach to analyzing historical rental data and predicting future demand.

This project focuses on analyzing bike rental patterns and developing a predictive model using historical data.

# 3. PROBLEM STATEMENT

Bike rental demand varies according to several factors, such as:

- Time of the day
- Season
- Weather conditions
- Temperature
- Humidity
- Wind speed
- Working days and holidays

Without proper demand forecasting, bike-sharing services may experience insufficient bike availability during high-demand periods and unnecessary resource allocation during low-demand periods.

Therefore, a machine learning-based approach is required to analyze historical bike rental data and predict the expected number of bike rentals.

# 4. OBJECTIVES

The main objectives of this project are:

1. To analyze historical bike-sharing rental data.
2. To identify patterns in bike rental demand.
3. To study the relationship between weather conditions and rental demand.
4. To understand how hourly and seasonal variations affect bike rentals.
5. To perform data preprocessing and exploratory data analysis.
6. To develop machine learning models for demand prediction.
7. To compare Linear Regression and Random Forest Regression.
8. To evaluate model performance using standard evaluation metrics.
9. To develop an interactive dashboard for demand prediction and visualization.

# 5. DATASET DESCRIPTION

## 5.1 Dataset Source

The dataset used in this project is the UCI Bike Sharing Dataset.

It contains historical information about bike rental counts along with environmental and seasonal information.

**Dataset file:** hour.csv

**Total records:** 17,379

**Total columns:** 17

The dataset contains hourly bike rental information.

## 5.2 Important Dataset Features

| Feature | Description |
|---|---|
| instant | Record index |
| dteday | Date of rental record |
| season | Season of the year |
| yr | Year |
| mnth | Month |
| hr | Hour of the day |
| holiday | Indicates whether the day is a holiday |
| weekday | Day of the week |
| workingday | Indicates whether it is a working day |
| weathersit | Weather condition |
| temp | Normalized temperature |
| atemp | Normalized feeling temperature |
| hum | Normalized humidity |
| windspeed | Normalized wind speed |
| casual | Casual user rentals |
| registered | Registered user rentals |
| cnt | Total number of bike rentals |

## 5.3 Target Variable

The target variable used in this project is:

**cnt – Total number of bike rentals.**

The machine learning model predicts the value of this variable using the selected input features.

# 6. TECHNOLOGIES AND TOOLS USED

The following tools and technologies were used:

### Programming Language
- Python

### Development Environment
- Visual Studio Code
- Jupyter Notebook

### Python Libraries

| Library | Purpose |
|---|---|
| Pandas | Data manipulation and analysis |
| NumPy | Numerical calculations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and evaluation |
| Joblib | Saving trained machine learning models |
| Streamlit | Developing the interactive dashboard |

# 7. METHODOLOGY

The project follows a systematic machine learning workflow.

## 7.1 Data Loading

The hourly bike-sharing dataset was loaded into the Jupyter Notebook using Pandas.

The dataset was examined to understand its structure, number of records, columns and data types.

## 7.2 Data Preprocessing

Data preprocessing was performed before model development.

The following steps were carried out:

1. The date column was converted into datetime format.
2. The record index was removed because it does not provide meaningful predictive information.
3. The date column was used for chronological splitting.
4. Casual and registered rental columns were removed because their sum forms the target variable, cnt.
5. The atemp column was removed to avoid using a highly related temperature feature alongside temp.
6. The remaining selected features were used for model training.

The selected input features were:

- Season
- Year
- Month
- Hour
- Holiday
- Weekday
- Working day
- Weather situation
- Temperature
- Humidity
- Wind speed

The target variable was total bike rental count (cnt).

## 7.3 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the patterns and relationships present in the dataset.

The following visualizations were created:

### A. Hourly Bike Rental Demand

This graph represents the average number of bike rentals at different hours of the day.

It helps identify the variation in rental demand throughout the day.

![Hourly Bike Rental Demand](hourly_demand.png)

### B. Seasonal Bike Rental Demand

This visualization compares average bike rentals across different seasons.

It helps understand how seasonal changes influence bike-sharing demand.

![Seasonal Bike Rental Demand](seasonal_demand.png)

### C. Weather vs Bike Rental Demand

This graph analyzes the relationship between weather conditions and bike rental demand.

It helps identify differences in rental activity under different weather situations.

![Weather vs Bike Rental Demand](weather_demand.png)

### D. Correlation Analysis

A correlation heatmap was generated to understand the relationships between numerical variables.

Correlation analysis helps identify features that have positive or negative relationships with bike rental demand.

## 7.4 Model Development

Two machine learning algorithms were implemented.

### A. Linear Regression

Linear Regression is a supervised machine learning algorithm used to predict continuous numerical values.

It identifies a linear relationship between input features and the target variable.

In this project, Linear Regression was used as the baseline model for predicting bike rental demand.

### B. Random Forest Regression

Random Forest Regression is an ensemble machine learning algorithm that combines multiple decision trees to generate predictions.

Each decision tree produces a prediction, and the final output is obtained by combining the predictions.

Random Forest can capture complex relationships between input variables and the target variable.

The model was configured using 200 decision trees and a fixed random state of 42.

## 7.5 Training and Testing

The dataset was divided chronologically to evaluate the models on later observations.

The training dataset contained records from January 2011 to August 2012.

The testing dataset contained records from September 2012 to December 2012.

| Dataset | Number of Records |
|---|---:|
| Training | 14,491 |
| Testing | 2,888 |
| Total | 17,379 |

This approach helps evaluate how the model performs when predicting data from a later time period.

# 8. MODEL EVALUATION METRICS

Three evaluation metrics were used to assess model performance.

## 8.1 Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted values.

A lower MAE indicates better prediction performance.

## 8.2 Root Mean Squared Error (RMSE)

RMSE measures the square root of the average squared prediction errors.

It gives greater importance to larger prediction errors.

A lower RMSE indicates better performance.

## 8.3 R² Score

R² Score measures how much of the variation in the target variable is explained by the model.

A value closer to 1 indicates a stronger fit to the evaluated data.

# 9. RESULTS AND DISCUSSION

## 9.1 Model Performance Comparison

The performance of Linear Regression and Random Forest Regression was compared using the testing dataset.

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 136.42 | 181.77 | 0.3026 |
| Random Forest | 48.44 | 73.74 | 0.8852 |

The results show that Random Forest Regression performed better than Linear Regression across all three evaluation metrics.

Random Forest produced lower MAE and RMSE values, indicating smaller prediction errors.

Its testing R² Score of 0.8852 indicates that it explained approximately 88.5% of the variation in bike rental demand in the test dataset.

Therefore, Random Forest Regression was selected as the final predictive model.

## 9.2 Training and Testing Performance

The Random Forest model was further evaluated using both training and testing datasets.

| Dataset | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Training | 8.73 | 14.55 | 0.9928 |
| Testing | 48.44 | 73.74 | 0.8852 |

The training performance is better than the testing performance.

This difference indicates a noticeable training-testing performance gap and suggests some overfitting.

However, the model maintains a strong R² Score on the testing dataset.

## 9.3 Actual vs Predicted Analysis

An actual-versus-predicted scatter plot was generated to compare the real bike rental counts with the values predicted by the Random Forest model.

The diagonal reference line represents perfect predictions.

Points closer to the reference line indicate more accurate predictions.

![Actual vs Predicted Bike Rental Demand](actual_vs_predicted.png)

## 9.4 Feature Importance Analysis

Feature importance analysis was performed using the Random Forest model.

It helps identify which input variables contributed more to the model's predictions.

The feature importance graph provides a visual comparison of the relative importance scores of the selected features.

![Random Forest Feature Importance](feature_importance.png)

These scores describe how the trained model uses the features. They do not necessarily prove that a feature causes changes in rental demand.

# 10. MODEL SAVING

After training and evaluating the Random Forest model, the trained model was saved using the Joblib library.

The following files were generated:

- bike_sharing_model.pkl
- feature_columns.pkl

The trained model can be loaded later without repeating the complete training process.

This makes it possible to use the model in the Streamlit dashboard for making predictions.

# 11. STREAMLIT DASHBOARD DEVELOPMENT

An interactive dashboard was developed using Streamlit.

The dashboard allows users to explore historical bike rental patterns and generate predictions using the trained Random Forest model.

The dashboard includes:

1. Project information and introduction.
2. Machine learning model information.
3. Input controls for prediction.
4. Predicted bike rental demand.
5. Hourly bike rental demand visualization.
6. Seasonal bike rental demand visualization.
7. Weather-related demand visualization.
8. Model performance metrics.
9. Comparison between Linear Regression and Random Forest.

The dashboard provides a user-friendly interface for understanding the results of the project.

# 12. APPLICATIONS

The proposed system can have several practical applications:

1. **Bike Availability Management:** Helps estimate the expected demand for rental bikes.
2. **Resource Planning:** Supports better allocation of bicycles across rental locations.
3. **Urban Transportation:** Provides insights into cycling and transportation patterns.
4. **Demand Forecasting:** Helps anticipate periods of high and low rental activity.
5. **Operational Planning:** Can support decisions related to bike-sharing service management.

# 13. LIMITATIONS

Although the Random Forest model achieved good testing performance, certain limitations exist.

1. The model was trained using historical data from a specific dataset.
2. Its performance may change when applied to different cities or bike-sharing systems.
3. The training and testing performance gap suggests some overfitting.
4. The model does not include additional information such as special local events, road conditions or real-time station availability.
5. Further validation is required before using the model in a real-world operational environment.

# 14. FUTURE SCOPE

The project can be improved and extended in several ways:

1. Implement advanced algorithms such as XGBoost and Gradient Boosting.
2. Perform hyperparameter tuning to improve model performance.
3. Use additional datasets from different cities.
4. Incorporate real-time weather information.
5. Develop time-series forecasting models.
6. Deploy the dashboard as an online application.
7. Include station-level demand prediction.
8. Improve generalization through additional validation and model optimization.

# 15. CONCLUSION

This project successfully demonstrates the application of data analysis and machine learning techniques for bike-sharing demand analysis and forecasting.

The UCI Bike Sharing Dataset was analyzed using Python, and exploratory data analysis was performed to understand the patterns in hourly, seasonal and weather-related bike rental demand.

Two machine learning algorithms, Linear Regression and Random Forest Regression, were developed and compared.

Random Forest Regression achieved better performance, with a testing MAE of 48.44, RMSE of 73.74 and R² Score of 0.8852.

The trained Random Forest model was saved and integrated into an interactive Streamlit dashboard.

Overall, the project demonstrates how historical data and machine learning can support bike rental demand forecasting and improve the understanding of urban bike-sharing patterns.

# 16. REFERENCES

1. UCI Machine Learning Repository – Bike Sharing Dataset.
2. Python Documentation – https://docs.python.org/
3. Pandas Documentation – https://pandas.pydata.org/docs/
4. NumPy Documentation – https://numpy.org/doc/
5. Scikit-learn Documentation – https://scikit-learn.org/stable/
6. Matplotlib Documentation – https://matplotlib.org/stable/
7. Streamlit Documentation – https://docs.streamlit.io/

---

**END OF PROJECT REPORT**