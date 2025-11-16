import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from textblob import TextBlob

# Generate synthetic data
np.random.seed(42)
n_samples = 100

data = {
    'loan_amount': np.random.randint(1000, 10000, n_samples),
    'interest_rate': np.random.uniform(0.05, 0.20, n_samples),
    'credit_score': np.random.randint(600, 800, n_samples),
    'debt_to_income': np.random.uniform(0.1, 0.5, n_samples),
    'unemployment_rate': np.random.uniform(3.0, 7.0, n_samples),
    'gdp_growth': np.random.uniform(-2.0, 5.0, n_samples),
    'economic_sentiment': [TextBlob("The economy is doing well").sentiment.polarity if i % 2 == 0 else TextBlob("The economy is facing challenges").sentiment.polarity for i in range(n_samples)], # Simulate sentiment
    'default': np.random.choice([0, 1], n_samples, p=[0.8, 0.2])  # 0: No Default, 1: Default
}

df = pd.DataFrame(data)

# Feature Engineering (Example: Interaction term)
df['loan_amount_x_interest'] = df['loan_amount'] * df['interest_rate']

# Data Preprocessing
X = df.drop('default', axis=1)
y = df['default']

# Scale numerical features
numerical_features = ['loan_amount', 'interest_rate', 'credit_score', 'debt_to_income', 'unemployment_rate', 'gdp_growth', 'loan_amount_x_interest', 'economic_sentiment']
scaler = StandardScaler()
X[numerical_features] = scaler.fit_transform(X[numerical_features])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Model Training (Logistic Regression)
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)

print("Classification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Time Series Forecasting (Example: Unemployment Rate)
# Using ARIMA to forecast unemployment rate (simplified example)
# In a real-world scenario, you'd have historical time series data
# and perform proper time series analysis.

# Create a simplified time series (using training data)
unemployment_data = df['unemployment_rate'].head(70) # Use only training data length

# Fit ARIMA model (example: order=(5,1,0))
try:
    arima_model = ARIMA(unemployment_data, order=(5,1,0))
    arima_fit = arima_model.fit()

    # Forecast future unemployment rate (example: next 5 periods)
    forecast = arima_fit.forecast(steps=5)
    print("\nUnemployment Rate Forecast:")
    print(forecast)
except Exception as e:
    print(f"ARIMA model failed: {e}")
    print("Skipping ARIMA forecast.")