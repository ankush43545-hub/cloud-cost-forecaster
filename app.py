import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.express as px

# 1. Page Config (Makes it look good on mobile)
st.set_page_config(page_title="Cloud Cost Forecaster", layout="centered")

st.title("📊 FinOps Cost Forecaster")
st.write("Upload your cloud bill to predict next month's waste.")

# 2. File Uploader
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    # Read the data
    df = pd.read_csv(uploaded_file)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')

    # 3. Analytics: Prediction Logic
    # We convert dates to numbers (1, 2, 3...) to do the math
    df['Day_Num'] = np.arange(len(df)).reshape(-1, 1)
    
    X = df[['Day_Num']] # Input
    y = df['Cost']      # Output
    
    model = LinearRegression()
    model.fit(X, y)
    
    # Predict for the next 30 days
    next_day = np.array([[len(df) + 30]])
    prediction = model.predict(next_day)[0]

    # 4. Anomaly Detection (Flagging Unusual Spend)
    threshold = df['Cost'].mean() + (df['Cost'].std() * 1.5)
    anomalies = df[df['Cost'] > threshold]

    # 5. Display Results
    col1, col2 = st.columns(2)
    col1.metric("Predicted Next Month", f"${prediction:.2f}")
    col2.metric("Anomalies Found", len(anomalies))

    # 6. The Chart
    fig = px.line(df, x='Date', y='Cost', title="Spending Trend Over Time")
    st.plotly_chart(fig, use_container_width=True)

    # 7. The Pitch/Action
    if not anomalies.empty:
        st.error("⚠️ Unusual spending detected on the following days:")
        st.write(anomalies[['Date', 'Cost']])
    else:
        st.success("✅ Spending appears stable. No major waste detected.")

else:
    st.info("Please upload a CSV with 'Date' and 'Cost' columns to begin.")
  
