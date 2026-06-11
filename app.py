import streamlit as st
import numpy as np
import pandas as pd
import pickle
import plotly.graph_objects as go
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
import yfinance as yf

st.set_page_config(page_title="Tesla Stock Predictor", layout="wide")
st.title("🚗 Tesla Stock Price Predictor")
st.markdown("### Using LSTM Deep Learning Model")

@st.cache_resource
def load_artifacts():
    model = load_model('lstm_model.h5', compile=False)
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_artifacts()

@st.cache_data(ttl=3600)
def get_latest_data():
    df = yf.download("TSLA", period="6mo", progress=False)
    if df.empty:
        st.error("Could not fetch data from Yahoo Finance. Please check your internet connection.")
        return np.zeros(60)
    closes = df['Close'].values[-60:]
    return closes

latest_prices = get_latest_data()

st.sidebar.header("Prediction Settings")
days_ahead = st.sidebar.selectbox("Select prediction horizon", [1, 5, 10])

def predict_n_days(last_60, n_days):
    last_60_reshaped = last_60.reshape(-1, 1)
    current_seq = scaler.transform(last_60_reshaped).flatten()
    predictions = []
    for _ in range(n_days):
        X_input = current_seq.reshape(1, 60, 1)
        pred_scaled = model.predict(X_input, verbose=0)[0, 0]
        predictions.append(pred_scaled)
        current_seq = np.append(current_seq[1:], pred_scaled)
    predictions = np.array(predictions).reshape(-1, 1)
    return scaler.inverse_transform(predictions).flatten()

if st.sidebar.button("Predict"):
    if len(latest_prices) < 60:
        st.error("Not enough data to make a prediction. Please try again later.")
    else:
        preds = predict_n_days(latest_prices, days_ahead)
        st.subheader(f"📈 Predicted Closing Price for Next {days_ahead} Day(s)")
        pred_df = pd.DataFrame({
            'Day': [f"Day {i+1}" for i in range(days_ahead)],
            'Predicted Price (USD)': preds
        })
        st.dataframe(pred_df.style.format({'Predicted Price (USD)': '${:.2f}'}))
        
        # Plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(1, 61)), y=latest_prices,
            mode='lines', name='Last 60 Days (Actual)',
            line=dict(color='blue')
        ))
        fig.add_trace(go.Scatter(
            x=list(range(61, 61+days_ahead)), y=preds,
            mode='lines+markers', name=f'Predicted Next {days_ahead} Days',
            line=dict(color='red', dash='dash')
        ))
        fig.update_layout(
            title="Tesla Stock Price Prediction",
            xaxis_title="Trading Day (relative)",
            yaxis_title="Price (USD)",
            hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # SAFE CONVERSION: use .item() to convert NumPy scalars to Python floats
        latest_price = latest_prices[-1].item()   # always returns a Python float
        predicted_price = preds[-1].item()
        
        col1, col2 = st.columns(2)
        col1.metric("Latest Closing Price", f"${latest_price:.2f}")
        change_pct = (predicted_price - latest_price) / latest_price * 100
        col2.metric(
            f"Predicted Price (Day {days_ahead})",
            f"${predicted_price:.2f}",
            delta=f"{change_pct:.2f}%"
        )

st.markdown("---")
st.caption("⚠️ Disclaimer: This is a predictive model based on historical data. Do not use for real trading without additional validation.")
