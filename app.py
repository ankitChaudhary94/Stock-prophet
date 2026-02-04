import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta

# Import your existing logic
from src.data_loader import get_universe_data
from src.features import build_features
from src.processing import get_splits, scale_features
from src.models import get_base_models, get_meta_learner
from src.stack import train_stacking_ensemble

# --- PAGE CONFIG ---
st.set_page_config(page_title="Stock Prophet", page_icon="📈", layout="wide")

# --- CACHED FUNCTIONS (Speed up the app) ---
@st.cache_data
def load_and_process_data():
    """Load data and build features only once."""
    t_df, m_df, p_dict = get_universe_data()
    full_df = build_features(t_df, m_df, p_dict)
    return full_df

@st.cache_resource
def train_model(full_df):
    """Train the model once and keep it in memory."""
    X_train, y_train, X_val, y_val, X_test, y_test = get_splits(full_df)
    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test)
    
    bases = get_base_models()
    meta = get_meta_learner()
    fitted_bases, trained_meta = train_stacking_ensemble(bases, meta, X_train_s, y_train, X_val_s, y_val)
    
    return fitted_bases, trained_meta, scaler

# --- MAIN UI ---
st.title("📈 Stock Prophet: AI Prediction System")
st.markdown("Predicting **AAPL** returns using an Ensemble of ElasticNet, Random Forest, and Gradient Boosting.")

# 1. Load Data
with st.spinner("Downloading Live Market Data..."):
    df = load_and_process_data()
    fitted_bases, trained_meta, scaler = train_model(df)

# 2. Sidebar Controls
st.sidebar.header("Control Panel")
latest_date = df.index.max().date()
st.sidebar.info(f"Latest Data Available: {latest_date}")

# User picks a date to analyze (default to latest)
selected_date = st.sidebar.date_input("Select Analysis Date", latest_date)

# 3. Prediction Logic
if st.sidebar.button("Generate Prediction", type="primary"):
    target_date = pd.Timestamp(selected_date)
    
    if target_date not in df.index:
        st.error(f"❌ Market data not found for {selected_date}. (The market might be closed or data incomplete).")
    else:
        # Prepare Data for Prediction
        row_raw = df.loc[[target_date]].drop(columns=['r_next'], errors='ignore')
        row_scaled = pd.DataFrame(scaler.transform(row_raw), index=row_raw.index, columns=row_raw.columns)
        
        # Get Predictions
        base_preds = pd.DataFrame(index=row_scaled.index)
        for name, model in fitted_bases.items():
            base_preds[name] = model.predict(row_scaled)
        
        r_hat = trained_meta.predict(base_preds)[0]
        current_price = df.loc[target_date, 'Adj Close']
        predicted_price = current_price * (1 + r_hat)
        decision = "BUY" if r_hat > 0.001 else "SELL" if r_hat < -0.001 else "HOLD"
        
        # --- DISPLAY RESULTS ---
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Current Price", f"${current_price:.2f}")
        with col2:
            st.metric("Predicted Price (Next Day)", f"${predicted_price:.2f}", delta=f"{r_hat:.2%}")
        with col3:
            color = "green" if decision == "BUY" else "red" if decision == "SELL" else "gray"
            st.markdown(f"### Signal: :{color}[{decision}]")

        # --- CHARTING ---
        st.subheader("Market Context")
        
        # Get recent history for chart (last 90 days)
        history = df.loc[:target_date].tail(90)
        
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=history.index,
                        open=history['Adj Close'], # Using Adj Close for simplicity, usually Open/High/Low/Close needed
                        high=history['High'],
                        low=history['Low'],
                        close=history['Close'],
                        name='Market Data'))
        
        fig.update_layout(title=f"AAPL Price Action (Last 90 Days)", xaxis_title="Date", yaxis_title="Price")
        st.plotly_chart(fig, use_container_width=True)

        # --- EXPLAINER ---
        st.subheader("Why this prediction?")
        drivers = row_scaled.iloc[0].abs().sort_values(ascending=False).head(5)
        
        # --- FIX: Rename to remove the Timestamp (which has colons) ---
        drivers_df = drivers.to_frame(name="Importance")
        
        st.bar_chart(drivers_df)
        
        with st.expander("See Raw Driver Values"):
            st.write(drivers)

else:
    st.info("👈 Click 'Generate Prediction' in the sidebar to start.")