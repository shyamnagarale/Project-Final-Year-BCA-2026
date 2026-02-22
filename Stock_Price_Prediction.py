import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Stock Prediction Dashboard",
    layout="wide"
)

# ---------------- LOAD CSS ----------------
def load_css():
    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# ---------------- HEADER ----------------
st.markdown("<h1 style='text-align: center;'>📈 Stock Price Prediction Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<hr style='border:2px solid #edeef0'>", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙ Prediction Settings")
stock_name = st.sidebar.text_input("Stock Name", "RELIANCE")
future_days = st.sidebar.slider("Predict Days Ahead", 1, 180, 30)

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("Upload CSV file (Date, Close columns required)", type=["csv"])

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    if 'Date' not in data.columns or 'Close' not in data.columns:
        st.error("CSV must contain 'Date' and 'Close' columns")
    else:
        data['Date'] = pd.to_datetime(data['Date'])
        data = data.sort_values('Date')

        data['Day_Number'] = np.arange(len(data))
        data['Prev_Close'] = data['Close'].shift(1)
        data = data.dropna()

        X = data[['Day_Number', 'Prev_Close']]
        y = data['Close']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )

        model = LinearRegression()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # ---------------- FUTURE PREDICTION ----------------
        future_day_number = data['Day_Number'].max() + future_days
        last_close = data['Close'].iloc[-1]

        future_input = [[future_day_number, last_close]]

        with st.spinner("Calculating prediction..."):
            future_price = model.predict(future_input)

        # ---------------- METRIC CARDS ----------------
        col1, col2, col3 = st.columns(3)

        col1.metric("Current Price", f"₹ {round(last_close,2)}")
        col2.metric("Predicted Price", f"₹ {round(future_price[0],2)}")
        col3.metric("Price Change", f"₹ {round(future_price[0]-last_close,2)}",
            delta=round(future_price[0]-last_close,2)
        )

        # ---------------- CHART ----------------
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=data['Date'],
            y=data['Close'],
            mode='lines',
            name='Actual Price'
        ))

        future_date = data['Date'].max() + pd.to_timedelta(future_days, unit='D')

        fig.add_trace(go.Scatter(
            x=[future_date],
            y=future_price,
            mode='markers',
            marker=dict(size=12, color='red'),
            name='Predicted'
        ))

        fig.update_layout(
            template="plotly_dark",
            title=f"{stock_name} Stock Price Chart",
            xaxis_title="Date",
            yaxis_title="Price"
        )

        st.plotly_chart(fig, use_container_width=True)

        # ---------------- MODEL PERFORMANCE ----------------
        st.subheader("📊 Model Performance")
        st.write("Mean Squared Error:", round(mse, 4))
        st.write("R2 Score:", round(r2, 4))

        # ---------------- DATA VIEW ----------------
        with st.expander("View Recent Data"):
            st.dataframe(data.tail(), use_container_width=True)

