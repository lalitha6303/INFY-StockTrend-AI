import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import shap

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from auth import register_user, login_user


# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------

st.set_page_config(page_title="AI Stock Price Predictor", layout="wide")

# -------------------------------------------------
# LOAD CSS
# -------------------------------------------------

def load_css():
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

st.title("📈 INFY StockTrend AI Forecasting System")

# -------------------------------------------------
# LOAD MODEL & DATA
# -------------------------------------------------

@st.cache_resource
def load_model():
    model = pickle.load(open("model.pkl","rb"))
    scaler = pickle.load(open("scaler.pkl","rb"))
    return model, scaler

@st.cache_data
def load_data():
    df = pd.read_csv("INFY.csv")
    X_test = pickle.load(open("X_test.pkl","rb"))
    y_test = pickle.load(open("y_test.pkl","rb"))
    return df, X_test, y_test

model, scaler = load_model()
df, X_test, y_test = load_data()

# -------------------------------------------------
# SESSION STATE
# -------------------------------------------------

if "page" not in st.session_state:
    st.session_state.page = "login"

# -------------------------------------------------
# LOGIN PAGE
# -------------------------------------------------

if st.session_state.page == "login":

    st.subheader("Login")

    username = st.text_input("Username", placeholder="Enter username")
    password = st.text_input("Password", type="password", placeholder="Enter password")

    c1,c2 = st.columns(2)

    with c1:
        if st.button("Login"):
            if login_user(username,password):
                st.session_state.page="dashboard"
                st.rerun()
            else:
                st.error("Invalid login")

    with c2:
        if st.button("Register"):
            st.session_state.page="register"
            st.rerun()

# -------------------------------------------------
# REGISTER PAGE
# -------------------------------------------------

elif st.session_state.page == "register":

    st.subheader("Create Account")

    new_user = st.text_input("Create Username", placeholder="Choose username")
    new_pass = st.text_input("Create Password", type="password", placeholder="Choose password")

    c1,c2 = st.columns(2)

    with c1:
        if st.button("Create Account"):
            register_user(new_user,new_pass)
            st.success("Registration successful")
            st.session_state.page="login"
            st.rerun()

    with c2:
        if st.button("Back"):
            st.session_state.page="login"
            st.rerun()

# -------------------------------------------------
# DASHBOARD
# -------------------------------------------------

elif st.session_state.page == "dashboard":

    st.sidebar.title("Navigation")

    if st.sidebar.button("Logout"):
        st.session_state.page="login"
        st.rerun()

    tab0,tab00,tab1,tab2,tab3 = st.tabs([
        "📂 Dataset Overview",
        "⚙️ Model Training",
        "📊 Stock Prediction Dashboard",
        "📑 Model Performance & Evaluation",
        "🧠 Explainability"
    ])

# =================================================
# TAB 0 : DATASET OVERVIEW
# =================================================

    with tab0:

        st.subheader("Dataset Overview")

        st.write("""
        This dataset contains historical stock market data for **Infosys (INFY)**.
        The AI model learns patterns from this data to predict the next day's stock price.
        """)

        st.subheader("Full Dataset")

        st.dataframe(
            df,
            height=500,
            use_container_width=True
        )

        col1,col2,col3 = st.columns(3)

        col1.metric("Total Records", df.shape[0])
        col2.metric("Total Columns", df.shape[1])
        col3.metric("Total Data Points", df.size)

        st.subheader("Dataset Columns")

        column_df = pd.DataFrame({
            "Column Name": df.columns
        })

        st.dataframe(column_df, use_container_width=True)

# =================================================
# TAB 00 : MODEL TRAINING
# =================================================

    with tab00:

        st.subheader("Model Training (Linear Regression)")

        st.write("""
        The model is trained using **Linear Regression** on historical stock data.

        The model learns relationships between:

        • Open Price  
        • High Price  
        • Low Price  
        • Close Price  
        • Volume  
        • Daily Return  
        • 7-Day Moving Average  
        • 30-Day Moving Average
        """)

        train_pred = model.predict(X_test)

        training_df = pd.DataFrame({
            "Actual Price": y_test,
            "Predicted Price": train_pred
        })

        st.subheader("Training Data Sample")

        st.dataframe(
            training_df.head(50),
            height=400,
            use_container_width=True
        )

        st.subheader("Training Visualization")

        fig_train = go.Figure()

        fig_train.add_trace(go.Scatter(
            y=y_test,
            name="Actual Price"
        ))

        fig_train.add_trace(go.Scatter(
            y=train_pred,
            name="Predicted Price"
        ))

        st.plotly_chart(fig_train,use_container_width=True)

# =================================================
# TAB 1 : PREDICTION (YOUR ORIGINAL CODE)
# =================================================

    with tab1:

        st.subheader("Stock Price Prediction")

        st.info("Enter today's stock values to predict tomorrow's closing price.")

        col1,col2,col3,col4 = st.columns(4)

        with col1:
            open_price = st.text_input(
                "Open Price",
                placeholder="Example: 1520 (price when market opens)"
            )

        with col2:
            high_price = st.text_input(
                "High Price",
                placeholder="Example: 1550 (highest price today)"
            )

        with col3:
            low_price = st.text_input(
                "Low Price",
                placeholder="Example: 1495 (lowest price today)"
            )

        with col4:
            close_price = st.text_input(
                "Close Price",
                placeholder="Example: 1532 (closing price today)"
            )

        col5,col6,col7,col8 = st.columns(4)

        with col5:
            volume = st.text_input(
                "Volume",
                placeholder="Example: 3500000 (shares traded)"
            )

        with col6:
            daily_return = st.text_input(
                "Daily Return",
                placeholder="Example: 0.02 (2% daily change)"
            )

        with col7:
            ma7 = st.text_input(
                "MA7 (7-Day Moving Avg)",
                placeholder="Example: 1525"
            )

        with col8:
            ma30 = st.text_input(
                "MA30 (30-Day Moving Avg)",
                placeholder="Example: 1508"
            )

        if st.button("🔮 Predict Tomorrow Price"):

            if open_price and high_price and low_price and close_price and volume and daily_return and ma7 and ma30:

                try:

                    input_data = np.array([[

                        float(open_price),
                        float(high_price),
                        float(low_price),
                        float(close_price),
                        float(volume),
                        float(daily_return),
                        float(ma7),
                        float(ma30)

                    ]])

                    scaled = scaler.transform(input_data)

                    predicted_price = model.predict(scaled)[0]

                    st.success(f"Predicted Tomorrow Closing Price: ₹{round(predicted_price,2)}")

                    current_price = df["Close"].iloc[-1]

                    change = ((predicted_price-current_price)/current_price)*100

                    if predicted_price > current_price:

                        st.success("📈 BUY SIGNAL")

                    else:

                        st.error("📉 SELL SIGNAL")

                    st.info(f"Expected price change: {round(change,2)}%")

                    fig = go.Figure()

                    fig.add_trace(go.Scatter(
                        x=df["Date"].tail(100),
                        y=df["Close"].tail(100),
                        name="Historical Price"
                    ))

                    fig.add_trace(go.Scatter(
                        x=[df["Date"].iloc[-1]],
                        y=[predicted_price],
                        mode="markers",
                        marker=dict(size=12,color="red"),
                        name="Predicted Price"
                    ))

                    st.plotly_chart(fig,use_container_width=True)

                except:
                    st.error("Enter valid numeric values")

        st.subheader("Historical Stock Price")

        fig2 = go.Figure()

        fig2.add_trace(go.Scatter(
            x=df["Date"].tail(200),
            y=df["Close"].tail(200),
            name="Close Price"
        ))

        st.plotly_chart(fig2,use_container_width=True)

# =================================================
# TAB 2 : MODEL PERFORMANCE (UNCHANGED)
# =================================================

    with tab2:

        st.subheader("Model Performance")

        pred_all = model.predict(X_test)

        mae = mean_absolute_error(y_test,pred_all)
        rmse = np.sqrt(mean_squared_error(y_test,pred_all))
        mape = np.mean(np.abs((y_test-pred_all)/y_test))*100
        r2 = r2_score(y_test,pred_all)*100

        c1,c2,c3,c4 = st.columns(4)

        c1.metric("MAE",round(mae,2))
        c2.metric("RMSE",round(rmse,2))
        c3.metric("MAPE",f"{round(mape,2)}%")
        c4.metric("Accuracy",f"{round(r2,2)}%")
        st.markdown("---")

        st.subheader("Features Used for Prediction")

        features = pd.DataFrame({

            "Feature":[
                "Open Price",
                "High Price",
                "Low Price",
                "Close Price",
                "Volume",
                "Daily Return",
                "MA7",
                "MA30"
            ],

            "Explanation":[
                "Price when trading starts",
                "Highest price during the day",
                "Lowest price during the day",
                "Final price when market closes",
                "Total shares traded in a day",
                "Daily percentage change in stock price",
                "Average stock price of last 7 days",
                "Average stock price of last 30 days"
            ]
        })

        st.dataframe(features, use_container_width=True)


# =================================================
# TAB 3 : EXPLAINABILITY (UNCHANGED)
# =================================================

    with tab3:

        st.subheader("Factors Influencing Stock Price")

        explainer = shap.Explainer(model, X_test)

        shap_values = explainer(X_test)

        importance = np.abs(shap_values.values).mean(axis=0)

        features = [
            "Open Price","High Price","Low Price","Close Price",
            "Volume","Daily Return","MA7","MA30"
        ]

        imp_df = pd.DataFrame({
            "Feature":features,
            "Importance":importance
        }).sort_values("Importance",ascending=False)

        st.bar_chart(imp_df.set_index("Feature"))
        st.write(
        """
        Higher importance means that the feature has a stronger influence on the AI prediction.
        """
        )

        st.markdown("---")

        st.subheader("How AI Predicts Stock Prices")

        st.write(
        """
        This system uses **Machine Learning (Linear Regression)** to understand how stock prices change.

        The AI analyzes relationships between factors like:

        • Opening price  
        • Highest and lowest price of the day  
        • Trading volume  
        • Short-term market trends (7 day average)  
        • Long-term market trends (30 day average)

        Using these patterns from historical data, the AI predicts the **most likely closing price for the next day**.

        The system then compares this predicted price with the current price and generates a **BUY or SELL signal**.

        If predicted price > current price → BUY signal  
        If predicted price < current price → SELL signal
        """
        )