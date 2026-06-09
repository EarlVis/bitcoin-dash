# ============================================================
# Bitcoin Masters - Revised Streamlit Dashboard
# ============================================================

# -----------------------------
# Import libraries
# -----------------------------
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st

import plotly.express as px
import plotly.graph_objects as go

import matplotlib.pyplot as plt
from PIL import Image
from urllib.request import urlopen

from scipy import stats
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.seasonal import seasonal_decompose


# -----------------------------
# Streamlit page configuration
# -----------------------------
st.set_page_config(
    page_title="Bitcoin Masters",
    page_icon="₿",
    layout="wide"
)


# -----------------------------
# Helper functions
# -----------------------------
@st.cache_data
def load_btc_data():
    """
    Load Bitcoin historical data from Yahoo Finance.
    The result is cached to make the Streamlit app faster.
    """
    ticker_symbol = "BTC-USD"

    data = yf.Ticker(ticker_symbol).history(period="10y").reset_index()

    if data.empty:
        raise ValueError("No data was returned from Yahoo Finance.")

    data["Date"] = pd.to_datetime(data["Date"]).dt.tz_localize(None)

    data = data[["Date", "Open", "High", "Low", "Close", "Volume"]]
    data = data.dropna()

    data.set_index("Date", inplace=True)
    data.sort_index(inplace=True)

    return data


def filter_by_date(data, start_date, end_date):
    """
    Filter data using selected start and end dates.
    """
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)

    return data.loc[(data.index >= start_date) & (data.index <= end_date)].copy()


def get_available_years(data):
    """
    Return sorted unique years available in the dataset.
    """
    return sorted(data.index.year.unique())


def plot_price_trend(data, title="Bitcoin Close Price Trend"):
    """
    Create a Plotly line chart for Bitcoin closing price.
    """
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["Close"],
            mode="lines",
            name="Bitcoin Close Price",
            line=dict(width=2),
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price ($)",
        xaxis_showgrid=True,
        yaxis_showgrid=True,
        plot_bgcolor="black",
        paper_bgcolor="black",
        font=dict(color="white"),
        hovermode="x unified",
    )

    return fig


def calculate_returns(data):
    """
    Add daily percentage returns and log returns.
    """
    data = data.copy()
    data["Daily Return"] = data["Close"].pct_change()
    data["Log Return"] = np.log(data["Close"] / data["Close"].shift(1))
    return data


def run_linear_regression(data):
    """
    Run simple linear regression using time steps as the independent variable
    and Bitcoin closing price as the dependent variable.
    """
    X = np.arange(len(data)).reshape(-1, 1)
    y = data["Close"].values.reshape(-1, 1)

    model = LinearRegression()
    model.fit(X, y)

    predictions = model.predict(X)

    results = {
        "Coefficient": model.coef_[0][0],
        "Intercept": model.intercept_[0],
        "R-squared": model.score(X, y),
    }

    return X, y, predictions, results


def moving_average_forecast(data, window=30):
    """
    Simple moving average baseline.
    """
    data = data.copy()
    data[f"MA_{window}"] = data["Close"].rolling(window=window).mean()
    return data


# -----------------------------
# Load data
# -----------------------------
try:
    btc = load_btc_data()
except Exception as e:
    st.error("Failed to load Bitcoin data. Please check your internet connection or Yahoo Finance availability.")
    st.exception(e)
    st.stop()


btc_with_returns = calculate_returns(btc)
available_years = get_available_years(btc)


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("Navigation")

page = st.sidebar.selectbox(
    "Select a Page",
    [
        "Home",
        "Exploratory Data Analysis",
        "Time Series Analysis",
        "Models",
    ],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Date Filter")

default_start = btc.index.min().date()
default_end = btc.index.max().date()

selected_start_date = st.sidebar.date_input("Start Date", default_start)
selected_end_date = st.sidebar.date_input("End Date", default_end)

filtered_btc = filter_by_date(btc, selected_start_date, selected_end_date)

if filtered_btc.empty:
    st.warning("No data available for the selected date range.")
    st.stop()


# -----------------------------
# App title
# -----------------------------
st.title("Bitcoin Masters")


# ============================================================
# Home Page
# ============================================================
if page == "Home":
    st.header("Home Page")
    st.subheader("Welcome to the home of all things crypto.")

    col1, col2 = st.columns([1, 4])

    with col1:
        st.write("Bitcoin ($)")
        try:
            image_btc = Image.open(
                urlopen("https://s2.coinmarketcap.com/static/img/coins/64x64/1.png")
            )
            st.image(image_btc, width=80)
        except Exception:
            st.info("Bitcoin logo could not be loaded.")

    with col2:
        st.markdown(
            """
            Bitcoin is one of the most widely observed digital assets in the world.
            This dashboard explores its historical price movement, trading volume,
            volatility, time series behaviour, and basic modelling patterns.
            """
        )

    st.markdown("---")

    show_more_rows = st.checkbox("Show More Rows")

    with st.expander("Recent Bitcoin Data", expanded=True):
        if show_more_rows:
            st.dataframe(filtered_btc)
        else:
            st.dataframe(filtered_btc.tail(5))

    st.header("Bitcoin Price Trend")
    fig = plot_price_trend(filtered_btc, "Bitcoin Price Trend")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
        ### Overview

        This chart visualizes Bitcoin's closing price over the selected date range.

        ### Insights

        - The line shows how Bitcoin's price has changed over time.
        - Sharp upward movements may indicate strong buying pressure.
        - Sharp downward movements may indicate selling pressure, uncertainty, or broader market weakness.
        - Long-term trend analysis helps understand market cycles, but it should not be treated as guaranteed prediction.
        """
    )


# ============================================================
# Exploratory Data Analysis Page
# ============================================================
elif page == "Exploratory Data Analysis":
    st.header("Exploratory Data Analysis")

    analysis_option = st.selectbox(
        "Select Analysis",
        [
            "Volume Analysis",
            "Yearly Trends",
            "Quarterly Trends",
            "Regression Analysis",
            "Volatility Analysis",
            "Returns Analysis",
        ],
    )

    # --------------------------------------------------------
    # Volume Analysis
    # --------------------------------------------------------
    if analysis_option == "Volume Analysis":
        st.subheader("Volume Analysis per Year")

        selected_year = st.selectbox("Select Year", available_years)

        year_data = btc[btc.index.year == selected_year].copy()

        if year_data.empty:
            st.warning("No data available for the selected year.")
        else:
            fig_volume = px.line(
                year_data,
                x=year_data.index,
                y="Volume",
                labels={"x": "Date", "Volume": "Trading Volume"},
                title=f"Bitcoin Volume Analysis for {selected_year}",
            )

            fig_volume.update_layout(
                plot_bgcolor="black",
                paper_bgcolor="black",
                font=dict(color="white"),
                hovermode="x unified",
            )

            st.plotly_chart(fig_volume, use_container_width=True)

            st.markdown(
                """
                ### Volume Analysis

                Trading volume shows how much Bitcoin was traded during a period.

                ### Insights

                - High volume may suggest stronger market activity.
                - Low volume may suggest reduced interest or market hesitation.
                - Volume spikes can sometimes appear around major market events.
                """
            )

    # --------------------------------------------------------
    # Yearly Trends
    # --------------------------------------------------------
    elif analysis_option == "Yearly Trends":
        st.subheader("Yearly Trends for Close Prices")

        selected_year = st.selectbox("Select Year", available_years)

        year_data = btc[btc.index.year == selected_year].copy()

        if year_data.empty:
            st.warning("No data available for the selected year.")
        else:
            fig_yearly = plot_price_trend(
                year_data,
                f"Bitcoin Close Price Trend ({selected_year})",
            )

            fig_yearly.update_layout(xaxis_rangeslider_visible=True)

            st.plotly_chart(fig_yearly, use_container_width=True)

            st.markdown(
                f"""
                ### Bitcoin Close Price Trend for {selected_year}

                This line chart shows how Bitcoin's closing price moved throughout {selected_year}.
                """
            )

            st.markdown("---")

            monthly_averages = year_data.resample("M").mean()
            monthly_averages["Month"] = monthly_averages.index.strftime("%B %Y")

            fig_high_low = go.Figure()

            fig_high_low.add_trace(
                go.Bar(
                    x=monthly_averages["Month"],
                    y=monthly_averages["High"],
                    name="High",
                )
            )

            fig_high_low.add_trace(
                go.Bar(
                    x=monthly_averages["Month"],
                    y=monthly_averages["Low"],
                    name="Low",
                )
            )

            fig_high_low.update_layout(
                barmode="group",
                title=f"Monthly Average High and Low Prices for {selected_year}",
                xaxis_title="Month",
                yaxis_title="Price ($)",
                legend_title="Price Type",
                plot_bgcolor="black",
                paper_bgcolor="black",
                font=dict(color="white"),
            )

            st.plotly_chart(fig_high_low, use_container_width=True)

            st.markdown(
                """
                ### Monthly Average High and Low Prices

                This chart compares monthly average high and low prices.
                It helps show how wide the monthly price range was.
                """
            )

            st.markdown("---")

            fig_open_close = go.Figure()

            fig_open_close.add_trace(
                go.Bar(
                    x=monthly_averages["Month"],
                    y=monthly_averages["Open"],
                    name="Open",
                )
            )

            fig_open_close.add_trace(
                go.Bar(
                    x=monthly_averages["Month"],
                    y=monthly_averages["Close"],
                    name="Close",
                )
            )

            fig_open_close.update_layout(
                barmode="group",
                title=f"Monthly Average Open and Close Prices for {selected_year}",
                xaxis_title="Month",
                yaxis_title="Price ($)",
                legend_title="Price Type",
                plot_bgcolor="black",
                paper_bgcolor="black",
                font=dict(color="white"),
            )

            st.plotly_chart(fig_open_close, use_container_width=True)

            st.markdown(
                """
                ### Monthly Average Open and Close Prices

                This chart compares monthly opening and closing price averages.
                It gives a simple view of whether months generally ended stronger or weaker.
                """
            )

    # --------------------------------------------------------
    # Quarterly Trends
    # --------------------------------------------------------
    elif analysis_option == "Quarterly Trends":
        st.subheader("Quarterly Trends")
        st.subheader("Candlestick Chart for Quarters")

        selected_year = st.selectbox("Select Year", available_years)

        quarters = {
            "First Quarter (Jan-Mar)": (1, 3),
            "Second Quarter (Apr-Jun)": (4, 6),
            "Third Quarter (Jul-Sep)": (7, 9),
            "Fourth Quarter (Oct-Dec)": (10, 12),
        }

        selected_quarter = st.selectbox("Select Quarter", list(quarters.keys()))

        start_month, end_month = quarters[selected_quarter]

        quarter_data = btc[
            (btc.index.year == selected_year)
            & (btc.index.month >= start_month)
            & (btc.index.month <= end_month)
        ].copy()

        if quarter_data.empty:
            st.warning("No data available for the selected quarter.")
        else:
            fig_candle = go.Figure(
                data=[
                    go.Candlestick(
                        x=quarter_data.index,
                        open=quarter_data["Open"],
                        high=quarter_data["High"],
                        low=quarter_data["Low"],
                        close=quarter_data["Close"],
                    )
                ]
            )

            fig_candle.update_layout(
                title=f"Bitcoin Candlestick Chart - {selected_quarter} {selected_year}",
                xaxis_title="Date",
                yaxis_title="Price ($)",
                xaxis_rangeslider_visible=True,
                plot_bgcolor="black",
                paper_bgcolor="black",
                font=dict(color="white"),
            )

            st.plotly_chart(fig_candle, use_container_width=True)

            st.markdown(
                f"""
                ### Candlestick Chart

                This chart shows Bitcoin's open, high, low, and close prices during
                {selected_quarter} of {selected_year}.

                ### Insights

                - Candlesticks help show price movement more richly than a simple line chart.
                - Long candles suggest strong price movement.
                - Small candles may suggest hesitation or reduced volatility.
                """
            )

    # --------------------------------------------------------
    # Regression Analysis
    # --------------------------------------------------------
    elif analysis_option == "Regression Analysis":
        st.subheader("Simple Linear Trend Analysis")

        selected_year = st.selectbox("Select Year", available_years)

        year_data = btc[btc.index.year == selected_year].copy()

        if len(year_data) <= 1:
            st.warning("Not enough data available for regression analysis.")
        else:
            X, y, predictions, results = run_linear_regression(year_data)

            results_df = pd.DataFrame(
                {
                    "Year": [selected_year],
                    "Coefficient": [results["Coefficient"]],
                    "Intercept": [results["Intercept"]],
                    "R-squared": [results["R-squared"]],
                }
            )

            st.subheader(f"Regression Results for {selected_year}")
            st.table(results_df)

            fig, ax = plt.subplots(figsize=(10, 6))

            ax.scatter(X, y, label="Actual Prices")
            ax.plot(X, predictions, label="Regression Line")

            ax.set_xlabel("Days")
            ax.set_ylabel("Bitcoin Price ($)")
            ax.set_title(f"Simple Linear Trend Analysis for {selected_year}")
            ax.legend()
            ax.grid(True)

            st.pyplot(fig)

            st.markdown(
                f"""
                ### Overview

                This analysis fits a simple linear trend line to Bitcoin's closing prices
                for {selected_year}.

                ### Important Note

                This is not a full forecasting model. It only shows whether the selected
                year had an overall upward or downward linear trend.

                Bitcoin price behaviour is usually nonlinear, volatile, and influenced by
                market sentiment, macroeconomic conditions, regulation, liquidity, and investor behaviour.
                """
            )

    # --------------------------------------------------------
    # Volatility Analysis
    # --------------------------------------------------------
    elif analysis_option == "Volatility Analysis":
        st.subheader("Volatility Analysis")

        selected_year = st.selectbox("Select Year", available_years)

        year_data = btc[btc.index.year == selected_year].copy()
        year_data["Daily Return"] = year_data["Close"].pct_change()

        volatility_window = st.slider(
            "Select Rolling Volatility Window",
            min_value=7,
            max_value=90,
            value=30,
        )

        year_data["Volatility"] = year_data["Daily Return"].rolling(
            window=volatility_window
        ).std()

        fig_volatility = px.line(
            year_data,
            x=year_data.index,
            y="Volatility",
            title=f"Bitcoin Rolling Volatility for {selected_year}",
        )

        fig_volatility.update_layout(
            xaxis_title="Date",
            yaxis_title="Volatility",
            plot_bgcolor="black",
            paper_bgcolor="black",
            font=dict(color="white"),
            hovermode="x unified",
        )

        st.plotly_chart(fig_volatility, use_container_width=True)

        st.markdown(
            """
            ### Volatility Analysis

            Volatility measures how much Bitcoin's returns fluctuate over time.

            ### Key Points

            - Higher volatility means greater uncertainty and risk.
            - Lower volatility suggests more stable price movement.
            - Rolling volatility is useful because market risk changes over time.
            """
        )

    # --------------------------------------------------------
    # Returns Analysis
    # --------------------------------------------------------
    elif analysis_option == "Returns Analysis":
        st.subheader("Returns Analysis")

        selected_year = st.selectbox("Select Year", available_years)

        year_data = btc_with_returns[btc_with_returns.index.year == selected_year].copy()

        if year_data.empty:
            st.warning("No data available for the selected year.")
        else:
            fig_returns = px.line(
                year_data,
                x=year_data.index,
                y="Daily Return",
                title=f"Bitcoin Daily Returns for {selected_year}",
            )

            fig_returns.update_layout(
                xaxis_title="Date",
                yaxis_title="Daily Return",
                plot_bgcolor="black",
                paper_bgcolor="black",
                font=dict(color="white"),
                hovermode="x unified",
            )

            st.plotly_chart(fig_returns, use_container_width=True)

            fig_hist = px.histogram(
                year_data.dropna(),
                x="Daily Return",
                nbins=50,
                title=f"Distribution of Bitcoin Daily Returns for {selected_year}",
            )

            fig_hist.update_layout(
                xaxis_title="Daily Return",
                yaxis_title="Frequency",
                plot_bgcolor="black",
                paper_bgcolor="black",
                font=dict(color="white"),
            )

            st.plotly_chart(fig_hist, use_container_width=True)

            st.markdown(
                """
                ### Returns Analysis

                Returns are often more useful than raw prices in financial analysis.

                ### Why Returns Matter

                - They show percentage change rather than absolute price level.
                - They help compare different time periods more fairly.
                - They are commonly used in risk, volatility, and portfolio analysis.
                """
            )


# ============================================================
# Time Series Analysis Page
# ============================================================
elif page == "Time Series Analysis":
    st.header("Time Series Analysis")

    ts_option = st.selectbox(
        "Select Time Series Analysis",
        [
            "QQ Plot",
            "Lag Plot",
            "ACF Plot",
            "Seasonality",
            "Stationarity",
        ],
    )

    start_date_ts = st.date_input(
        "Select Start Date",
        value=btc.index.min().date(),
        key="ts_start_date",
    )

    ts_data = btc.loc[pd.to_datetime(start_date_ts):].copy()

    if ts_data.empty:
        st.warning("No data available from the selected start date.")
        st.stop()

    # --------------------------------------------------------
    # QQ Plot
    # --------------------------------------------------------
    if ts_option == "QQ Plot":
        st.subheader("QQ Plot Results")

        fig, ax = plt.subplots(figsize=(8, 6))
        stats.probplot(ts_data["Close"].dropna(), plot=ax)
        ax.set_title("QQ Plot of Bitcoin Closing Prices")

        st.pyplot(fig)

        st.markdown(
            """
            ### QQ Plot Summary

            A QQ plot compares the distribution of Bitcoin prices with a normal distribution.

            ### Interpretation

            - If the points follow the diagonal line closely, the data is approximately normal.
            - If the points deviate strongly, the data is not normally distributed.
            - Financial price data often does not follow a perfect normal distribution.
            """
        )

    # --------------------------------------------------------
    # Lag Plot
    # --------------------------------------------------------
    elif ts_option == "Lag Plot":
        st.subheader("Lag Plot Results")

        lag = st.slider(
            "Select Lag Value",
            min_value=1,
            max_value=365,
            value=1,
        )

        lag_data = ts_data.copy()
        lag_data[f"Lag_{lag}"] = lag_data["Close"].shift(lag)
        lag_data = lag_data.dropna()

        fig, ax = plt.subplots(figsize=(8, 6))

        ax.scatter(
            lag_data["Close"],
            lag_data[f"Lag_{lag}"],
            edgecolors="k",
        )

        ax.set_xlabel("Close")
        ax.set_ylabel(f"Lagged Close Price: Lag {lag}")
        ax.set_title(f"Lag Plot for Bitcoin Close Price - Lag {lag}")

        st.pyplot(fig)

        st.markdown(
            f"""
            ### Lag Plot Summary

            This plot compares Bitcoin's current closing price with its value from {lag}
            previous time step(s).

            ### Interpretation

            - A clear pattern suggests autocorrelation.
            - A random scatter suggests weak relationship at that lag.
            - Autocorrelation helps reveal time-based dependency in the data.
            """
        )

    # --------------------------------------------------------
    # ACF Plot
    # --------------------------------------------------------
    elif ts_option == "ACF Plot":
        st.subheader("ACF Plot Results")

        num_lags = st.slider(
            "Select Number of Lags",
            min_value=1,
            max_value=365,
            value=90,
        )

        close_series = ts_data["Close"].dropna()

        fig, ax = plt.subplots(figsize=(12, 6))
        plot_acf(close_series, lags=num_lags, zero=False, ax=ax)
        ax.set_title(f"ACF Plot of Bitcoin Close Price - Lags = {num_lags}")

        st.pyplot(fig)

        st.markdown(
            """
            ### ACF Plot Summary

            The Autocorrelation Function plot shows how strongly current values relate
            to past values.

            ### Interpretation

            - Large spikes suggest meaningful autocorrelation.
            - Bars outside the confidence interval may be statistically significant.
            - ACF is useful when selecting time series forecasting models.
            """
        )

    # --------------------------------------------------------
    # Seasonality
    # --------------------------------------------------------
    elif ts_option == "Seasonality":
        st.subheader("Seasonal Decomposition")

        seasonality_option = st.radio(
            "Select Seasonality Option",
            [
                "Yearly Seasonality",
                "Weekly Seasonality",
            ],
        )

        close_series = ts_data["Close"].copy()
        close_series = close_series.asfreq("D")
        close_series = close_series.ffill()

        if seasonality_option == "Yearly Seasonality":
            period = 365
            title = "Yearly Seasonality"
        else:
            period = 7
            title = "Weekly Seasonality"

        if len(close_series) < period * 2:
            st.warning(
                "Not enough data for this seasonal decomposition. "
                "Select an earlier start date or choose weekly seasonality."
            )
        else:
            decomposition = seasonal_decompose(
                close_series,
                model="multiplicative",
                period=period,
            )

            fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)

            axes[0].plot(decomposition.observed)
            axes[0].set_ylabel("Observed")

            axes[1].plot(decomposition.trend)
            axes[1].set_ylabel("Trend")

            axes[2].plot(decomposition.seasonal)
            axes[2].set_ylabel("Seasonal")

            axes[3].plot(decomposition.resid)
            axes[3].set_ylabel("Residual")

            fig.suptitle(f"Bitcoin Seasonal Decomposition - {title}", fontsize=16)
            plt.tight_layout()

            st.pyplot(fig)

            st.markdown(
                f"""
                ### {title} Decomposition Summary

                Seasonal decomposition separates the time series into:

                - **Observed**: the original Bitcoin price series.
                - **Trend**: the long-term direction.
                - **Seasonal**: repeating pattern.
                - **Residual**: unexplained movement after trend and seasonality are removed.
                """
            )

    # --------------------------------------------------------
    # Stationarity
    # --------------------------------------------------------
    elif ts_option == "Stationarity":
        st.subheader("Stationarity Results - Augmented Dickey-Fuller Test")

        close_series = ts_data["Close"].dropna()

        result = adfuller(close_series)

        test_statistic = result[0]
        p_value = result[1]
        lags_used = result[2]
        observations_used = result[3]
        critical_values = result[4]

        st.write(f"Test Statistic: {test_statistic}")
        st.write(f"P-Value: {p_value}")
        st.write(f"Lags Used: {lags_used}")
        st.write(f"Number of Observations Used: {observations_used}")

        st.write("Critical Values:")
        for key, value in critical_values.items():
            st.write(f"{key}: {value}")

        alpha = 0.05

        st.subheader("Stationarity Assessment")

        if p_value <= alpha:
            st.success(
                f"P-value ({p_value:.5f}) is less than or equal to {alpha}. "
                "The data is likely stationary. Reject the null hypothesis."
            )
        else:
            st.warning(
                f"P-value ({p_value:.5f}) is greater than {alpha}. "
                "The data is likely not stationary. Fail to reject the null hypothesis."
            )

        st.markdown(
            """
            ### ADF Test Interpretation

            The Augmented Dickey-Fuller test checks whether a time series is stationary.

            - **Null hypothesis**: the series is not stationary.
            - **Alternative hypothesis**: the series is stationary.

            Bitcoin prices are often non-stationary because the price level changes over time.
            In many financial models, analysts use returns or differenced prices instead of raw prices.
            """
        )


# ============================================================
# Models Page
# ============================================================
elif page == "Models":
    st.header("Models")

    model_option = st.selectbox(
        "Select Model",
        [
            "Moving Average Baseline",
            "Simple Linear Regression",
        ],
    )

    selected_year = st.selectbox("Select Year", available_years)

    model_data = btc[btc.index.year == selected_year].copy()

    if model_data.empty:
        st.warning("No data available for the selected year.")
        st.stop()

    # --------------------------------------------------------
    # Moving Average Baseline
    # --------------------------------------------------------
    if model_option == "Moving Average Baseline":
        st.subheader("Moving Average Baseline Model")

        window = st.slider(
            "Select Moving Average Window",
            min_value=7,
            max_value=120,
            value=30,
        )

        ma_data = moving_average_forecast(model_data, window=window)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=ma_data.index,
                y=ma_data["Close"],
                mode="lines",
                name="Actual Close Price",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=ma_data.index,
                y=ma_data[f"MA_{window}"],
                mode="lines",
                name=f"{window}-Day Moving Average",
            )
        )

        fig.update_layout(
            title=f"Bitcoin Moving Average Baseline for {selected_year}",
            xaxis_title="Date",
            yaxis_title="Price ($)",
            plot_bgcolor="black",
            paper_bgcolor="black",
            font=dict(color="white"),
            hovermode="x unified",
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            """
            ### Moving Average Baseline

            A moving average smooths price movement by averaging recent values.

            ### Why It Is Useful

            - It helps reduce short-term noise.
            - It shows the general trend direction.
            - It provides a simple baseline before using advanced models.

            This is not a strong predictive model, but it is useful for comparison.
            """
        )

    # --------------------------------------------------------
    # Simple Linear Regression
    # --------------------------------------------------------
    elif model_option == "Simple Linear Regression":
        st.subheader("Simple Linear Regression Model")

        if len(model_data) <= 1:
            st.warning("Not enough data for regression.")
        else:
            X, y, predictions, results = run_linear_regression(model_data)

            results_df = pd.DataFrame(
                {
                    "Metric": ["Coefficient", "Intercept", "R-squared"],
                    "Value": [
                        results["Coefficient"],
                        results["Intercept"],
                        results["R-squared"],
                    ],
                }
            )

            st.table(results_df)

            fig, ax = plt.subplots(figsize=(10, 6))

            ax.scatter(X, y, label="Actual Prices")
            ax.plot(X, predictions, label="Regression Line")

            ax.set_xlabel("Days")
            ax.set_ylabel("Bitcoin Close Price ($)")
            ax.set_title(f"Simple Linear Regression for {selected_year}")
            ax.legend()
            ax.grid(True)

            st.pyplot(fig)

            st.markdown(
                """
                ### Model Explanation

                This model uses time steps to estimate Bitcoin closing price.

                ### Important Warning

                This is a simple educational model. Bitcoin price prediction requires
                more advanced approaches because the market is volatile, nonlinear,
                and affected by external events.

                Better future improvements may include:

                - ARIMA
                - SARIMA
                - Prophet
                - XGBoost with lag features
                - LSTM neural networks
                - Risk-adjusted performance metrics
                """
            )
