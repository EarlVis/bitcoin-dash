# ============================================================
# Bitcoin Masters - Streamlit dashboard (v2)
# Data: Yahoo Finance via yfinance (ingestion unchanged)
# ============================================================
from urllib.request import urlopen

import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from statsmodels.tsa.stattools import acf, adfuller
from statsmodels.tsa.seasonal import seasonal_decompose


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
st.set_page_config(page_title="Bitcoin Masters", page_icon="₿", layout="wide")

TICKER = "BTC-USD"
HISTORY_PERIOD = "10y"
TRADING_DAYS = 365  # crypto trades every day, so annualise with 365 rather than 252
LOGO_URL = "https://s2.coinmarketcap.com/static/img/coins/64x64/1.png"

PAGES = ["Home", "Exploratory Data Analysis", "Time Series Analysis", "Models"]
EDA_OPTIONS = [
    "Volume Analysis",
    "Yearly Trends",
    "Quarterly Trends",
    "Regression Analysis",
    "Volatility Analysis",
    "Returns Analysis",
    "Drawdown Analysis",
]
TS_OPTIONS = ["QQ Plot", "Lag Plot", "ACF Plot", "Seasonality", "Stationarity"]
QUARTERS = {
    "Q1 (Jan-Mar)": (1, 3),
    "Q2 (Apr-Jun)": (4, 6),
    "Q3 (Jul-Sep)": (7, 9),
    "Q4 (Oct-Dec)": (10, 12),
}


# ------------------------------------------------------------
# Data loading
# ------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner="Fetching Bitcoin data from Yahoo Finance...")
def load_btc_data():
    """Stream BTC-USD history from Yahoo Finance. Cache refreshes hourly."""
    data = yf.Ticker(TICKER).history(period=HISTORY_PERIOD).reset_index()
    if data.empty:
        raise ValueError("No data was returned from Yahoo Finance.")
    data["Date"] = pd.to_datetime(data["Date"]).dt.tz_localize(None)
    data = data[["Date", "Open", "High", "Low", "Close", "Volume"]].dropna()
    return data.set_index("Date").sort_index()


@st.cache_data(ttl=86400, show_spinner=False)
def load_logo_bytes(url):
    """Fetch the logo once a day; a failure just hides the image."""
    try:
        with urlopen(url, timeout=5) as response:
            return response.read()
    except Exception:
        return None


def add_derived_columns(data):
    """
    Compute returns and moving averages on the FULL series, so rolling
    windows never reset when the user changes the date filter.
    """
    out = data.copy()
    out["Daily Return"] = out["Close"].pct_change()
    out["Log Return"] = np.log(out["Close"]).diff()
    out["SMA 50"] = out["Close"].rolling(50).mean()
    out["SMA 200"] = out["Close"].rolling(200).mean()
    return out


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def filter_by_date(data, start, end):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    return data.loc[(data.index >= start) & (data.index <= end)]


def drawdown_series(close):
    """Fractional drop from the running peak (0 at a new high, negative otherwise)."""
    return close / close.cummax() - 1


def annualised_volatility(log_returns):
    clean = log_returns.dropna()
    if len(clean) < 2:
        return np.nan
    return clean.std(ddof=1) * np.sqrt(TRADING_DAYS)


def rolling_volatility(log_returns, window):
    return log_returns.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS)


def fmt_usd(x, decimals=2):
    return "–" if pd.isna(x) else f"${x:,.{decimals}f}"


def fmt_pct(x, signed=True):
    if pd.isna(x):
        return "–"
    return f"{x:+.2%}" if signed else f"{x:.2%}"


def delta_pct(x):
    """Delta argument for st.metric: None hides the delta entirely."""
    return None if pd.isna(x) else fmt_pct(x)


def style_fig(fig, title=None, y_title=None, x_title="Date", height=480):
    fig.update_layout(
        template="plotly_dark",
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        hovermode="x unified",
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def show(fig):
    # If your Streamlit version warns about this argument, change it in this one place.
    st.plotly_chart(fig, use_container_width=True)


def year_selector(data, key):
    years = sorted({int(y) for y in data.index.year})
    return st.selectbox("Select year", years, index=len(years) - 1, key=key)


# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------
try:
    btc = load_btc_data()
except Exception as e:
    st.error("Failed to load Bitcoin data. Check your internet connection or Yahoo Finance availability.")
    st.exception(e)
    st.stop()

full = add_derived_columns(btc)


# ------------------------------------------------------------
# Sidebar: navigation and the date filter used by EVERY page
# ------------------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Select a page", PAGES)

st.sidebar.markdown("---")
st.sidebar.subheader("Date range")

data_min = btc.index.min().date()
data_max = btc.index.max().date()
start_date = st.sidebar.date_input("Start date", value=data_min, min_value=data_min, max_value=data_max)
end_date = st.sidebar.date_input("End date", value=data_max, min_value=data_min, max_value=data_max)

if start_date > end_date:
    st.sidebar.error("Start date must be on or before the end date.")
    st.stop()

view = filter_by_date(full, start_date, end_date)
if view.empty:
    st.warning("No data available for the selected date range.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.download_button(
    "Download selected range (CSV)",
    data=view[["Open", "High", "Low", "Close", "Volume"]].to_csv().encode("utf-8"),
    file_name=f"btc_{start_date}_{end_date}.csv",
    mime="text/csv",
)

st.title("Bitcoin Masters")


# ============================================================
# Home
# ============================================================
def page_home(view, full):
    st.header("Home")

    left, right = st.columns([1, 5])
    with left:
        logo = load_logo_bytes(LOGO_URL)
        if logo:
            st.image(logo, width=72)
        st.caption("Bitcoin (BTC-USD)")
    with right:
        st.subheader("Welcome to the home of all things crypto.")
        st.markdown(
            "Bitcoin is one of the most widely observed digital assets in the world. "
            "This dashboard explores its historical price movement, trading volume, "
            "volatility, time series behaviour and simple forecasting baselines."
        )

    close = view["Close"]
    latest = close.iloc[-1]
    change_1d = close.iloc[-1] / close.iloc[-2] - 1 if len(close) > 1 else np.nan
    range_return = close.iloc[-1] / close.iloc[0] - 1
    max_drawdown = drawdown_series(close).min()
    volatility = annualised_volatility(view["Log Return"])
    year_ago = full.index.max() - pd.Timedelta(days=365)
    high_52w = full.loc[full.index > year_ago, "Close"].max()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Latest close", fmt_usd(latest), delta_pct(change_1d))
    c2.metric("Return over range", fmt_pct(range_return))
    c3.metric("Max drawdown in range", fmt_pct(max_drawdown, signed=False))
    c4.metric("Annualised volatility", fmt_pct(volatility, signed=False))
    c5.metric("52-week high", fmt_usd(high_52w, 0), delta_pct(latest / high_52w - 1))
    st.caption(
        "The latest candle is still forming until midnight UTC. The 52-week high uses the full "
        "dataset, not just the selected range."
    )

    st.divider()

    show_log = st.toggle("Logarithmic price scale", value=False)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view.index, y=close, name="Close", mode="lines", line=dict(width=2)))
    fig.add_trace(go.Scatter(x=view.index, y=view["SMA 50"], name="50-day average",
                             mode="lines", line=dict(width=1.2, dash="dot")))
    fig.add_trace(go.Scatter(x=view.index, y=view["SMA 200"], name="200-day average",
                             mode="lines", line=dict(width=1.2, dash="dash")))
    if show_log:
        fig.update_yaxes(type="log")
    style_fig(fig, "Bitcoin close price", "Price (USD)")
    show(fig)

    st.subheader("Recent data")
    show_all = st.checkbox("Show all rows in the selected range")
    table = (view if show_all else view.tail(5))[["Open", "High", "Low", "Close", "Volume"]].reset_index()
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Date": st.column_config.DatetimeColumn("Date", format="YYYY-MM-DD"),
            "Open": st.column_config.NumberColumn(format="$%.2f"),
            "High": st.column_config.NumberColumn(format="$%.2f"),
            "Low": st.column_config.NumberColumn(format="$%.2f"),
            "Close": st.column_config.NumberColumn(format="$%.2f"),
            "Volume": st.column_config.NumberColumn(format="%.0f"),
        },
    )

    st.markdown(
        """
        ### How to read this

        - The solid line is the daily closing price over the selected range.
        - The 50- and 200-day averages smooth out day-to-day noise. Traders often watch
          when the shorter average crosses the longer one, but that is a heuristic, not a forecast.
        - Long-term trends describe market cycles. They do not predict future prices.
        """
    )


# ============================================================
# Exploratory Data Analysis
# ============================================================
def eda_volume(view, full):
    st.subheader("Trading volume")
    year = year_selector(view, "volume_year")
    yd = view[view.index.year == year]
    if yd.empty:
        st.warning("No data available for the selected year.")
        return

    vol_30 = full["Volume"].rolling(30).mean().reindex(yd.index)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yd.index, y=yd["Volume"], name="Daily volume", mode="lines"))
    fig.add_trace(go.Scatter(x=yd.index, y=vol_30, name="30-day average", mode="lines",
                             line=dict(width=3)))
    style_fig(fig, f"Bitcoin trading volume, {year}", "Volume")
    show(fig)

    st.markdown(
        """
        Volume shows how much was traded. High volume alongside a large price move suggests
        conviction; low volume suggests hesitation. The 30-day average uses the full history,
        so it is not distorted at the start of the year.
        """
    )


def eda_yearly(view):
    st.subheader("Yearly trends")
    year = year_selector(view, "yearly_year")
    yd = view[view.index.year == year]
    if yd.empty:
        st.warning("No data available for the selected year.")
        return

    fig = go.Figure(go.Scatter(x=yd.index, y=yd["Close"], mode="lines", name="Close"))
    fig.update_xaxes(rangeslider_visible=True)
    style_fig(fig, f"Close price, {year}", "Price (USD)")
    show(fig)

    # True monthly high/low/open/close (not averages of daily values)
    monthly = yd.resample("ME").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    labels = monthly.index.strftime("%b %Y")

    fig_range = go.Figure([
        go.Bar(x=labels, y=monthly["High"], name="Monthly high"),
        go.Bar(x=labels, y=monthly["Low"], name="Monthly low"),
    ])
    fig_range.update_layout(barmode="group")
    style_fig(fig_range, f"Monthly high and low, {year}", "Price (USD)", x_title="Month")
    show(fig_range)

    fig_oc = go.Figure([
        go.Bar(x=labels, y=monthly["Open"], name="Month open"),
        go.Bar(x=labels, y=monthly["Close"], name="Month close"),
    ])
    fig_oc.update_layout(barmode="group")
    style_fig(fig_oc, f"Monthly open and close, {year}", "Price (USD)", x_title="Month")
    show(fig_oc)


def eda_quarterly(view):
    st.subheader("Quarterly candlestick chart")
    year = year_selector(view, "quarter_year")
    quarter = st.selectbox("Select quarter", list(QUARTERS))
    start_m, end_m = QUARTERS[quarter]

    qd = view[
        (view.index.year == year)
        & (view.index.month >= start_m)
        & (view.index.month <= end_m)
    ]
    if qd.empty:
        st.warning("No data available for the selected quarter.")
        return

    fig = go.Figure(go.Candlestick(
        x=qd.index, open=qd["Open"], high=qd["High"], low=qd["Low"], close=qd["Close"], name="BTC-USD",
    ))
    fig.update_xaxes(rangeslider_visible=False)
    style_fig(fig, f"Bitcoin candlesticks, {quarter} {year}", "Price (USD)")
    show(fig)

    st.markdown(
        """
        Each candle shows open, high, low and close for one day. Long bodies mean strong
        directional movement; small bodies with long wicks mean the price swung and came back.
        """
    )


def eda_regression(view):
    st.subheader("Linear trend within a year")
    year = year_selector(view, "regression_year")
    yd = view[view.index.year == year]
    if len(yd) < 3:
        st.warning("Not enough data in this year for a regression.")
        return

    x = np.arange(len(yd))
    y = yd["Close"].values
    fit = stats.linregress(x, y)
    fitted = fit.intercept + fit.slope * x

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Slope (USD per day)", f"{fit.slope:,.2f}")
    c2.metric("R²", f"{fit.rvalue ** 2:.3f}")
    c3.metric("p-value (slope)", f"{fit.pvalue:.2g}")
    c4.metric("Days in sample", f"{len(yd)}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yd.index, y=y, mode="markers", name="Actual close", marker=dict(size=5)))
    fig.add_trace(go.Scatter(x=yd.index, y=fitted, mode="lines", name="Linear fit", line=dict(width=3)))
    style_fig(fig, f"Linear trend, {year}", "Price (USD)")
    show(fig)

    st.markdown(
        """
        This is an in-sample description of direction, not a forecast. Bitcoin prices are
        nonlinear and autocorrelated, so a low R² is normal and the p-value is indicative only,
        because it assumes independent observations.
        """
    )


def eda_volatility(full, view):
    st.subheader("Rolling volatility")
    year = year_selector(view, "volatility_year")
    window = st.slider("Rolling window (days)", 7, 90, 30, key="volatility_window")
    yd = view[view.index.year == year]
    if yd.empty:
        st.warning("No data available for the selected year.")
        return

    # Rolling on the full series, then sliced: January is not artificially calm or noisy.
    roll = rolling_volatility(full["Log Return"], window).reindex(yd.index)
    fig = go.Figure(go.Scatter(x=yd.index, y=roll, mode="lines", name=f"{window}-day volatility"))
    style_fig(fig, f"Annualised rolling volatility, {year}", "Volatility (annualised)")
    show(fig)

    latest_valid = roll.dropna()
    c1, c2 = st.columns(2)
    c1.metric("Latest annualised volatility",
              fmt_pct(latest_valid.iloc[-1] if len(latest_valid) else np.nan, signed=False))
    c2.metric("Average for the year", fmt_pct(roll.mean(), signed=False))


def eda_returns(full, view):
    st.subheader("Daily returns")
    year = year_selector(view, "returns_year")
    ret = view[view.index.year == year]["Daily Return"].dropna()
    if len(ret) < 3:
        st.warning("Not enough data in this year for returns analysis.")
        return

    fig = go.Figure(go.Scatter(x=ret.index, y=ret * 100, mode="lines", name="Daily return"))
    style_fig(fig, f"Daily returns, {year}", "Daily return (%)")
    show(fig)

    fig_hist = go.Figure(go.Histogram(x=ret * 100, nbinsx=50, name="Daily return"))
    style_fig(fig_hist, f"Distribution of daily returns, {year}", "Days", x_title="Daily return (%)")
    show(fig_hist)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean daily return", f"{ret.mean() * 100:.2f}%")
    c2.metric("Std. deviation", f"{ret.std(ddof=1) * 100:.2f}%")
    c3.metric("Skewness", f"{stats.skew(ret):.2f}")
    c4.metric("Excess kurtosis", f"{stats.kurtosis(ret):.2f}")

    st.markdown(
        """
        Returns are better than raw prices for comparing periods, because they measure change
        rather than level. Excess kurtosis above zero means extreme days occur more often than a
        normal distribution would predict, which is typical for crypto.
        """
    )


def eda_drawdown(view):
    st.subheader("Drawdown from peak")
    dd = drawdown_series(view["Close"])
    trough = dd.idxmin()

    fig = go.Figure(go.Scatter(x=dd.index, y=dd * 100, mode="lines", fill="tozeroy", name="Drawdown"))
    style_fig(fig, "Drawdown from previous peak", "Drawdown (%)")
    show(fig)

    c1, c2 = st.columns(2)
    c1.metric("Max drawdown", fmt_pct(dd.min(), signed=False))
    c2.metric("Trough date", trough.strftime("%d %b %Y"))
    st.caption("Peaks are measured within the selected date range.")


def page_eda(view, full):
    st.header("Exploratory Data Analysis")
    option = st.selectbox("Select analysis", EDA_OPTIONS)

    if option == "Volume Analysis":
        eda_volume(view, full)
    elif option == "Yearly Trends":
        eda_yearly(view)
    elif option == "Quarterly Trends":
        eda_quarterly(view)
    elif option == "Regression Analysis":
        eda_regression(view)
    elif option == "Volatility Analysis":
        eda_volatility(full, view)
    elif option == "Returns Analysis":
        eda_returns(full, view)
    elif option == "Drawdown Analysis":
        eda_drawdown(view)


# ============================================================
# Time Series Analysis
# ============================================================
def ts_qq(log_returns):
    st.subheader("QQ plot of log returns")
    if len(log_returns) < 10:
        st.warning("Not enough data for a QQ plot.")
        return

    (osm, osr), (slope, intercept, _) = stats.probplot(log_returns.values, dist="norm")
    line_x = np.array([osm.min(), osm.max()])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Log returns", marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=line_x, y=slope * line_x + intercept, mode="lines", name="Normal reference"))
    style_fig(fig, "Log returns against a normal distribution", "Observed quantiles",
              x_title="Theoretical normal quantiles", height=520)
    show(fig)

    st.markdown(
        """
        Points on the diagonal mean the returns look normal. Bending away at the ends means
        heavy tails: rare, large moves happen more often than a normal distribution allows.
        This plot uses log returns, because raw prices are never normal.
        """
    )


def ts_lag(log_returns):
    st.subheader("Lag plot of log returns")
    max_lag = min(365, len(log_returns) - 2)
    if max_lag < 3:
        st.warning("Not enough data for a lag plot.")
        return

    lag = st.slider("Lag (days)", 1, max_lag, 1)
    earlier = log_returns.iloc[:-lag].values
    later = log_returns.iloc[lag:].values

    fig = go.Figure(go.Scatter(x=earlier, y=later, mode="markers", name=f"Lag {lag}",
                               marker=dict(size=5, opacity=0.6)))
    style_fig(fig, f"Return today vs return {lag} day(s) earlier", "Return today",
              x_title=f"Return {lag} day(s) earlier", height=520)
    show(fig)

    corr = np.corrcoef(earlier, later)[0, 1]
    st.metric("Correlation at this lag", f"{corr:.3f}")
    st.markdown(
        """
        A tight diagonal cloud means returns depend on their past. A round cloud around zero
        means little linear dependence at that lag. Price levels are almost always strongly
        correlated with their own past, so this plot uses returns instead.
        """
    )


def ts_acf(log_returns):
    st.subheader("Autocorrelation of log returns")
    max_lag = min(365, len(log_returns) // 2)
    if max_lag < 3:
        st.warning("Not enough data for an ACF plot.")
        return

    nlags = st.slider("Number of lags", 2, max_lag, min(90, max_lag))
    vals, ci = acf(log_returns.values, nlags=nlags, alpha=0.05, fft=True)
    lags = np.arange(1, nlags + 1)
    vals = vals[1:]
    band = ci[1:, 1] - vals  # half-width of the 95% confidence band

    fig = go.Figure()
    fig.add_trace(go.Bar(x=lags, y=vals, name="Autocorrelation"))
    fig.add_trace(go.Scatter(x=lags, y=band, mode="lines", line=dict(dash="dash"), name="95% band"))
    fig.add_trace(go.Scatter(x=lags, y=-band, mode="lines", line=dict(dash="dash"),
                             showlegend=False))
    style_fig(fig, "Autocorrelation of daily log returns", "Correlation",
              x_title="Lag (days)", height=520)
    show(fig)

    st.markdown(
        """
        Bars outside the dashed band are statistically unusual at 95% confidence. With a few
        outliers, you will often see one or two bars poke out by chance, so look for clusters
        rather than single spikes.
        """
    )


def ts_seasonality(close):
    st.subheader("Seasonal decomposition (log price)")
    option = st.radio("Seasonality", ["Yearly", "Weekly"], horizontal=True)
    period = 365 if option == "Yearly" else 7

    daily = np.log(close).asfreq("D").ffill()
    if len(daily) < 2 * period:
        st.warning(f"Need at least {2 * period} days for {option.lower()} decomposition. Widen the date range.")
        return

    dec = seasonal_decompose(daily, model="additive", period=period)
    names = ["Observed (log price)", "Trend", "Seasonal", "Residual"]
    parts = [dec.observed, dec.trend, dec.seasonal, dec.resid]

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, subplot_titles=names, vertical_spacing=0.07)
    for i, part in enumerate(parts, start=1):
        fig.add_trace(go.Scatter(x=part.index, y=part.values, mode="lines", showlegend=False), row=i, col=1)
    style_fig(fig, f"{option} seasonality", None, height=850)
    show(fig)

    st.markdown(
        """
        The model is additive on log prices, which is the same as multiplicative on prices.
        Seasonal patterns in Bitcoin are weak and unstable, so expect the seasonal panel to
        be small compared with the residuals.
        """
    )


def ts_stationarity(close, log_returns):
    st.subheader("Stationarity: Augmented Dickey-Fuller test")
    st.markdown(
        "Null hypothesis: the series has a unit root (it is non-stationary). "
        "A small p-value favours stationarity."
    )

    if len(close) < 20 or len(log_returns) < 20:
        st.warning("Not enough data for the ADF test.")
        return

    summary = {}
    pvals = {}
    for label, series in [("Close price", close), ("Log returns", log_returns)]:
        res = adfuller(series.values, autolag="AIC")
        pvals[label] = res[1]
        summary[label] = {
            "Test statistic": f"{res[0]:.3f}",
            "p-value": f"{res[1]:.4f}",
            "Lags used": f"{res[2]}",
            "Observations": f"{res[3]}",
            "Critical value (5%)": f"{res[4]['5%']:.3f}",
        }

    st.table(pd.DataFrame(summary))

    for label, p in pvals.items():
        if p <= 0.05:
            st.success(f"{label}: p = {p:.4f} is at or below 0.05, so the test favours stationarity.")
        else:
            st.warning(f"{label}: p = {p:.4f} is above 0.05, so the test cannot reject a unit root.")

    st.markdown(
        """
        The usual result: prices fail the test and returns pass it. That is why most
        quantitative work models returns rather than prices.
        """
    )


def page_timeseries(view):
    st.header("Time Series Analysis")
    option = st.selectbox("Select analysis", TS_OPTIONS)

    close = view["Close"].dropna()
    log_returns = view["Log Return"].dropna()

    if option == "QQ Plot":
        ts_qq(log_returns)
    elif option == "Lag Plot":
        ts_lag(log_returns)
    elif option == "ACF Plot":
        ts_acf(log_returns)
    elif option == "Seasonality":
        ts_seasonality(close)
    elif option == "Stationarity":
        ts_stationarity(close, log_returns)


# ============================================================
# Models
# ============================================================
def page_models(view):
    st.header("Models")
    st.markdown(
        "Each model forecasts forward from a cut-off date, then is scored on prices it never saw. "
        "Scoring on unseen data is what separates a real test from a curve fitted to the past."
    )

    close = view["Close"]
    max_horizon = min(180, len(close) // 3)
    if max_horizon < 8:
        st.warning("Select a date range of at least about 3 weeks to run the models.")
        return

    horizon = st.slider("Forecast horizon (days)", 7, max_horizon, min(30, max_horizon))
    train = close.iloc[:-horizon]
    test = close.iloc[-horizon:]
    window = st.slider("Moving average window (days)", 2, min(120, len(train)), min(30, len(train)))

    steps = np.arange(1, horizon + 1)
    last = train.iloc[-1]
    drift = (train.iloc[-1] - train.iloc[0]) / (len(train) - 1)
    slope, intercept = np.polyfit(np.arange(len(train)), train.values, 1)
    t_test = len(train) + steps - 1

    forecasts = {
        "Naive (last close)": np.full(horizon, last),
        f"{window}-day moving average": np.full(horizon, train.iloc[-window:].mean()),
        "Drift (average daily change)": last + drift * steps,
        "Linear trend": slope * t_test + intercept,
    }

    actual = test.values
    rows = []
    for name, pred in forecasts.items():
        err = actual - pred
        rows.append({
            "Model": name,
            "MAE ($)": np.mean(np.abs(err)),
            "RMSE ($)": np.sqrt(np.mean(err ** 2)),
            "MAPE (%)": np.mean(np.abs(err / actual)) * 100,
        })
    scores = pd.DataFrame(rows).sort_values("RMSE ($)").reset_index(drop=True)

    st.subheader("Holdout scores")
    st.dataframe(
        scores.style.format({"MAE ($)": "${:,.0f}", "RMSE ($)": "${:,.0f}", "MAPE (%)": "{:.2f}%"}),
        hide_index=True,
    )
    st.success(f"Lowest RMSE on this holdout: {scores.loc[0, 'Model']}.")
    st.caption(
        "One holdout window is a single test, so a model that wins here may lose on another period. "
        "The naive forecast is the benchmark to beat, and it is hard to beat for Bitcoin."
    )

    context_start = max(0, len(train) - 3 * horizon)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=train.index[context_start:], y=train.values[context_start:],
                             name="Training data", mode="lines", line=dict(width=2)))
    fig.add_trace(go.Scatter(x=test.index, y=actual, name="Actual (holdout)", mode="lines",
                             line=dict(width=3)))
    for name, pred in forecasts.items():
        fig.add_trace(go.Scatter(x=test.index, y=pred, name=name, mode="lines", line=dict(dash="dot")))
    style_fig(fig, "Forecasts vs actual prices", "Price (USD)", height=520)
    show(fig)

    st.markdown(
        """
        ### Adding stronger models

        The forecasts are a dictionary, so ARIMA, Prophet or a gradient-boosting model with lag
        features can be added as one more entry. Add it, and keep the naive baseline in the
        table so the comparison stays honest.
        """
    )


# ============================================================
# Router
# ============================================================
if page == "Home":
    page_home(view, full)
elif page == "Exploratory Data Analysis":
    page_eda(view, full)
elif page == "Time Series Analysis":
    page_timeseries(view)
elif page == "Models":
    page_models(view)

st.divider()
st.caption("Data: Yahoo Finance via yfinance. For education and research only, not financial advice.")
