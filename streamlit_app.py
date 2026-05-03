# References:
# yfinance library: https://pypi.org/project/yfinance/
# Streamlit documentation: https://docs.streamlit.io/
# Pandas documentation: https://pandas.pydata.org/docs/
# Matplotlib documentation: https://matplotlib.org/stable/index.html
# Scikit learn IsolationForest: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html
# SQLite3 documentation: https://docs.python.org/3/library/sqlite3.html

import sqlite3
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import yfinance as yf
from sklearn.ensemble import IsolationForest


DB_NAME = "stock_history.db"


# -----------------------------
# DATABASE SETUP
# -----------------------------

def create_database():
    # Connect to the SQLite database file. If it does not exist, Python creates it.
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    # Create a table to store each stock search and the main results.
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS search_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT,
            latest_price REAL,
            avg_price REAL,
            high_price REAL,
            low_price REAL,
            trend TEXT,
            total_return REAL,
            search_date TEXT
        )
    """)

    # Save the database changes and close the connection.
    conn.commit()
    conn.close()


def save_to_history(stats):
    # Open the database so the current search can be saved.
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    # Insert the key stock results into the search history table.
    cursor.execute("""
        INSERT INTO search_history (
            ticker,
            latest_price,
            avg_price,
            high_price,
            low_price,
            trend,
            total_return,
            search_date
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        stats["ticker"],
        stats["latest"],
        stats["avg"],
        stats["high"],
        stats["low"],
        stats["trend"],
        stats["total_return"],
        datetime.now().strftime("%Y-%m-%d %H:%M")
    ))

    # Save the new row and close the database connection.
    conn.commit()
    conn.close()


def get_history():
    # Read the saved search history into a pandas DataFrame.
    conn = sqlite3.connect(DB_NAME)

    history = pd.read_sql_query("""
        SELECT
            search_date AS Date,
            ticker AS Ticker,
            latest_price AS Latest_Price,
            avg_price AS Average_Price,
            high_price AS High_Price,
            low_price AS Low_Price,
            trend AS Trend,
            total_return AS Total_Return_Percent
        FROM search_history
        ORDER BY id DESC
    """, conn)

    # Close the database connection after reading the data.
    conn.close()
    return history


def clear_history():
    # Open the database and delete all saved searches.
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM search_history")

    # Save the change and close the database connection.
    conn.commit()
    conn.close()


# -----------------------------
# STOCK DATA AND ANALYTICS
# -----------------------------

def run_analysis(ticker):
    # Download six months of daily stock data from Yahoo Finance.
    df = yf.download(
        ticker,
        period="6mo",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    # If the ticker does not return data, stop and show a useful error.
    if df.empty:
        raise ValueError("No data was found for this ticker. Please check the symbol and try again.")

    # Some yfinance results can have multi level column names, so this makes the Close column safer to use.
    if isinstance(df.columns, pd.MultiIndex):
        close_series = df["Close"].iloc[:, 0]
    else:
        close_series = df["Close"]

    # Keep only the closing price and remove missing rows.
    df = pd.DataFrame({"Close": close_series}).dropna()

    # Calculate simple and exponential moving averages for trend comparison.
    df["SMA_30"] = df["Close"].rolling(30).mean()
    df["SMA_60"] = df["Close"].rolling(60).mean()
    df["EMA_20"] = df["Close"].ewm(span=20).mean()

    # Calculate daily percentage change and total return.
    df["Daily_Return_%"] = df["Close"].pct_change() * 100
    df["Total_Return_%"] = ((1 + df["Close"].pct_change()).cumprod() - 1) * 100

    # Remove rows that still have missing values before using machine learning.
    df_clean = df.dropna().copy()

    # The analysis needs enough rows after the 60 day moving average is calculated.
    if len(df_clean) < 10:
        raise ValueError("Not enough data was available to complete the analysis.")

    # Use closing price and daily return together to find unusual trading days.
    features = df_clean[["Close", "Daily_Return_%"]]
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(features)

    # Mark normal days as 1 and unusual days as negative 1.
    df_clean["anomaly"] = model.predict(features)

    # Save only the rows that were detected as unusual.
    anomalies = df_clean[df_clean["anomaly"] == -1]

    # Use the most recent row for the summary numbers.
    latest_row = df_clean.iloc[-1]

    # Compare the 30 day and 60 day moving averages to label the trend.
    if latest_row["SMA_30"] > latest_row["SMA_60"]:
        trend = "Uptrend"
    elif latest_row["SMA_30"] < latest_row["SMA_60"]:
        trend = "Downtrend"
    else:
        trend = "Neutral"

    # Put the main results into one dictionary for the dashboard and database.
    stats = {
        "ticker": ticker,
        "latest": round(float(latest_row["Close"]), 2),
        "avg": round(float(df["Close"].mean()), 2),
        "high": round(float(df["Close"].max()), 2),
        "low": round(float(df["Close"].min()), 2),
        "sma_30": round(float(latest_row["SMA_30"]), 2),
        "sma_60": round(float(latest_row["SMA_60"]), 2),
        "ema_20": round(float(latest_row["EMA_20"]), 2),
        "daily_return": round(float(latest_row["Daily_Return_%"]), 2),
        "total_return": round(float(latest_row["Total_Return_%"]), 2),
        "trend": trend
    }

    return df_clean, stats, anomalies


def draw_chart(df, stats, anomalies):
    # Create a chart for the stock price, moving averages, and anomaly points.
    fig, ax = plt.subplots(figsize=(11, 5.5))

    # Plot the closing price line.
    ax.plot(df.index, df["Close"], label="Close Price", linewidth=1.5)

    # Plot the moving average lines.
    ax.plot(df.index, df["SMA_30"], label="SMA 30", linewidth=1, linestyle="--")
    ax.plot(df.index, df["SMA_60"], label="SMA 60", linewidth=1, linestyle="--")
    ax.plot(df.index, df["EMA_20"], label="EMA 20", linewidth=1, linestyle="--")

    # Mark unusual days with red dots so they stand out on the chart.
    if not anomalies.empty:
        ax.scatter(
            anomalies.index,
            anomalies["Close"],
            color="red",
            zorder=5,
            label="Anomaly",
            s=40
        )

    # Add chart labels and formatting.
    ax.set_title(f"{stats['ticker']} Stock Price, Moving Averages, and Anomalies")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price USD")
    ax.legend(loc="upper left", fontsize=8)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()

    return fig


# -----------------------------
# STREAMLIT DASHBOARD
# -----------------------------

# Create the database as soon as the app starts.
create_database()

# Set the web page title and layout.
st.set_page_config(
    page_title="Stock Analytics Dashboard",
    page_icon="📈",
    layout="wide"
)

# Main title and project explanation.
st.title("Stock Analytics Dashboard")
st.write(
    "This dashboard pulls live stock market data, calculates moving averages, "
    "detects unusual trading days, and saves each search in a backend database."
)

# Sidebar gives users simple directions.
st.sidebar.header("How to use the app")
st.sidebar.write("1. Enter a stock ticker like AAPL, MSFT, TSLA, or NVDA.")
st.sidebar.write("2. Click Analyze Stock.")
st.sidebar.write("3. View the chart, statistics, anomalies, and saved search history.")
st.sidebar.info("The red dots on the chart show unusual trading days detected by Isolation Forest.")

# User enters the ticker symbol here.
ticker = st.text_input("Enter a stock ticker symbol", value="AAPL").strip().upper()

# Create three buttons across the page.
button_col1, button_col2, button_col3 = st.columns(3)
analyze_clicked = button_col1.button("Analyze Stock", use_container_width=True)
history_clicked = button_col2.button("View History", use_container_width=True)
clear_clicked = button_col3.button("Clear History", use_container_width=True)

# Run the analysis when the user clicks Analyze Stock.
if analyze_clicked:
    if ticker == "":
        st.warning("Please enter a stock ticker.")
    else:
        try:
            with st.spinner("Fetching stock data and running analysis..."):
                df, stats, anomalies = run_analysis(ticker)
                save_to_history(stats)

            st.success(f"Showing results for {stats['ticker']}")

            # Show the main stock statistics as dashboard cards.
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            metric_col1.metric("Latest Price", f"${stats['latest']}")
            metric_col2.metric("6 Month Average", f"${stats['avg']}")
            metric_col3.metric("6 Month High", f"${stats['high']}")
            metric_col4.metric("6 Month Low", f"${stats['low']}")

            metric_col5, metric_col6, metric_col7, metric_col8 = st.columns(4)
            metric_col5.metric("SMA 30", f"${stats['sma_30']}")
            metric_col6.metric("SMA 60", f"${stats['sma_60']}")
            metric_col7.metric("EMA 20", f"${stats['ema_20']}")
            metric_col8.metric("Trend", stats["trend"])

            metric_col9, metric_col10 = st.columns(2)
            metric_col9.metric("Daily Return", f"{stats['daily_return']}%")
            metric_col10.metric("Total Return", f"{stats['total_return']}%")

            # Show the chart with moving averages and anomaly dots.
            st.subheader("Price History, Moving Averages, and Anomalies")
            chart = draw_chart(df, stats, anomalies)
            st.pyplot(chart)

            # Show anomaly details below the chart.
            st.info(f"{len(anomalies)} unusual trading day(s) detected.")

            if not anomalies.empty:
                anomaly_table = anomalies[["Close", "Daily_Return_%"]].copy()
                anomaly_table["Close"] = anomaly_table["Close"].round(2)
                anomaly_table["Daily_Return_%"] = anomaly_table["Daily_Return_%"].round(2)
                st.write("Anomaly Details")
                st.dataframe(anomaly_table, use_container_width=True)

        except Exception as error:
            st.error(f"Could not complete the analysis: {error}")

# Show saved searches when the user clicks View History.
if history_clicked:
    st.subheader("Search History")
    history = get_history()

    if history.empty:
        st.write("No search history has been saved yet.")
    else:
        st.dataframe(history, use_container_width=True)

# Clear saved searches when the user clicks Clear History.
if clear_clicked:
    clear_history()
    st.success("Search history cleared.")
