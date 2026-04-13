"""
NSE PRO TRADING SCANNER - ULTIMATE EDITION
All F&O Stocks + Indices | IV Rank | Greeks | Spreads | Alerts | Backtesting | Journal | P&L | Risk Calculator
"""

import streamlit as st
import requests
import time
import pandas as pd
import numpy as np
from scipy.stats import norm
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from strategies import (IVRankCalculator, SpreadCalculator, AlertSystem, Backtester, TradeJournal,
                        PnLCalculator, PositionSizer, GreeksHeatmapData)

# --- APP SETUP ---
st.set_page_config(page_title="NSE Pro Scanner - Ultimate", layout="wide", initial_sidebar_state="expanded")

if "page" not in st.session_state:
    st.session_state.page = "home"

# --- ALL F&O STOCKS (70+ stocks with options) ---
FO_STOCKS = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "LT", "ITC", "KOTAKBANK",
    "AXISBANK", "BAJFINANCE", "BAJAJFINSV", "MARUTI", "HINDUNILVR", "ASIANPAINT", "SUNPHARMA",
    "ULTRACEMCO", "NESTLEIND", "TITAN", "WIPRO", "ONGC", "NTPC", "POWERGRID", "COALINDIA",
    "TATASTEEL", "JSWSTEEL", "HINDALCO", "ADANIPORTS", "ADANIENT", "BPCL", "IOC", "GRASIM",
    "SHREECEM", "DIVISLAB", "DRREDDY", "CIPLA", "EICHERMOT", "HEROMOTOCO", "BAJAJ-AUTO",
    "M&M", "TECHM", "HCLTECH", "INDUSINDBK", "SBILIFE", "HDFCLIFE", "ICICIPRULI", "BRITANNIA",
    "DABUR", "GODREJCP", "PIDILITIND", "BERGEPAINT", "APOLLOHOSP", "MAXHEALTH", "TATACONSUM",
    "DLF", "LODHA", "OBEROIRLTY", "VEDL", "SAIL", "BANKBARODA", "PNB", "CANBK", "IDFCFIRSTB",
    "FEDERALBNK", "BANDHANBNK", "AMBUJACEM", "ACC", "ASHOKLEY", "ASTRAL", "BAJAJHLDNG"
]

INDICES = {
    "NIFTY 50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
    "IT INDEX": "^CNXIT",
    "PHARMA INDEX": "^CNXPHARMA"
}

# --- CORE FUNCTIONS ---
YAHOO_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json, text/javascript, */*; q=0.01"
}
YAHOO_SESSION = requests.Session()
YAHOO_SESSION.headers.update(YAHOO_HEADERS)


def get_stock_data(ticker, period="1y"):
    """Fetch stock/index data safely using Yahoo Finance chart API."""
    try:
        if ticker in INDICES:
            symbol = INDICES[ticker]
        else:
            symbol = f"{ticker}.NS"

        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        params = {
            "interval": "1d",
            "includePrePost": "false",
            "events": "div,splits"
        }

        if period.endswith("d"):
            days = int(period[:-1])
            end_dt = datetime.utcnow()
            start_dt = end_dt - timedelta(days=days)
            params["period1"] = int(start_dt.timestamp())
            params["period2"] = int(end_dt.timestamp())
        else:
            params["range"] = period

        response = None
        for _ in range(3):
            response = YAHOO_SESSION.get(url, params=params, timeout=15)
            if response.status_code == 429:
                time.sleep(2)
                continue
            break

        if response is None or response.status_code != 200:
            return None

        payload = response.json()
        chart = payload.get("chart", {})
        if chart.get("error") or not chart.get("result"):
            return None

        result = chart["result"][0]
        timestamps = result.get("timestamp") or []
        quote = result.get("indicators", {}).get("quote", [{}])[0]
        adjclose = result.get("indicators", {}).get("adjclose", [{}])[0].get("adjclose", [])

        if not timestamps or not quote.get("close"):
            return None

        data = pd.DataFrame({
            "Open": quote.get("open", []),
            "High": quote.get("high", []),
            "Low": quote.get("low", []),
            "Close": quote.get("close", []),
            "Adj Close": adjclose if adjclose else quote.get("close", []),
            "Volume": quote.get("volume", [])
        }, index=pd.to_datetime(timestamps, unit="s"))

        data.index.name = None
        data = data.dropna(subset=["Close"])

        if data.empty or len(data) < 2:
            return None

        return data
    except:
        return None

def safe_float(value):
    """Safely convert to float"""
    try:
        if hasattr(value, 'iloc'):
            value = value.iloc[0]
        return float(value)
    except:
        return None

def calculate_volatility(ticker):
    """Calculate annualized volatility"""
    hist = get_stock_data(ticker, period="60d")
    if hist is None or len(hist) < 2:
        return None
    try:
        returns = hist['Close'].pct_change().dropna()
        vol = returns.std() * np.sqrt(252)
        return float(vol) if not np.isnan(vol) else None
    except:
        return None

def calculate_support_resistance(df):
    """Find S&R levels"""
    if df is None or len(df) < 20:
        return None, None, None, None
    try:
        s20 = float(df['Low'].tail(20).min())
        r20 = float(df['High'].tail(20).max())
        s52 = float(df['Low'].tail(252).min())
        r52 = float(df['High'].tail(252).max())
        return s20, r20, s52, r52
    except:
        return None, None, None, None

def bs_greeks(S, K, T, r, sigma, option_type='call'):
    """Calculate Black-Scholes Greeks"""
    try:
        S = safe_float(S)
        K = safe_float(K)
        sigma = safe_float(sigma)
        
        if S is None or K is None or sigma is None or T <= 0 or sigma <= 0:
            return None
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        delta = float(norm.cdf(d1)) if option_type == 'call' else float(norm.cdf(d1) - 1)
        gamma = float(norm.pdf(d1) / (S * sigma * np.sqrt(T)))
        theta = float((-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))) / 365)
        vega = float(S * norm.pdf(d1) * np.sqrt(T) / 100)
        
        return {'delta': delta, 'gamma': gamma, 'theta': theta, 'vega': vega}
    except:
        return None

def calculate_rsi(df, period=14):
    """Calculate RSI"""
    if len(df) < period + 1:
        return None
    try:
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs.iloc[-1]))
        return float(rsi) if not np.isnan(rsi) else None
    except:
        return None

# --- MAIN INTERFACE ---
st.title("🎯 NSE PRO TRADING SCANNER - ULTIMATE")
st.markdown("**All F&O Stocks + Indices | IV Rank • Greeks • Spreads • Alerts • Backtest • Journal • P&L • Risk**")

st.markdown("---")
col1, col2, col3, col4, col5, col6, col7 = st.columns(7)

with col1:
    if st.button("📊 SCAN", use_container_width=True):
        st.session_state.page = "scan"
with col2:
    if st.button("🔍 ANALYSIS", use_container_width=True):
        st.session_state.page = "analysis"
with col3:
    if st.button("⚡ OPTIONS", use_container_width=True):
        st.session_state.page = "options"
with col4:
    if st.button("📈 STRATEGIES", use_container_width=True):
        st.session_state.page = "strategies"
with col5:
    if st.button("📖 JOURNAL", use_container_width=True):
        st.session_state.page = "journal"
with col6:
    if st.button("💰 TOOLS", use_container_width=True):
        st.session_state.page = "tools"
with col7:
    if st.button("❓ HELP", use_container_width=True):
        st.session_state.page = "help"

st.markdown("---")

# Choose between STOCKS and INDICES
ticker_mode = st.radio("Select Market", ["📈 FO STOCKS", "📊 INDICES"], horizontal=True)

if ticker_mode == "📈 FO STOCKS":
    available_tickers = FO_STOCKS
    market_type = "stock"
else:
    available_tickers = list(INDICES.keys())
    market_type = "index"

# ========== SCAN ==========
if st.session_state.page == "scan":
    st.header("📊 Market Scan")
    scan_type = st.selectbox("Filter", ["📈 Trending Up", "📉 Trending Down", "🎯 High Volatility"])
    
    if st.button("▶️ START SCAN", use_container_width=True):
        progress = st.progress(0)
        status = st.empty()
        results = []
        
        for i, ticker in enumerate(available_tickers):
            progress.progress((i + 1) / len(available_tickers))
            status.text(f"Scanning {ticker}... ({i+1}/{len(available_tickers)})")
            
            try:
                data = get_stock_data(ticker, period="60d")
                if data is None or len(data) < 5:
                    continue
                
                current = safe_float(data['Close'].iloc[-1])
                prev = safe_float(data['Close'].iloc[-2])
                if current is None or prev is None or prev == 0:
                    continue
                
                change = ((current - prev) / prev) * 100
                high_20 = float(data['High'].tail(20).max())
                low_20 = float(data['Low'].tail(20).min())
                vol = calculate_volatility(ticker)
                rsi = calculate_rsi(data)
                
                trend = "UP" if change > 0 else "DOWN"
                
                if (scan_type == "📈 Trending Up" and change > 1) or \
                   (scan_type == "📉 Trending Down" and change < -1) or \
                   (scan_type == "🎯 High Volatility" and vol and vol > 0.35):
                    
                    results.append({
                        "Ticker": ticker,
                        "Price": f"₹{current:.2f}",
                        "Change": f"{change:+.2f}%",
                        "RSI": f"{rsi:.0f}" if rsi else "N/A",
                        "Vol": f"{vol*100:.1f}%" if vol else "N/A",
                        "Trend": trend
                    })
            except:
                continue
        
        status.empty()
        
        if results:
            st.success(f"✅ Found {len(results)} opportunities")
            st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
        else:
            st.info("No opportunities found")

# ========== ANALYSIS ==========
elif st.session_state.page == "analysis":
    st.header("🔍 Technical Analysis")
    ticker = st.selectbox("Select", available_tickers)
    hist = get_stock_data(ticker, period="180d")
    
    if hist is None:
        st.error("Could not fetch data")
    else:
        current = safe_float(hist['Close'].iloc[-1])
        prev = safe_float(hist['Close'].iloc[-2])
        change = ((current - prev) / prev) * 100 if prev else 0
        vol = calculate_volatility(ticker)
        rsi = calculate_rsi(hist)
        
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("💰 Price", f"₹{current:.2f}", f"{change:+.2f}%")
        with col_m2:
            st.metric("📊 Vol", f"{vol*100:.1f}%" if vol else "N/A", "Ann.")
        with col_m3:
            st.metric("🎯 RSI", f"{rsi:.0f}" if rsi else "N/A", "14")
        with col_m4:
            vol_ma = safe_float(hist['Volume'].tail(20).mean())
            st.metric("💧 Vol", f"{int(vol_ma):,}" if vol_ma else "N/A", "20-day")
        
        st.markdown("---")
        
        # Support & Resistance
        s20, r20, s52, r52 = calculate_support_resistance(hist)
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.write("**Recent (20-day)**")
            if s20 and r20:
                st.write(f"🔴 R: ₹{r20:.2f} | 🟢 S: ₹{s20:.2f}")
        with col_s2:
            st.write("**Long-term (52-week)**")
            if s52 and r52:
                st.write(f"🔴 H: ₹{r52:.2f} | 🟢 L: ₹{s52:.2f}")
        
        try:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hist.tail(90).index, y=hist.tail(90)['Close'], mode='lines', name='Price'))
            if s20:
                fig.add_hline(y=r20, line_dash="dash", line_color="red", annotation_text="Res")
                fig.add_hline(y=s20, line_dash="dash", line_color="green", annotation_text="Sup")
            fig.update_layout(height=350, xaxis_title="Date", yaxis_title="Price")
            st.plotly_chart(fig, use_container_width=True)
        except:
            st.warning("Could not generate chart")

# ========== OPTIONS (Stocks only) ==========
elif st.session_state.page == "options" and market_type == "stock":
    st.header("⚡ Options Tools")
    ticker = st.selectbox("Select Stock", FO_STOCKS)
    hist = get_stock_data(ticker)
    
    if hist is None:
        st.error("Could not fetch data")
    else:
        current = safe_float(hist['Close'].iloc[-1])
        vol = calculate_volatility(ticker)
        
        st.markdown(f"**{ticker} | Price: ₹{current:.2f} | Vol: {vol*100:.1f}%**")
        
        # IV Rank
        st.subheader("💎 IV RANK")
        iv_calc = IVRankCalculator(ticker)
        iv_result = iv_calc.calculate_iv_rank(vol)
        
        if iv_result:
            col_iv = st.columns(4)
            with col_iv[0]:
                st.metric("Rank", f"{iv_result['iv_rank']:.0f}%")
            with col_iv[1]:
                st.metric("Percentile", f"{iv_result['iv_percentile']:.0f}%")
            with col_iv[2]:
                st.metric("52W", f"{iv_result['iv_low']:.1f}-{iv_result['iv_high']:.1f}%")
            with col_iv[3]:
                st.write(f"**{iv_result['action']}**")
        
        st.markdown("---")
        
        # Greeks
        st.subheader("📊 Greeks Calculator")
        col_g1, col_g2, col_g3 = st.columns(3)
        with col_g1:
            strike = st.number_input("Strike", value=current, step=50.0)
        with col_g2:
            dte = st.slider("DTE", 1, 90, 30)
        with col_g3:
            opt_type = st.selectbox("Type", ["CALL", "PUT"])
        
        if st.button("Calculate", use_container_width=True):
            greeks = bs_greeks(current, strike, dte/365, 0.06, vol, opt_type.lower())
            if greeks:
                col_res = st.columns(4)
                with col_res[0]:
                    st.metric("Δ", f"{greeks['delta']:.3f}")
                with col_res[1]:
                    st.metric("Γ", f"{greeks['gamma']:.5f}")
                with col_res[2]:
                    st.metric("Θ", f"{greeks['theta']:.5f}")
                with col_res[3]:
                    st.metric("ν", f"{greeks['vega']:.5f}")

elif st.session_state.page == "options" and market_type == "index":
    st.info("Options tools available for F&O STOCKS only. Use STRATEGIES tab for index analysis.")

# ========== STRATEGIES ==========
elif st.session_state.page == "strategies":
    st.header("📈 Strategy Builder")
    ticker = st.selectbox("Select", available_tickers)
    hist = get_stock_data(ticker)
    
    if hist is None:
        st.error("Could not fetch data")
    else:
        current = safe_float(hist['Close'].iloc[-1])
        vol = calculate_volatility(ticker)
        
        # Strategy selector
        strategy_tabs = st.tabs(["Spreads", "P&L Calculator", "Alerts", "Backtest"])
        
        with strategy_tabs[0]:
            st.markdown("**Select Strategy**")
            strat = st.selectbox("", ["Iron Condor", "Bull Call Spread", "Bull Put Spread", "Strangle"], key="strat")
            
            if strat == "Iron Condor":
                ic = SpreadCalculator.iron_condor(current, vol, 30)
                for k, v in ic.items():
                    st.write(f"• {k}: {v}")
            elif strat == "Bull Call Spread":
                bcs = SpreadCalculator.bull_call_spread(current, vol, 30)
                for k, v in bcs.items():
                    st.write(f"• {k}: {v}")
        
        with strategy_tabs[1]:
            st.markdown("**Spread P&L Calculator**")
            calc_type = st.selectbox("Strategy Type", ["Iron Condor", "Vertical Spread"], key="calc")
            
            if calc_type == "Iron Condor":
                col_ic1, col_ic2, col_ic3 = st.columns(3)
                with col_ic1:
                    sell_call_prem = st.number_input("Sell Call Premium", min_value=0.0, value=10.0)
                with col_ic2:
                    sell_put_prem = st.number_input("Sell Put Premium", min_value=0.0, value=10.0)
                with col_ic3:
                    width = st.number_input("Strike Width", min_value=50, value=200, step=50)
                
                if st.button("Calculate P&L"):
                    result = PnLCalculator.iron_condor_pnl(sell_call_prem, sell_put_prem, width, width, current)
                    col_res = st.columns(2)
                    with col_res[0]:
                        st.metric("Max Profit", f"₹{result['Max Profit']:.0f}")
                        st.metric("Max Loss", f"₹{result['Max Loss']:.0f}")
                    with col_res[1]:
                        st.write(f"Profit Range: {result['Profit Range']}")
                        st.write(f"Breakevens: {result['Breakevens']}")
        
        with strategy_tabs[2]:
            st.markdown("**Alert System**")
            s20, r20, _, _ = calculate_support_resistance(hist)
            rsi = calculate_rsi(hist)
            
            if s20 and r20:
                alerts = []
                if current > r20:
                    alerts.append(f"🚀 BREAKOUT at ₹{r20:.2f}")
                if current < s20:
                    alerts.append(f"💥 BREAKDOWN at ₹{s20:.2f}")
                if s20 * 0.98 < current < s20 * 1.02:
                    alerts.append(f"📍 SUPPORT TEST at ₹{s20:.2f}")
                
                if rsi and rsi > 70:
                    alerts.append(f"⚠️ OVERBOUGHT (RSI: {rsi:.0f})")
                elif rsi and rsi < 30:
                    alerts.append(f"💡 OVERSOLD (RSI: {rsi:.0f})")
                
                if alerts:
                    for alert in alerts:
                        st.success(alert)
                else:
                    st.info("No active alerts")
        
        with strategy_tabs[3]:
            st.markdown("**Backtest Strategy**")
            if st.button("Backtest Breakout (1 year)"):
                hist_1y = get_stock_data(ticker, period="1y")
                if hist_1y is not None:
                    result = Backtester.backtest_breakout_strategy(hist_1y)
                    if result:
                        col_b = st.columns(4)
                        with col_b[0]:
                            st.metric("Return", result['Total Return'])
                        with col_b[1]:
                            st.metric("Win Rate", result['Win Rate'])
                        with col_b[2]:
                            st.metric("Trades", result['Trades'])
                        with col_b[3]:
                            st.metric("Max DD", result['Max Drawdown'])

# ========== TRADE JOURNAL ==========
elif st.session_state.page == "journal":
    st.header("📖 Trade Journal")
    journal = TradeJournal()
    
    tab_new, tab_active, tab_stats = st.tabs(["Log Trade", "Active", "Stats"])
    
    with tab_new:
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            symbol = st.selectbox("Stock", FO_STOCKS if market_type == "stock" else list(INDICES.keys()), key="tj_s")
            entry = st.number_input("Entry", min_value=1.0, step=10.0)
            strategy = st.selectbox("Strategy", ["Breakout", "Support", "Iron Condor", "Put Spread", "Other"])
        with col_t2:
            target = st.number_input("Target", min_value=1.0, step=10.0)
            stoploss = st.number_input("SL", min_value=1.0, step=10.0)
            notes = st.text_input("Notes")
        
        if st.button("Log Trade", use_container_width=True):
            journal.add_trade(symbol, strategy, entry, target, stoploss, notes)
            st.success("✅ Logged!")
    
    with tab_active:
        active = journal.trades[journal.trades['Status'] == 'OPEN']
        if len(active) > 0:
            st.dataframe(active, use_container_width=True)
        else:
            st.info("No active trades")
    
    with tab_stats:
        stats = journal.get_stats()
        if stats:
            col_s = st.columns(4)
            with col_s[0]:
                st.metric("Closed", stats['Total Trades'])
            with col_s[1]:
                st.metric("Win %", stats['Win Rate'])
            with col_s[2]:
                st.metric("Wins", stats['Wins'])
            with col_s[3]:
                st.metric("Losses", stats['Losses'])
        else:
            st.info("No closed trades yet")

# ========== TOOLS ==========
elif st.session_state.page == "tools":
    st.header("💰 Risk & Position Tools")
    
    tool_tabs = st.tabs(["Position Sizing", "Greeks Heatmap", "Risk Calculator"])
    
    with tool_tabs[0]:
        st.markdown("**Position Sizing Calculator**")
        col_ps1, col_ps2, col_ps3 = st.columns(3)
        with col_ps1:
            account = st.number_input("Account Size (₹)", min_value=10000.0, value=100000.0)
        with col_ps2:
            risk_pct = st.slider("Risk %", 0.5, 5.0, 2.0)
        with col_ps3:
            entry_price = st.number_input("Entry Price", min_value=1.0, value=100.0)
        
        col_ps4, col_ps5 = st.columns(2)
        with col_ps4:
            sl_price = st.number_input("Stop Loss", min_value=1.0, value=95.0)
        with col_ps5:
            st.write("")
        
        if st.button("Calculate Position"):
            size = PositionSizer.fixed_risk_position(account, risk_pct, entry_price, sl_price)
            st.success(f"**Lot Size: {size} shares (~₹{size * entry_price:,.0f})**")
            st.info(f"Max Risk: ₹{risk_pct}% = ₹{account * risk_pct / 100:,.0f}")
    
    with tool_tabs[1]:
        st.markdown("**Greeks Heatmap**")
        ticker = st.selectbox("Select Stock", FO_STOCKS, key="hm_ticker")
        hist = get_stock_data(ticker)
        
        if hist is not None:
            current = safe_float(hist['Close'].iloc[-1])
            vol = calculate_volatility(ticker)
            dte = st.slider("DTE", 1, 90, 30, key="hm_dte")
            greek_sel = st.selectbox("Greek", ["Delta", "Gamma", "Theta"], key="hm_greek")
            
            if st.button("Generate Heatmap"):
                strikes = np.arange(current * 0.95, current * 1.05, max(50, current * 0.02))
                greeks_df = GreeksHeatmapData.generate_greeks_grid(current, strikes, vol, dte)
                
                pivot = greeks_df.pivot_table(values=greek_sel.lower(), index='Strike', columns='Type')
                fig = go.Figure(data=go.Heatmap(z=pivot.values, x=pivot.columns, y=pivot.index, colorscale='RdYlGn'))
                st.plotly_chart(fig, use_container_width=True)
    
    with tool_tabs[2]:
        st.markdown("**Risk Management Calculator**")
        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            total_account = st.number_input("Total Account", min_value=10000.0, value=500000.0)
        with col_r2:
            open_risk = st.number_input("Open Position Risk", min_value=0.0, value=10000.0)
        with col_r3:
            st.write("")
        
        heat = PositionSizer.portfolio_heat(open_risk, total_account)
        if heat < 2:
            st.success(f"✅ Portfolio Heat: {heat:.1f}% (Safe)")
        elif heat < 5:
            st.warning(f"⚠️ Portfolio Heat: {heat:.1f}% (Moderate)")
        else:
            st.error(f"🔴 Portfolio Heat: {heat:.1f}% (High Risk!)")

# ========== HELP ==========
elif st.session_state.page == "help":
    st.header("❓ Trading Guide & Rules")
    
    help_tabs = st.tabs(["Quick Start", "Strategies", "IV Rank", "Greeks", "Rules"])
    
    with help_tabs[0]:
        st.markdown("""
        ### Quick Start Workflow
        1. **SCAN** - Find opportunities
        2. **ANALYSIS** - Check support/resistance
        3. **OPTIONS/STRATEGIES** - Plan your trade
        4. **TOOLS** - Calculate position size & risk
        5. **JOURNAL** - Log the trade
        """)
    
    with help_tabs[1]:
        st.markdown("""
        ### Income Strategies (65-70% win rate)
        - **Iron Condor**: Sell both put & call spread
        - Use when: IV Rank > 50
        - Target: 30-50% max profit
        
        ### Growth Strategies (40-60% win rate)
        - **Long Call**: Buy ATM/OTM on breakout
        - **Strangle**: Buy both sides, expect big move
        - Use when: IV Rank < 30
        """)
    
    with help_tabs[2]:
        st.markdown("""
        ### IV Rank Explained
        - **0-30**: Low IV = Buy premium (options cheap)
        - **30-60**: Normal = Balanced
        - **60-100**: High IV = Sell premium (collect high)
        """)
    
    with help_tabs[3]:
        st.markdown("""
        ### Greeks Quick Guide
        - **Delta**: How much option moves with stock (0-1)
        - **Gamma**: How fast delta changes (ATM = highest)
        - **Theta**: Daily decay (time value loss)
        - **Vega**: Sensitivity to volatility changes
        """)
    
    with help_tabs[4]:
        st.markdown("""
        ### Trading Rules
        ✅ **DO:**
        - Use S&R for entries/exits
        - Check IV Rank before trade
        - Position size based on risk
        - Set stop loss ALWAYS
        - Track trades in journal
        
        ❌ **DON'T:**
        - Trade without plan
        - Ignore volatility
        - Chase winners
        - Average down on losses
        - Risk > 2% per trade
        """)

# Default page
if st.session_state.page == "home":
    st.markdown("""
    ## Welcome to NSE Pro Scanner
    - ✅ 70+ F&O Stocks + 5 Indices
    - ✅ IV Rank, Greeks, Spreads
    - ✅ Alerts, Backtesting, Journal
    - ✅ P&L Calculator, Position Sizer
    - ✅ Complete Risk Management
    """)
