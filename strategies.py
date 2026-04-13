"""
Professional Trading Strategies Library
Includes: IV Rank, Spread Calculators, Alerts, Backtesting
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy.stats import norm
import json
import os

class IVRankCalculator:
    """Calculate IV Rank and IV Percentile"""
    
    def __init__(self, symbol):
        self.symbol = symbol
        self.history_file = f"data/{symbol}_iv.json"
        self.load_history()
    
    def load_history(self):
        """Load historical IV data"""
        if os.path.exists(self.history_file):
            with open(self.history_file, 'r') as f:
                self.iv_data = json.load(f)
        else:
            self.iv_data = {}
    
    def save_history(self):
        """Save IV history"""
        os.makedirs("data", exist_ok=True)
        with open(self.history_file, 'w') as f:
            json.dump(self.iv_data, f)
    
    def add_iv_point(self, volatility):
        """Add IV data point for today"""
        today = datetime.now().strftime("%Y-%m-%d")
        if today not in self.iv_data:
            self.iv_data[today] = float(volatility)
            self.save_history()
    
    def calculate_iv_rank(self, current_iv):
        """
        IV Rank = (Current IV - 52W Low) / (52W High - 52W Low) * 100
        Result:
        - IV Rank > 50 = Sell Premium (High volatility)
        - IV Rank < 30 = Buy Premium (Low volatility)
        - 30-50 = Normal
        """
        self.add_iv_point(current_iv)
        
        if len(self.iv_data) < 10:
            return None
        
        iv_values = list(self.iv_data.values())[-252:]  # 1 year max
        iv_low = min(iv_values)
        iv_high = max(iv_values)
        
        if iv_high == iv_low:
            iv_rank = 50
        else:
            iv_rank = ((current_iv - iv_low) / (iv_high - iv_low)) * 100
        
        iv_percentile = (sum(1 for iv in iv_values if iv < current_iv) / len(iv_values)) * 100
        
        if iv_rank > 60:
            action = "🔥 SELL PREMIUM"
            color = "red"
        elif iv_rank < 30:
            action = "💎 BUY PREMIUM"
            color = "green"
        else:
            action = "⚖️ NEUTRAL"
            color = "orange"
        
        return {
            "iv_rank": iv_rank,
            "iv_percentile": iv_percentile,
            "iv_low": iv_low * 100,
            "iv_high": iv_high * 100,
            "current_iv": current_iv * 100,
            "action": action,
            "color": color
        }


class SpreadCalculator:
    """Calculate P&L for different spread strategies"""
    
    @staticmethod
    def iron_condor(stock_price, vol, dte, sell_call_delta=0.2, sell_put_delta=0.2):
        """
        Iron Condor: Sell call spread + sell put spread
        Collects premium from both sides
        """
        results = {}
        
        # Estimate strikes based on delta
        call_strike = stock_price * (1 + (vol * np.sqrt(dte/365) * 0.5))
        put_strike = stock_price * (1 - (vol * np.sqrt(dte/365) * 0.5))
        
        call_width = 200
        put_width = 200
        
        IC = {
            "Sell Call Strike": round(call_strike, 0),
            "Buy Call Strike": round(call_strike + call_width, 0),
            "Sell Put Strike": round(put_strike, 0),
            "Buy Put Strike": round(put_strike - put_width, 0),
            "Max Profit": "Width - Premium Paid",
            "Max Loss": "Width - Premium Collected",
            "Breakevens": [
                round(put_strike - put_width/2, 0),
                round(call_strike + call_width/2, 0)
            ],
            "Probability of Profit": "~65-70%"
        }
        return IC
    
    @staticmethod
    def bull_call_spread(stock_price, vol, dte):
        """Buy ATM call, Sell OTM call"""
        atm_strike = round(stock_price, 0)
        otm_strike = round(stock_price * 1.02, 0)
        
        return {
            "Buy Call Strike": atm_strike,
            "Sell Call Strike": otm_strike,
            "Max Profit": f"₹{(otm_strike - atm_strike)*100}",
            "Max Loss": "Premium Paid - Premium Received",
            "Breakeven": f"₹{atm_strike}+Premium",
            "Use When": "Moderately bullish, limited upside"
        }
    
    @staticmethod
    def bull_put_spread(stock_price, vol, dte):
        """Sell OTM put, Buy deeper OTM put"""
        put1_strike = round(stock_price * 0.98, 0)
        put2_strike = round(stock_price * 0.96, 0)
        
        return {
            "Sell Put Strike": put1_strike,
            "Buy Put Strike": put2_strike,
            "Max Profit": "Premium Collected",
            "Max Loss": f"₹{(put1_strike - put2_strike)*100}",
            "Breakeven": f"₹{put1_strike}-Premium Collected",
            "Use When": "Mildly bullish, income strategy"
        }
    
    @staticmethod
    def strangle(stock_price, vol, dte):
        """Buy OTM call + Buy OTM put"""
        call_strike = round(stock_price * 1.03, 0)
        put_strike = round(stock_price * 0.97, 0)
        
        return {
            "Buy Call Strike": call_strike,
            "Buy Put Strike": put_strike,
            "Max Profit": "Unlimited",
            "Max Loss": "Premium Paid",
            "Breakevens": [f"₹{put_strike}-Premium", f"₹{call_strike}+Premium"],
            "Use When": "Expecting large move but direction unclear"
        }


class AlertSystem:
    """Generate trading alerts"""
    
    @staticmethod
    def check_breakout(current_price, resistance, threshold=1.0):
        """Check if price broke resistance"""
        if current_price > resistance * (1 + threshold/100):
            return {"alert": "🚀 BREAKOUT!", "signal": "BUY", "level": resistance}
        return None
    
    @staticmethod
    def check_support_test(current_price, support, threshold=1.0):
        """Check if price testing support"""
        if current_price < support * (1 + threshold/100) and current_price > support * (1 - threshold/100):
            return {"alert": "📍 SUPPORT TEST", "signal": "BUY/BOUNCE", "level": support}
        return None
    
    @staticmethod
    def check_breakdown(current_price, support, threshold=1.0):
        """Check if price broke support"""
        if current_price < support * (1 - threshold/100):
            return {"alert": "💥 BREAKDOWN!", "signal": "SELL", "level": support}
        return None
    
    @staticmethod
    def check_rsi_extreme(rsi, threshold_high=70, threshold_low=30):
        """Check RSI extremes"""
        if rsi > threshold_high:
            return {"alert": "⚠️ OVERBOUGHT", "signal": "SELL", "rsi": rsi}
        elif rsi < threshold_low:
            return {"alert": "💡 OVERSOLD", "signal": "BUY", "rsi": rsi}
        return None


class Backtester:
    """Backtest strategies on historical data"""
    
    @staticmethod
    def backtest_breakout_strategy(df, lookback=20):
        """
        Strategy: Buy on breakout above resistance
        Sell on breakdown below support
        """
        if len(df) < lookback + 10:
            return None
        
        df = df.copy()
        df['High_Max'] = df['High'].rolling(window=lookback).max().shift(1)
        df['Low_Min'] = df['Low'].rolling(window=lookback).min().shift(1)
        
        # Signals: 1 = buy (breakout), -1 = sell (breakdown), 0 = hold
        df['Signal'] = 0
        df.loc[df['Close'] > df['High_Max'], 'Signal'] = 1
        df.loc[df['Close'] < df['Low_Min'], 'Signal'] = -1
        
        # Calculate returns
        df['Position'] = df['Signal'].ffill()
        df['Daily_Return'] = df['Close'].pct_change()
        df['Strategy_Return'] = df['Position'] * df['Daily_Return']
        
        total_return = (df['Strategy_Return'].sum()) * 100
        cum_returns = (1 + df['Strategy_Return']).cumprod()
        
        trades = (df['Signal'] != 0).sum()
        winning_trades = (df['Strategy_Return'] > 0).sum()
        win_rate = (winning_trades / trades * 100) if trades > 0 else 0
        
        max_dd = ((cum_returns.cummax() - cum_returns) / cum_returns.cummax()).max() * 100
        
        return {
            "Total Return": f"{total_return:+.2f}%",
            "Win Rate": f"{win_rate:.1f}%",
            "Trades": int(trades),
            "Max Drawdown": f"{max_dd:.2f}%",
            "Strategy": "Breakout/Breakdown"
        }
    
    @staticmethod
    def backtest_support_resistance(df, lookback=20):
        """
        Strategy: Buy at support, sell at resistance
        """
        if len(df) < lookback + 10:
            return None
        
        df = df.copy()
        df['Resistance'] = df['High'].rolling(window=lookback).max()
        df['Support'] = df['Low'].rolling(window=lookback).min()
        
        df['Signal'] = 0
        df.loc[df['Close'] <= df['Support'], 'Signal'] = 1  # Buy at support
        df.loc[df['Close'] >= df['Resistance'], 'Signal'] = -1  # Sell at resistance
        
        df['Position'] = df['Signal'].ffill()
        df['Daily_Return'] = df['Close'].pct_change()
        df['Strategy_Return'] = df['Position'] * df['Daily_Return']
        
        total_return = (df['Strategy_Return'].sum()) * 100
        cum_returns = (1 + df['Strategy_Return']).cumprod()
        
        trades = (df['Signal'] != 0).sum()
        winning_trades = (df['Strategy_Return'] > 0).sum()
        win_rate = (winning_trades / trades * 100) if trades > 0 else 0
        
        return {
            "Total Return": f"{total_return:+.2f}%",
            "Win Rate": f"{win_rate:.1f}%",
            "Trades": int(trades),
            "Strategy": "Support/Resistance"
        }


class TradeJournal:
    """Track trades and performance"""
    
    def __init__(self, filename="trades/journal.csv"):
        self.filename = filename
        self.load_trades()
    
    def load_trades(self):
        """Load existing trades"""
        if os.path.exists(self.filename):
            self.trades = pd.read_csv(self.filename)
        else:
            self.trades = pd.DataFrame(columns=[
                'Date', 'Symbol', 'Strategy', 'Entry', 'Target', 'SL', 
                'Exit', 'Status', 'P&L', 'Outcome', 'Notes'
            ])
    
    def add_trade(self, symbol, strategy, entry, target, sl, notes=""):
        """Log a new trade"""
        trade = {
            'Date': datetime.now().strftime("%Y-%m-%d %H:%M"),
            'Symbol': symbol,
            'Strategy': strategy,
            'Entry': entry,
            'Target': target,
            'SL': sl,
            'Exit': None,
            'Status': 'OPEN',
            'P&L': None,
            'Outcome': None,
            'Notes': notes
        }
        self.trades = pd.concat([self.trades, pd.DataFrame([trade])], ignore_index=True)
        self.save_trades()
    
    def update_trade(self, index, exit_price):
        """Update trade with exit"""
        if index < len(self.trades):
            entry = self.trades.iloc[index]['Entry']
            self.trades.at[index, 'Exit'] = exit_price
            self.trades.at[index, 'Status'] = 'CLOSED'
            
            pnl = exit_price - entry
            pnl_pct = (pnl / entry) * 100
            self.trades.at[index, 'P&L'] = f"{pnl:+.2f}"
            
            if exit_price >= self.trades.iloc[index]['Target']:
                self.trades.at[index, 'Outcome'] = 'WIN'
            elif exit_price <= self.trades.iloc[index]['SL']:
                self.trades.at[index, 'Outcome'] = 'LOSS'
            else:
                self.trades.at[index, 'Outcome'] = 'PARTIAL'
            
            self.save_trades()
    
    def save_trades(self):
        """Save trades to CSV"""
        os.makedirs("trades", exist_ok=True)
        self.trades.to_csv(self.filename, index=False)
    
    def get_stats(self):
        """Get performance statistics"""
        if len(self.trades) == 0:
            return None
        
        closed = self.trades[self.trades['Status'] == 'CLOSED']
        if len(closed) == 0:
            return None
        
        wins = len(closed[closed['Outcome'] == 'WIN'])
        losses = len(closed[closed['Outcome'] == 'LOSS'])
        
        return {
            "Total Trades": len(closed),
            "Wins": wins,
            "Losses": losses,
            "Win Rate": f"{(wins/(wins+losses)*100):.1f}%" if (wins+losses) > 0 else "N/A",
            "Open Trades": len(self.trades[self.trades['Status'] == 'OPEN'])
        }


class PnLCalculator:
    """Calculate profit/loss for different spreads"""
    
    @staticmethod
    def iron_condor_pnl(sell_call_premium, sell_put_premium, call_width, put_width, stock_price_at_exp):
        """Calculate Iron Condor P&L"""
        sell_call_strike = stock_price_at_exp + (call_width / 2)
        sell_put_strike = stock_price_at_exp - (put_width / 2)
        buy_call_strike = sell_call_strike + call_width
        buy_put_strike = sell_put_strike - put_width
        
        total_premium_collected = sell_call_premium + sell_put_premium
        max_profit = total_premium_collected
        max_loss = call_width - total_premium_collected
        
        return {
            "Max Profit": max_profit,
            "Max Loss": max_loss,
            "Profit Range": f"₹{sell_put_strike:.0f} - ₹{sell_call_strike:.0f}",
            "Breakevens": [sell_put_strike - total_premium_collected, sell_call_strike + total_premium_collected]
        }
    
    @staticmethod
    def vertical_spread_pnl(long_premium, short_premium, strike_width):
        """Calculate vertical spread P&L"""
        net_premium_paid = long_premium - short_premium
        max_profit = strike_width - net_premium_paid
        max_loss = net_premium_paid
        
        return {
            "Max Profit": max_profit,
            "Max Loss": max_loss,
            "Breakeven": f"Long Strike + {net_premium_paid:.2f}",
            "ROI": f"{(max_profit / max_loss * 100):.1f}%" if max_loss > 0 else "N/A"
        }


class PositionSizer:
    """Calculate position size based on risk management"""
    
    @staticmethod
    def kelly_criterion(win_rate, avg_win, avg_loss):
        """Kelly Criterion: optimal position size"""
        if avg_loss <= 0 or (win_rate <= 0 or win_rate >= 1):
            return 0.02  # Default 2%
        
        kelly = (win_rate - (1 - win_rate) * (avg_loss / avg_win)) / 1
        return max(0.01, min(0.25, kelly))  # Between 1-25%
    
    @staticmethod
    def fixed_risk_position(account_size, risk_pct, entry, stop_loss):
        """Calculate lot size for fixed risk"""
        risk_amount = account_size * (risk_pct / 100)
        risk_per_share = abs(entry - stop_loss)
        
        if risk_per_share == 0:
            return 0
        
        lots = int(risk_amount / risk_per_share / 100) * 100  # Round to lot
        return max(100, lots)
    
    @staticmethod
    def portfolio_heat(open_positions_risk, account_size):
        """Calculate total portfolio risk"""
        return (open_positions_risk / account_size) * 100


class GreeksHeatmapData:
    """Generate data for Greeks heatmap visualization"""
    
    @staticmethod
    def generate_greeks_grid(stock_price, strikes, volatility, dte, r=0.06):
        """Generate Greeks for multiple strikes for heatmap"""
        from scipy.stats import norm
        
        greeks_list = []
        T = dte / 365
        
        for strike in strikes:
            for opt_type in ['CALL', 'PUT']:
                d1 = (np.log(stock_price / strike) + (r + 0.5 * volatility ** 2) * T) / (volatility * np.sqrt(T))
                d2 = d1 - volatility * np.sqrt(T)
                
                if opt_type == 'CALL':
                    delta = norm.cdf(d1)
                else:
                    delta = norm.cdf(d1) - 1
                
                gamma = norm.pdf(d1) / (stock_price * volatility * np.sqrt(T))
                theta = (-stock_price * norm.pdf(d1) * volatility / (2 * np.sqrt(T))) / 365
                vega = stock_price * norm.pdf(d1) * np.sqrt(T) / 100
                
                greeks_list.append({
                    'Strike': strike,
                    'Type': opt_type,
                    'Delta': delta,
                    'Gamma': gamma,
                    'Theta': theta,
                    'Vega': vega
                })
        
        return pd.DataFrame(greeks_list)
