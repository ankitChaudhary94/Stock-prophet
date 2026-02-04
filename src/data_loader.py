import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

# --- CONFIGURATION ---
TARGET_TICKER = "AAPL"
MARKET_TICKER = "QQQ"
PEER_TICKERS = ["MSFT", "GOOGL", "AMZN", "META", "NVDA"]

# Dynamic Date Range: Load last 4 years
END_DATE = datetime.today().strftime('%Y-%m-%d')
START_DATE = (datetime.today() - timedelta(days=365*4)).strftime('%Y-%m-%d')

def load_live_data(ticker):
    """
    Downloads data from Yahoo Finance.
    """
    print(f"Downloading {ticker}...")
    
    # auto_adjust=False ensures we get 'Adj Close' explicitly
    df = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=False, progress=False)
    
    if df.empty:
        raise ValueError(f"No data found for {ticker}")

    # FIX: Flatten multi-level columns if yfinance returns them (e.g., Price -> Ticker)
    if isinstance(df.columns, pd.MultiIndex):
        # We only want the top level (Price Type) if the second level is the Ticker
        try:
            df.columns = df.columns.get_level_values(0)
        except IndexError:
            pass

    return df

def get_universe_data():
    """
    Fetches Target, Market, and Peers from Yahoo Finance.
    """
    print(f"--- Fetching Live Data ({START_DATE} to {END_DATE}) ---")
    
    try:
        target_df = load_live_data(TARGET_TICKER)
        market_df = load_live_data(MARKET_TICKER)
        
        peers_dict = {}
        for p in PEER_TICKERS:
            try:
                peers_dict[p] = load_live_data(p)
            except Exception as e:
                print(f"Warning: Could not fetch {p}. {e}")

        # Alignment: Find common dates
        common_dates = target_df.index.intersection(market_df.index)
        target_df = target_df.loc[common_dates]
        market_df = market_df.loc[common_dates]
        
        aligned_peers = {}
        for ticker, df in peers_dict.items():
            df_aligned = df.reindex(common_dates)
            
            # --- THE FIX IS HERE ---
            # Old: df_aligned.fillna(method='ffill') -> Broken in Pandas 2.0
            # New: df_aligned.ffill()
            if df_aligned.isnull().mean().max() < 0.1: 
                aligned_peers[ticker] = df_aligned.ffill()
            else:
                print(f"Dropping {ticker} (too much missing data)")

        print(f"Data Loaded! Recent Date: {target_df.index.max().date()}")
        return target_df, market_df, aligned_peers

    except Exception as e:
        print(f"Critical Error loading data: {e}")
        # Return empty dataframes to prevent 'NoneType' crash in other scripts
        return pd.DataFrame(), pd.DataFrame(), {}

if __name__ == "__main__":
    t, m, p = get_universe_data()
    if not t.empty:
        print(t.tail())