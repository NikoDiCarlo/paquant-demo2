import numpy as np
import pandas as pd
import typing
import math
from datetime import datetime

def validate_ohlcv(df: pd.DataFrame) -> None:
    required = ['open', 'high', 'low', 'close', 'volume']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing [{col}] column")
    for col in ['open', 'high', 'low', 'close']:
        if df[col].dtype != np.float64:
            raise ValueError(f"Non-float64 OHLCV: {col}")
    if not (df['volume'].dtype == np.float64 or df['volume'].dtype == np.int64):
        raise ValueError("Non-float64/int64 OHLCV: volume")
    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        raise ValueError("Index must be strictly increasing and unique")
    if df[required].isnull().any().any():
        raise ValueError("Missing values in OHLCV columns")
    if (df['volume'] < 0).any():
        raise ValueError("Negative volume detected")

def ingest(df: pd.DataFrame) -> pd.DataFrame:
    validate_ohlcv(df)
    df = df.copy()
    if df.index.tz is not None:
        df.index = df.index.tz_convert(None)
    df = df.sort_index()
    return df

def features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    high = out['high']
    low = out['low']
    open_ = out['open']
    close = out['close']
    rng = high - low
    with np.errstate(divide='ignore', invalid='ignore'):
        pressure = (high - open_) / rng - (open_ - low) / rng
        pressure = pressure.replace([np.inf, -np.inf], 0).fillna(0)
    # Normalize to [-1,1]
    pressure = pressure.clip(-1, 1)
    out['pressure'] = pressure
    # EMA of pressure
    out['EMA_pressure'] = pressure.ewm(span=10, adjust=False, min_periods=1).mean()
    # Volume-weighted pressure
    vwp_raw = pressure * out['volume']
    out['VWP'] = vwp_raw.ewm(span=10, adjust=False, min_periods=1).mean()
    # 20-period SMA of VWP
    out['VWP_SMA20'] = out['VWP'].rolling(window=20, min_periods=1).mean()
    # 20-period SMA of volume
    out['vol_SMA20'] = out['volume'].rolling(window=20, min_periods=1).mean()
    return out

def signal(df: pd.DataFrame) -> pd.Series:
    f = features(df)
    ema = f['EMA_pressure']
    vwp = f['VWP']
    vwp_sma = f['VWP_SMA20']
    vol = f['volume']
    vol_sma = f['vol_SMA20']
    idx = f.index

    long_entry = (
        (ema > 0.3) &
        (vwp.shift(1) <= vwp_sma.shift(1)) & (vwp > vwp_sma) &
        (vol > 1.5 * vol_sma)
    )
    long_exit = (
        (ema < 0.1) |
        (vol < 0.8 * vol_sma)
    )

    pos = pd.Series(0, index=idx, dtype=np.float64)
    in_long = False
    trailing_peak = None

    for i in range(len(idx)):
        if not in_long:
            if long_entry.iloc[i]:
                in_long = True
                pos.iloc[i] = 1.0
                trailing_peak = ema.iloc[i]
            else:
                pos.iloc[i] = 0.0
        else:
            trailing_peak = max(trailing_peak, ema.iloc[i])
            trailing_stop = (ema.iloc[i] < (trailing_peak - 0.4))
            if long_exit.iloc[i] or trailing_stop:
                in_long = False
                pos.iloc[i] = 0.0
                trailing_peak = None
            else:
                pos.iloc[i] = 1.0
    return pos

def execute(
    df: pd.DataFrame,
    pos: typing.Union[pd.Series, pd.DataFrame],
    cost_bps: float,
    exec_convention: str = "open_to_open"
) -> pd.DataFrame:
    df = df.copy()
    pos = pos.reindex(df.index).fillna(0).clip(-1, 1)
    pos_lag = pos.shift(1).fillna(0)
    if exec_convention == "open_to_open":
        ret = df['open'].pct_change().shift(-1)
        exec_price = df['open']
    elif exec_convention == "close_to_close":
        ret = df['close'].pct_change().shift(-1)
        exec_price = df['close']
    elif exec_convention == "close_to_open":
        ret = (df['open'].shift(-1) - df['close']) / df['close']
        exec_price = df['close']
    elif exec_convention == "open_to_close":
        ret = (df['close'] - df['open']) / df['open']
        exec_price = df['open']
    else:
        raise ValueError("Invalid exec_convention")
    ret = ret.fillna(0)
    gross = pos_lag * ret
    turnover = (pos - pos_lag).abs()
    cost = turnover * (cost_bps * 1e-4)
    net = gross - cost
    out = pd.DataFrame({
        'position': pos,
        'position_lag': pos_lag,
        'gross_return': gross,
        'turnover': turnover,
        'cost': cost,
        'net_return': net
    }, index=df.index)
    return out

def metrics(df: pd.DataFrame) -> dict:
    net = df['net_return']
    gross = df['gross_return']
    turnover = df['turnover']
    cost = df['cost']
    pos = df['position']
    periods = len(df)
    if periods < 2:
        return {
            'sharpe': 0.0, 'cagr': 0.0, 'max_drawdown': 0.0, 'calmar_ratio': 0.0,
            'win_rate': 0.0, 'trade_count': 0, 'turnover_avg': 0.0, 'cost_drag': 0.0
        }
    dt = df.index
    if isinstance(dt, pd.DatetimeIndex):
        freq = pd.infer_freq(dt)
        if freq is None:
            delta = (dt[1:] - dt[:-1]).median()
            if delta <= pd.Timedelta('1H'):
                bars_per_day = 24*60 // (delta.seconds//60)
            else:
                bars_per_day = 1
        else:
            if freq in ['T', 'min']:
                bars_per_day = 390
            elif freq in ['H']:
                bars_per_day = 6
            else:
                bars_per_day = 1
        periods_per_year = 252 * bars_per_day
    else:
        periods_per_year = 252
    mean = net.mean()
    std = net.std(ddof=0)
    sharpe = float(np.sqrt(periods_per_year) * mean / std) if std > 0 else 0.0
    equity = (1 + net).cumprod()
    dd = equity / equity.cummax() - 1
    max_dd = float(dd.min())
    total_years = periods / periods_per_year
    cagr = float(equity.iloc[-1] ** (1/total_years) - 1) if total_years > 0 else 0.0
    calmar = float(-cagr / max_dd) if max_dd < 0 else 0.0
    win_rate = float((net > 0).sum() / (net != 0).sum()) if (net != 0).sum() > 0 else 0.0
    trade_count = int((turnover > 0).sum())
    turnover_avg = float(turnover.mean())
    cost_drag = float(cost.sum() / gross.abs().sum()) if gross.abs().sum() > 0 else 0.0
    return {
        'sharpe': sharpe,
        'cagr': cagr,
        'max_drawdown': max_dd,
        'calmar_ratio': calmar,
        'win_rate': win_rate,
        'trade_count': trade_count,
        'turnover_avg': turnover_avg,
        'cost_drag': cost_drag
    }

def run(
    df: pd.DataFrame,
    cost_bps: float = 0.0,
    exec_convention: str = "open_to_open"
) -> dict:
    df_ing = ingest(df)
    pos = signal(df_ing)
    bt = execute(df_ing, pos, cost_bps, exec_convention)
    m = metrics(bt)
    return {"df": bt, "metrics": m}
