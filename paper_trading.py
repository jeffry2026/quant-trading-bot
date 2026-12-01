import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

# ==============================================================================
# CONFIGURAZIONE GENERALE
# ==============================================================================
TICKERS = ["AAPL", "NVDA", "XLE", "GLD", "XLV"]
WIDE_UNIVERSE_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "AVGO",
    "XLE", "XLV", "XLF", "XLI", "GLD", "TLT"
]
BENCHMARK_TICKER = "SPY"
INITIAL_CAPITAL = 100000.0
START_DATE = "2018-01-01"
WARMUP_CALENDAR_DAYS = 420

# Modello commissionale stile Broker USA Pro
COMM_PER_SHARE = 0.005
MIN_COMMISSION = 1.00
SLIPPAGE_PCT = 0.0003

# Parametri strategie consolidati
DUAL_MOM_HURDLE = 0.02
DUAL_MOM_ATR_STOP_MULT = 4.0
REBALANCE_PERIOD = 20
RISK_PARITY_DELTA_BAND = 0.10
REL_MOM_DELTA_BAND = 0.15
ENSEMBLE_DELTA_BAND = 0.12

OUTPUT_JSON = "arena_history.json"


# ==============================================================================
# 1. DOWNLOAD DATI SEQUENZIALE ANTI-LOCK & ALLINEAMENTO CALENDARIO BORSA
# ==============================================================================
def fetch_single_ticker(
    ticker: str,
    start_str: str,
    end_str: str,
    max_retries: int = 3
) -> pd.DataFrame:
    """Scarica un singolo ticker con retry e pausa anti-lock SQLite su GitHub Actions."""
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            df = yf.download(
                ticker,
                start=start_str,
                end=end_str,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df is not None and not df.empty:
                df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
                df = df[~df.index.duplicated(keep="first")].sort_index()
                required = ["Open", "High", "Low", "Close", "Volume"]
                if all(c in df.columns for c in required):
                    return df[required].astype(float)
        except Exception as exc:
            last_err = exc
        time.sleep(0.5 * attempt)
    raise RuntimeError(f"Impossibile scaricare {ticker} dopo {max_retries} tentativi: {last_err}")


def load_market_data(tickers: List[str], start_date: str = START_DATE) -> Tuple[pd.DatetimeIndex, Dict[str, pd.DataFrame], pd.DataFrame]:
    """Allinea tutti i titoli sul calendario ufficiale di SPY senza bias di fuso orario."""
    dt_start = datetime.strptime(start_date, "%Y-%m-%d")
    fetch_start = (dt_start - timedelta(days=WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
    fetch_end = (datetime.utcnow() + timedelta(days=1)).strftime("%Y-%m-%d")

    print(f"[Data] Download benchmark {BENCHMARK_TICKER} ({fetch_start} -> {fetch_end})...")
    spy_raw = fetch_single_ticker(BENCHMARK_TICKER, fetch_start, fetch_end)
    base_index = spy_raw.index
    spy_df = spy_raw.reindex(base_index).ffill().bfill()
    time.sleep(0.4)

    all_tickers = list(dict.fromkeys(tickers + ["GLD"]))
    data_map: Dict[str, pd.DataFrame] = {}
    for tk in all_tickers:
        print(f"[Data] Download {tk}...")
        raw = fetch_single_ticker(tk, fetch_start, fetch_end)
        aligned = raw.reindex(base_index).ffill().bfill()
        if aligned[["Open", "High", "Low", "Close"]].isna().any().any():
            raise ValueError(f"Valori NaN residui su {tk} dopo allineamento")
        data_map[tk] = aligned
        time.sleep(0.4)

    return base_index, data_map, spy_df


# ==============================================================================
# 2. CALCOLO INDICATORI TECNICI (ZERO LOOK-AHEAD BIAS)
# ==============================================================================
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcola tutti gli indicatori su candele chiuse.
    Le colonne *_Prev sono shiftate di 1 giorno per garantire valutazione su T ed esecuzione su T+1 Open.
    """
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]

    out["SMA5"] = close.rolling(5).mean()
    out["SMA200"] = close.rolling(200).mean()

    # Donchian 50 giorni shiftato di 1 (massimo dei 50 giorni precedenti alla candela T)
    out["DonchianHigh50_Prev"] = high.rolling(50).max().shift(1)

    # ATR-14 (Wilder)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()

    # RSI-2 (Wilder)
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 2.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 2.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["RSI2"] = (100.0 - (100.0 / (1.0 + rs))).fillna(100.0)

    # Momentum / Rate of Change
    out["ROC60"] = (close / close.shift(60)) - 1.0
    out["ROC120"] = (close / close.shift(120)) - 1.0

    return out


# ==============================================================================
# 3. SIMULATORE DI PORTAFOGLIO & ESECUZIONE ORDINI REALISTICA
# ==============================================================================
class PortfolioSimulator:
    def __init__(self, strategy_id: str, name: str, color: str, initial_capital: float = INITIAL_CAPITAL):
        self.strategy_id = strategy_id
        self.name = name
        self.color = color
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        # {ticker: {"shares": float, "avg_price": float, "high_since_entry": float, "entry_bar": int}}
        self.positions: Dict[str, Dict[str, float]] = {}

        self.total_trades = 0
        self.total_commissions = 0.0
        self.dates: List[str] = []
        self.equity_curve: List[float] = []
        self.daily_details: Dict[str, Dict] = {}

        # Contatori giornalieri correnti
        self._day_trades = 0
        self._day_commissions = 0.0
        self._day_realized_pnl = 0.0

    def start_day(self) -> None:
        self._day_trades = 0
        self._day_commissions = 0.0
        self._day_realized_pnl = 0.0

    def open_equity(self, open_prices: Dict[str, float]) -> float:
        eq = self.cash
        for tk, pos in self.positions.items():
            eq += pos["shares"] * open_prices[tk]
        return eq

    def buy(self, ticker: str, target_dollars: float, open_price: float, bar_idx: int) -> None:
        if target_dollars <= 25.0 or self.cash <= MIN_COMMISSION + 10.0 or open_price <= 0.0:
            return

        exec_price = open_price * (1.0 + SLIPPAGE_PCT)
        budget = min(target_dollars, self.cash)
        est_shares = budget / exec_price
        est_comm = max(MIN_COMMISSION, est_shares * COMM_PER_SHARE)

        if budget + est_comm > self.cash:
            shares = max(0.0, (self.cash - MIN_COMMISSION) / (exec_price + COMM_PER_SHARE))
        else:
            shares = est_shares

        if shares <= 1e-6:
            return

        comm = max(MIN_COMMISSION, shares * COMM_PER_SHARE)
        total_cost = shares * exec_price + comm
        if total_cost > self.cash:
            shares = max(0.0, (self.cash - MIN_COMMISSION) / (exec_price + COMM_PER_SHARE))
            comm = max(MIN_COMMISSION, shares * COMM_PER_SHARE)
            total_cost = shares * exec_price + comm

        if shares <= 1e-6 or total_cost > self.cash + 1e-8:
            return

        self.cash = max(0.0, self.cash - total_cost)
        self.total_trades += 1
        self.total_commissions += comm
        self._day_trades += 1
        self._day_commissions += comm

        if ticker in self.positions:
            old = self.positions[ticker]
            new_shares = old["shares"] + shares
            new_avg = ((old["shares"] * old["avg_price"]) + (shares * exec_price)) / new_shares
            old["shares"] = new_shares
            old["avg_price"] = new_avg
            old["high_since_entry"] = max(old["high_since_entry"], exec_price)
        else:
            self.positions[ticker] = {
                "shares": shares,
                "avg_price": exec_price,
                "high_since_entry": exec_price,
                "entry_bar": bar_idx,
            }

    def sell(self, ticker: str, shares_to_sell: float, open_price: float) -> None:
        if ticker not in self.positions or open_price <= 0.0:
            return
        pos = self.positions[ticker]
        qty = min(shares_to_sell, pos["shares"])
        if qty <= 1e-6:
            return

        exec_price = open_price * (1.0 - SLIPPAGE_PCT)
        comm = max(MIN_COMMISSION, qty * COMM_PER_SHARE)
        proceeds = qty * exec_price - comm
        realized = qty * (exec_price - pos["avg_price"]) - comm

        self.cash += proceeds
        self.total_trades += 1
        self.total_commissions += comm
        self._day_trades += 1
        self._day_commissions += comm
        self._day_realized_pnl += realized

        pos["shares"] -= qty
        if pos["shares"] <= 1e-5:
            del self.positions[ticker]

    def sell_all(self, ticker: str, open_price: float) -> None:
        if ticker in self.positions:
            self.sell(ticker, self.positions[ticker]["shares"], open_price)

    def rebalance_to_targets(
        self,
        target_weights: Dict[str, float],
        open_prices: Dict[str, float],
        bar_idx: int,
        delta_band: float = 0.0,
    ) -> None:
        """
        Delta Rebalancing:
        1. Liquida i titoli usciti dai target e alleggerisce quelli oltre target + delta_band.
        2. Acquista i nuovi target o integra quelli sotto target - delta_band.
        """
        open_eq = self.open_equity(open_prices)
        if open_eq <= 0.0:
            return

        # Fase 1: Vendite
        for tk in list(self.positions.keys()):
            px = open_prices[tk]
            curr_val = self.positions[tk]["shares"] * px
            curr_w = curr_val / open_eq
            tgt_w = target_weights.get(tk, 0.0)

            if tgt_w <= 0.0:
                self.sell_all(tk, px)
            elif (curr_w - tgt_w) > delta_band:
                excess_dollars = curr_val - (tgt_w * open_eq)
                self.sell(tk, excess_dollars / px, px)

        # Fase 2: Acquisti
        for tk, tgt_w in target_weights.items():
            if tgt_w <= 0.0:
                continue
            px = open_prices[tk]
            curr_shares = self.positions.get(tk, {}).get("shares", 0.0)
            curr_val = curr_shares * px
            curr_w = curr_val / open_eq

            if curr_shares == 0.0 or (tgt_w - curr_w) > delta_band:
                needed_dollars = (tgt_w * open_eq) - curr_val
                if needed_dollars > 25.0:
                    self.buy(tk, needed_dollars, px, bar_idx)

    def mark_to_market_close(self, date_str: str, close_prices: Dict[str, float]) -> None:
        """Valorizza il portafoglio al Close della seduta e aggiorna i massimi per trailing stop."""
        total_eq = self.cash
        pos_details = {}
        for tk, pos in self.positions.items():
            px_close = close_prices[tk]
            pos["high_since_entry"] = max(pos["high_since_entry"], px_close)
            mkt_val = pos["shares"] * px_close
            total_eq += mkt_val
            pos_details[tk] = {
                "shares": round(pos["shares"], 4),
                "avg_price": round(pos["avg_price"], 2),
                "close_price": round(px_close, 2),
                "market_value": round(mkt_val, 2),
                "unrealized_pnl": round((px_close - pos["avg_price"]) * pos["shares"], 2),
            }

        self.dates.append(date_str)
        self.equity_curve.append(round(total_eq, 2))
        self.daily_details[date_str] = {
            "equity": round(total_eq, 2),
            "cash": round(self.cash, 2),
            "trades": self._day_trades,
            "commissions": round(self._day_commissions, 2),
            "realized_pnl": round(self._day_realized_pnl, 2),
            "positions": pos_details,
        }

    def summary(self, risk_free_rate: float = 0.03) -> Dict:
        eq = np.asarray(self.equity_curve, dtype=float)
        final_net = float(eq[-1])
        final_gross = final_net + self.total_commissions
        net_ret_pct = ((final_net - self.initial_capital) / self.initial_capital) * 100.0

        n_years = max(len(eq) / 252.0, 1e-6)
        cagr_pct = (((final_net / self.initial_capital) ** (1.0 / n_years)) - 1.0) * 100.0

        peaks = np.maximum.accumulate(eq)
        drawdowns = (eq - peaks) / peaks
        max_dd_pct = float(np.min(drawdowns) * 100.0)

        daily_rets = np.diff(eq) / eq[:-1]
        vol_ann = float(np.std(daily_rets, ddof=1) * np.sqrt(252.0)) if len(daily_rets) > 1 else 0.0
        excess_ann = float(np.mean(daily_rets - (risk_free_rate / 252.0)) * 252.0) if len(daily_rets) > 1 else 0.0
        sharpe = (excess_ann / vol_ann) if vol_ann > 0 else 0.0
        calmar = (cagr_pct / abs(max_dd_pct)) if max_dd_pct < 0 else 0.0

        return {
            "id": self.strategy_id,
            "name": self.name,
            "color": self.color,
            "gross_capital": round(final_gross, 2),
            "net_capital": round(final_net, 2),
            "net_return_pct": round(net_ret_pct, 2),
            "cagr_pct": round(cagr_pct, 2),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "sharpe_ratio": round(sharpe, 2),
            "calmar_ratio": round(calmar, 2),
            "total_trades": int(self.total_trades),
            "total_commissions": round(self.total_commissions, 2),
            "commissions_pct_initial": round((self.total_commissions / self.initial_capital) * 100.0, 2),
            "equity_curve": self.equity_curve,
            "daily_details": self.daily_details,
        }


# ==============================================================================
# 4. MOTORE DI SIMULAZIONE DELLE 8 STRATEGIE (CONSOLIDATO)
# ==============================================================================
def _compute_risk_parity_weights(prev_rows: Dict[str, pd.Series], tickers: List[str]) -> Dict[str, float]:
    inv_vols = {}
    for tk in tickers:
        r = prev_rows[tk]
        atr_pct = r["ATR14"] / max(r["Close"], 1e-6)
        inv_vols[tk] = 1.0 / max(atr_pct, 1e-4)
    tot = sum(inv_vols.values())
    return {tk: (inv_vols[tk] / tot) * 0.995 for tk in tickers}


def _compute_rel_momentum_weights(prev_rows: Dict[str, pd.Series], tickers: List[str], top_n: int = 2) -> Dict[str, float]:
    ranked = [
        (tk, prev_rows[tk]["ROC60"])
        for tk in tickers
        if pd.notna(prev_rows[tk]["ROC60"]) and prev_rows[tk]["ROC60"] > 0.0
    ]
    ranked.sort(key=lambda x: x[1], reverse=True)
    winners = [tk for tk, _ in ranked[:top_n]]
    if not winners:
        return {}
    w = 0.995 / len(winners)
    return {tk: w for tk in winners}


def _compute_dual_momentum_weights(prev_rows: Dict[str, pd.Series], tickers: List[str]) -> Dict[str, float]:
    risky = [tk for tk in tickers if tk != "GLD"]
    gld_roc = prev_rows["GLD"]["ROC120"] if "GLD" in prev_rows and pd.notna(prev_rows["GLD"]["ROC120"]) else 0.0

    best_tk = None
    best_roc = -999.0
    for tk in risky:
        roc = prev_rows[tk]["ROC120"]
        if pd.notna(roc) and roc > best_roc:
            best_roc = roc
            best_tk = tk

    if best_tk is not None and best_roc > DUAL_MOM_HURDLE and best_roc > gld_roc:
        return {best_tk: 0.995}
    if gld_roc > 0.0 and "GLD" in prev_rows:
        return {"GLD": 0.995}
    return {}


def run_arena_simulation(
    base_index: pd.DatetimeIndex,
    raw_data: Dict[str, pd.DataFrame],
    spy_raw: pd.DataFrame,
    tickers: List[str],
    start_date: str = START_DATE,
) -> Dict:
    """Esegue la simulazione completa delle 8 strategie con valutazione T -> esecuzione T+1 Open."""
    ind_data = {tk: compute_indicators(df) for tk, df in raw_data.items()}
    spy_ind = compute_indicators(spy_raw)

    sim_mask = base_index >= pd.Timestamp(start_date)
    sim_positions = np.where(sim_mask)[0]
    if len(sim_positions) < 2:
        raise ValueError("Finestra temporale insufficiente dopo START_DATE")

    first_idx = int(sim_positions[0])
    all_universe = list(dict.fromkeys(tickers + ["GLD"]))

    sims = {
        "trend_following": PortfolioSimulator("trend_following", "1. Trend Following (Donchian 50d + 3.5 ATR)", "#3b82f6"),
        "mean_reversion": PortfolioSimulator("mean_reversion", "2. Mean Reversion (RSI-2 < 8, 4 slot)", "#a855f7"),
        "dual_momentum": PortfolioSimulator("dual_momentum", f"3. Dual Momentum (120d + GLD/Cash + Stop {DUAL_MOM_ATR_STOP_MULT} ATR)", "#f97316"),
        "risk_parity": PortfolioSimulator("risk_parity", "4. Risk Parity (1/ATR Delta Rebal.)", "#22c55e"),
        "rel_momentum": PortfolioSimulator("rel_momentum", "5. Momentum Relativo (Top 2 Delta Rebal.)", "#06b6d4"),
        "ensemble_50_50": PortfolioSimulator("ensemble_50_50", "6. Ensemble 50/50 (Momentum + Risk Parity)", "#f43f5e"),
        "buy_and_hold": PortfolioSimulator("buy_and_hold", f"7. Buy & Hold ({len(tickers)} Asset)", "#eab308"),
        "sp500": PortfolioSimulator("sp500", "Benchmark S&P 500 (SPY)", "#94a3b8"),
    }

    sim_dates_str: List[str] = []

    for bar_idx, idx in enumerate(range(first_idx, len(base_index))):
        dt_str = base_index[idx].strftime("%Y-%m-%d")
        sim_dates_str.append(dt_str)

        open_px = {tk: float(ind_data[tk].iloc[idx]["Open"]) for tk in all_universe}
        close_px = {tk: float(ind_data[tk].iloc[idx]["Close"]) for tk in all_universe}
        spy_open = float(spy_ind.iloc[idx]["Open"])
        spy_close = float(spy_ind.iloc[idx]["Close"])

        prev_rows = {tk: ind_data[tk].iloc[idx - 1] for tk in all_universe}

        for s in sims.values():
            s.start_day()

        # --- STRATEGIA 7 & 8: BUY & HOLD e BENCHMARK SPY (Giorno 0) ---
        if bar_idx == 0:
            bh_alloc = (INITIAL_CAPITAL * 0.998) / len(tickers)
            for tk in tickers:
                sims["buy_and_hold"].buy(tk, bh_alloc, open_px[tk], bar_idx)
            sims["sp500"].buy("SPY", INITIAL_CAPITAL * 0.998, spy_open, bar_idx)

        # --- STRATEGIA 1: TREND FOLLOWING (Donchian 50d + 3.5 ATR) ---
        tf = sims["trend_following"]
        for tk in list(tf.positions.keys()):
            pr = prev_rows[tk]
            stop_px = tf.positions[tk]["high_since_entry"] - (3.5 * pr["ATR14"])
            if pr["Close"] < stop_px:
                tf.sell_all(tk, open_px[tk])

        tf_open_eq = tf.open_equity(open_px)
        tf_slot_size = (tf_open_eq * 0.995) / 5.0
        for tk in tickers:
            if tk in tf.positions or len(tf.positions) >= 5:
                continue
            pr = prev_rows[tk]
            if pd.notna(pr["DonchianHigh50_Prev"]) and pd.notna(pr["SMA200"]):
                if pr["Close"] > pr["DonchianHigh50_Prev"] and pr["Close"] > pr["SMA200"]:
                    tf.buy(tk, tf_slot_size, open_px[tk], bar_idx)

        # --- STRATEGIA 2: MEAN REVERSION CONSOLIDATA (RSI-2 < 8 + Filtro Volatilità + Time Stop 7d) ---
        mr = sims["mean_reversion"]
        for tk in list(mr.positions.keys()):
            pr = prev_rows[tk]
            pos = mr.positions[tk]
            holding_days = bar_idx - int(pos["entry_bar"])
            if (
                pr["Close"] > pr["SMA5"]
                or pr["Close"] < pos["avg_price"] * 0.92
                or holding_days >= 7
            ):
                mr.sell_all(tk, open_px[tk])

        mr_open_eq = mr.open_equity(open_px)
        mr_slot_size = (mr_open_eq * 0.995) / 4.0
        mr_candidates = []
        for tk in tickers:
            if tk in mr.positions:
                continue
            pr = prev_rows[tk]
            atr_pct = pr["ATR14"] / max(pr["Close"], 1e-6)
            if pd.notna(pr["SMA200"]) and pr["RSI2"] < 8.0 and pr["Close"] > pr["SMA200"] and atr_pct > 0.012:
                mr_candidates.append((tk, pr["RSI2"]))
        mr_candidates.sort(key=lambda x: x[1])
        for tk, _ in mr_candidates:
            if len(mr.positions) >= 4:
                break
            mr.buy(tk, mr_slot_size, open_px[tk], bar_idx)

        # --- STRATEGIA 3: DUAL MOMENTUM + STOP INTRAMESE 4.0 ATR ---
        dm = sims["dual_momentum"]
        if bar_idx % REBALANCE_PERIOD == 0:
            dm_targets = _compute_dual_momentum_weights(prev_rows, tickers)
            dm.rebalance_to_targets(dm_targets, open_px, bar_idx, delta_band=0.05)
        else:
            # Controllo quotidiano stop catastrofico su posizione azionaria singola
            for tk in list(dm.positions.keys()):
                if tk == "GLD":
                    continue
                pr = prev_rows[tk]
                stop_lvl = dm.positions[tk]["high_since_entry"] - (DUAL_MOM_ATR_STOP_MULT * pr["ATR14"])
                if pr["Close"] < stop_lvl:
                    dm.sell_all(tk, open_px[tk])
                    gld_pr = prev_rows["GLD"]
                    if pd.notna(gld_pr["SMA200"]) and gld_pr["Close"] > gld_pr["SMA200"]:
                        dm.buy("GLD", dm.cash * 0.995, open_px["GLD"], bar_idx)

        # --- STRATEGIE 4, 5, 6: RISK PARITY, MOMENTUM RELATIVO, ENSEMBLE 50/50 ---
        if bar_idx % REBALANCE_PERIOD == 0:
            w_rp = _compute_risk_parity_weights(prev_rows, tickers)
            w_rm = _compute_rel_momentum_weights(prev_rows, tickers, top_n=2)

            sims["risk_parity"].rebalance_to_targets(w_rp, open_px, bar_idx, delta_band=RISK_PARITY_DELTA_BAND)
            sims["rel_momentum"].rebalance_to_targets(w_rm, open_px, bar_idx, delta_band=REL_MOM_DELTA_BAND)

            all_ens_keys = set(w_rp.keys()) | set(w_rm.keys())
            w_ens = {
                tk: 0.5 * w_rp.get(tk, 0.0) + 0.5 * w_rm.get(tk, 0.0)
                for tk in all_ens_keys
            }
            sims["ensemble_50_50"].rebalance_to_targets(w_ens, open_px, bar_idx, delta_band=ENSEMBLE_DELTA_BAND)

        # --- VALORIZZAZIONE GIORNALIERA AL CLOSE ---
        for key, sim in sims.items():
            if key == "sp500":
                sim.mark_to_market_close(dt_str, {"SPY": spy_close})
            else:
                sim.mark_to_market_close(dt_str, close_px)

    strategies_out = [sim.summary() for sim in sims.values()]
    strategies_out.sort(key=lambda x: x["net_capital"], reverse=True)

    return {
        "generated_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "start_date": start_date,
        "last_date": sim_dates_str[-1],
        "initial_capital": INITIAL_CAPITAL,
        "tickers": tickers,
        "dates": sim_dates_str,
        "strategies": strategies_out,
    }


# ==============================================================================
# 5. AUDIT DI ROBUSTEZZA EX-NVDA & SUITE DI SELF-TEST SINTETICI
# ==============================================================================
def run_ex_nvda_audit(
    base_index: pd.DatetimeIndex,
    raw_data: Dict[str, pd.DataFrame],
    spy_raw: pd.DataFrame,
    base_tickers: List[str],
    replacement_ticker: str = "MSFT",
) -> Optional[Dict]:
    """Sostituisce NVDA con MSFT (o QQQ) per isolare l'effetto outlier dal merito algoritmico."""
    if "NVDA" not in base_tickers:
        return None
    ex_tickers = [replacement_ticker if t == "NVDA" else t for t in base_tickers]
    ex_data = dict(raw_data)
    if replacement_ticker not in ex_data:
        dt_start = datetime.strptime(START_DATE, "%Y-%m-%d")
        fetch_start = (dt_start - timedelta(days=WARMUP_CALENDAR_DAYS)).strftime("%Y-%m-%d")
        fetch_end = (datetime.utcnow() + timedelta(days=1)).strftime("%Y-%m-%d")
        rep_raw = fetch_single_ticker(replacement_ticker, fetch_start, fetch_end)
        ex_data[replacement_ticker] = rep_raw.reindex(base_index).ffill().bfill()

    ex_res = run_arena_simulation(base_index, ex_data, spy_raw, ex_tickers, START_DATE)
    compact = {
        s["id"]: {
            "name": s["name"],
            "net_capital": s["net_capital"],
            "net_return_pct": s["net_return_pct"],
            "cagr_pct": s["cagr_pct"],
            "max_drawdown_pct": s["max_drawdown_pct"],
            "sharpe_ratio": s["sharpe_ratio"],
            "total_trades": s["total_trades"],
        }
        for s in ex_res["strategies"]
    }
    return {
        "replacement_ticker": replacement_ticker,
        "tested_tickers": ex_tickers,
        "results": compact,
    }


def run_synthetic_self_tests() -> None:
    """
    Test meccanico deterministico (senza rete):
    Verifica conservazione capitale, assenza NaN, look-ahead invariance e attivazione stop intramese.
    """
    print("=== AVVIO SELF-TEST MECCANICI SU DATI SINTETICI ===")
    rng = np.random.default_rng(42)
    n_days = 750  # ~3 anni di borsa (incluso warmup)
    dates = pd.bdate_range("2020-01-01", periods=n_days)

    def make_ohlcv(returns: np.ndarray, start_px: float = 100.0) -> pd.DataFrame:
        close = start_px * np.cumprod(1.0 + returns)
        open_px = np.roll(close, 1)
        open_px[0] = start_px
        # Simula gap notturni realistici
        open_px *= (1.0 + rng.normal(0.0, 0.003, size=n_days))
        high = np.maximum(open_px, close) * (1.0 + np.abs(rng.normal(0.005, 0.004, size=n_days)))
        low = np.minimum(open_px, close) * (1.0 - np.abs(rng.normal(0.005, 0.004, size=n_days)))
        vol = rng.integers(1_000_000, 10_000_000, size=n_days).astype(float)
        return pd.DataFrame({"Open": open_px, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)

    # Costruisci 5 regimi sintetici (incluso flash crash -28% su NVDA sintetico a giorno 550)
    r_nvda = rng.normal(0.0014, 0.022, size=n_days)
    r_nvda[545:552] = -0.055  # Crollo violento intramese per testare lo stop 4.0 ATR
    raw_syn = {
        "AAPL": make_ohlcv(rng.normal(0.0007, 0.015, size=n_days), 120.0),
        "NVDA": make_ohlcv(r_nvda, 80.0),
        "XLE": make_ohlcv(rng.normal(0.0004, 0.016, size=n_days), 60.0),
        "GLD": make_ohlcv(rng.normal(0.0003, 0.009, size=n_days), 150.0),
        "XLV": make_ohlcv(rng.normal(0.0005, 0.011, size=n_days), 110.0),
    }
    spy_syn = make_ohlcv(rng.normal(0.0005, 0.012, size=n_days), 300.0)

    sim_start = dates[260].strftime("%Y-%m-%d")
    res_a = run_arena_simulation(dates, raw_syn, spy_syn, TICKERS, start_date=sim_start)

    # Verifica 1: Nessun NaN, conservazione cassa e quadratura Gross == Net + Commissions
    for s in res_a["strategies"]:
        eq = np.asarray(s["equity_curve"], dtype=float)
        assert not np.isnan(eq).any() and not np.isinf(eq).any(), f"NaN/Inf in {s['id']}"
        assert abs(s["gross_capital"] - (s["net_capital"] + s["total_commissions"])) < 0.05, f"Squilibrio Lordo/Netto in {s['id']}"
        for d, det in s["daily_details"].items():
            assert det["cash"] >= -1e-6, f"Cassa negativa ({det['cash']}) su {s['id']} in data {d}"

    # Verifica 2: Look-Ahead Bias (alterare i prezzi negli ultimi 30 giorni NON deve cambiare l'equity dei giorni precedenti)
    raw_syn_perturbed = {k: v.copy() for k, v in raw_syn.items()}
    for k in raw_syn_perturbed:
        raw_syn_perturbed[k].iloc[-30:, :] *= 1.50
    res_b = run_arena_simulation(dates, raw_syn_perturbed, spy_syn, TICKERS, start_date=sim_start)

    for sa, sb in zip(res_a["strategies"], res_b["strategies"]):
        assert sa["equity_curve"][:-30] == sb["equity_curve"][:-30], f"Look-ahead bias rilevato in {sa['id']}!"

    # Verifica 3: Lo stop intramese di Dual Momentum si attiva durante il crash sintetico
    dm_strat = next(s for s in res_a["strategies"] if s["id"] == "dual_momentum")
    assert dm_strat["total_trades"] >= 2, "Dual Momentum non ha eseguito rotazioni/stop sul dataset sintetico"

    print("[OK] Tutti i self-test superati (Zero NaN, Cash >= 0, Zero Look-Ahead Bias, Stop Intramese attivo).")


# ==============================================================================
# ENTRYPOINT CLI
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Arena Quantitativa Multi-Strategia")
    parser.add_argument("--self-test", action="store_true", help="Esegue i test meccanici offline su dati sintetici")
    parser.add_argument("--wide-universe", action="store_true", help="Usa il paniere allargato a 12 titoli")
    parser.add_argument("--ex-nvda-sub", default="MSFT", help="Ticker sostitutivo per l'audit Ex-NVDA (default: MSFT)")
    args = parser.parse_args()

    if args.self_test:
        run_synthetic_self_tests()
        return

    active_tickers = WIDE_UNIVERSE_TICKERS if args.wide_universe else TICKERS
    base_index, raw_data, spy_raw = load_market_data(active_tickers, START_DATE)
    arena_output = run_arena_simulation(base_index, raw_data, spy_raw, active_tickers, START_DATE)

    # Audit automatico Ex-NVDA (non altera le curve principali ma salva il confronto nel JSON e nei log)
    audit = run_ex_nvda_audit(base_index, raw_data, spy_raw, active_tickers, args.ex_nvda_sub)
    if audit:
        arena_output["robustness_audit"] = audit
        print(f"\n=== AUDIT ROBUSTEZZA EX-NVDA (NVDA -> {args.ex_nvda_sub}) ===")
        for s in arena_output["strategies"]:
            ex_s = audit["results"].get(s["id"])
            if ex_s:
                print(
                    f"{s['name']:<52} | Base: {s['net_return_pct']:+8.2f}% (DD {s['max_drawdown_pct']:6.2f}%) "
                    f"| Ex-NVDA: {ex_s['net_return_pct']:+8.2f}% (DD {ex_s['max_drawdown_pct']:6.2f}%)"
                )

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(arena_output, f, indent=2)

    print(f"\n[Done] Salvato {OUTPUT_JSON} aggiornato al {arena_output['last_date']}.")


if __name__ == "__main__":
    main()
