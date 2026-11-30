import json
import time
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import yfinance as yf

# --- CONFIGURAZIONE GENERALE ---
TICKERS = ["AAPL", "NVDA", "XLE", "GLD", "XLV"]
BENCHMARK_TICKER = "SPY"
INITIAL_CAPITAL = 100000.0
START_DATE = "2018-01-01"
HISTORY_FILE = "arena_history.json"

# --- MODELLO COMMISSIONI & SLIPPAGE ---
COMM_PER_SHARE = 0.005
MIN_COMMISSION = 1.00
SLIPPAGE_PCT = 0.0003

# --- PARAMETRI STRATEGIE ---
TREND_DONCHIAN_DAYS = 20
TREND_ATR_MULT = 3.0

MEANREV_RSI_THRESHOLD = 15
MEANREV_MAX_SLOTS = 4
MEANREV_STOP_PCT = 0.92

DUAL_MOM_LOOKBACK = 120
DUAL_MOM_HURDLE = 0.02

STRATEGIES = {
    "trend_following": "1. Trend Following (Donchian 20d + 3 ATR)",
    "mean_reversion": "2. Mean Reversion (RSI-2 < 15, 4 slot)",
    "dual_momentum": "3. Dual Momentum (120d + Rifugio GLD/Cash)",
    "risk_parity": "4. Risk Parity (1/ATR Delta Rebal.)",
    "rel_momentum": "5. Momentum Relativo (Top 2 Delta Rebal.)",
    "ensemble_50_50": "6. Ensemble 50/50 (Momentum + Risk Parity)",
    "buy_and_hold": "7. Buy & Hold (5 Asset)",
    "sp500": "Benchmark S&P 500 (SPY)"
}


def calc_trade_cost(shares, price):
    if shares <= 0 or pd.isna(price):
        return 0.0
    comm = max(MIN_COMMISSION, shares * COMM_PER_SHARE)
    slippage = (shares * price) * SLIPPAGE_PCT
    return round(comm + slippage, 2)


def compute_indicators(df):
    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    df["SMA5"] = close.rolling(5).mean()
    df["SMA20"] = close.rolling(20).mean()
    df["SMA50"] = close.rolling(50).mean()
    df["SMA200"] = close.rolling(200).mean()

    df["DonchianHigh20_Prev"] = high.rolling(TREND_DONCHIAN_DAYS).max().shift(1)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(2).mean()
    loss = (-delta.clip(upper=0)).rolling(2).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI2"] = (100 - (100 / (1 + rs))).fillna(50)

    df["ROC60"] = close.pct_change(60)
    df["ROC120"] = close.pct_change(DUAL_MOM_LOOKBACK)

    return df


def fetch_single_ticker(ticker, start_fetch, retries=3):
    for attempt in range(1, retries + 1):
        try:
            df = yf.Ticker(ticker).history(start=start_fetch, auto_adjust=True)
            if df is not None and not df.empty and "Close" in df.columns:
                df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                df = df[~df.index.duplicated(keep="last")].dropna(subset=["Close", "Open"])
                if not df.empty:
                    return df
        except Exception as exc:
            print(f"[!] Tentativo {attempt}/{retries} fallito per {ticker}: {exc}")
        time.sleep(1.5 * attempt)
    raise RuntimeError(f"Impossibile scaricare i dati per {ticker} dopo {retries} tentativi.")


def download_market_data():
    all_tickers = TICKERS + [BENCHMARK_TICKER]
    start_fetch = (datetime.strptime(START_DATE, "%Y-%m-%d") - timedelta(days=420)).strftime("%Y-%m-%d")

    raw_map = {}
    for t in all_tickers:
        print(f"    -> Scaricamento {t}...")
        raw_map[t] = fetch_single_ticker(t, start_fetch)
        time.sleep(0.4)

    base_index = raw_map[BENCHMARK_TICKER].index
    data = {}
    for t in all_tickers:
        df = raw_map[t].reindex(base_index).ffill().bfill()
        data[t] = compute_indicators(df)
    return data


def init_portfolio(capital=INITIAL_CAPITAL):
    return {"cash": capital, "positions": {}, "total_fees": 0.0, "trades_count": 0}


def portfolio_value(pf, prices):
    val = pf["cash"]
    for t, pos in pf["positions"].items():
        val += pos["shares"] * prices[t]
    return val


def build_position_details(pf, prices):
    details = []
    for t, pos in pf["positions"].items():
        curr = prices[t]
        tot_val = pos["shares"] * curr
        pnl_pct = ((curr - pos["entry_price"]) / pos["entry_price"]) * 100
        pnl_usd = tot_val - (pos["shares"] * pos["entry_price"])
        details.append({
            "ticker": t,
            "shares": pos["shares"],
            "entry_price": round(pos["entry_price"], 2),
            "close_price": round(curr, 2),
            "total_value": round(tot_val, 2),
            "pnl_pct": round(pnl_pct, 2),
            "pnl_usd": round(pnl_usd, 2)
        })
    return details


def execute_sell(pf, ticker, exec_price):
    pos = pf["positions"][ticker]
    fee = calc_trade_cost(pos["shares"], exec_price)
    pf["cash"] += (pos["shares"] * exec_price) - fee
    pf["total_fees"] += fee
    pf["trades_count"] += 1
    del pf["positions"][ticker]
    return fee


def execute_partial_sell(pf, ticker, shares_to_sell, exec_price):
    """Vende solo una quota parte della posizione evitando di liquidare tutto."""
    if ticker not in pf["positions"]:
        return 0.0
    pos = pf["positions"][ticker]
    shares_to_sell = min(int(shares_to_sell), pos["shares"])
    if shares_to_sell <= 0:
        return 0.0
    fee = calc_trade_cost(shares_to_sell, exec_price)
    pf["cash"] += (shares_to_sell * exec_price) - fee
    pf["total_fees"] += fee
    pf["trades_count"] += 1
    pos["shares"] -= shares_to_sell
    if pos["shares"] <= 0:
        del pf["positions"][ticker]
    return fee


def execute_buy(pf, ticker, budget, exec_price, extra_fields=None):
    """Acquista nuove azioni o incrementa una posizione esistente calcolando il prezzo medio."""
    if pd.isna(exec_price) or pd.isna(budget) or exec_price <= 0 or budget <= 0:
        return 0.0
    shares = int(budget // (exec_price * (1 + SLIPPAGE_PCT) + COMM_PER_SHARE))
    if shares <= 0:
        return 0.0
    fee = calc_trade_cost(shares, exec_price)
    pf["cash"] -= (shares * exec_price + fee)
    pf["total_fees"] += fee
    pf["trades_count"] += 1

    if ticker in pf["positions"]:
        old = pf["positions"][ticker]
        tot_shares = old["shares"] + shares
        avg_entry = ((old["shares"] * old["entry_price"]) + (shares * exec_price)) / tot_shares
        old["shares"] = tot_shares
        old["entry_price"] = avg_entry
        if extra_fields:
            old.update(extra_fields)
    else:
        pos_data = {"shares": shares, "entry_price": exec_price}
        if extra_fields:
            pos_data.update(extra_fields)
        pf["positions"][ticker] = pos_data
    return fee


def run_arena():
    print("[+] Scaricamento dati reali da Yahoo Finance...")
    data = download_market_data()

    spy_df = data[BENCHMARK_TICKER]
    trading_days = spy_df[spy_df.index >= pd.Timestamp(START_DATE)].index
    print(f"[+] Sedute totali da simulare: {len(trading_days)} (dal {trading_days[0].date()} al {trading_days[-1].date()})")

    pfs = {
        "trend_following": init_portfolio(),
        "mean_reversion": init_portfolio(),
        "dual_momentum": init_portfolio(),
        "risk_parity": init_portfolio(),
        "rel_momentum": init_portfolio(),
        "buy_and_hold": init_portfolio(),
        "sp500": init_portfolio()
    }

    history_days = []
    prev_equities = {k: INITIAL_CAPITAL for k in STRATEGIES.keys()}

    for day_idx, dt in enumerate(trading_days):
        date_str = dt.strftime("%Y-%m-%d")
        pos_idx = spy_df.index.get_loc(dt)
        prev_dt = spy_df.index[pos_idx - 1]

        open_prices = {t: float(data[t].loc[dt, "Open"]) for t in TICKERS + [BENCHMARK_TICKER]}
        close_prices = {t: float(data[t].loc[dt, "Close"]) for t in TICKERS + [BENCHMARK_TICKER]}
        day_fees = {k: 0.0 for k in STRATEGIES.keys()}

        # -------------------------------------------------------------------------
        # 1. TREND FOLLOWING (Donchian 20d + SMA200 + Trailing 3.0 ATR, compounding)
        # -------------------------------------------------------------------------
        pf1 = pfs["trend_following"]
        for t in list(pf1["positions"].keys()):
            prev_row = data[t].loc[prev_dt]
            prev_close = float(prev_row["Close"])
            prev_atr = float(prev_row["ATR14"])
            pos = pf1["positions"][t]
            pos["high_since_entry"] = max(pos["high_since_entry"], prev_close)
            pos["stop"] = max(pos["stop"], pos["high_since_entry"] - TREND_ATR_MULT * prev_atr)
            if prev_close < pos["stop"]:
                day_fees["trend_following"] += execute_sell(pf1, t, open_prices[t])

        curr_eq1 = portfolio_value(pf1, open_prices)
        slot_budget1 = (curr_eq1 * 0.995) / len(TICKERS)
        for t in TICKERS:
            if t not in pf1["positions"]:
                prev_row = data[t].loc[prev_dt]
                prev_close = float(prev_row["Close"])
                prev_atr = float(prev_row["ATR14"])
                donchian_prev = float(prev_row["DonchianHigh20_Prev"])
                if prev_close > donchian_prev and prev_close > float(prev_row["SMA200"]):
                    budget = min(pf1["cash"], slot_budget1)
                    day_fees["trend_following"] += execute_buy(
                        pf1, t, budget, open_prices[t],
                        {"high_since_entry": open_prices[t], "stop": open_prices[t] - TREND_ATR_MULT * prev_atr}
                    )

        # -------------------------------------------------------------------------
        # 2. MEAN REVERSION (RSI-2 < 15, max 4 slot, compounding)
        # -------------------------------------------------------------------------
        pf2 = pfs["mean_reversion"]
        for t in list(pf2["positions"].keys()):
            prev_row = data[t].loc[prev_dt]
            prev_close = float(prev_row["Close"])
            pos = pf2["positions"][t]
            if prev_close > float(prev_row["SMA5"]) or prev_close < pos["entry_price"] * MEANREV_STOP_PCT:
                day_fees["mean_reversion"] += execute_sell(pf2, t, open_prices[t])

        curr_eq2 = portfolio_value(pf2, open_prices)
        slot_budget2 = (curr_eq2 * 0.995) / MEANREV_MAX_SLOTS
        for t in TICKERS:
            if t not in pf2["positions"] and len(pf2["positions"]) < MEANREV_MAX_SLOTS:
                prev_row = data[t].loc[prev_dt]
                prev_close = float(prev_row["Close"])
                if float(prev_row["RSI2"]) < MEANREV_RSI_THRESHOLD and prev_close > float(prev_row["SMA200"]):
                    budget = min(pf2["cash"], slot_budget2)
                    day_fees["mean_reversion"] += execute_buy(pf2, t, budget, open_prices[t])

        # -------------------------------------------------------------------------
        # 3. DUAL MOMENTUM (120d Relativo + Assoluto con rifugio GLD / Liquidita')
        # -------------------------------------------------------------------------
        pf3 = pfs["dual_momentum"]
        if day_idx % 20 == 0:
            risk_assets = ["AAPL", "NVDA", "XLE", "XLV"]
            gld_roc120 = float(data["GLD"].loc[prev_dt, "ROC120"])
            best_eq_ticker, best_eq_roc = max(
                [(t, float(data[t].loc[prev_dt, "ROC120"])) for t in risk_assets],
                key=lambda x: x[1]
            )

            if best_eq_roc > max(DUAL_MOM_HURDLE, gld_roc120):
                target_asset = best_eq_ticker
            elif gld_roc120 > 0:
                target_asset = "GLD"
            else:
                target_asset = None

            # Vende solo se il titolo target e' cambiato rispetto al mese precedente
            for t in list(pf3["positions"].keys()):
                if t != target_asset:
                    day_fees["dual_momentum"] += execute_sell(pf3, t, open_prices[t])

            if target_asset is not None:
                curr_eq3 = portfolio_value(pf3, open_prices)
                target_val = curr_eq3 * 0.995
                curr_val = pf3["positions"][target_asset]["shares"] * open_prices[target_asset] if target_asset in pf3["positions"] else 0.0
                if curr_val < target_val * 0.90:
                    deficit_usd = min(pf3["cash"], target_val - curr_val)
                    if deficit_usd > open_prices[target_asset]:
                        day_fees["dual_momentum"] += execute_buy(pf3, target_asset, deficit_usd, open_prices[target_asset])

        # -------------------------------------------------------------------------
        # 4. RISK PARITY (Inverse Volatility 1/ATR con Ribilanciamento Differenziale)
        # -------------------------------------------------------------------------
        pf4 = pfs["risk_parity"]
        if day_idx % 20 == 0:
            inv_vols = {}
            for t in TICKERS:
                prev_row = data[t].loc[prev_dt]
                atr_pct = float(prev_row["ATR14"]) / float(prev_row["Close"])
                inv_vols[t] = 1.0 / max(atr_pct, 0.002)
            total_inv_vol = sum(inv_vols.values())

            curr_eq4 = portfolio_value(pf4, open_prices)
            avail_eq4 = curr_eq4 * 0.995

            # Prima riduce solo chi pesa piu' del +10% oltre il target
            for t in TICKERS:
                target_val = avail_eq4 * (inv_vols[t] / total_inv_vol)
                curr_val = pf4["positions"][t]["shares"] * open_prices[t] if t in pf4["positions"] else 0.0
                if curr_val > target_val * 1.10:
                    shares_to_sell = int((curr_val - target_val) // open_prices[t])
                    if shares_to_sell > 0:
                        day_fees["risk_parity"] += execute_partial_sell(pf4, t, shares_to_sell, open_prices[t])

            # Poi integra solo chi pesa piu' del -10% sotto il target
            for t in TICKERS:
                target_val = avail_eq4 * (inv_vols[t] / total_inv_vol)
                curr_val = pf4["positions"][t]["shares"] * open_prices[t] if t in pf4["positions"] else 0.0
                if curr_val < target_val * 0.90:
                    deficit_usd = min(pf4["cash"], target_val - curr_val)
                    if deficit_usd > open_prices[t]:
                        day_fees["risk_parity"] += execute_buy(pf4, t, deficit_usd, open_prices[t])

        # -------------------------------------------------------------------------
        # 5. MOMENTUM RELATIVO (Top 2 titoli a 60gg con Ribilanciamento Differenziale)
        # -------------------------------------------------------------------------
        pf5 = pfs["rel_momentum"]
        if day_idx % 20 == 0:
            ranked = sorted(
                [(t, float(data[t].loc[prev_dt, "ROC60"])) for t in TICKERS],
                key=lambda x: x[1],
                reverse=True
            )
            winners = [t for t, roc in ranked[:2] if roc > 0]

            # 1. Vende SOLO i titoli usciti dalla Top 2
            for t in list(pf5["positions"].keys()):
                if t not in winners:
                    day_fees["rel_momentum"] += execute_sell(pf5, t, open_prices[t])

            if winners:
                curr_eq5 = portfolio_value(pf5, open_prices)
                target_per_winner = (curr_eq5 * 0.995) / len(winners)

                # 2. Riduce eventuali eccessi oltre +15% dal peso target
                for t in winners:
                    if t in pf5["positions"]:
                        curr_val = pf5["positions"][t]["shares"] * open_prices[t]
                        if curr_val > target_per_winner * 1.15:
                            shares_to_sell = int((curr_val - target_per_winner) // open_prices[t])
                            if shares_to_sell > 0:
                                day_fees["rel_momentum"] += execute_partial_sell(pf5, t, shares_to_sell, open_prices[t])

                # 3. Compra i nuovi entrati o integra chi e' sotto -15% dal target
                for t in winners:
                    curr_val = pf5["positions"][t]["shares"] * open_prices[t] if t in pf5["positions"] else 0.0
                    if curr_val < target_per_winner * 0.85:
                        deficit_usd = min(pf5["cash"], target_per_winner - curr_val)
                        if deficit_usd > open_prices[t]:
                            day_fees["rel_momentum"] += execute_buy(pf5, t, deficit_usd, open_prices[t])

        # -------------------------------------------------------------------------
        # 7. BUY & HOLD (5 Asset dal Giorno 1)
        # -------------------------------------------------------------------------
        pf7 = pfs["buy_and_hold"]
        if day_idx == 0:
            for t in TICKERS:
                budget = (INITIAL_CAPITAL * 0.995) / len(TICKERS)
                day_fees["buy_and_hold"] += execute_buy(pf7, t, budget, open_prices[t])

        # -------------------------------------------------------------------------
        # 8. BENCHMARK S&P 500 (SPY dal Giorno 1)
        # -------------------------------------------------------------------------
        pf_spy = pfs["sp500"]
        if day_idx == 0:
            day_fees["sp500"] += execute_buy(pf_spy, BENCHMARK_TICKER, INITIAL_CAPITAL * 0.998, open_prices[BENCHMARK_TICKER])

        eq1 = portfolio_value(pf1, close_prices)
        eq2 = portfolio_value(pf2, close_prices)
        eq3 = portfolio_value(pf3, close_prices)
        eq4 = portfolio_value(pf4, close_prices)
        eq5 = portfolio_value(pf5, close_prices)
        # 6. ENSEMBLE 50/50 (50% Momentum Relativo + 50% Risk Parity)
        eq6 = 0.5 * eq5 + 0.5 * eq4
        day_fees["ensemble_50_50"] = round(0.5 * day_fees["rel_momentum"] + 0.5 * day_fees["risk_parity"], 2)
        eq7 = portfolio_value(pf7, close_prices)
        eq_spy = portfolio_value(pf_spy, close_prices)

        equities = {
            "trend_following": round(eq1, 2),
            "mean_reversion": round(eq2, 2),
            "dual_momentum": round(eq3, 2),
            "risk_parity": round(eq4, 2),
            "rel_momentum": round(eq5, 2),
            "ensemble_50_50": round(eq6, 2),
            "buy_and_hold": round(eq7, 2),
            "sp500": round(eq_spy, 2)
        }

        daily_returns = {}
        for k, eq in equities.items():
            ret = ((eq - prev_equities[k]) / prev_equities[k]) * 100
            daily_returns[k] = round(ret, 2)
            prev_equities[k] = eq

        ens_positions = []
        for p in build_position_details(pf5, close_prices):
            ens_positions.append({
                **p, "ticker": f"{p['ticker']} [Mom 50%]",
                "total_value": round(p["total_value"] * 0.5, 2),
                "pnl_usd": round(p["pnl_usd"] * 0.5, 2)
            })
        for p in build_position_details(pf4, close_prices):
            ens_positions.append({
                **p, "ticker": f"{p['ticker']} [RiskPar 50%]",
                "total_value": round(p["total_value"] * 0.5, 2),
                "pnl_usd": round(p["pnl_usd"] * 0.5, 2)
            })

        history_days.append({
            "date": date_str,
            "equities": equities,
            "daily_returns": daily_returns,
            "daily_fees": {k: round(v, 2) for k, v in day_fees.items()},
            "positions": {
                "trend_following": build_position_details(pf1, close_prices),
                "mean_reversion": build_position_details(pf2, close_prices),
                "dual_momentum": build_position_details(pf3, close_prices),
                "risk_parity": build_position_details(pf4, close_prices),
                "rel_momentum": build_position_details(pf5, close_prices),
                "ensemble_50_50": ens_positions,
                "buy_and_hold": build_position_details(pf7, close_prices),
                "sp500": build_position_details(pf_spy, close_prices)
            }
        })

    summary = {}
    last_eq = history_days[-1]["equities"]
    ens_fees = round(0.5 * pf5["total_fees"] + 0.5 * pf4["total_fees"], 2)
    ens_trades = int(round(0.5 * pf5["trades_count"] + 0.5 * pf4["trades_count"]))

    fee_map = {
        "trend_following": (pf1["total_fees"], pf1["trades_count"]),
        "mean_reversion": (pf2["total_fees"], pf2["trades_count"]),
        "dual_momentum": (pf3["total_fees"], pf3["trades_count"]),
        "risk_parity": (pf4["total_fees"], pf4["trades_count"]),
        "rel_momentum": (pf5["total_fees"], pf5["trades_count"]),
        "ensemble_50_50": (ens_fees, ens_trades),
        "buy_and_hold": (pf7["total_fees"], pf7["trades_count"]),
        "sp500": (pf_spy["total_fees"], pf_spy["trades_count"])
    }

    for k, label in STRATEGIES.items():
        peak = INITIAL_CAPITAL
        max_dd = 0.0
        for d in history_days:
            val = d["equities"][k]
            if val > peak:
                peak = val
            dd = ((val - peak) / peak) * 100
            if dd < max_dd:
                max_dd = dd

        net_eq = last_eq[k]
        fees_paid, n_trades = fee_map[k]
        gross_eq = round(net_eq + fees_paid, 2)
        net_ret_pct = ((net_eq - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100
        fee_impact_pct = (fees_paid / INITIAL_CAPITAL) * 100

        summary[k] = {
            "name": label,
            "gross_equity": gross_eq,
            "final_equity": net_eq,
            "total_return_pct": round(net_ret_pct, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "total_fees_usd": round(fees_paid, 2),
            "fee_impact_pct": round(fee_impact_pct, 3),
            "trades_count": n_trades
        }

    output = {
        "last_updated": history_days[-1]["date"],
        "start_date": START_DATE,
        "initial_capital": INITIAL_CAPITAL,
        "strategies_meta": STRATEGIES,
        "summary": summary,
        "history": history_days
    }

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"[OK] Arena aggiornata dal {START_DATE} al {history_days[-1]['date']} ({len(history_days)} sedute).")


if __name__ == "__main__":
    run_arena()
