#!/usr/bin/env python3
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr

# ----------------------------
# Config: where to find data
# ----------------------------
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
CACHE_DAILY = DATA_DIR / "daily.csv"

# Put your raw files into ./data (recommended) OR keep absolute paths below as fallbacks.
CANDIDATE_SALES_PATHS = [
    DATA_DIR / "1.매출보고서일별집계_SELR_DALY_SUMR.txt",
    Path("/Users/veyseavlang/WORK/13Project/HRD_20250703/DATA/1.매출보고서일별집계_SELR_DALY_SUMR.txt"),
    ]
CANDIDATE_PURCH_PATHS = [
    DATA_DIR / "3.매입보고서일별집계_BUYR_DALY_SUMR.txt",
    Path("/Users/veyseavlang/WORK/13Project/HRD_20250703/DATA/3.매입보고서일별집계_BUYR_DALY_SUMR.txt"),
    ]

# ----------------------------
# Parsing helpers
# ----------------------------
def _read_pipe_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, sep="|", engine="python", dtype=str,
        header=0, skip_blank_lines=True, on_bad_lines="skip"
    )
    # Drop unnamed cols, trim headers and cell whitespace
    df = df.loc[:, ~df.columns.str.contains(r"^Unnamed", case=False)]
    df.columns = df.columns.str.strip()
    df = df.apply(lambda s: s.str.strip() if s.dtype == "object" else s)
    # Keep only rows that look like real dates
    if "trsc_dt" in df.columns:
        df = df[df["trsc_dt"].str.fullmatch(r"\d{8}", na=False)]
    return df

def _to_datetime8(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="%Y%m%d", errors="coerce")

def _to_number(s: pd.Series) -> pd.Series:
    if s.dtype != "object":
        return pd.to_numeric(s, errors="coerce").fillna(0)
    s = s.str.replace(",", "", regex=False)
    return pd.to_numeric(s, errors="coerce").fillna(0)

def _first_existing(paths):
    for p in paths:
        if p and Path(p).exists():
            return Path(p)
    return None

# ----------------------------
# Build/Load daily dataframe
# ----------------------------
def load_or_build_daily() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if CACHE_DAILY.exists():
        return pd.read_csv(CACHE_DAILY, parse_dates=["trsc_dt"])

    sales_path = _first_existing(CANDIDATE_SALES_PATHS)
    purch_path = _first_existing(CANDIDATE_PURCH_PATHS)

    if not sales_path or not purch_path:
        raise FileNotFoundError(
            "Raw files not found.\n"
            f"Looked for:\n  SALES: {', '.join(map(str, CANDIDATE_SALES_PATHS))}\n"
            f"  BUY  : {', '.join(map(str, CANDIDATE_PURCH_PATHS))}\n"
            "Place the files in ./data or update CANDIDATE_*_PATHS."
        )

    sales_raw = _read_pipe_table(sales_path)
    purch_raw = _read_pipe_table(purch_path)

    # Column normalization (map variants if present)
    sales_map = {
        "trsc_dt": "trsc_dt", "sale_cnt": "sale_cnt", "sale_amt": "sale_amt",
        "splv_amt": "splv_amt", "item_tax": "item_tax", "ctmn_amt": "ctmn_amt",
        "rcbt_bal": "rcbl_bal", "rcbl_bal": "rcbl_bal",
        "cmlt_sale_cnt": "cmlt_sale_cnt", "cmlt_sale_amt": "cmlt_sale_amt",
        "cmlt_ctmn_amt": "cmlt_ctmn_amt", "cmlt_ctmn_cnt": "cmlt_ctmn_cnt",
        "ctmn_cnt": "ctmn_cnt",
    }
    sales = sales_raw.rename(columns={k: v for k, v in sales_map.items() if k in sales_raw.columns})
    for req in ["trsc_dt", "sale_cnt", "sale_amt"]:
        if req not in sales.columns:
            raise KeyError(f"Missing sales column: {req}")
    sales["trsc_dt"] = _to_datetime8(sales["trsc_dt"])
    sales["sale_cnt"] = _to_number(sales["sale_cnt"])
    sales["sale_amt"] = _to_number(sales["sale_amt"])
    for opt in ["splv_amt","item_tax","ctmn_amt","rcbl_bal","cmlt_sale_cnt","cmlt_sale_amt","cmlt_ctmn_amt","cmlt_ctmn_cnt","ctmn_cnt"]:
        if opt in sales.columns: sales[opt] = _to_number(sales[opt])
    sales = sales.dropna(subset=["trsc_dt"])

    purch_map = {
        "trsc_dt": "trsc_dt", "buy_cnt": "buy_cnt", "buy_amt": "buy_amt",
        "splv_amt": "splv_amt", "item_tax": "item_tax",
        "paym_amt": "paym_amt", "upay_bal": "upay_bal",
        "cmlt_buy_cnt": "cmlt_buy_cnt", "cmlt_buy_amt": "cmlt_buy_amt",
        "cmlt_paym_amt": "cmlt_paym_amt", "paym_cnt": "paym_cnt",
    }
    purch = purch_raw.rename(columns={k: v for k, v in purch_map.items() if k in purch_raw.columns})
    for req in ["trsc_dt", "buy_cnt", "buy_amt"]:
        if req not in purch.columns:
            raise KeyError(f"Missing purchase column: {req}")
    purch["trsc_dt"] = _to_datetime8(purch["trsc_dt"])
    purch["buy_cnt"] = _to_number(purch["buy_cnt"])
    purch["buy_amt"] = _to_number(purch["buy_amt"])
    for opt in ["splv_amt","item_tax","paym_amt","upay_bal","cmlt_buy_cnt","cmlt_buy_amt","cmlt_paym_amt","paym_cnt"]:
        if opt in purch.columns: purch[opt] = _to_number(purch[opt])
    purch = purch.dropna(subset=["trsc_dt"])

    daily = pd.merge(
        sales[["trsc_dt","sale_cnt","sale_amt"]],
        purch[["trsc_dt","buy_cnt","buy_amt"]],
        on="trsc_dt", how="outer"
    ).fillna(0)

    daily["net_profit"] = daily["sale_amt"] - daily["buy_amt"]

    # Cache for faster restarts
    daily.sort_values("trsc_dt").to_csv(CACHE_DAILY, index=False)
    return daily

# ----------------------------
# Scenario + UI
# ----------------------------
def run_scenario(daily_df: pd.DataFrame, price=1.0, vol_s=1.0, vol_b=1.0, cost=1.0, grain="ME") -> pd.DataFrame:
    out = daily_df.copy()
    out["sale_amt_base"]   = out["sale_amt"]
    out["net_profit_base"] = out["net_profit"]

    out["sale_cnt_scn"]    = np.round(out["sale_cnt"] * vol_s)
    out["buy_cnt_scn"]     = np.round(out["buy_cnt"]  * vol_b)
    out["sale_amt_scn"]    = out["sale_amt"] * price * vol_s
    out["buy_amt_scn"]     = out["buy_amt"]  * cost  * vol_b
    out["net_profit_scn"]  = out["sale_amt_scn"] - out["buy_amt_scn"]

    res = (out.set_index("trsc_dt").resample(grain).sum().reset_index())
    return res

def simulate(price, vol_s, vol_b, cost, grain):
    res = run_scenario(DAILY, price, vol_s, vol_b, cost, grain)

    fig, ax = plt.subplots(figsize=(10,5))
    ax.plot(res["trsc_dt"], res["sale_amt_base"], label="Sales (base)")
    ax.plot(res["trsc_dt"], res["sale_amt_scn"],  label="Sales (scenario)", linestyle="--")
    ax.plot(res["trsc_dt"], res["net_profit_base"], label="Profit (base)")
    ax.plot(res["trsc_dt"], res["net_profit_scn"],  label="Profit (scenario)", linestyle="--")
    ax.set_title("What-if Playground")
    ax.legend(); fig.autofmt_xdate()

    summary = res[["trsc_dt","sale_amt_base","sale_amt_scn","net_profit_base","net_profit_scn"]].tail(12)

    sales_base  = float(res["sale_amt_base"].sum())
    sales_scn   = float(res["sale_amt_scn"].sum())
    profit_base = float(res["net_profit_base"].sum())
    profit_scn  = float(res["net_profit_scn"].sum())
    headline = (
        f"Sales Δ%: {((sales_scn / max(sales_base,1e-9)) - 1)*100:,.2f}%"
        f"   |   Profit Δ%: {((profit_scn / max(profit_base,1e-9)) - 1)*100:,.2f}%"
    )

    return fig, summary, headline

# Load data once (builds cache if needed)
DAILY = load_or_build_daily()

with gr.Blocks(title="What-if Playground") as demo:
    gr.Markdown("### Adjust the levers and see the impact on Sales and Profit")

    with gr.Row():
        price = gr.Slider(0.70, 1.30, step=0.01, value=1.00, label="Price ×")
        cost  = gr.Slider(0.70, 1.30, step=0.01, value=1.00, label="Cost ×")
    with gr.Row():
        vol_s = gr.Slider(0.70, 1.30, step=0.01, value=1.00, label="Sales Volume ×")
        vol_b = gr.Slider(0.70, 1.30, step=0.01, value=1.00, label="Buy Volume ×")
    grain = gr.Dropdown(choices=[("Monthly","M"),("Daily","D")], value="M", label="Time Grain")

    run = gr.Button("Run")
    plot = gr.Plot(label="Baseline vs Scenario")
    table = gr.Dataframe(label="Recent periods (summary)")
    headline = gr.Markdown()

    run.click(fn=simulate, inputs=[price, vol_s, vol_b, cost, grain], outputs=[plot, table, headline])

if __name__ == "__main__":
    demo.launch()
