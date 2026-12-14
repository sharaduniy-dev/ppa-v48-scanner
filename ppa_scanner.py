from __future__ import annotations

import os
import time
import math
import random
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyotp
import requests
import yfinance as yf
from SmartApi import SmartConnect

# ============================================================================
# 1. SCANNER & PPA v4.9.1 [RANGE GUARD] CONFIGURATION
# ============================================================================
IST = ZoneInfo("Asia/Kolkata")

# Playbook filter: RETEST-only, clean R:R (>= 1.5), cutoff 13:30 IST
ALLOWED_SIGNALS = {"RETEST"}
MIN_GRADE = "B"             # "B" allows A+, A, B RETEST setups; set "A" for A/A+ only
ALERT_DIR = False
ALERT_NEXT_STOP = False
ALERT_TIGHT_RR = False      # Enforce >= 1:1.5 CLEAN (or OPEN SKY) matching v4.9.1 backtest

# Feed reliability & GitHub Actions cron tolerance
USE_YF_FALLBACK = True      # Fall back to Yahoo Finance (^NSEI / ^BSESN) if SmartAPI rate-limits
MAX_BAR_AGE_SEC = 660       # 11m tolerance for GitHub Actions cron queue delays
HISTORY_DAYS = 12           # ~8-9 trading days: covers 75m 14-bar SMA + 5-day ADR

# Risk-cap display parameters (1-lot current-week ATM)
RUPEE_CAP_INR = 1800.0

# Core PPA v4.9.1 parameters
MAJOR_TF_MIN = 75
MINOR_TF_MIN = 30
MAJ_DISP = 1.45
MAJ_BASE_CAP = 1.35
MAJ_BOS_LEN = 5
MAX_MAJ_Z = 3

M30_DISP = 1.35
M30_BASE_CAP = 1.25
M30_BOS_LEN = 5
MAX_30_Z = 3
MAX_TOUCHES = 2

EXT_LOOKBK = 6
OR_MINUTES = 15
IB_MINUTES = 60
SHOW_IB = False
SWING_L = 3
SWING_R = 2
FLAG_LEN = 6
BOX_LEN = 12
CHOP_EFF = 0.28
FUEL_WARN = 105.0
TREND_FUEL = 160.0
CT_GUARD = True
SWEEP_CLEAR = 2.5
COOLDOWN = 5
GIANT_MULT = 2.4

# v4.9.1 winning RETEST cutoff: 13:30 IST (last valid bar opens 13:25, closes 13:30)
CUTOFF_HR = 13
CUTOFF_MIN = 30
MIN_RR = 1.5
MAX_STOP_ADR = 1.5
NEXT_STOP_BARS = 25

# Index-calibrated Range Guard floors, stop floors, lot specs, and backtested exit rules
# Note: Update SENSEX lot_size from 20 -> 25 when Jan 2027 lot revision takes effect
INDICES = [
    {
        "name": "NIFTY",
        "exchange": "NSE",
        "token": "99926000",
        "yf_ticker": "^NSEI",
        "buffer": 15.0,
        "mintick": 0.05,
        "abs_break_floor": 22.0,
        "abs_sweep_floor": 16.0,
        "abs_tunnel_floor": 80.0,
        "abs_day_floor": 105.0,
        "min_stop_floor": 20.0,
        "lot_size": 65,
        "ratchet_trig_inr": 2500.0,
        "ratchet_lock_inr": 1500.0,
    },
    {
        "name": "SENSEX",
        "exchange": "BSE",
        "token": "99919000",
        "yf_ticker": "^BSESN",
        "buffer": 45.0,
        "mintick": 0.05,
        "abs_break_floor": 65.0,
        "abs_sweep_floor": 50.0,
        "abs_tunnel_floor": 250.0,
        "abs_day_floor": 320.0,
        "min_stop_floor": 60.0,
        "lot_size": 20,
        "ratchet_trig_inr": None,
        "ratchet_lock_inr": None,
    },
]

GRADE_RANK = {"A+": 4, "A": 3, "B": 2, "C": 1}
RATE_LIMIT_KEYWORDS = ("exceeding access rate", "access denied", "rate limit", "ab1004")


def _is_rate_limit_err(err_msg: str) -> bool:
    low = (err_msg or "").lower()
    return any(k in low for k in RATE_LIMIT_KEYWORDS)


def _clean_5m_dataframe(df: pd.DataFrame, now_ist: datetime) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize(IST)
    else:
        df["timestamp"] = df["timestamp"].dt.tz_convert(IST)

    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" not in df.columns:
        df["volume"] = 0
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("timestamp")
    df = df.drop_duplicates(subset=["timestamp"]).reset_index(drop=True)

    # Regular NSE/BSE market session (09:15 - 15:25 open timestamps)
    mins = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
    df = df[(mins >= 555) & (mins <= 925)].reset_index(drop=True)

    # Exclude any live/unclosed forming 5-minute bar
    df["close_time"] = df["timestamp"] + timedelta(minutes=5)
    df = df[df["close_time"] <= now_ist].reset_index(drop=True)
    return df


# ============================================================================
# 2. ANGEL ONE SMARTAPI, YFINANCE FALLBACK & TELEGRAM HELPERS
# ============================================================================
def login_smartapi(max_attempts: int = 3) -> SmartConnect:
    api_key = os.environ["ANGEL_API_KEY"].strip()
    client_id = os.environ["ANGEL_CLIENT_ID"].strip()
    pin = os.environ["ANGEL_PIN"].strip()
    totp_secret = os.environ["ANGEL_TOTP_SECRET"].strip().replace(" ", "")

    last_err = None
    for attempt in range(max_attempts):
        try:
            totp = pyotp.TOTP(totp_secret).now()
            obj = SmartConnect(api_key=api_key)
            resp = obj.generateSession(client_id, pin, totp)
            if isinstance(resp, dict) and resp.get("status"):
                return obj
            last_err = f"SmartAPI login failed: {resp}"
        except Exception as exc:
            last_err = str(exc)

        if attempt < max_attempts - 1:
            sleep_s = 5.0 * (attempt + 1) if _is_rate_limit_err(str(last_err)) else 2.5 * (attempt + 1)
            print(f"[AUTH] Retry {attempt + 1}/{max_attempts - 1} in {sleep_s:.1f}s -> {last_err}")
            time.sleep(sleep_s)

    raise RuntimeError(f"SmartAPI login failed after {max_attempts} attempts: {last_err}")


def fetch_5m_candles_smartapi(
    obj: SmartConnect,
    exchange: str,
    token: str,
    now_ist: datetime,
    max_attempts: int = 3,
) -> pd.DataFrame:
    from_dt = (now_ist - timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d 09:15")
    to_dt = now_ist.strftime("%Y-%m-%d %H:%M")

    params = {
        "exchange": exchange,
        "symboltoken": token,
        "interval": "FIVE_MINUTE",
        "fromdate": from_dt,
        "todate": to_dt,
    }

    last_err = None
    for attempt in range(max_attempts):
        try:
            resp = obj.getCandleData(params)
            if isinstance(resp, dict) and resp.get("status") and isinstance(resp.get("data"), list) and len(resp["data"]) > 0:
                raw = pd.DataFrame(
                    resp["data"],
                    columns=["timestamp", "open", "high", "low", "close", "volume"],
                )
                return _clean_5m_dataframe(raw, now_ist)
            last_err = f"Empty/error SmartAPI response: {resp}"
        except Exception as exc:
            last_err = str(exc)

        if attempt < max_attempts - 1:
            sleep_s = 5.0 * (2 ** attempt) if _is_rate_limit_err(str(last_err)) else 2.5 * (attempt + 1)
            print(f"[{exchange}:{token}] SmartAPI retry {attempt + 1}/{max_attempts - 1} in {sleep_s:.1f}s -> {last_err}")
            time.sleep(sleep_s)

    raise RuntimeError(f"SmartAPI fetch failed for {exchange}:{token} -> {last_err}")


def fetch_5m_candles_yfinance(yf_ticker: str, now_ist: datetime) -> pd.DataFrame:
    hist = yf.Ticker(yf_ticker).history(period="15d", interval="5m", auto_adjust=False)
    if hist is None or hist.empty:
        raise RuntimeError(f"yfinance returned empty data for {yf_ticker}")

    hist = hist.reset_index()
    if isinstance(hist.columns, pd.MultiIndex):
        hist.columns = [c[0] if isinstance(c, tuple) else c for c in hist.columns]

    ts_col = hist.columns[0]
    hist = hist.rename(columns={ts_col: "timestamp"})
    hist.columns = [str(c).lower() for c in hist.columns]

    needed = ["timestamp", "open", "high", "low", "close"]
    if not all(col in hist.columns for col in needed):
        raise RuntimeError(f"yfinance missing OHLC columns for {yf_ticker}: {list(hist.columns)}")

    cols = needed + (["volume"] if "volume" in hist.columns else [])
    return _clean_5m_dataframe(hist[cols], now_ist)


def fetch_5m_with_fallback(
    smart_api: SmartConnect | None,
    cfg: dict,
    now_ist: datetime,
) -> tuple[pd.DataFrame, str]:
    if smart_api is not None:
        try:
            df = fetch_5m_candles_smartapi(smart_api, cfg["exchange"], cfg["token"], now_ist)
            if len(df) >= 50:
                return df, "SmartAPI"
            raise RuntimeError(f"Insufficient SmartAPI rows ({len(df)})")
        except Exception as exc:
            print(f"[{cfg['name']}] SmartAPI failed -> {exc}")
            if not USE_YF_FALLBACK:
                raise

    if USE_YF_FALLBACK:
        print(f"[{cfg['name']}] Switching to yfinance fallback ({cfg['yf_ticker']})...")
        df = fetch_5m_candles_yfinance(cfg["yf_ticker"], now_ist)
        return df, "yfinance Fallback"

    raise RuntimeError(f"No data source available for {cfg['name']}")


def send_telegram(text: str) -> None:
    bot_token = os.environ["TELEGRAM_BOT_TOKEN"].strip()
    chat_id = os.environ["TELEGRAM_CHAT_ID"].strip()
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "disable_web_page_preview": True,
    }
    last_err = None
    for attempt in range(3):
        try:
            r = requests.post(url, json=payload, timeout=15)
            if r.ok:
                return
            last_err = f"Telegram send failed ({r.status_code}): {r.text}"
        except Exception as exc:
            last_err = str(exc)
        if attempt < 2:
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(last_err)


# ============================================================================
# 3. HTF RESAMPLING & NON-REPAINTING S&D ENGINE (75m & 30m)
# ============================================================================
def build_htf_zones_series(df_5m: pd.DataFrame, tf_min: int, d_mult: float, body_min: float, base_cap: float, bos_len: int):
    dates = df_5m["timestamp"].dt.date
    mins_since_open = (df_5m["timestamp"].dt.hour * 60 + df_5m["timestamp"].dt.minute) - 555
    bucket_id = mins_since_open // tf_min

    grp_key = pd.Series(list(zip(dates, bucket_id)), index=df_5m.index)
    htf = df_5m.groupby(grp_key, sort=False).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )

    h = htf["high"].to_numpy()
    l = htf["low"].to_numpy()
    o = htf["open"].to_numpy()
    c = htf["close"].to_numpy()
    n = len(htf)

    r = h - l
    avg_r = pd.Series(r).rolling(14, min_periods=14).mean().to_numpy()
    sw_hi = pd.Series(h).rolling(bos_len, min_periods=bos_len).max().to_numpy()
    sw_lo = pd.Series(l).rolling(bos_len, min_periods=bos_len).min().to_numpy()

    v_sup = np.zeros(n, dtype=int)
    s_top = np.full(n, np.nan)
    s_bot = np.full(n, np.nan)
    v_dem = np.zeros(n, dtype=int)
    d_top = np.full(n, np.nan)
    d_bot = np.full(n, np.nan)

    for k in range(2, n):
        safe_avg_r = r[k] if np.isnan(avg_r[k]) else avg_r[k]
        body = abs(c[k] - o[k])
        b_rat = body / r[k] if r[k] > 0 else 0.0
        c_pos = (c[k] - l[k]) / r[k] if r[k] > 0 else 0.5

        base_tight = r[k - 1] <= safe_avg_r * base_cap
        base_dem = base_tight and ((c[k - 1] <= o[k - 1]) or (r[k - 1] <= safe_avg_r * 1.0))
        base_sup = base_tight and ((c[k - 1] >= o[k - 1]) or (r[k - 1] <= safe_avg_r * 1.0))

        prev_sw_hi = sw_hi[k - 1]
        prev_sw_lo = sw_lo[k - 1]
        cur_sw_lo = sw_lo[k]
        cur_sw_hi = sw_hi[k]

        dem_struct = (
            (not np.isnan(prev_sw_hi) and c[k] > prev_sw_hi)
            or (
                not np.isnan(cur_sw_lo)
                and min(l[k - 1], l[k]) <= cur_sw_lo
                and c[k] > max(h[k - 1], h[k - 2])
            )
        )
        sup_struct = (
            (not np.isnan(prev_sw_lo) and c[k] < prev_sw_lo)
            or (
                not np.isnan(cur_sw_hi)
                and max(h[k - 1], h[k]) >= cur_sw_hi
                and c[k] < min(l[k - 1], l[k - 2])
            )
        )

        disp_up = (
            base_dem
            and dem_struct
            and c[k] > o[k]
            and b_rat >= body_min
            and c_pos >= 0.72
            and r[k] >= safe_avg_r * d_mult
            and c[k] > h[k - 1]
        )
        disp_dn = (
            base_sup
            and sup_struct
            and c[k] < o[k]
            and b_rat >= body_min
            and c_pos <= 0.28
            and r[k] >= safe_avg_r * d_mult
            and c[k] < l[k - 1]
        )

        dt = h[k - 1] if r[k - 1] <= safe_avg_r * 1.05 else max(o[k - 1], c[k - 1])
        db = min(l[k - 1], l[k])
        sb = l[k - 1] if r[k - 1] <= safe_avg_r * 1.05 else min(o[k - 1], c[k - 1])
        st = max(h[k - 1], h[k])
        max_h = safe_avg_r * (base_cap * 1.15)

        if disp_up and dt > db and (dt - db) <= max_h:
            v_dem[k] = 1
            d_top[k] = dt
            d_bot[k] = db
        if disp_dn and st > sb and (st - sb) <= max_h:
            v_sup[k] = 1
            s_top[k] = st
            s_bot[k] = sb

    key_to_idx = {key: idx for idx, key in enumerate(htf.index)}
    n5 = len(df_5m)
    events = [None] * n5
    prev_key = None
    for i in range(n5):
        cur_key = grp_key.iat[i]
        if prev_key is not None and cur_key != prev_key:
            prev_htf_i = key_to_idx[prev_key]
            events[i] = (
                int(v_sup[prev_htf_i]),
                float(s_top[prev_htf_i]) if not np.isnan(s_top[prev_htf_i]) else None,
                float(s_bot[prev_htf_i]) if not np.isnan(s_bot[prev_htf_i]) else None,
                int(v_dem[prev_htf_i]),
                float(d_top[prev_htf_i]) if not np.isnan(d_top[prev_htf_i]) else None,
                float(d_bot[prev_htf_i]) if not np.isnan(d_bot[prev_htf_i]) else None,
            )
        prev_key = cur_key
    return events


# ============================================================================
# 4. CORE PPA v4.9.1 [RANGE GUARD] BAR-BY-BAR ENGINE
# ============================================================================
def _nearest_above(px, min_gap, levels):
    best = None
    for lv in levels:
        if lv is not None and not math.isnan(lv) and lv > px + min_gap:
            best = lv if best is None else min(best, lv)
    return best


def _nearest_below(px, min_gap, levels):
    best = None
    for lv in levels:
        if lv is not None and not math.isnan(lv) and lv < px - min_gap:
            best = lv if best is None else max(best, lv)
    return best


def evaluate_ppa_v491(df: pd.DataFrame, cfg: dict, feed_src: str = "SmartAPI") -> dict:
    n = len(df)
    if n < 50:
        raise RuntimeError(f"Insufficient candles ({n}) for {cfg['name']}")

    eff_buffer = cfg["buffer"]
    mintick = cfg["mintick"]
    abs_break_floor = cfg["abs_break_floor"]
    abs_sweep_floor = cfg["abs_sweep_floor"]
    abs_tunnel_floor = cfg["abs_tunnel_floor"]
    abs_day_floor = cfg["abs_day_floor"]
    min_stop_floor = cfg["min_stop_floor"]

    maj_events = build_htf_zones_series(df, MAJOR_TF_MIN, MAJ_DISP, 0.60, MAJ_BASE_CAP, MAJ_BOS_LEN)
    m30_events = build_htf_zones_series(df, MINOR_TF_MIN, M30_DISP, 0.58, M30_BASE_CAP, M30_BOS_LEN)

    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    ts = df["timestamp"].tolist()
    close_ts = df["close_time"].tolist()

    bar_rng = h - l
    avg_bar10 = pd.Series(bar_rng).rolling(10, min_periods=10).mean().to_numpy()
    avg_bar20 = pd.Series(bar_rng).rolling(20, min_periods=20).mean().to_numpy()
    sum_rng6 = pd.Series(bar_rng).rolling(6, min_periods=6).sum().to_numpy()
    hi_ext = pd.Series(h).rolling(EXT_LOOKBK, min_periods=EXT_LOOKBK).max().to_numpy()
    lo_ext = pd.Series(l).rolling(EXT_LOOKBK, min_periods=EXT_LOOKBK).min().to_numpy()

    maj_sup, maj_dem, sup_30, dem_30 = [], [], [], []
    maj_dem_armed = maj_sup_armed = dem30_armed = sup30_armed = True

    day_high = day_low = None
    pdh = pdl = pdc = pdh2 = pdl2 = None
    orh = orl = ibh = ibl = None
    or_locked = ib_locked = broke_orh = broke_orl = False
    day_start_ts = None
    day_start_bar = 0
    adr_arr = []

    pdl_arm = pdc_bull_arm = orl_arm = ibl_arm = True
    pdh_arm = pdc_bear_arm = orh_arm = ibh_arm = True

    day_sh = day_sl = last_sh = prev_sh = last_sl = prev_sl = None
    last_sh_idx = prev_sh_idx = last_sl_idx = prev_sl_idx = None
    sh_broken = sl_broken = False
    struct_dir = 0
    active_stop = None
    locked_stop = None
    locked_tgt = None
    locked_dir = 0
    last_candle = "NONE"

    last_sig_bar = -100
    zone_break_dir = 0
    zone_next_stop = None
    zone_break_bar = None
    zone_stop_reached = False
    zone_stop_open_sky = False

    prev_date = None
    final_state = {}

    for i in range(n):
        cur_date = ts[i].date()
        is_new_day = prev_date is None or cur_date != prev_date
        cur_mins = ts[i].hour * 60 + ts[i].minute
        past_cutoff = cur_mins >= (CUTOFF_HR * 60 + CUTOFF_MIN)

        # --- Create new HTF zones ---
        if maj_events[i] is not None:
            m_ns, m_st, m_sb, m_nd, m_dt, m_db = maj_events[i]
            if m_ns == 1 and m_st is not None and m_sb is not None:
                mid = (m_st + m_sb) * 0.5
                if not any(z["bot"] <= mid <= z["top"] for z in maj_sup):
                    maj_sup.append({"top": m_st, "bot": m_sb, "cnt": 0, "was_in": False, "last_b": -100})
                    maj_sup_armed = True
                    if len(maj_sup) > MAX_MAJ_Z:
                        maj_sup.pop(0)
            if m_nd == 1 and m_dt is not None and m_db is not None:
                mid = (m_dt + m_db) * 0.5
                if not any(z["bot"] <= mid <= z["top"] for z in maj_dem):
                    maj_dem.append({"top": m_dt, "bot": m_db, "cnt": 0, "was_in": False, "last_b": -100})
                    maj_dem_armed = True
                    if len(maj_dem) > MAX_MAJ_Z:
                        maj_dem.pop(0)

        if m30_events[i] is not None:
            s_ns, s_st, s_sb, s_nd, s_dt, s_db = m30_events[i]
            if s_ns == 1 and s_st is not None and s_sb is not None:
                mid = (s_st + s_sb) * 0.5
                dup = any(z["bot"] <= mid <= z["top"] for z in sup_30) or any(
                    z["bot"] <= mid <= z["top"] for z in maj_sup
                )
                if not dup:
                    sup_30.append({"top": s_st, "bot": s_sb, "cnt": 0, "was_in": False, "last_b": -100})
                    sup30_armed = True
                    if len(sup_30) > MAX_30_Z:
                        sup_30.pop(0)
            if s_nd == 1 and s_dt is not None and s_db is not None:
                mid = (s_dt + s_db) * 0.5
                dup = any(z["bot"] <= mid <= z["top"] for z in dem_30) or any(
                    z["bot"] <= mid <= z["top"] for z in maj_dem
                )
                if not dup:
                    dem_30.append({"top": s_dt, "bot": s_db, "cnt": 0, "was_in": False, "last_b": -100})
                    dem30_armed = True
                    if len(dem_30) > MAX_30_Z:
                        dem_30.pop(0)

        # --- Manage active zones ---
        in_maj_sup = in_maj_dem = in_30_sup = in_30_dem = False
        near_maj_sup = near_maj_dem = near_30_sup = near_30_dem = None
        maj_sup_touch = maj_dem_touch = sup30_touch = dem30_touch = 0
        broke_sup_bar = broke_dem_bar = False

        def manage_zones(zlist, is_supply):
            nonlocal broke_sup_bar, broke_dem_bar
            in_z = False
            near_wall = None
            hit_touches = 0
            for idx in range(len(zlist) - 1, -1, -1):
                z = zlist[idx]
                hit = (h[i] >= z["bot"] and l[i] <= z["top"])
                if hit and not z["was_in"] and (i - z["last_b"]) >= 4:
                    z["cnt"] += 1
                    z["was_in"] = True
                    z["last_b"] = i
                elif hit:
                    z["last_b"] = i
                elif not hit and z["was_in"]:
                    z["was_in"] = False

                broken = (c[i] > z["top"]) if is_supply else (c[i] < z["bot"])
                if broken:
                    if is_supply:
                        broke_sup_bar = True
                    else:
                        broke_dem_bar = True

                if broken or z["cnt"] > MAX_TOUCHES:
                    zlist.pop(idx)
                else:
                    if hit:
                        in_z = True
                        hit_touches = max(hit_touches, z["cnt"])
                    if is_supply:
                        if z["bot"] > c[i] and (near_wall is None or z["bot"] < near_wall):
                            near_wall = z["bot"]
                    else:
                        if z["top"] < c[i] and (near_wall is None or z["top"] > near_wall):
                            near_wall = z["top"]
            return in_z, near_wall, hit_touches

        in_maj_sup, near_maj_sup, maj_sup_touch = manage_zones(maj_sup, True)
        in_maj_dem, near_maj_dem, maj_dem_touch = manage_zones(maj_dem, False)
        in_30_sup, near_30_sup, sup30_touch = manage_zones(sup_30, True)
        in_30_dem, near_30_dem, dem30_touch = manage_zones(dem_30, False)

        in_any_dem = in_maj_dem or in_30_dem
        in_any_sup = in_maj_sup or in_30_sup

        # --- Session memory & ADR ---
        if is_new_day:
            if day_high is not None and day_low is not None:
                pdh2, pdl2 = pdh, pdl
                pdh, pdl, pdc = day_high, day_low, c[i - 1]
                prev_span = day_high - day_low
                if prev_span > 0:
                    adr_arr.append(prev_span)
                    if len(adr_arr) > 5:
                        adr_arr.pop(0)

            day_high, day_low = h[i], l[i]
            orh, orl = h[i], l[i]
            ibh, ibl = h[i], l[i]
            or_locked = ib_locked = broke_orh = broke_orl = False
            maj_dem_armed = maj_sup_armed = dem30_armed = sup30_armed = True
            pdl_arm = pdc_bull_arm = orl_arm = ibl_arm = True
            pdh_arm = pdc_bear_arm = orh_arm = ibh_arm = True
            day_start_ts = ts[i]
            day_start_bar = i

            day_sh = day_sl = last_sh = prev_sh = last_sl = prev_sl = None
            last_sh_idx = prev_sh_idx = last_sl_idx = prev_sl_idx = None
            sh_broken = sl_broken = False
            struct_dir = 0
            active_stop = None
            locked_stop = None
            locked_tgt = None
            locked_dir = 0
            last_candle = "NONE"

            zone_break_dir = 0
            zone_next_stop = None
            zone_break_bar = None
            zone_stop_reached = False
            zone_stop_open_sky = False
        else:
            day_high = max(day_high, h[i])
            day_low = min(day_low, l[i])
            elapsed_min = (ts[i] - day_start_ts).total_seconds() / 60.0
            if elapsed_min < OR_MINUTES:
                orh = max(orh, h[i])
                orl = min(orl, l[i])
            else:
                or_locked = True
            if elapsed_min < IB_MINUTES:
                ibh = max(ibh, h[i])
                ibl = min(ibl, l[i])
            else:
                ib_locked = True

        # v4.9.1 Range Guard: require meaningful OR break (>= abs_break_floor * 0.5) for two-way flag
        if or_locked:
            if c[i] > orh + abs_break_floor * 0.5 or h[i] >= orh + abs_break_floor:
                broke_orh = True
            if c[i] < orl - abs_break_floor * 0.5 or l[i] <= orl - abs_break_floor:
                broke_orl = True

        inside_or = or_locked and c[i] < orh and c[i] > orl
        inside_ib = ib_locked and c[i] < ibh and c[i] > ibl
        is_whipsaw = broke_orh and broke_orl and inside_or
        or_span = (orh - orl) if (or_locked and orh is not None and orl is not None) else 0.0
        or_pos = (c[i] - orl) / or_span if or_span > 0 else 0.5
        day_span = day_high - day_low
        adr5 = (sum(adr_arr) / len(adr_arr)) if len(adr_arr) > 0 else None
        adr_used_pct = ((day_span / adr5) * 100.0) if (adr5 is not None and adr5 > 0) else None
        fuel_spent = adr_used_pct is not None and adr_used_pct >= FUEL_WARN
        fuel_hard_cap = adr_used_pct is not None and adr_used_pct >= TREND_FUEL

        # --- Candle anatomy & bar stats ---
        br = bar_rng[i]
        ab10 = avg_bar10[i]
        ab20 = avg_bar20[i]
        safe_ab10 = br if np.isnan(ab10) else ab10
        safe_ab20 = br if np.isnan(ab20) else ab20
        stable_bar = min(safe_ab10, safe_ab20)

        body_sz = abs(c[i] - o[i])
        body_rat = body_sz / br if br > 0 else 0.0
        close_pos = (c[i] - l[i]) / br if br > 0 else 0.5
        up_wick = h[i] - max(o[i], c[i])
        dn_wick = min(o[i], c[i]) - l[i]
        prev_rng = bar_rng[i - 1] if i >= 1 else 0.0
        prev_body = abs(c[i - 1] - o[i - 1]) if i >= 1 else 0.0

        is_bull = c[i] > o[i]
        is_bear = c[i] < o[i]
        is_strong_bull = is_bull and body_rat >= 0.55 and close_pos >= 0.70 and br >= safe_ab10 * 0.85
        is_strong_bear = is_bear and body_rat >= 0.55 and close_pos <= 0.30 and br >= safe_ab10 * 0.85
        is_giant_bar = (not np.isnan(ab10)) and br > ab10 * GIANT_MULT
        zone_tol = max(stable_bar * 0.40, mintick * 5.0)

        # Re-arm one-shot zones
        if not in_maj_dem and (near_maj_dem is None or c[i] > near_maj_dem + stable_bar * 1.5):
            maj_dem_armed = True
        if not in_maj_sup and (near_maj_sup is None or c[i] < near_maj_sup - stable_bar * 1.5):
            maj_sup_armed = True
        if not in_30_dem and (near_30_dem is None or c[i] > near_30_dem + stable_bar * 1.2):
            dem30_armed = True
        if not in_30_sup and (near_30_sup is None or c[i] < near_30_sup - stable_bar * 1.2):
            sup30_armed = True

        # Re-arm one-shot sweeps using v4.9.1 abs_sweep_floor
        clear_dist = max(stable_bar * SWEEP_CLEAR, abs_sweep_floor)
        if not pdl_arm and pdl is not None and c[i] > pdl + clear_dist:
            pdl_arm = True
        if not pdc_bull_arm and pdc is not None and c[i] > pdc + clear_dist:
            pdc_bull_arm = True
        if not orl_arm and or_locked and orl is not None and c[i] > orl + clear_dist:
            orl_arm = True
        if not ibl_arm and SHOW_IB and ib_locked and ibl is not None and c[i] > ibl + clear_dist:
            ibl_arm = True

        if not pdh_arm and pdh is not None and c[i] < pdh - clear_dist:
            pdh_arm = True
        if not pdc_bear_arm and pdc is not None and c[i] < pdc - clear_dist:
            pdc_bear_arm = True
        if not orh_arm and or_locked and orh is not None and c[i] < orh - clear_dist:
            orh_arm = True
        if not ibh_arm and SHOW_IB and ib_locked and ibh is not None and c[i] < ibh - clear_dist:
            ibh_arm = True

        path_eff = (
            abs(c[i] - c[i - 6]) / sum_rng6[i]
            if (i >= 6 and not np.isnan(sum_rng6[i]) and sum_rng6[i] > 0)
            else 0.5
        )

        # --- v4.9.1 Dead-Range Guard ---
        tunnel_win = min(BOX_LEN, i - day_start_bar + 1)
        tunnel_span = (
            float(np.max(h[i - tunnel_win + 1 : i + 1])) - float(np.min(l[i - tunnel_win + 1 : i + 1]))
            if tunnel_win >= 2
            else day_span
        )
        tunnel_floor = max(abs_tunnel_floor, adr5 * 0.28) if adr5 is not None else abs_tunnel_floor
        day_floor = max(abs_day_floor, adr5 * 0.42) if adr5 is not None else abs_day_floor
        is_dead_range = ib_locked and (
            (tunnel_span < abs_tunnel_floor and day_span < day_floor)
            or (tunnel_span < tunnel_floor and day_span < abs_day_floor and path_eff < CHOP_EFF)
        )

        # --- Candlestick patterns ---
        pat_bull_pin = pat_bear_pin = pat_bull_eng = pat_bear_eng = False
        pat_mstar = pat_estar = pat_twz_bot = pat_twz_top = pat_bull_ib = pat_bear_ib = False
        if i >= 2 and not np.isnan(hi_ext[i]) and not np.isnan(lo_ext[i]) and not np.isnan(hi_ext[i - 1]):
            is_local_top_star = h[i - 1] >= hi_ext[i - 1]
            is_local_bot_star = l[i - 1] <= lo_ext[i - 1]
            is_local_top_bar = max(h[i], h[i - 1]) >= hi_ext[i]
            is_local_bot_bar = min(l[i], l[i - 1]) <= lo_ext[i]

            pat_bull_pin = (
                or_locked and is_local_bot_bar and dn_wick >= body_sz * 2.0
                and dn_wick >= br * 0.55 and up_wick <= br * 0.22
                and close_pos >= 0.65 and br >= stable_bar * 0.80
            )
            pat_bear_pin = (
                or_locked and is_local_top_bar and up_wick >= body_sz * 2.0
                and up_wick >= br * 0.55 and dn_wick <= br * 0.22
                and close_pos <= 0.35 and br >= stable_bar * 0.80
            )
            pat_bull_eng = (
                or_locked and is_local_bot_bar and is_bull and c[i - 1] < o[i - 1]
                and c[i] >= o[i - 1] and o[i] <= c[i - 1]
                and body_sz > prev_body * 1.10 and body_rat >= 0.55 and br >= stable_bar * 0.80
            )
            pat_bear_eng = (
                or_locked and is_local_top_bar and is_bear and c[i - 1] > o[i - 1]
                and c[i] <= o[i - 1] and o[i] >= c[i - 1]
                and body_sz > prev_body * 1.10 and body_rat >= 0.55 and br >= stable_bar * 0.80
            )
            mid_small = prev_rng > 0 and prev_body <= prev_rng * 0.40
            pat_mstar = (
                or_locked and is_local_bot_star and c[i - 2] < o[i - 2]
                and abs(c[i - 2] - o[i - 2]) >= (h[i - 2] - l[i - 2]) * 0.50
                and mid_small and is_bull and c[i] > (o[i - 2] + c[i - 2]) * 0.5 and body_rat >= 0.50
            )
            pat_estar = (
                or_locked and is_local_top_star and c[i - 2] > o[i - 2]
                and abs(c[i - 2] - o[i - 2]) >= (h[i - 2] - l[i - 2]) * 0.50
                and mid_small and is_bear and c[i] < (o[i - 2] + c[i - 2]) * 0.5 and body_rat >= 0.50
            )
            twz_tol = stable_bar * 0.14
            pat_twz_bot = (
                or_locked and is_local_bot_bar and c[i - 1] < o[i - 1] and is_bull
                and abs(l[i] - l[i - 1]) <= twz_tol and close_pos >= 0.68
                and br >= stable_bar * 0.90 and prev_rng >= stable_bar * 0.85
            )
            pat_twz_top = (
                or_locked and is_local_top_bar and c[i - 1] > o[i - 1] and is_bear
                and abs(h[i] - h[i - 1]) <= twz_tol and close_pos <= 0.32
                and br >= stable_bar * 0.90 and prev_rng >= stable_bar * 0.85
            )
            was_inside = h[i - 1] <= h[i - 2] and l[i - 1] >= l[i - 2]
            pat_bull_ib = or_locked and was_inside and c[i] > h[i - 2] and is_bull and body_rat >= 0.50 and br >= stable_bar * 0.80
            pat_bear_ib = or_locked and was_inside and c[i] < l[i - 2] and is_bear and body_rat >= 0.50 and br >= stable_bar * 0.80

        has_bull_rev_c = pat_mstar or pat_bull_eng or pat_bull_pin or pat_twz_bot
        has_bear_rev_c = pat_estar or pat_bear_eng or pat_bear_pin or pat_twz_top
        bull_c_txt = (
            "M-STAR" if pat_mstar else "ENG" if pat_bull_eng else "PIN" if pat_bull_pin
            else "TWZ" if pat_twz_bot else "IB" if pat_bull_ib else ""
        )
        bear_c_txt = (
            "E-STAR" if pat_estar else "ENG" if pat_bear_eng else "PIN" if pat_bear_pin
            else "TWZ" if pat_twz_top else "IB" if pat_bear_ib else ""
        )

        # --- Swing pivots (L=3, R=2) ---
        ph = pl = None
        if i >= SWING_L + SWING_R:
            p = i - SWING_R
            left_h = h[p - SWING_L : p]
            right_h = h[p + 1 : p + SWING_R + 1]
            if np.all(h[p] >= left_h) and np.all(h[p] > right_h):
                ph = float(h[p])

            left_l = l[p - SWING_L : p]
            right_l = l[p + 1 : p + SWING_R + 1]
            if np.all(l[p] <= left_l) and np.all(l[p] < right_l):
                pl = float(l[p])

        if ph is not None:
            prev_sh, prev_sh_idx = last_sh, last_sh_idx
            last_sh, last_sh_idx = ph, i - SWING_R
            day_sh = ph
            sh_broken = False
            if struct_dir == -1 and locked_dir == 0:
                active_stop = ph

        if pl is not None:
            prev_sl, prev_sl_idx = last_sl, last_sl_idx
            last_sl, last_sl_idx = pl, i - SWING_R
            day_sl = pl
            sl_broken = False
            if struct_dir == 1 and locked_dir == 0:
                active_stop = pl

        today_hl = prev_sl_idx is not None and last_sl_idx is not None and prev_sl_idx >= day_start_bar and last_sl > prev_sl
        today_lh = prev_sh_idx is not None and last_sh_idx is not None and prev_sh_idx >= day_start_bar and last_sh < prev_sh
        is_grind_up = or_locked and not is_whipsaw and not is_dead_range and c[i] > orh and today_hl and c[i] > last_sl
        is_grind_dn = or_locked and not is_whipsaw and not is_dead_range and c[i] < orl and today_lh and c[i] < last_sh
        is_grind = is_grind_up or is_grind_dn

        if is_grind_up:
            struct_dir = 1
            if locked_dir == 0 and (active_stop is None or last_sl > active_stop):
                active_stop = last_sl
        elif is_grind_dn:
            struct_dir = -1
            if locked_dir == 0 and (active_stop is None or last_sh < active_stop):
                active_stop = last_sh

        pos_in_day = (c[i] - day_low) / day_span if day_span > 0 else 0.5
        is_chop = (not is_grind) and (
            inside_or
            or is_dead_range
            or (inside_ib and path_eff < CHOP_EFF)
            or (path_eff < CHOP_EFF * 0.75 and 0.30 < pos_in_day < 0.70)
        )

        def x_up(lv):
            return i >= 1 and lv is not None and c[i - 1] <= lv and c[i] > lv

        def x_dn(lv):
            return i >= 1 and lv is not None and c[i - 1] >= lv and c[i] < lv

        bull_bos = bear_bos = False
        if or_locked and day_sh is not None and not sh_broken and c[i] > day_sh:
            bull_bos = True
            sh_broken = True
            struct_dir = 1
            if locked_dir == 0:
                active_stop = day_sl if day_sl is not None else orl

        if or_locked and day_sl is not None and not sl_broken and c[i] < day_sl:
            bear_bos = True
            sl_broken = True
            struct_dir = -1
            if locked_dir == 0:
                active_stop = day_sh if day_sh is not None else orh

        if or_locked and (x_up(orh) or (SHOW_IB and ib_locked and x_up(ibh))) and is_bull and struct_dir <= 0:
            bull_bos = True
            struct_dir = 1
            if locked_dir == 0:
                active_stop = day_sl if (day_sl is not None and day_sl >= day_low) else orl

        if or_locked and (x_dn(orl) or (SHOW_IB and ib_locked and x_dn(ibl))) and is_bear and struct_dir >= 0:
            bear_bos = True
            struct_dir = -1
            if locked_dir == 0:
                active_stop = day_sh if (day_sh is not None and day_sh <= day_high) else orh

        strong_trend_up = is_grind_up or (or_locked and not is_chop and not is_whipsaw and c[i] > orh and struct_dir == 1)
        strong_trend_dn = is_grind_dn or (or_locked and not is_chop and not is_whipsaw and c[i] < orl and struct_dir == -1)
        mid_or_chop = inside_or and ib_locked and 0.30 < or_pos < 0.70

        # --- External walls (computed before signal gating so v4.9.1 minRR gates accurately) ---
        min_space_gap = max(eff_buffer + 10.0, safe_ab10)
        next_res = _nearest_above(
            c[i], min_space_gap,
            [near_maj_sup, near_30_sup, pdh, pdc, orh, ibh if (SHOW_IB and ib_locked) else None, pdh2],
        )
        next_sup = _nearest_below(
            c[i], min_space_gap,
            [near_maj_dem, near_30_dem, pdl, pdc, orl, ibl if (SHOW_IB and ib_locked) else None, pdl2],
        )

        # --- Dual shelves (6-bar flag / 12-bar box) ---
        flag_h = float(np.max(h[i - FLAG_LEN : i])) if i >= FLAG_LEN else np.nan
        flag_l = float(np.min(l[i - FLAG_LEN : i])) if i >= FLAG_LEN else np.nan
        is_tight_flg = (not np.isnan(ab10)) and (not np.isnan(flag_h)) and (flag_h - flag_l) <= ab10 * 2.5

        box_h = float(np.max(h[i - BOX_LEN : i])) if i >= BOX_LEN else np.nan
        box_l = float(np.min(l[i - BOX_LEN : i])) if i >= BOX_LEN else np.nan
        is_flat_box = (not np.isnan(ab10)) and (not np.isnan(box_h)) and (box_h - box_l) <= ab10 * 3.4

        # --- Signal primitives ---
        def swept_low(lv):
            if lv is None or i < 1:
                return False
            one_b = l[i] < lv and c[i] > lv and c[i] > o[i] and ((c[i] - l[i]) / max(br, mintick)) >= 0.55
            two_b = l[i - 1] < lv and c[i - 1] <= lv and c[i] > lv and c[i] > o[i] and body_rat >= 0.45
            return one_b or two_b

        def swept_high(lv):
            if lv is None or i < 1:
                return False
            one_b = h[i] > lv and c[i] < lv and c[i] < o[i] and ((h[i] - c[i]) / max(br, mintick)) >= 0.55
            two_b = h[i - 1] > lv and c[i - 1] >= lv and c[i] < lv and c[i] < o[i] and body_rat >= 0.45
            return one_b or two_b

        def retest_bull(lv):
            if lv is None or i < 3:
                return False
            return (
                c[i - 2] > lv and c[i - 3] > lv
                and (l[i] <= lv + zone_tol or l[i - 1] <= lv + zone_tol)
                and l[i] >= lv - zone_tol * 1.5
                and c[i] > lv and c[i] > o[i] and close_pos >= 0.62
            )

        def retest_bear(lv):
            if lv is None or i < 3:
                return False
            return (
                c[i - 2] < lv and c[i - 3] < lv
                and (h[i] >= lv - zone_tol or h[i - 1] >= lv - zone_tol)
                and h[i] <= lv + zone_tol * 1.5
                and c[i] < lv and c[i] < o[i] and close_pos <= 0.38
            )

        bull_wf_lock = CT_GUARD and strong_trend_dn and fuel_spent
        bear_wf_lock = CT_GUARD and strong_trend_up and fuel_spent
        bull_z_ok = (has_bull_rev_c and i >= 1 and c[i] > h[i - 1]) if (CT_GUARD and strong_trend_dn) else (has_bull_rev_c or is_strong_bull)
        bear_z_ok = (has_bear_rev_c and i >= 1 and c[i] < l[i - 1]) if (CT_GUARD and strong_trend_up) else (has_bear_rev_c or is_strong_bear)

        raw_bull_maj_z = or_locked and not is_dead_range and in_maj_dem and maj_dem_armed and bull_z_ok and not bull_wf_lock and not is_giant_bar
        raw_bear_maj_z = or_locked and not is_dead_range and in_maj_sup and maj_sup_armed and bear_z_ok and not bear_wf_lock and not is_giant_bar
        raw_bull_30_z = or_locked and not is_dead_range and in_30_dem and dem30_armed and bull_z_ok and not bull_wf_lock and not is_giant_bar and not raw_bull_maj_z
        raw_bear_30_z = or_locked and not is_dead_range and in_30_sup and sup30_armed and bear_z_ok and not bear_wf_lock and not is_giant_bar and not raw_bear_maj_z
        raw_bull_zone = raw_bull_maj_z or raw_bull_30_z
        raw_bear_zone = raw_bear_maj_z or raw_bear_30_z

        sw_pdl = pdl_arm and swept_low(pdl)
        sw_pdc_b = pdc_bull_arm and swept_low(pdc)
        sw_orl = orl_arm and swept_low(orl)
        sw_ibl = SHOW_IB and ib_locked and ibl_arm and swept_low(ibl)

        sw_pdh = pdh_arm and swept_high(pdh)
        sw_pdc_s = pdc_bear_arm and swept_high(pdc)
        sw_orh = orh_arm and swept_high(orh)
        sw_ibh = SHOW_IB and ib_locked and ibh_arm and swept_high(ibh)

        bull_sw_ct = (not (CT_GUARD and strong_trend_dn)) or ((has_bull_rev_c or in_any_dem) and i >= 1 and c[i] > h[i - 1])
        bear_sw_ct = (not (CT_GUARD and strong_trend_up)) or ((has_bear_rev_c or in_any_sup) and i >= 1 and c[i] < l[i - 1])

        if is_chop or is_dead_range or is_whipsaw:
            sw_pdc_b = False
            sw_pdc_s = False

        raw_bull_sweep = or_locked and (sw_pdl or sw_pdc_b or sw_orl or sw_ibl) and bull_sw_ct
        raw_bear_sweep = or_locked and (sw_pdh or sw_pdc_s or sw_orh or sw_ibh) and bear_sw_ct

        ret_bull_lvls = [lbl for lbl, lv in (("PDH", pdh), ("PDL", pdl), ("PDC", pdc), ("ORH", orh)) if retest_bull(lv)]
        ret_bear_lvls = [lbl for lbl, lv in (("PDH", pdh), ("PDL", pdl), ("PDC", pdc), ("ORL", orl)) if retest_bear(lv)]

        raw_bull_retest = (
            or_locked and not is_chop and not is_dead_range and not is_whipsaw
            and not raw_bull_zone and not raw_bull_sweep and not is_giant_bar
            and len(ret_bull_lvls) > 0
        )
        raw_bear_retest = (
            or_locked and not is_chop and not is_dead_range and not is_whipsaw
            and not raw_bear_zone and not raw_bear_sweep and not is_giant_bar
            and len(ret_bear_lvls) > 0
        )

        bull_box_snap = is_flat_box and c[i] > box_h and is_strong_bull
        bear_box_snap = is_flat_box and c[i] < box_l and is_strong_bear
        bull_flg_snap = is_tight_flg and c[i] > flag_h and is_strong_bull
        bear_flg_snap = is_tight_flg and c[i] < flag_l and is_strong_bear

        bull_shelf_fuel = (not fuel_spent) or strong_trend_up
        bear_shelf_fuel = (not fuel_spent) or strong_trend_dn

        raw_bull_shelf = (
            or_locked and bull_shelf_fuel and not is_chop and not is_whipsaw and not is_dead_range and not mid_or_chop
            and (bull_box_snap or bull_flg_snap) and not is_giant_bar and not raw_bull_zone and not raw_bull_sweep
            and (orh is not None and c[i] >= orh + abs_break_floor * 0.5)
        )
        raw_bear_shelf = (
            or_locked and bear_shelf_fuel and not is_chop and not is_whipsaw and not is_dead_range and not mid_or_chop
            and (bear_box_snap or bear_flg_snap) and not is_giant_bar and not raw_bear_zone and not raw_bear_sweep
            and (orl is not None and c[i] <= orl - abs_break_floor * 0.5)
        )

        raw_bull_dir = (
            or_locked and not is_chop and not is_whipsaw and not is_dead_range and bull_shelf_fuel
            and (bull_bos or x_up(pdh)) and is_strong_bull and not is_giant_bar
            and not raw_bull_zone and not raw_bull_sweep and not raw_bull_retest and not raw_bull_shelf
        )
        raw_bear_dir = (
            or_locked and not is_chop and not is_whipsaw and not is_dead_range and bear_shelf_fuel
            and (bear_bos or x_dn(pdl)) and is_strong_bear and not is_giant_bar
            and not raw_bear_zone and not raw_bear_sweep and not raw_bear_retest and not raw_bear_shelf
        )

        # --- Candidate stop (with v4.9.1 min_stop_floor) & R:R gate ---
        raw_bull_stop = (
            (box_l if bull_box_snap else flag_l) if raw_bull_shelf
            else (min(l[i], l[i - 1]) if i >= 1 else l[i])
        )
        raw_bear_stop = (
            (box_h if bear_box_snap else flag_h) if raw_bear_shelf
            else (max(h[i], h[i - 1]) if i >= 1 else h[i])
        )
        cand_bull_stop = min(raw_bull_stop, c[i] - min_stop_floor)
        cand_bear_stop = max(raw_bear_stop, c[i] + min_stop_floor)

        cand_bull_tgt = (next_res - eff_buffer) if next_res is not None else None
        cand_bear_tgt = (next_sup + eff_buffer) if next_sup is not None else None

        cand_bull_risk = max(c[i] - cand_bull_stop, min_stop_floor)
        cand_bear_risk = max(cand_bear_stop - c[i], min_stop_floor)

        cand_bull_rr = ((cand_bull_tgt - c[i]) / cand_bull_risk) if cand_bull_tgt is not None else None
        cand_bear_rr = ((c[i] - cand_bear_tgt) / cand_bear_risk) if cand_bear_tgt is not None else None

        bull_rr_ok = True if ALERT_TIGHT_RR else (cand_bull_tgt is None or (cand_bull_rr is not None and cand_bull_rr >= MIN_RR))
        bear_rr_ok = True if ALERT_TIGHT_RR else (cand_bear_tgt is None or (cand_bear_rr is not None and cand_bear_rr >= MIN_RR))

        can_fire = (not past_cutoff) and (i - last_sig_bar) >= COOLDOWN

        sig_bull_sw_wait = can_fire and raw_bull_sweep and is_giant_bar and bull_rr_ok
        sig_bear_sw_wait = can_fire and raw_bear_sweep and is_giant_bar and bear_rr_ok
        sig_bull_maj_z = can_fire and raw_bull_maj_z and bull_rr_ok
        sig_bear_maj_z = can_fire and raw_bear_maj_z and bear_rr_ok
        sig_bull_30_z = can_fire and raw_bull_30_z and not sig_bull_maj_z and bull_rr_ok
        sig_bear_30_z = can_fire and raw_bear_30_z and not sig_bear_maj_z and bear_rr_ok
        sig_bull_zone = sig_bull_maj_z or sig_bull_30_z
        sig_bear_zone = sig_bear_maj_z or sig_bear_30_z
        sig_bull_sweep = can_fire and raw_bull_sweep and not is_giant_bar and not sig_bull_zone and bull_rr_ok
        sig_bear_sweep = can_fire and raw_bear_sweep and not is_giant_bar and not sig_bear_zone and bear_rr_ok
        sig_bull_retest = can_fire and raw_bull_retest and not sig_bull_zone and not sig_bull_sweep and bull_rr_ok
        sig_bear_retest = can_fire and raw_bear_retest and not sig_bear_zone and not sig_bear_sweep and bear_rr_ok
        sig_bull_shelf = can_fire and raw_bull_shelf and not sig_bull_zone and not sig_bull_sweep and not sig_bull_retest and bull_rr_ok
        sig_bear_shelf = can_fire and raw_bear_shelf and not sig_bear_zone and not sig_bear_sweep and not sig_bear_retest and bear_rr_ok
        sig_bull_dir = ALERT_DIR and can_fire and raw_bull_dir and not sig_bull_zone and not sig_bull_sweep and not sig_bull_retest and not sig_bull_shelf and bull_rr_ok
        sig_bear_dir = ALERT_DIR and can_fire and raw_bear_dir and not sig_bear_zone and not sig_bear_sweep and not sig_bear_retest and not sig_bear_shelf and bear_rr_ok

        # Lock stop & fixed target on fired signal (static v4.9.1 behavior)
        fired_bull = sig_bull_zone or sig_bull_sweep or sig_bull_retest or sig_bull_shelf or sig_bull_dir
        fired_bear = sig_bear_zone or sig_bear_sweep or sig_bear_retest or sig_bear_shelf or sig_bear_dir

        if fired_bull:
            struct_dir = 1
            locked_dir = 1
            locked_stop = cand_bull_stop
            locked_tgt = cand_bull_tgt
            active_stop = locked_stop
            last_sig_bar = i
        elif fired_bear:
            struct_dir = -1
            locked_dir = -1
            locked_stop = cand_bear_stop
            locked_tgt = cand_bear_tgt
            active_stop = locked_stop
            last_sig_bar = i

        # Disarm fired zones / swept levels
        if sig_bull_maj_z:
            maj_dem_armed = False
        if sig_bear_maj_z:
            maj_sup_armed = False
        if sig_bull_30_z:
            dem30_armed = False
        if sig_bear_30_z:
            sup30_armed = False

        if sig_bull_sweep or sig_bull_sw_wait:
            if sw_pdl: pdl_arm = False
            if sw_pdc_b: pdc_bull_arm = False
            if sw_orl: orl_arm = False
            if sw_ibl: ibl_arm = False
        if sig_bear_sweep or sig_bear_sw_wait:
            if sw_pdh: pdh_arm = False
            if sw_pdc_s: pdc_bear_arm = False
            if sw_orh: orh_arm = False
            if sw_ibh: ibh_arm = False

        # Strict major-edge candle tracker
        touch_pdl = pdl is not None and l[i] <= pdl + zone_tol and h[i] >= pdl - zone_tol
        touch_pdh = pdh is not None and h[i] >= pdh - zone_tol and l[i] <= pdh + zone_tol
        at_maj_bull_wall = in_maj_dem or in_30_dem or touch_pdl
        at_maj_bear_wall = in_maj_sup or in_30_sup or touch_pdh
        bull_c_ok = (not is_whipsaw) and (not bull_wf_lock) and (
            (not (CT_GUARD and strong_trend_dn)) or ((in_maj_dem or touch_pdl) and i >= 1 and c[i] > h[i - 1])
        )
        bear_c_ok = (not is_whipsaw) and (not bear_wf_lock) and (
            (not (CT_GUARD and strong_trend_up)) or ((in_maj_sup or touch_pdh) and i >= 1 and c[i] < l[i - 1])
        )
        if at_maj_bull_wall and bull_c_ok and bull_c_txt:
            last_candle = f"{bull_c_txt} ▲"
        if at_maj_bear_wall and bear_c_ok and bear_c_txt:
            last_candle = f"{bear_c_txt} ▼"

        # Broken-zone Next Stop tracker
        max_scan_pts = adr5 * MAX_STOP_ADR if (adr5 is not None and adr5 > 0) else None
        if broke_sup_bar:
            zone_break_dir = 1
            zone_break_bar = i
            zone_stop_reached = False
            cand_up = (next_res - eff_buffer) if next_res is not None else None
            within = (max_scan_pts is None) or (cand_up is not None and (cand_up - c[i]) <= max_scan_pts)
            zone_next_stop = cand_up if within else None
            zone_stop_open_sky = zone_next_stop is None
        if broke_dem_bar:
            zone_break_dir = -1
            zone_break_bar = i
            zone_stop_reached = False
            cand_dn = (next_sup + eff_buffer) if next_sup is not None else None
            within = (max_scan_pts is None) or (cand_dn is not None and (c[i] - cand_dn) <= max_scan_pts)
            zone_next_stop = cand_dn if within else None
            zone_stop_open_sky = zone_next_stop is None

        if zone_break_dir == 1 and zone_next_stop is not None and h[i] >= zone_next_stop:
            zone_stop_reached = True
        if zone_break_dir == -1 and zone_next_stop is not None and l[i] <= zone_next_stop:
            zone_stop_reached = True
        if zone_break_bar is not None and (i - zone_break_bar) > NEXT_STOP_BARS and zone_stop_reached:
            zone_break_dir = 0
            zone_next_stop = None

        # --- Final closed bar snapshot ---
        if i == n - 1:
            eff_stop = locked_stop if locked_stop is not None else active_stop
            eff_tgt = (
                locked_tgt if locked_dir != 0
                else (next_res - eff_buffer) if (struct_dir == 1 and next_res is not None)
                else (next_sup + eff_buffer) if (struct_dir == -1 and next_sup is not None)
                else None
            )
            risk_pts = abs(c[i] - eff_stop) if eff_stop is not None else None
            reward_pts = abs(eff_tgt - c[i]) if eff_tgt is not None else None
            rr_ratio = (reward_pts / risk_pts) if (risk_pts is not None and risk_pts > 0 and reward_pts is not None) else None

            regime_txt = (
                "OPENING RANGE" if not or_locked else
                "CUTOFF LOCK (13:30)" if past_cutoff else
                "DEAD RANGE (GUARD)" if is_dead_range else
                "WHIPSAW (2-WAY)" if is_whipsaw else
                "EXTREME ADR (TREND)" if fuel_hard_cap else
                "EXHAUSTED / FLAT" if (fuel_spent and is_chop) else
                "TREND UP (GRIND)" if is_grind_up else
                "TREND DN (GRIND)" if is_grind_dn else
                "ROTATION / CHOP" if is_chop else
                "TREND UP (HH/HL)" if struct_dir == 1 else
                "TREND DN (LH/LL)" if struct_dir == -1 else
                "BALANCED RANGE"
            )

            zone_txt = (
                f"IN {MAJOR_TF_MIN}M DEMAND" if in_maj_dem else
                f"IN {MAJOR_TF_MIN}M SUPPLY" if in_maj_sup else
                f"IN {MINOR_TF_MIN}M DEMAND" if in_30_dem else
                f"IN {MINOR_TF_MIN}M SUPPLY" if in_30_sup else
                f"NEAR {MAJOR_TF_MIN}M DEM" if (near_maj_dem is not None and (c[i] - near_maj_dem) <= zone_tol * 2.5) else
                f"NEAR {MAJOR_TF_MIN}M SUP" if (near_maj_sup is not None and (near_maj_sup - c[i]) <= zone_tol * 2.5) else
                f"NEAR {MINOR_TF_MIN}M DEM" if (near_30_dem is not None and (c[i] - near_30_dem) <= zone_tol * 2.0) else
                f"NEAR {MINOR_TF_MIN}M SUP" if (near_30_sup is not None and (near_30_sup - c[i]) <= zone_tol * 2.0) else
                "CLEAR AIR"
            )

            sig_code = "STATUS"
            sig_label = "STATUS CHECK"
            sig_dir = 0
            zone_touches = 0

            if sig_bull_maj_z:
                sig_code, sig_dir = "MAJ_ZONE", 1
                zone_touches = max(1, maj_dem_touch)
                sig_label = f"MAJ ZONE ▲ (75m DEM · T{zone_touches}" + (f" + {bull_c_txt})" if bull_c_txt else ")")
            elif sig_bear_maj_z:
                sig_code, sig_dir = "MAJ_ZONE", -1
                zone_touches = max(1, maj_sup_touch)
                sig_label = f"MAJ ZONE ▼ (75m SUP · T{zone_touches}" + (f" + {bear_c_txt})" if bear_c_txt else ")")
            elif sig_bull_30_z:
                sig_code, sig_dir = "ZONE", 1
                zone_touches = max(1, dem30_touch)
                sig_label = f"ZONE ▲ (30m DEM · T{zone_touches}" + (f" + {bull_c_txt})" if bull_c_txt else ")")
            elif sig_bear_30_z:
                sig_code, sig_dir = "ZONE", -1
                zone_touches = max(1, sup30_touch)
                sig_label = f"ZONE ▼ (30m SUP · T{zone_touches}" + (f" + {bear_c_txt})" if bear_c_txt else ")")
            elif sig_bull_sweep:
                sig_code, sig_dir = "SWEEP", 1
                lvls = [lbl for flag, lbl in ((sw_pdl, "PDL"), (sw_pdc_b, "PDC"), (sw_orl, "ORL"), (sw_ibl, "IBL")) if flag]
                sig_label = f"SWEEP ▲ ({'/'.join(lvls)})"
            elif sig_bear_sweep:
                sig_code, sig_dir = "SWEEP", -1
                lvls = [lbl for flag, lbl in ((sw_pdh, "PDH"), (sw_pdc_s, "PDC"), (sw_orh, "ORH"), (sw_ibh, "IBH")) if flag]
                sig_label = f"SWEEP ▼ ({'/'.join(lvls)})"
            elif sig_bull_sw_wait:
                sig_code, sig_dir = "SWEEP_WAIT", 1
                sig_label = "SWEEP ▲ (WAIT PAUSE — Giant Bar)"
            elif sig_bear_sw_wait:
                sig_code, sig_dir = "SWEEP_WAIT", -1
                sig_label = "SWEEP ▼ (WAIT PAUSE — Giant Bar)"
            elif sig_bull_retest:
                sig_code, sig_dir = "RETEST", 1
                sig_label = f"RETEST ▲ ({'/'.join(ret_bull_lvls)} Polarity Flip)"
            elif sig_bear_retest:
                sig_code, sig_dir = "RETEST", -1
                sig_label = f"RETEST ▼ ({'/'.join(ret_bear_lvls)} Polarity Flip)"
            elif sig_bull_shelf:
                sig_code, sig_dir = "SHELF", 1
                kind = "Box Snap" if bull_box_snap else "Tight Flag"
                sig_label = f"SHELF ▲ ({kind})"
            elif sig_bear_shelf:
                sig_code, sig_dir = "SHELF", -1
                kind = "Box Snap" if bear_box_snap else "Tight Flag"
                sig_label = f"SHELF ▼ ({kind})"
            elif ALERT_DIR and sig_bull_dir:
                sig_code, sig_dir = "DIR", 1
                sig_label = "DIR ▲ (Structure Expansion)"
            elif ALERT_DIR and sig_bear_dir:
                sig_code, sig_dir = "DIR", -1
                sig_label = "DIR ▼ (Structure Expansion)"
            elif ALERT_NEXT_STOP and not past_cutoff and or_locked and broke_sup_bar:
                sig_code, sig_dir = "NEXT_STOP", 1
                sig_label = "ZONE BREAK ↑ (NEXT STOP ACTIVE)"
            elif ALERT_NEXT_STOP and not past_cutoff and or_locked and broke_dem_bar:
                sig_code, sig_dir = "NEXT_STOP", -1
                sig_label = "ZONE BREAK ↓ (NEXT STOP ACTIVE)"

            next_stop_str = "—"
            if zone_break_dir != 0:
                if zone_stop_open_sky:
                    next_stop_str = "OPEN SKY (NO WALL)"
                elif zone_stop_reached:
                    next_stop_str = f"{zone_next_stop:.1f} (REACHED)"
                else:
                    ndist = abs(zone_next_stop - c[i])
                    arrow = "↑" if zone_break_dir == 1 else "↓"
                    next_stop_str = f"{arrow} {zone_next_stop:.1f} ({ndist:.0f} pts)"

            outside_or = (
                (sig_dir == 1 and orh is not None and c[i] > orh)
                or (sig_dir == -1 and orl is not None and c[i] < orl)
                or (sig_dir == 0 and ((struct_dir == 1 and orh is not None and c[i] > orh) or (struct_dir == -1 and orl is not None and c[i] < orl)))
            )
            edge_candle = bull_c_txt if sig_dir == 1 else bear_c_txt if sig_dir == -1 else ""

            final_state = {
                "name": cfg["name"],
                "feed_src": feed_src,
                "lot_size": cfg["lot_size"],
                "min_stop_floor": min_stop_floor,
                "ratchet_trig_inr": cfg.get("ratchet_trig_inr"),
                "ratchet_lock_inr": cfg.get("ratchet_lock_inr"),
                "close_time": close_ts[i],
                "spot_close": float(c[i]),
                "sig_code": sig_code,
                "sig_label": sig_label,
                "sig_dir": sig_dir,
                "struct_dir": struct_dir,
                "regime": regime_txt,
                "zone_txt": zone_txt,
                "adr_pct": adr_used_pct,
                "fuel_spent": fuel_spent,
                "fuel_hard_cap": fuel_hard_cap,
                "active_stop": eff_stop,
                "is_locked": locked_dir != 0,
                "risk_pts": risk_pts,
                "target_px": eff_tgt,
                "reward_pts": reward_pts,
                "rr_ratio": rr_ratio,
                "next_stop_str": next_stop_str,
                "is_whipsaw": is_whipsaw,
                "is_dead_range": is_dead_range,
                "is_chop": is_chop,
                "or_locked": or_locked,
                "past_cutoff": past_cutoff,
                "outside_or": outside_or,
                "strong_trend_up": strong_trend_up,
                "strong_trend_dn": strong_trend_dn,
                "zone_touches": zone_touches,
                "edge_candle": edge_candle,
                "last_candle": last_candle,
            }

        prev_date = cur_date

    return final_state


# ============================================================================
# 5. PURE-OHLC AUDIT GRADE ENGINE (A+ / A / B / C — RETEST-FIRST v4.9.1)
# ============================================================================
def compute_audit_grade(state: dict, peer_state: dict) -> dict:
    sig_code = state["sig_code"]
    sig_dir = state["sig_dir"]
    eff_dir = sig_dir if sig_dir != 0 else state["struct_dir"]
    rr = state["rr_ratio"]
    adr = state["adr_pct"]

    dual_signal = (
        sig_dir != 0
        and peer_state["sig_dir"] == sig_dir
        and peer_state["sig_code"] != "STATUS"
    )
    peer_trend_aligned = (
        eff_dir != 0
        and peer_state["struct_dir"] == eff_dir
        and not peer_state["is_chop"]
        and not peer_state["is_whipsaw"]
        and not peer_state.get("is_dead_range", False)
    )
    dual_confluence = dual_signal or peer_trend_aligned

    trend_aligned = (
        (eff_dir == 1 and state["strong_trend_up"])
        or (eff_dir == -1 and state["strong_trend_dn"])
    )
    has_rev_candle = state["edge_candle"] in ("PIN", "ENG", "M-STAR", "E-STAR", "TWZ")
    is_t2_zone = sig_code in ("MAJ_ZONE", "ZONE") and state["zone_touches"] >= 2

    is_open_sky = state["target_px"] is None and state["risk_pts"] is not None
    very_tight_rr = (rr is not None) and (rr < 1.2)
    tight_rr = (rr is not None) and (rr < MIN_RR)
    clean_rr = is_open_sky or (rr is not None and rr >= MIN_RR)
    prime_rr = is_open_sky or (rr is not None and rr >= 2.0)

    fresh_adr = adr is not None and adr < 80.0
    late_adr = adr is not None and 80.0 <= adr < FUEL_WARN
    trend_adr = adr is not None and FUEL_WARN <= adr < TREND_FUEL
    ext_adr = adr is not None and adr >= TREND_FUEL

    positives = []
    cautions = []

    if is_open_sky:
        positives.append("Open Sky")
    elif prime_rr:
        positives.append(f"Wide R:R (1:{rr:.1f})")
    elif clean_rr:
        positives.append(f"Clean R:R (1:{rr:.1f})")
    elif rr is not None:
        cautions.append(f"Tight R:R (1:{rr:.1f})")

    if fresh_adr:
        positives.append(f"Fresh ADR ({adr:.0f}%)")
    elif late_adr:
        cautions.append(f"Late ADR ({adr:.0f}%)")
    elif trend_adr:
        if sig_code in ("RETEST", "SHELF") and trend_aligned:
            positives.append(f"Trend ADR ({adr:.0f}%)")
        else:
            cautions.append(f"High ADR ({adr:.0f}%)")
    elif ext_adr:
        cautions.append(f"EXT ADR ({adr:.0f}%)")

    if state["outside_or"]:
        positives.append("Outside OR")
    if has_rev_candle:
        positives.append(f"{state['edge_candle']} Candle")
    if dual_signal:
        positives.append(f"Dual Signal ({peer_state['name']})")
    elif peer_trend_aligned:
        positives.append(f"{peer_state['name']} Aligned")

    if state["is_dead_range"]:
        cautions.append("Dead Range Guard")
    elif state["is_whipsaw"]:
        cautions.append("Whipsaw Regime")
    elif state["is_chop"]:
        cautions.append("Chop / Inside OR")
    if is_t2_zone:
        cautions.append("T2 Tested Zone")
    if sig_code == "SWEEP_WAIT":
        cautions.append("Giant Bar — Wait Pause")
    if sig_code == "DIR":
        cautions.append("DIR-Only Trigger")
    if state["past_cutoff"]:
        cautions.append("Past 13:30 Cutoff")

    yellow_flags = 0
    if tight_rr and not very_tight_rr:
        yellow_flags += 1
    if state["is_chop"]:
        yellow_flags += 1
    if late_adr or (trend_adr and not (sig_code in ("RETEST", "SHELF") and trend_aligned)):
        yellow_flags += 1
    if is_t2_zone:
        yellow_flags += 1
    if sig_code in ("SWEEP_WAIT", "DIR", "NEXT_STOP"):
        yellow_flags += 1

    # Promote RETEST into Tier-1 A+ eligibility for v4.9.1
    is_tier1_aplus_sig = (
        (sig_code == "RETEST" and (state["outside_or"] or trend_aligned))
        or (sig_code == "MAJ_ZONE" and not is_t2_zone)
        or (sig_code == "SWEEP")
        or (sig_code == "SHELF" and trend_aligned and state["outside_or"])
    )

    if (
        very_tight_rr
        or state["is_whipsaw"]
        or state["is_dead_range"]
        or state["past_cutoff"]
        or (ext_adr and not (sig_code in ("RETEST", "SHELF") and trend_aligned and clean_rr))
        or (sig_code == "DIR" and (tight_rr or state["is_chop"] or state["fuel_spent"]))
        or yellow_flags >= 2
    ):
        grade = "C"
    elif (
        is_tier1_aplus_sig
        and prime_rr
        and fresh_adr
        and not state["is_chop"]
        and (dual_confluence or has_rev_candle or (sig_code == "RETEST" and state["outside_or"]))
        and yellow_flags == 0
    ):
        grade = "A+"
    elif (
        sig_code in ("RETEST", "MAJ_ZONE", "ZONE", "SWEEP", "SHELF")
        and clean_rr
        and not state["is_chop"]
        and not is_t2_zone
        and ((adr is None or adr < FUEL_WARN) or (sig_code in ("RETEST", "SHELF") and trend_aligned and not ext_adr))
    ):
        grade = "A"
    else:
        grade = "B"

    badge_map = {
        "A+": ("A+ 🟢", "Prime 1-Lot RETEST"),
        "A": ("A 🟢", "Standard Valid"),
        "B": ("B 🟡", "Selective — Check Dhan"),
        "C": ("C 🔴", "Low-Edge / Skip"),
    }
    badge, stance = badge_map[grade]

    opt_side = "CE" if eff_dir == 1 else "PE" if eff_dir == -1 else ""
    opt_cap_pts = RUPEE_CAP_INR / state["lot_size"]
    r_trig = state.get("ratchet_trig_inr")
    r_lock = state.get("ratchet_lock_inr")

    if grade == "C" or not opt_side:
        opt_guide = "SKIP / WATCH ONLY"
        exit_guide = "No active position — wait for clean RETEST < 13:30 IST"
    else:
        opt_guide = (
            f"1-Lot Current-Week ATM {opt_side} | "
            f"Init SL -₹{int(RUPEE_CAP_INR)} (-{opt_cap_pts:.1f} opt pts on {state['lot_size']} lot)"
        )
        if r_trig is not None and r_lock is not None:
            trig_pts = r_trig / state["lot_size"]
            lock_pts = r_lock / state["lot_size"]
            exit_guide = (
                f"Ratchet SL to +₹{int(r_lock)} (+{lock_pts:.1f} opt pts) after "
                f"+₹{int(r_trig)} (+{trig_pts:.1f} pts) | Final: FIXED TGT* or 15:15 EOD"
            )
        else:
            exit_guide = "Hands-Off to FIXED TGT* or 15:15 IST EOD (No Early Book / No Ratchet)"

    reasons = (cautions + positives) if grade in ("B", "C") else (positives + cautions)
    why_line = " · ".join(reasons[:4]) if reasons else "Standard Structure"

    return {
        "grade": grade,
        "badge": badge,
        "stance": stance,
        "dual_signal": dual_signal,
        "dual_confluence": dual_confluence,
        "why": why_line,
        "opt_guide": opt_guide,
        "exit_guide": exit_guide,
    }


def format_message(state: dict, audit: dict) -> str:
    t_str = state["close_time"].strftime("%H:%M IST")
    adr = state["adr_pct"]
    if adr is None:
        adr_str = "CALIBRATING"
    else:
        tag = "EXT" if state["fuel_hard_cap"] else "TREND" if state["fuel_spent"] else "LATE" if adr >= 80 else "FRESH"
        adr_str = f"{adr:.0f}% ({tag})"

    rr = state["rr_ratio"]
    if rr is None:
        rr_str = "OPEN SKY" if state["target_px"] is None and state["risk_pts"] is not None else "—"
    else:
        rr_str = f"1:{rr:.1f} ({'CLEAN ✅' if rr >= MIN_RR else 'TIGHT ⚠️'})"

    lock_mark = "*" if state["is_locked"] else ""
    stop_str = (
        f"{state['active_stop']:.1f}{lock_mark} ({state['risk_pts']:.0f} pts | floor {state['min_stop_floor']:.0f})"
        if state["active_stop"] is not None else "—"
    )
    if state["target_px"] is not None:
        tgt_str = f"{state['target_px']:.1f}{lock_mark} ({state['reward_pts']:.0f} pts)"
    elif state["risk_pts"] is not None:
        ref_dir = state["sig_dir"] if state["sig_dir"] != 0 else state["struct_dir"]
        ref_2r = state["spot_close"] + (2.0 * state["risk_pts"] * ref_dir) if ref_dir != 0 else None
        tgt_str = f"OPEN SKY (2R ref: {ref_2r:.1f})" if ref_2r is not None else "OPEN SKY"
    else:
        tgt_str = "—"

    conf_tag = "  |  🔥 DUAL CONFLUENCE" if audit["dual_signal"] else ""
    feed_tag = f" [{state['feed_src']}]" if state["feed_src"] != "SmartAPI" else ""

    if state.get("ratchet_trig_inr") is not None:
        rules_line = (
            f"Rules: Hard Spot Stop (No Close Wait) · No Early Book · "
            f"Ratchet Only After +₹{int(state['ratchet_trig_inr'])} · Cap 1 Win / 2 Stops · Cutoff 13:30 IST"
        )
    else:
        rules_line = (
            "Rules: Hard Spot Stop (No Close Wait) · No Trail / No BE / No Early Book · "
            "Cap 1 Win / 2 Stops · Cutoff 13:30 IST"
        )

    lines = [
        f"PPA v4.9.1 [Range Guard] — {state['name']} 5m ({t_str}){feed_tag}",
        f"Grade: {audit['badge']} ({audit['stance']}){conf_tag}",
        f"Signal: {state['sig_label']}",
        f"Why: {audit['why']}",
        "",
        f"Spot Close: {state['spot_close']:.2f}",
        f"Regime: {state['regime']}  |  Zone: {state['zone_txt']}",
        f"ADR Fuel: {adr_str}  |  Space (R:R): {rr_str}",
        f"Struct Stop: {stop_str}",
        f"Fixed Target: {tgt_str}",
        f"Next Stop: {state['next_stop_str']}",
        "",
        f"Plan: {audit['opt_guide']}",
        f"Exit: {audit['exit_guide']}",
        rules_line,
    ]
    return "\n".join(lines)


# ============================================================================
# 6. MAIN RUNNER
# ============================================================================
def main() -> None:
    force_report = os.environ.get("FORCE_REPORT", "false").strip().lower() in ("true", "1", "yes")
    now_ist = datetime.now(IST)
    cur_mins = now_ist.hour * 60 + now_ist.minute

    # Active RETEST window: 09:30 - 13:45 IST (15m cron buffer past 13:30 cutoff)
    if not force_report:
        if now_ist.weekday() >= 5 or cur_mins < (9 * 60 + 30) or cur_mins > (13 * 60 + 45):
            print(f"[{now_ist.strftime('%H:%M:%S IST')}] Outside v4.9.1 RETEST alert window (09:30-13:45 IST). Exiting cleanly.")
            return
        jitter = random.uniform(5.0, 15.0)
        print(f"[JITTER] Waiting {jitter:.1f}s to avoid :00/:05 shared-IP burst...")
        time.sleep(jitter)
        now_ist = datetime.now(IST)

    smart_api = None
    try:
        smart_api = login_smartapi()
    except Exception as exc:
        print(f"[AUTH] SmartAPI login unavailable -> {exc}")
        if not USE_YF_FALLBACK:
            raise

    states = {}
    for idx, cfg in enumerate(INDICES):
        if idx > 0 and smart_api is not None:
            time.sleep(random.uniform(4.0, 6.0))
        try:
            df, feed_src = fetch_5m_with_fallback(smart_api, cfg, now_ist)
            states[cfg["name"]] = evaluate_ppa_v491(df, cfg, feed_src=feed_src)
        except Exception as exc:
            print(f"[{cfg['name']}] Skipped this cycle due to fetch/eval error: {exc}")

    if not states:
        raise RuntimeError("Both NIFTY and SENSEX failed to fetch from SmartAPI and fallback.")

    min_rank = GRADE_RANK.get(MIN_GRADE, 1)
    dummy_peer = {
        "name": "PEER",
        "sig_dir": 0,
        "sig_code": "STATUS",
        "struct_dir": 0,
        "is_chop": True,
        "is_whipsaw": False,
        "is_dead_range": False,
    }

    for cfg in INDICES:
        name = cfg["name"]
        if name not in states:
            continue
        peer_name = "SENSEX" if name == "NIFTY" else "NIFTY"
        st = states[name]
        peer_st = states.get(peer_name, dummy_peer)
        audit = compute_audit_grade(st, peer_st)

        bar_age_sec = (now_ist - st["close_time"]).total_seconds()
        is_fresh = bar_age_sec <= MAX_BAR_AGE_SEC
        has_allowed_signal = st["sig_code"] in ALLOWED_SIGNALS

        print(
            f"[{name} | {st['feed_src']}] {st['close_time'].strftime('%Y-%m-%d %H:%M IST')} | "
            f"Sig={st['sig_label']} | Grade={audit['grade']} | "
            f"Age={bar_age_sec:.0f}s | Why={audit['why']}"
        )

        if force_report:
            send_telegram(format_message(st, audit))
            time.sleep(0.5)
            continue

        if not is_fresh:
            print(f"[{name}] Skipping stale bar (age {bar_age_sec:.0f}s > {MAX_BAR_AGE_SEC}s).")
            continue

        if not has_allowed_signal:
            continue

        if not ALERT_TIGHT_RR and st["rr_ratio"] is not None and st["rr_ratio"] < MIN_RR:
            print(f"[{name}] Muted tight R:R signal ({st['rr_ratio']:.2f}).")
            continue

        if GRADE_RANK[audit["grade"]] < min_rank:
            print(f"[{name}] Muted grade {audit['grade']} (< MIN_GRADE {MIN_GRADE}).")
            continue

        send_telegram(format_message(st, audit))
        time.sleep(0.5)


if __name__ == "__main__":
    main()
