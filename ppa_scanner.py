import os
import time
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyotp
import requests
from SmartApi import SmartConnect

IST = ZoneInfo("Asia/Kolkata")

# ============================================================================
# CONFIG (Matches PPA v4.8.2 Defaults)
# ============================================================================
SYMBOLS = [
    {"name": "NIFTY",  "exchange": "NSE", "token": "99926000", "buffer": 15.0, "mintick": 0.05},
    {"name": "SENSEX", "exchange": "BSE", "token": "99919000", "buffer": 45.0, "mintick": 0.05},
]

CFG = {
    "maj_tf_min": 75,
    "maj_disp": 1.45,
    "maj_body_min": 0.60,
    "maj_base_cap": 1.35,
    "maj_bos_len": 5,
    "max_maj_z": 3,
    "min_tf_min": 30,
    "m30_disp": 1.35,
    "m30_body_min": 0.58,
    "m30_base_cap": 1.25,
    "m30_bos_len": 5,
    "max_30_z": 3,
    "max_touches": 2,
    "ext_lookback": 6,
    "or_minutes": 15,
    "ib_minutes": 60,
    "swing_l": 3,
    "swing_r": 2,
    "flag_len": 6,
    "box_len": 12,
    "chop_eff": 0.28,
    "fuel_warn": 105.0,
    "trend_fuel": 160.0,
    "ct_guard": True,
    "sweep_clear": 2.5,
    "cooldown": 5,
    "giant_mult": 2.4,
    "cutoff_hr": 14,
    "cutoff_min": 45,
    "min_rr": 1.5,
    "max_stop_adr": 1.5,
    "next_stop_bars": 25,
    "alert_dir": os.getenv("ALERT_DIR", "false").lower() == "true",
    "alert_tight_rr": os.getenv("ALERT_TIGHT_RR", "true").lower() == "true",
    "fresh_window_sec": int(os.getenv("FRESH_WINDOW_SEC", "320")),
    "force_report": os.getenv("FORCE_REPORT", "false").lower() == "true",
}


@dataclass
class Zone:
    top: float
    bot: float
    touches: int = 0
    in_zone: bool = False
    last_touch_bar: int = -100


# ============================================================================
# TELEGRAM & ANGEL ONE SMARTAPI CLIENTS
# ============================================================================
def send_telegram(text: str) -> None:
    token = os.environ["TELEGRAM_BOT_TOKEN"].strip()
    chat_id = os.environ["TELEGRAM_CHAT_ID"].strip()
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(
        url,
        json={
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=20,
    )
    resp.raise_for_status()


def login_smartapi() -> SmartConnect:
    api_key = os.environ["ANGEL_API_KEY"].strip()
    client_id = os.environ["ANGEL_CLIENT_ID"].strip()
    pin = os.environ["ANGEL_PIN"].strip()
    totp_secret = os.environ["ANGEL_TOTP_SECRET"].strip()

    smart_api = SmartConnect(api_key=api_key)
    last_err = None
    for attempt in range(2):
        otp = pyotp.TOTP(totp_secret).now()
        res = smart_api.generateSession(client_id, pin, otp)
        if res and res.get("status"):
            return smart_api
        last_err = res
        time.sleep(3)
    raise RuntimeError(f"Angel One login failed: {last_err}")


def fetch_5m_candles(
    smart_api: SmartConnect,
    exchange: str,
    symboltoken: str,
    lookback_days: int = 16,
) -> pd.DataFrame:
    now_ist = datetime.now(IST)
    from_dt = (now_ist - timedelta(days=lookback_days)).replace(hour=9, minute=15, second=0, microsecond=0)
    to_dt = now_ist

    params = {
        "exchange": exchange,
        "symboltoken": symboltoken,
        "interval": "FIVE_MINUTE",
        "fromdate": from_dt.strftime("%Y-%m-%d %H:%M"),
        "todate": to_dt.strftime("%Y-%m-%d %H:%M"),
    }

    res = None
    for _ in range(2):
        res = smart_api.getCandleData(params)
        if res and res.get("status") and res.get("data"):
            break
        time.sleep(1.0)

    if not res or not res.get("status") or not res.get("data"):
        raise RuntimeError(f"No candle data for {exchange}:{symboltoken} -> {res}")

    df = pd.DataFrame(res["data"], columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"])
    if df["ts"].dt.tz is None:
        df["ts"] = df["ts"].dt.tz_localize(IST)
    else:
        df["ts"] = df["ts"].dt.tz_convert(IST)

    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)

    df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)

    # Filter regular NSE/BSE cash session (09:15 to 15:25 bar opens)
    mins = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    df = df[(mins >= 9 * 60 + 15) & (mins <= 15 * 60 + 25)].reset_index(drop=True)

    # Drop any currently forming (unclosed) 5-minute bar
    cutoff_open = now_ist - timedelta(minutes=5)
    df = df[df["ts"] <= cutoff_open].reset_index(drop=True)
    return df


# ============================================================================
# EXACT NSE/BSE SESSION HTF RESAMPLER (75m = 5 Exact Bars/Day, 30m)
# ============================================================================
def build_htf_zone_events(
    df5: pd.DataFrame,
    tf_min: int,
    d_mult: float,
    body_min: float,
    base_cap: float,
    bos_len: int,
) -> Dict[pd.Timestamp, Tuple[int, float, float, int, float, float]]:
    """
    Resamples 5m bars into exact NSE/BSE session buckets starting at 09:15 IST
    and emits non-repainting HTF zone creation events keyed to the first 5m bar
    after the HTF candle closes (equivalent to Pine [1] + lookahead_on).
    """
    tmp = df5.copy()
    tmp["trade_date"] = tmp["ts"].dt.date
    mins_since_open = (tmp["ts"].dt.hour * 60 + tmp["ts"].dt.minute) - (9 * 60 + 15)
    tmp["bucket"] = mins_since_open // tf_min

    htf = (
        tmp.groupby(["trade_date", "bucket"], sort=True)
        .agg(
            start_ts=("ts", "first"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
        )
        .reset_index(drop=True)
    )

    r = htf["high"] - htf["low"]
    avg_r = r.rolling(14, min_periods=1).mean()
    body = (htf["close"] - htf["open"]).abs()
    b_rat = np.where(r > 0, body / r, 0.0)
    c_pos = np.where(r > 0, (htf["close"] - htf["low"]) / r, 0.5)
    sw_hi = htf["high"].rolling(bos_len, min_periods=1).max()
    sw_lo = htf["low"].rolling(bos_len, min_periods=1).min()

    events: Dict[pd.Timestamp, Tuple[int, float, float, int, float, float]] = {}

    # Evaluate closed HTF bar k-1 and attach to bar k's start_ts (non-repainting)
    for k in range(3, len(htf)):
        j = k - 1
        safe_avg = avg_r.iloc[j] if not np.isnan(avg_r.iloc[j]) else r.iloc[j]
        base_tight = r.iloc[j - 1] <= safe_avg * base_cap
        base_dem = base_tight and ((htf["close"].iloc[j - 1] <= htf["open"].iloc[j - 1]) or (r.iloc[j - 1] <= safe_avg))
        base_sup = base_tight and ((htf["close"].iloc[j - 1] >= htf["open"].iloc[j - 1]) or (r.iloc[j - 1] <= safe_avg))

        dem_struct = (htf["close"].iloc[j] > sw_hi.iloc[j - 1]) or (
            min(htf["low"].iloc[j - 1], htf["low"].iloc[j]) <= sw_lo.iloc[j]
            and htf["close"].iloc[j] > max(htf["high"].iloc[j - 1], htf["high"].iloc[j - 2])
        )
        sup_struct = (htf["close"].iloc[j] < sw_lo.iloc[j - 1]) or (
            max(htf["high"].iloc[j - 1], htf["high"].iloc[j]) >= sw_hi.iloc[j]
            and htf["close"].iloc[j] < min(htf["low"].iloc[j - 1], htf["low"].iloc[j - 2])
        )

        disp_up = (
            base_dem
            and dem_struct
            and htf["close"].iloc[j] > htf["open"].iloc[j]
            and b_rat[j] >= body_min
            and c_pos[j] >= 0.72
            and r.iloc[j] >= safe_avg * d_mult
            and htf["close"].iloc[j] > htf["high"].iloc[j - 1]
        )
        disp_dn = (
            base_sup
            and sup_struct
            and htf["close"].iloc[j] < htf["open"].iloc[j]
            and b_rat[j] >= body_min
            and c_pos[j] <= 0.28
            and r.iloc[j] >= safe_avg * d_mult
            and htf["close"].iloc[j] < htf["low"].iloc[j - 1]
        )

        d_top = htf["high"].iloc[j - 1] if r.iloc[j - 1] <= safe_avg * 1.05 else max(htf["open"].iloc[j - 1], htf["close"].iloc[j - 1])
        d_bot = min(htf["low"].iloc[j - 1], htf["low"].iloc[j])
        s_bot = htf["low"].iloc[j - 1] if r.iloc[j - 1] <= safe_avg * 1.05 else min(htf["open"].iloc[j - 1], htf["close"].iloc[j - 1])
        s_top = max(htf["high"].iloc[j - 1], htf["high"].iloc[j])
        max_h = safe_avg * (base_cap * 1.15)

        v_dem = 1 if (disp_up and d_top > d_bot and (d_top - d_bot) <= max_h) else 0
        v_sup = 1 if (disp_dn and s_top > s_bot and (s_top - s_bot) <= max_h) else 0

        if v_sup == 1 or v_dem == 1:
            events[htf["start_ts"].iloc[k]] = (v_sup, float(s_top), float(s_bot), v_dem, float(d_top), float(d_bot))

    return events


# ============================================================================
# PPA v4.8.2 CORE EVALUATOR
# ============================================================================
def nearest_above(px: float, min_gap: float, levels: List[Optional[float]]) -> Optional[float]:
    best = None
    for lv in levels:
        if lv is not None and not math.isnan(lv) and lv > px + min_gap:
            best = lv if best is None else min(best, lv)
    return best


def nearest_below(px: float, min_gap: float, levels: List[Optional[float]]) -> Optional[float]:
    best = None
    for lv in levels:
        if lv is not None and not math.isnan(lv) and lv < px - min_gap:
            best = lv if best is None else max(best, lv)
    return best


def is_pivot_high(highs: np.ndarray, idx: int, left: int, right: int) -> Optional[float]:
    p = idx - right
    if p - left < 0 or idx >= len(highs):
        return None
    val = highs[p]
    if np.all(val > highs[p - left : p]) and np.all(val >= highs[p + 1 : idx + 1]):
        return float(val)
    return None


def is_pivot_low(lows: np.ndarray, idx: int, left: int, right: int) -> Optional[float]:
    p = idx - right
    if p - left < 0 or idx >= len(lows):
        return None
    val = lows[p]
    if np.all(val < lows[p - left : p]) and np.all(val <= lows[p + 1 : idx + 1]):
        return float(val)
    return None


def evaluate_ppa(df: pd.DataFrame, sym_cfg: dict) -> dict:
    maj_events = build_htf_zone_events(
        df, CFG["maj_tf_min"], CFG["maj_disp"], CFG["maj_body_min"], CFG["maj_base_cap"], CFG["maj_bos_len"]
    )
    m30_events = build_htf_zone_events(
        df, CFG["min_tf_min"], CFG["m30_disp"], CFG["m30_body_min"], CFG["m30_base_cap"], CFG["m30_bos_len"]
    )

    opens = df["open"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    times = df["ts"].tolist()
    n = len(df)

    ranges = highs - lows
    avg10 = pd.Series(ranges).rolling(10, min_periods=1).mean().to_numpy()
    avg20 = pd.Series(ranges).rolling(20, min_periods=1).mean().to_numpy()
    sum6 = pd.Series(ranges).rolling(6, min_periods=1).sum().to_numpy()
    hi_ext = pd.Series(highs).rolling(CFG["ext_lookback"], min_periods=1).max().to_numpy()
    lo_ext = pd.Series(lows).rolling(CFG["ext_lookback"], min_periods=1).min().to_numpy()

    flag_h_arr = pd.Series(highs).rolling(CFG["flag_len"], min_periods=1).max().shift(1).to_numpy()
    flag_l_arr = pd.Series(lows).rolling(CFG["flag_len"], min_periods=1).min().shift(1).to_numpy()
    box_h_arr = pd.Series(highs).rolling(CFG["box_len"], min_periods=1).max().shift(1).to_numpy()
    box_l_arr = pd.Series(lows).rolling(CFG["box_len"], min_periods=1).min().shift(1).to_numpy()

    maj_sup: List[Zone] = []
    maj_dem: List[Zone] = []
    sup_30: List[Zone] = []
    dem_30: List[Zone] = []

    maj_dem_armed = maj_sup_armed = dem30_armed = sup30_armed = True
    pdl_arm = pdc_bull_arm = orl_arm = True
    pdh_arm = pdc_bear_arm = orh_arm = True

    day_high = day_low = pdh = pdl = pdc = pdh2 = pdl2 = orh = orl = ibh = ibl = None
    or_locked = ib_locked = broke_orh = broke_orl = False
    day_start_ts = None
    day_start_bar = 0
    adr_arr: List[float] = []

    day_sh = day_sl = last_sh = prev_sh = last_sl = prev_sl = None
    last_sh_idx = prev_sh_idx = last_sl_idx = prev_sl_idx = None
    sh_broken = sl_broken = False
    struct_dir = 0
    active_stop = None
    last_sig_bar = -100

    zone_break_dir = 0
    zone_next_stop = None
    zone_break_bar = None
    zone_stop_reached = False
    zone_stop_open_sky = False

    eff_buf = sym_cfg["buffer"]
    mintick = sym_cfg["mintick"]

    recent_signals: List[dict] = []
    latest_snapshot: dict = {}

    for i in range(n):
        ts = times[i]
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        is_new_day = (i == 0) or (ts.date() != times[i - 1].date())

        # --- Inject new HTF zones on bar open (non-repainting) ---
        if ts in maj_events:
            vs, st, sb, vd, dt, db = maj_events[ts]
            if vs == 1:
                mid = 0.5 * (st + sb)
                if not any(z.bot <= mid <= z.top for z in maj_sup):
                    maj_sup.append(Zone(st, sb))
                    maj_sup_armed = True
                    if len(maj_sup) > CFG["max_maj_z"]:
                        maj_sup.pop(0)
            if vd == 1:
                mid = 0.5 * (dt + db)
                if not any(z.bot <= mid <= z.top for z in maj_dem):
                    maj_dem.append(Zone(dt, db))
                    maj_dem_armed = True
                    if len(maj_dem) > CFG["max_maj_z"]:
                        maj_dem.pop(0)

        if ts in m30_events:
            vs, st, sb, vd, dt, db = m30_events[ts]
            if vs == 1:
                mid = 0.5 * (st + sb)
                dup = any(z.bot <= mid <= z.top for z in sup_30) or any(z.bot <= mid <= z.top for z in maj_sup)
                if not dup:
                    sup_30.append(Zone(st, sb))
                    sup30_armed = True
                    if len(sup_30) > CFG["max_30_z"]:
                        sup_30.pop(0)
            if vd == 1:
                mid = 0.5 * (dt + db)
                dup = any(z.bot <= mid <= z.top for z in dem_30) or any(z.bot <= mid <= z.top for z in maj_dem)
                if not dup:
                    dem_30.append(Zone(dt, db))
                    dem30_armed = True
                    if len(dem_30) > CFG["max_30_z"]:
                        dem_30.pop(0)

        # --- Manage Active Zones & Touch Expiry ---
        in_maj_sup = in_maj_dem = in_30_sup = in_30_dem = False
        near_maj_sup = near_maj_dem = near_30_sup = near_30_dem = None
        broke_sup_bar = broke_dem_bar = False

        def manage_zones(zlist: List[Zone], is_supply: bool) -> Tuple[bool, Optional[float], bool]:
            in_z = False
            near_lvl = None
            broke = False
            for idx in range(len(zlist) - 1, -1, -1):
                z = zlist[idx]
                hit = (h >= z.bot and l <= z.top)
                if hit and not z.in_zone and (i - z.last_touch_bar) >= 4:
                    z.touches += 1
                    z.in_zone = True
                    z.last_touch_bar = i
                elif hit:
                    z.last_touch_bar = i
                elif not hit and z.in_zone:
                    z.in_zone = False

                is_broken = (c > z.top) if is_supply else (c < z.bot)
                if is_broken:
                    broke = True
                if is_broken or z.touches > CFG["max_touches"]:
                    zlist.pop(idx)
                else:
                    if hit:
                        in_z = True
                    if is_supply and z.bot > c:
                        near_lvl = z.bot if near_lvl is None else min(near_lvl, z.bot)
                    if (not is_supply) and z.top < c:
                        near_lvl = z.top if near_lvl is None else max(near_lvl, z.top)
            return in_z, near_lvl, broke

        in_maj_sup, near_maj_sup, b1 = manage_zones(maj_sup, True)
        in_maj_dem, near_maj_dem, b2 = manage_zones(maj_dem, False)
        in_30_sup, near_30_sup, b3 = manage_zones(sup_30, True)
        in_30_dem, near_30_dem, b4 = manage_zones(dem_30, False)
        broke_sup_bar = b1 or b3
        broke_dem_bar = b2 or b4
        in_any_dem = in_maj_dem or in_30_dem
        in_any_sup = in_maj_sup or in_30_sup

        # --- Session State & 5D ADR ---
        if is_new_day:
            if day_high is not None and day_low is not None:
                pdh2, pdl2 = pdh, pdl
                pdh, pdl, pdc = day_high, day_low, closes[i - 1]
                prev_span = day_high - day_low
                if prev_span > 0:
                    adr_arr.append(prev_span)
                    if len(adr_arr) > 5:
                        adr_arr.pop(0)

            day_high, day_low = h, l
            orh, orl, ibh, ibl = h, l, h, l
            or_locked = ib_locked = broke_orh = broke_orl = False
            maj_dem_armed = maj_sup_armed = dem30_armed = sup30_armed = True
            pdl_arm = pdc_bull_arm = orl_arm = True
            pdh_arm = pdc_bear_arm = orh_arm = True
            day_start_ts = ts
            day_start_bar = i

            day_sh = day_sl = last_sh = prev_sh = last_sl = prev_sl = None
            last_sh_idx = prev_sh_idx = last_sl_idx = prev_sl_idx = None
            sh_broken = sl_broken = False
            struct_dir = 0
            active_stop = None
            zone_break_dir = 0
            zone_next_stop = None
            zone_break_bar = None
            zone_stop_reached = False
            zone_stop_open_sky = False
        else:
            day_high = max(day_high, h)
            day_low = min(day_low, l)
            elapsed_min = (ts - day_start_ts).total_seconds() / 60.0
            if elapsed_min < CFG["or_minutes"]:
                orh = max(orh, h)
                orl = min(orl, l)
            else:
                or_locked = True
            if elapsed_min < CFG["ib_minutes"]:
                ibh = max(ibh, h)
                ibl = min(ibl, l)
            else:
                ib_locked = True

        if or_locked:
            if c > orh:
                broke_orh = True
            if c < orl:
                broke_orl = True

        inside_or = or_locked and (orl < c < orh)
        inside_ib = ib_locked and (ibl < c < ibh)
        is_whipsaw = broke_orh and broke_orl and inside_or
        or_span = (orh - orl) if (or_locked and orh is not None and orl is not None) else 0.0
        or_pos = (c - orl) / or_span if or_span > 0 else 0.5
        day_span = day_high - day_low
        adr5 = float(np.mean(adr_arr)) if adr_arr else None
        adr_used_pct = ((day_span / adr5) * 100.0) if (adr5 and adr5 > 0) else None
        fuel_spent = adr_used_pct is not None and adr_used_pct >= CFG["fuel_warn"]
        fuel_hard_cap = adr_used_pct is not None and adr_used_pct >= CFG["trend_fuel"]

        # --- Candle Anatomy & Strict Reversal Patterns ---
        bar_rng = ranges[i]
        avg_bar = avg10[i]
        stable_bar = min(avg10[i], avg20[i])
        body = abs(c - o)
        b_rat = body / bar_rng if bar_rng > 0 else 0.0
        c_pos = (c - l) / bar_rng if bar_rng > 0 else 0.5
        u_wick = h - max(o, c)
        l_wick = min(o, c) - l
        prev_rng = ranges[i - 1] if i >= 1 else bar_rng
        prev_body = abs(closes[i - 1] - opens[i - 1]) if i >= 1 else body

        is_bull = c > o
        is_bear = c < o
        is_strong_bull = is_bull and b_rat >= 0.55 and c_pos >= 0.70 and bar_rng >= avg_bar * 0.85
        is_strong_bear = is_bear and b_rat >= 0.55 and c_pos <= 0.30 and bar_rng >= avg_bar * 0.85
        is_giant = bar_rng > avg_bar * CFG["giant_mult"]
        zone_tol = max(stable_bar * 0.40, mintick * 5)

        # Re-arm zones & sweeps after clearing away
        if not in_maj_dem and (near_maj_dem is None or c > near_maj_dem + stable_bar * 1.5):
            maj_dem_armed = True
        if not in_maj_sup and (near_maj_sup is None or c < near_maj_sup - stable_bar * 1.5):
            maj_sup_armed = True
        if not in_30_dem and (near_30_dem is None or c > near_30_dem + stable_bar * 1.2):
            dem30_armed = True
        if not in_30_sup and (near_30_sup is None or c < near_30_sup - stable_bar * 1.2):
            sup30_armed = True

        clear_dist = stable_bar * CFG["sweep_clear"]
        if not pdl_arm and pdl is not None and c > pdl + clear_dist:
            pdl_arm = True
        if not pdc_bull_arm and pdc is not None and c > pdc + clear_dist:
            pdc_bull_arm = True
        if not orl_arm and or_locked and orl is not None and c > orl + clear_dist:
            orl_arm = True
        if not pdh_arm and pdh is not None and c < pdh - clear_dist:
            pdh_arm = True
        if not pdc_bear_arm and pdc is not None and c < pdc - clear_dist:
            pdc_bear_arm = True
        if not orh_arm and or_locked and orh is not None and c < orh - clear_dist:
            orh_arm = True

        path_eff = abs(c - closes[i - 6]) / sum6[i] if (i >= 6 and sum6[i] > 0) else 0.5

        is_local_top_star = i >= 1 and highs[i - 1] >= hi_ext[i - 1]
        is_local_bot_star = i >= 1 and lows[i - 1] <= lo_ext[i - 1]
        is_local_top_bar = i >= 1 and max(h, highs[i - 1]) >= hi_ext[i]
        is_local_bot_bar = i >= 1 and min(l, lows[i - 1]) <= lo_ext[i]

        pat_bull_pin = or_locked and is_local_bot_bar and l_wick >= body * 2.0 and l_wick >= bar_rng * 0.55 and u_wick <= bar_rng * 0.22 and c_pos >= 0.65 and bar_rng >= stable_bar * 0.80
        pat_bear_pin = or_locked and is_local_top_bar and u_wick >= body * 2.0 and u_wick >= bar_rng * 0.55 and l_wick <= bar_rng * 0.22 and c_pos <= 0.35 and bar_rng >= stable_bar * 0.80
        pat_bull_eng = i >= 1 and or_locked and is_local_bot_bar and is_bull and closes[i - 1] < opens[i - 1] and c >= opens[i - 1] and o <= closes[i - 1] and body > prev_body * 1.10 and b_rat >= 0.55 and bar_rng >= stable_bar * 0.80
        pat_bear_eng = i >= 1 and or_locked and is_local_top_bar and is_bear and closes[i - 1] > opens[i - 1] and c <= opens[i - 1] and o >= closes[i - 1] and body > prev_body * 1.10 and b_rat >= 0.55 and bar_rng >= stable_bar * 0.80

        mid_small = prev_rng > 0 and prev_body <= prev_rng * 0.40
        pat_mstar = i >= 2 and or_locked and is_local_bot_star and closes[i - 2] < opens[i - 2] and abs(closes[i - 2] - opens[i - 2]) >= ranges[i - 2] * 0.50 and mid_small and is_bull and c > 0.5 * (opens[i - 2] + closes[i - 2]) and b_rat >= 0.50
        pat_estar = i >= 2 and or_locked and is_local_top_star and closes[i - 2] > opens[i - 2] and abs(closes[i - 2] - opens[i - 2]) >= ranges[i - 2] * 0.50 and mid_small and is_bear and c < 0.5 * (opens[i - 2] + closes[i - 2]) and b_rat >= 0.50

        twz_tol = stable_bar * 0.14
        pat_twz_bot = i >= 1 and or_locked and is_local_bot_bar and closes[i - 1] < opens[i - 1] and is_bull and abs(l - lows[i - 1]) <= twz_tol and c_pos >= 0.68 and bar_rng >= stable_bar * 0.90 and prev_rng >= stable_bar * 0.85
        pat_twz_top = i >= 1 and or_locked and is_local_top_bar and closes[i - 1] > opens[i - 1] and is_bear and abs(h - highs[i - 1]) <= twz_tol and c_pos <= 0.32 and bar_rng >= stable_bar * 0.90 and prev_rng >= stable_bar * 0.85

        has_bull_rev_c = pat_mstar or pat_bull_eng or pat_bull_pin or pat_twz_bot
        has_bear_rev_c = pat_estar or pat_bear_eng or pat_bear_pin or pat_twz_top

        # --- Swing Structure & Grind / Chop ---
        ph = is_pivot_high(highs, i, CFG["swing_l"], CFG["swing_r"])
        pl = is_pivot_low(lows, i, CFG["swing_l"], CFG["swing_r"])

        if ph is not None:
            prev_sh, prev_sh_idx = last_sh, last_sh_idx
            last_sh, last_sh_idx = ph, i - CFG["swing_r"]
            day_sh = ph
            sh_broken = False
            if struct_dir == -1:
                active_stop = ph

        if pl is not None:
            prev_sl, prev_sl_idx = last_sl, last_sl_idx
            last_sl, last_sl_idx = pl, i - CFG["swing_r"]
            day_sl = pl
            sl_broken = False
            if struct_dir == 1:
                active_stop = pl

        today_hl = last_sl_idx is not None and prev_sl_idx is not None and prev_sl_idx >= day_start_bar and last_sl > prev_sl
        today_lh = last_sh_idx is not None and prev_sh_idx is not None and prev_sh_idx >= day_start_bar and last_sh < prev_sh
        is_grind_up = or_locked and not is_whipsaw and c > orh and today_hl and c > last_sl
        is_grind_dn = or_locked and not is_whipsaw and c < orl and today_lh and c < last_sh
        is_grind = is_grind_up or is_grind_dn

        if is_grind_up:
            struct_dir = 1
            if active_stop is None or last_sl > active_stop:
                active_stop = last_sl
        elif is_grind_dn:
            struct_dir = -1
            if active_stop is None or last_sh < active_stop:
                active_stop = last_sh

        pos_in_day = (c - day_low) / day_span if day_span > 0 else 0.5
        is_chop = (not is_grind) and (
            inside_or
            or (inside_ib and path_eff < CFG["chop_eff"])
            or (path_eff < CFG["chop_eff"] * 0.75 and 0.30 < pos_in_day < 0.70)
        )

        bull_bos = bear_bos = False
        if or_locked and day_sh is not None and not sh_broken and c > day_sh:
            bull_bos, sh_broken, struct_dir = True, True, 1
            active_stop = day_sl if day_sl is not None else orl
        if or_locked and day_sl is not None and not sl_broken and c < day_sl:
            bear_bos, sl_broken, struct_dir = True, True, -1
            active_stop = day_sh if day_sh is not None else orh

        cross_up_orh = i >= 1 and orh is not None and closes[i - 1] <= orh and c > orh
        cross_dn_orl = i >= 1 and orl is not None and closes[i - 1] >= orl and c < orl
        cross_up_pdh = i >= 1 and pdh is not None and closes[i - 1] <= pdh and c > pdh
        cross_dn_pdl = i >= 1 and pdl is not None and closes[i - 1] >= pdl and c < pdl

        if or_locked and cross_up_orh and is_bull and struct_dir <= 0:
            bull_bos, struct_dir = True, 1
            active_stop = day_sl if (day_sl is not None and day_sl >= day_low) else orl
        if or_locked and cross_dn_orl and is_bear and struct_dir >= 0:
            bear_bos, struct_dir = True, -1
            active_stop = day_sh if (day_sh is not None and day_sh <= day_high) else orh

        strong_trend_up = is_grind_up or (or_locked and not is_chop and not is_whipsaw and c > orh and struct_dir == 1)
        strong_trend_dn = is_grind_dn or (or_locked and not is_chop and not is_whipsaw and c < orl and struct_dir == -1)
        mid_or_chop = inside_or and ib_locked and (0.30 < or_pos < 0.70)

        # --- Signal Detection ---
        def swept_low(lvl: Optional[float]) -> bool:
            if lvl is None or i < 1:
                return False
            one = l < lvl and c > lvl and is_bull and ((c - l) / max(bar_rng, mintick)) >= 0.55
            two = lows[i - 1] < lvl and closes[i - 1] <= lvl and c > lvl and is_bull and b_rat >= 0.45
            return one or two

        def swept_high(lvl: Optional[float]) -> bool:
            if lvl is None or i < 1:
                return False
            one = h > lvl and c < lvl and is_bear and ((h - c) / max(bar_rng, mintick)) >= 0.55
            two = highs[i - 1] > lvl and closes[i - 1] >= lvl and c < lvl and is_bear and b_rat >= 0.45
            return one or two

        def retest_bull(lvl: Optional[float]) -> bool:
            if lvl is None or i < 3:
                return False
            return (
                closes[i - 2] > lvl and closes[i - 3] > lvl
                and (l <= lvl + zone_tol or lows[i - 1] <= lvl + zone_tol)
                and l >= lvl - zone_tol * 1.5
                and c > lvl and is_bull and c_pos >= 0.62
            )

        def retest_bear(lvl: Optional[float]) -> bool:
            if lvl is None or i < 3:
                return False
            return (
                closes[i - 2] < lvl and closes[i - 3] < lvl
                and (h >= lvl - zone_tol or highs[i - 1] >= lvl - zone_tol)
                and h <= lvl + zone_tol * 1.5
                and c < lvl and is_bear and c_pos <= 0.38
            )

        bull_wf_lock = CFG["ct_guard"] and strong_trend_dn and fuel_spent
        bear_wf_lock = CFG["ct_guard"] and strong_trend_up and fuel_spent
        bull_z_ok = (has_bull_rev_c and i >= 1 and c > highs[i - 1]) if (CFG["ct_guard"] and strong_trend_dn) else (has_bull_rev_c or is_strong_bull)
        bear_z_ok = (has_bear_rev_c and i >= 1 and c < lows[i - 1]) if (CFG["ct_guard"] and strong_trend_up) else (has_bear_rev_c or is_strong_bear)

        raw_bull_maj = or_locked and in_maj_dem and maj_dem_armed and bull_z_ok and not bull_wf_lock and not is_giant
        raw_bear_maj = or_locked and in_maj_sup and maj_sup_armed and bear_z_ok and not bear_wf_lock and not is_giant
        raw_bull_30 = or_locked and in_30_dem and dem30_armed and bull_z_ok and not bull_wf_lock and not is_giant and not raw_bull_maj
        raw_bear_30 = or_locked and in_30_sup and sup30_armed and bear_z_ok and not bear_wf_lock and not is_giant and not raw_bear_maj
        raw_bull_zone = raw_bull_maj or raw_bull_30
        raw_bear_zone = raw_bear_maj or raw_bear_30

        sw_pdl = pdl_arm and swept_low(pdl)
        sw_pdc_b = pdc_bull_arm and swept_low(pdc)
        sw_orl = orl_arm and swept_low(orl)
        sw_pdh = pdh_arm and swept_high(pdh)
        sw_pdc_s = pdc_bear_arm and swept_high(pdc)
        sw_orh = orh_arm and swept_high(orh)

        bull_sw_ct = (not (CFG["ct_guard"] and strong_trend_dn)) or ((has_bull_rev_c or in_any_dem) and i >= 1 and c > highs[i - 1])
        bear_sw_ct = (not (CFG["ct_guard"] and strong_trend_up)) or ((has_bear_rev_c or in_any_sup) and i >= 1 and c < lows[i - 1])
        raw_bull_sweep = or_locked and (sw_pdl or sw_pdc_b or sw_orl) and bull_sw_ct
        raw_bear_sweep = or_locked and (sw_pdh or sw_pdc_s or sw_orh) and bear_sw_ct

        raw_bull_retest = or_locked and not is_chop and not raw_bull_zone and not raw_bull_sweep and not is_giant and any(
            retest_bull(lv) for lv in (pdh, pdl, pdc, orh)
        )
        raw_bear_retest = or_locked and not is_chop and not raw_bear_zone and not raw_bear_sweep and not is_giant and any(
            retest_bear(lv) for lv in (pdh, pdl, pdc, orl)
        )

        is_tight_flg = (not np.isnan(flag_h_arr[i])) and (flag_h_arr[i] - flag_l_arr[i]) <= avg_bar * 2.5
        is_flat_box = (not np.isnan(box_h_arr[i])) and (box_h_arr[i] - box_l_arr[i]) <= avg_bar * 3.4
        bull_box_snap = is_flat_box and c > box_h_arr[i] and is_strong_bull
        bear_box_snap = is_flat_box and c < box_l_arr[i] and is_strong_bear
        bull_flg_snap = is_tight_flg and c > flag_h_arr[i] and is_strong_bull
        bear_flg_snap = is_tight_flg and c < flag_l_arr[i] and is_strong_bear

        bull_shelf_fuel = (not fuel_spent) or strong_trend_up
        bear_shelf_fuel = (not fuel_spent) or strong_trend_dn
        raw_bull_shelf = or_locked and bull_shelf_fuel and not is_whipsaw and not mid_or_chop and (bull_box_snap or bull_flg_snap) and not is_giant and not raw_bull_zone and not raw_bull_sweep
        raw_bear_shelf = or_locked and bear_shelf_fuel and not is_whipsaw and not mid_or_chop and (bear_box_snap or bear_flg_snap) and not is_giant and not raw_bear_zone and not raw_bear_sweep

        raw_bull_dir = or_locked and not is_chop and not is_whipsaw and bull_shelf_fuel and (bull_bos or cross_up_pdh) and is_strong_bull and not is_giant and not raw_bull_zone and not raw_bull_sweep and not raw_bull_retest and not raw_bull_shelf
        raw_bear_dir = or_locked and not is_chop and not is_whipsaw and bear_shelf_fuel and (bear_bos or cross_dn_pdl) and is_strong_bear and not is_giant and not raw_bear_zone and not raw_bear_sweep and not raw_bear_retest and not raw_bear_shelf

        # Live Stop Assignment
        if raw_bull_zone or raw_bull_sweep or raw_bull_retest:
            struct_dir = 1
            active_stop = min(l, lows[i - 1]) if i >= 1 else l
        elif raw_bear_zone or raw_bear_sweep or raw_bear_retest:
            struct_dir = -1
            active_stop = max(h, highs[i - 1]) if i >= 1 else h
        elif raw_bull_shelf:
            struct_dir = 1
            active_stop = float(box_l_arr[i] if bull_box_snap else flag_l_arr[i])
        elif raw_bear_shelf:
            struct_dir = -1
            active_stop = float(box_h_arr[i] if bear_box_snap else flag_h_arr[i])

        # Cutoff & Cooldown Gate
        cur_mins = ts.hour * 60 + ts.minute
        past_cutoff = cur_mins >= (CFG["cutoff_hr"] * 60 + CFG["cutoff_min"])
        can_fire = (not past_cutoff) and ((i - last_sig_bar) >= CFG["cooldown"])

        sig_name = None
        sig_side = None
        strike_hint = ""

        if can_fire:
            if raw_bull_maj:
                sig_name, sig_side, strike_hint = "MAJ ZONE ▲", "BULL", "1-ITM CE"
                maj_dem_armed = False
            elif raw_bear_maj:
                sig_name, sig_side, strike_hint = "MAJ ZONE ▼", "BEAR", "1-ITM PE"
                maj_sup_armed = False
            elif raw_bull_30:
                sig_name, sig_side, strike_hint = "ZONE ▲", "BULL", "1-ITM CE"
                dem30_armed = False
            elif raw_bear_30:
                sig_name, sig_side, strike_hint = "ZONE ▼", "BEAR", "1-ITM PE"
                sup30_armed = False
            elif raw_bull_sweep and is_giant:
                sig_name, sig_side, strike_hint = "SWEEP WAIT PAUSE ▲", "BULL", "Wait pullback — giant bar"
            elif raw_bear_sweep and is_giant:
                sig_name, sig_side, strike_hint = "SWEEP WAIT PAUSE ▼", "BEAR", "Wait pullback — giant bar"
            elif raw_bull_sweep:
                sig_name, sig_side, strike_hint = "SWEEP ▲", "BULL", "ATM / 1-ITM CE"
            elif raw_bear_sweep:
                sig_name, sig_side, strike_hint = "SWEEP ▼", "BEAR", "ATM / 1-ITM PE"
            elif raw_bull_retest:
                sig_name, sig_side, strike_hint = "RETEST ▲", "BULL", "ATM CE"
            elif raw_bear_retest:
                sig_name, sig_side, strike_hint = "RETEST ▼", "BEAR", "ATM PE"
            elif raw_bull_shelf:
                sig_name, sig_side, strike_hint = "SHELF ▲", "BULL", "ATM CE"
            elif raw_bear_shelf:
                sig_name, sig_side, strike_hint = "SHELF ▼", "BEAR", "ATM PE"
            elif raw_bull_dir:
                sig_name, sig_side, strike_hint = "DIR ▲", "BULL", "ATM CE"
            elif raw_bear_dir:
                sig_name, sig_side, strike_hint = "DIR ▼", "BEAR", "ATM PE"

            if raw_bull_sweep and sig_name and "SWEEP" in sig_name:
                if sw_pdl:
                    pdl_arm = False
                if sw_pdc_b:
                    pdc_bull_arm = False
                if sw_orl:
                    orl_arm = False
            if raw_bear_sweep and sig_name and "SWEEP" in sig_name:
                if sw_pdh:
                    pdh_arm = False
                if sw_pdc_s:
                    pdc_bear_arm = False
                if sw_orh:
                    orh_arm = False

            if sig_name and "WAIT PAUSE" not in sig_name:
                last_sig_bar = i

        # --- Targets, Broken-Zone Next Stop & R:R ---
        min_space_gap = max(eff_buf + 10.0, avg_bar)
        next_res = nearest_above(c, min_space_gap, [near_maj_sup, near_30_sup, pdh, pdc, orh, pdh2])
        next_sup = nearest_below(c, min_space_gap, [near_maj_dem, near_30_dem, pdl, pdc, orl, pdl2])
        max_scan = adr5 * CFG["max_stop_adr"] if (adr5 and adr5 > 0) else None

        zone_break_event = None
        if broke_sup_bar:
            zone_break_dir = 1
            zone_break_bar = i
            zone_stop_reached = False
            cand = (next_res - eff_buf) if next_res is not None else None
            ok = (max_scan is None) or (cand is not None and (cand - c) <= max_scan)
            zone_next_stop = cand if ok else None
            zone_stop_open_sky = zone_next_stop is None
            zone_break_event = "SUPPLY BROKEN ↑"
        elif broke_dem_bar:
            zone_break_dir = -1
            zone_break_bar = i
            zone_stop_reached = False
            cand = (next_sup + eff_buf) if next_sup is not None else None
            ok = (max_scan is None) or (cand is not None and (c - cand) <= max_scan)
            zone_next_stop = cand if ok else None
            zone_stop_open_sky = zone_next_stop is None
            zone_break_event = "DEMAND BROKEN ↓"

        if zone_break_dir == 1 and zone_next_stop is not None and h >= zone_next_stop:
            zone_stop_reached = True
        if zone_break_dir == -1 and zone_next_stop is not None and l <= zone_next_stop:
            zone_stop_reached = True
        if zone_break_bar is not None and (i - zone_break_bar) > CFG["next_stop_bars"] and zone_stop_reached:
            zone_break_dir = 0
            zone_next_stop = None

        target_px = (next_res - eff_buf) if (struct_dir == 1 and next_res is not None) else (
            (next_sup + eff_buf) if (struct_dir == -1 and next_sup is not None) else None
        )
        risk_pts = abs(c - active_stop) if active_stop is not None else None
        reward_pts = abs(target_px - c) if target_px is not None else None
        rr_ratio = (reward_pts / risk_pts) if (risk_pts and risk_pts > 0 and reward_pts is not None) else None

        regime_txt = (
            "OPENING RANGE" if not or_locked else
            "LATE SESSION LOCK" if past_cutoff else
            "WHIPSAW (2-WAY)" if is_whipsaw else
            "EXTREME ADR (TREND)" if fuel_hard_cap else
            "EXHAUSTED / FLAT" if (fuel_spent and is_chop) else
            "TREND UP (GRIND)" if is_grind_up else
            "TREND DN (GRIND)" if is_grind_dn else
            "ROTATION / CHOP" if is_chop else
            "TREND UP (HH/HL)" if struct_dir == 1 else
            "TREND DN (LH/LL)" if struct_dir == -1 else "BALANCED RANGE"
        )
        zone_txt = (
            "IN 75M DEMAND" if in_maj_dem else
            "IN 75M SUPPLY" if in_maj_sup else
            "IN 30M DEMAND" if in_30_dem else
            "IN 30M SUPPLY" if in_30_sup else "CLEAR AIR"
        )

        snap = {
            "symbol": sym_cfg["name"],
            "bar_open": ts,
            "bar_close": ts + timedelta(minutes=5),
            "close": float(c),
            "signal": sig_name,
            "side": sig_side,
            "strike_hint": strike_hint,
            "zone_break_event": zone_break_event,
            "regime": regime_txt,
            "htf_zone": zone_txt,
            "adr_pct": adr_used_pct,
            "stop": active_stop,
            "risk_pts": risk_pts,
            "target": target_px,
            "reward_pts": reward_pts,
            "rr": rr_ratio,
            "next_stop": zone_next_stop,
            "next_stop_open_sky": zone_stop_open_sky,
            "past_cutoff": past_cutoff,
        }

        if i >= n - 2 and (sig_name or zone_break_event):
            recent_signals.append(snap)
        if i == n - 1:
            latest_snapshot = snap

    return {"latest": latest_snapshot, "recent": recent_signals}


# ============================================================================
# MESSAGE FORMATTER & MAIN RUNNER
# ============================================================================
def format_alert(snap: dict, confluence: bool = False) -> str:
    header_tag = "🔥 <b>DUAL CONFLUENCE (NIFTY + SENSEX)</b>\n" if confluence else ""
    sig_label = snap["signal"] or snap["zone_break_event"] or "STATUS CHECK"
    bar_str = snap["bar_close"].strftime("%H:%M IST")

    stop_str = f"{snap['stop']:.1f} ({snap['risk_pts']:.0f} pts)" if snap["stop"] is not None else "—"
    tgt_str = f"{snap['target']:.1f} ({snap['reward_pts']:.0f} pts)" if snap["target"] is not None else "OPEN SKY"
    if snap["rr"] is not None:
        rr_flag = "OK ✅" if snap["rr"] >= CFG["min_rr"] else "TIGHT ⚠️"
        rr_str = f"1:{snap['rr']:.1f} ({rr_flag})"
    else:
        rr_str = "—"

    adr_str = f"{snap['adr_pct']:.0f}%" if snap["adr_pct"] is not None else "CALIBRATING"
    if snap["next_stop"] is not None:
        ns_str = f"{snap['next_stop']:.1f}"
    elif snap["next_stop_open_sky"]:
        ns_str = "OPEN SKY (NO WALL)"
    else:
        ns_str = "—"

    lines = [
        f"{header_tag}<b>PPA v4.8.2 — {snap['symbol']} 5m ({bar_str})</b>",
        f"Signal: <b>{sig_label}</b>" + (f"  |  Play: <b>{snap['strike_hint']}</b>" if snap["strike_hint"] else ""),
        f"Spot Close: <code>{snap['close']:.2f}</code>",
        f"Regime: {snap['regime']}  |  Zone: {snap['htf_zone']}",
        f"ADR Fuel: <b>{adr_str}</b>  |  Space (R:R): <b>{rr_str}</b>",
        f"Struct Stop: <code>{stop_str}</code>",
        f"Fixed Target: <code>{tgt_str}</code>",
        f"Next Stop: <code>{ns_str}</code>",
        "",
        "<i>Checklist: Verify chart on Dhan before placing 1-lot limit order. Cutoff 14:45 IST.</i>",
    ]
    return "\n".join(lines)


def main() -> None:
    now_ist = datetime.now(IST)
    print(f"[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] Running PPA v4.8.2 scanner...")

    # Skip weekends / outside market hours unless manually forced
    if not CFG["force_report"]:
        if now_ist.weekday() >= 5:
            print("Weekend — exiting.")
            return
        cur_min = now_ist.hour * 60 + now_ist.minute
        if cur_min < (9 * 60 + 29) or cur_min > (14 * 60 + 50):
            print("Outside active alert window (09:30–14:45 IST) — exiting.")
            return

    smart_api = login_smartapi()
    results: Dict[str, dict] = {}

    for sym in SYMBOLS:
        df = fetch_5m_candles(smart_api, sym["exchange"], sym["token"])
        if df.empty:
            print(f"{sym['name']}: empty dataframe.")
            continue
        results[sym["name"]] = evaluate_ppa(df, sym)
        time.sleep(0.5)

    # Check dual-index directional confluence across the last 2 closed 5m bars
    sides_seen: Dict[str, set] = {"BULL": set(), "BEAR": set()}
    for name, res in results.items():
        for ev in res["recent"]:
            if ev["side"] in sides_seen and ev["signal"] and "DIR" not in ev["signal"]:
                sides_seen[ev["side"]].add(name)

    sent_count = 0
    for name, res in results.items():
        snap = res["latest"]
        if not snap:
            continue

        age_sec = (now_ist - snap["bar_close"]).total_seconds()
        is_fresh = 0 <= age_sec <= CFG["fresh_window_sec"]

        if CFG["force_report"]:
            send_telegram(format_alert(snap, confluence=False))
            sent_count += 1
            continue

        has_actionable_sig = False
        if snap["signal"]:
            if "DIR" in snap["signal"] and not CFG["alert_dir"]:
                has_actionable_sig = False
            else:
                has_actionable_sig = True
        if snap["zone_break_event"]:
            has_actionable_sig = True

        if not (is_fresh and has_actionable_sig and not snap["past_cutoff"]):
            print(f"{name}: No fresh alert (bar_close={snap['bar_close'].strftime('%H:%M')}, age={age_sec:.0f}s, sig={snap['signal']}).")
            continue

        if (not CFG["alert_tight_rr"]) and snap["rr"] is not None and snap["rr"] < CFG["min_rr"] and not snap["zone_break_event"]:
            print(f"{name}: Skipped tight R:R signal ({snap['rr']:.2f}).")
            continue

        is_conf = snap["side"] in sides_seen and len(sides_seen[snap["side"]]) >= 2
        send_telegram(format_alert(snap, confluence=is_conf))
        sent_count += 1

    print(f"Done. Alerts sent: {sent_count}")


if __name__ == "__main__":
    main()
