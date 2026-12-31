import streamlit as st
from PIL import Image
import google.generativeai as genai
import numpy as np
import pandas as pd
import requests
import sqlite3
import json
import re
import datetime

# ==============================================================================
# 1. SAYFA AYARLARI VE PROFESYONEL KARANLIK TEMA
# ==============================================================================
st.set_page_config(
    page_title="Spor Analiz Motoru v10.4 Omega Final",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="collapsed"
)

CSS_STYLES = (
    "<style>"
    ".main { background-color: #0b0f19; color: #f8fafc; }"
    ".stTabs [data-baseweb='tab-list'] { gap: 8px; flex-wrap: wrap; }"
    ".stTabs [data-baseweb='tab'] {"
    "    height: 50px; background-color: #1e293b; border-radius: 10px 10px 0px 0px;"
    "    padding: 10px 16px; font-size: 14px; font-weight: bold; color: #cbd5e1;"
    "}"
    ".stTabs [aria-selected='true'] { background-color: #00c853 !important; color: #ffffff !important; }"
    ".header-box {"
    "    padding: 18px 22px; border-radius: 12px;"
    "    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);"
    "    border-left: 6px solid #00e676; margin-bottom: 16px;"
    "    box-shadow: 0 4px 12px rgba(0,0,0,0.3);"
    "}"
    "</style>"
)
st.markdown(CSS_STYLES, unsafe_allow_html=True)

# ==============================================================================
# 2. KALICI PERFORMANS VE KASA GÜNLÜĞÜ (SQLite)
# ==============================================================================
DB_FILE = "quant_bet_tracker_v10.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "CREATE TABLE IF NOT EXISTS predictions ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "created_at TEXT, sport TEXT, league TEXT, match_name TEXT, "
        "market TEXT, odds REAL, win_prob REAL, trap_score INTEGER, "
        "stake_pct REAL, status TEXT DEFAULT 'BEKLEMEDE')"
    )
    conn.commit()
    conn.close()

def add_prediction_to_db(sport, league, match_name, market, odds, win_prob, trap_score, stake_pct):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    c.execute(
        "INSERT INTO predictions (created_at, sport, league, match_name, market, odds, win_prob, trap_score, stake_pct) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (now, sport, league, match_name, market, odds, win_prob, trap_score, stake_pct)
    )
    conn.commit()
    conn.close()

def update_prediction_status(pred_id, new_status):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("UPDATE predictions SET status = ? WHERE id = ?", (new_status, pred_id))
    conn.commit()
    conn.close()

def load_predictions_df():
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)
    conn.close()
    return df

init_db()

# ==============================================================================
# 3. HARİCİ VERİ SAĞLAYICI KATMANI (API-SPORTS TAM UÇ NOKTALARI)
# ==============================================================================
def fetch_api_sports_team_stats(sport: str, team_name: str, api_sports_key: str) -> dict:
    if not api_sports_key or not team_name.strip():
        return {"ok": False, "msg": "API-Sports anahtarı veya takım adı eksik."}
    try:
        headers = {"x-apisports-key": api_sports_key}
        if sport == "football":
            endpoint = "https://" + "v3.football.api-sports.io/teams"
            resp = requests.get(endpoint, headers=headers, params={"search": team_name.strip()}, timeout=10)
            data = resp.json()
            if data.get("response"):
                t_info = data["response"][0]["team"]
                return {"ok": True, "team_id": t_info["id"], "name": t_info["name"], "country": t_info.get("country", "")}
            return {"ok": False, "msg": "Futbol takımı bulunamadı."}
        else:
            endpoint = "https://" + "v1.basketball.api-sports.io/teams"
            resp = requests.get(endpoint, headers=headers, params={"search": team_name.strip()}, timeout=10)
            data = resp.json()
            if data.get("response"):
                t_info = data["response"][0]
                return {"ok": True, "team_id": t_info["id"], "name": t_info["name"], "country": t_info.get("country", {}).get("name", "")}
            return {"ok": False, "msg": "Basketbol takımı bulunamadı."}
    except Exception as e:
        return {"ok": False, "msg": f"Bağlantı hatası: {str(e)}"}

# ==============================================================================
# 4. MATEMATİKSEL MOTOR: MONTE CARLO, EWMA, DIXON-COLES, NEGATİF BİNOM, KELLY
# ==============================================================================
def calculate_ewma(scores: list, alpha: float = 0.40) -> float:
    if not scores:
        return 0.0
    ewma = float(scores[0])
    for s in scores[1:]:
        ewma = alpha * float(s) + (1.0 - alpha) * ewma
    return ewma

def kelly_criterion(win_prob: float, odds: float, fraction: float = 0.25) -> float:
    if odds <= 1.0 or win_prob <= 0.0:
        return 0.0
    b = odds - 1.0
    p = win_prob
    q = 1.0 - p
    full_kelly = ((b * p) - q) / b
    return max(0.0, round(full_kelly * fraction * 100.0, 2))

def run_basketball_quant_sim(
    recent_scores: list,
    team_pace: float,
    opp_pace: float,
    opp_def_rating: float,
    line: float,
    is_over: bool,
    opening_odds: float,
    current_odds: float,
    missing_usage_pct: float,
    three_pt_reliance: float,
    rest_days: int,
    h2h_avg_margin: float,
    simulations: int = 10000
):
    np.random.seed(42)
    ewma_score = calculate_ewma(recent_scores, alpha=0.40)
    raw_avg = float(np.mean(recent_scores))
    std_dev = float(np.std(recent_scores)) if len(recent_scores) > 1 else 4.0

    expected_pace = (team_pace * 0.55) + (opp_pace * 0.45)
    pace_factor = expected_pace / 80.0
    def_factor = opp_def_rating / 105.0
    usage_penalty = 1.0 - (missing_usage_pct / 100.0) * 0.35
    fatigue_penalty = 0.95 if rest_days <= 2 else 1.0

    projected_mean = ewma_score * pace_factor * def_factor * usage_penalty * fatigue_penalty

    volatility_mult = 1.0 + max(0.0, (three_pt_reliance - 0.33) * 1.6)
    adjusted_std = max(2.5, std_dev * volatility_mult)

    sim_results = np.random.normal(loc=projected_mean, scale=adjusted_std, size=simulations)
    sim_results = np.maximum(sim_results, 0)

    win_prob = float(np.mean(sim_results > line) if is_over else np.mean(sim_results < line))
    implied_prob = 1.0 / current_odds
    edge = (win_prob - implied_prob) * 100.0
    kelly_pct = kelly_criterion(win_prob, current_odds)

    trap_score = 0
    warnings = list()

    if is_over and (raw_avg > line + 1.5) and (projected_mean - line < 1.0):
        trap_score += 35
        warnings.append(
            f"TARİHİ SERİ TUZAĞI: Eski ortalama ({raw_avg:.1f}) yüksek görünse de tempo/savunma "
            f"düzeltmeli beklenti ({projected_mean:.1f}) barem ({line}) sınırına geriledi."
        )
    if opp_pace < 75.0 and team_pace > 80.0:
        trap_score += 25
        warnings.append(f"TEMPO BOĞULMASI: Rakip oyunu yavaşlatıyor (Pace: {opp_pace}). Hücum sayısı azalacak.")
    if current_odds - opening_odds >= 0.12:
        trap_score += 25
        warnings.append(f"TERS ORAN HAREKETİ (CLV): Oran {opening_odds} -> {current_odds} yükseldi; piyasa karşı tarafa kayıyor.")
    if abs(h2h_avg_margin) >= 20.0:
        trap_score += 20
        warnings.append(f"H2H FARK REHAVETİ: Önceki maçlarda ortalama {abs(h2h_avg_margin):.0f} sayı fark oluşmuş; rehavet riski yüksek.")
    if missing_usage_pct >= 20.0:
        trap_score += 25
        warnings.append(f"KADRO KULLANIM KAYBI: Takımın hücumlarının %{missing_usage_pct:.0f}'ini kullanan skorer eksik.")
    if three_pt_reliance >= 0.42:
        trap_score += 15
        warnings.append("YÜKSEK ÜÇLÜK VARYANSI: Şut yüzdesi düşerse skor aniden çökebilir.")

    return {
        "ewma_score": round(ewma_score, 2),
        "projected_mean": round(projected_mean, 2),
        "adjusted_std": round(adjusted_std, 2),
        "win_prob": round(win_prob * 100.0, 1),
        "implied_prob": round(implied_prob * 100.0, 1),
        "edge": round(edge, 1),
        "kelly_pct": kelly_pct,
        "trap_score": min(100, trap_score),
        "warnings": warnings,
        "sim_distribution": sim_results
    }

def run_football_quant_sim(
    home_xg_list: list,
    away_xg_list: list,
    home_xga_avg: float,
    away_xga_avg: float,
    home_actual_goals_avg: float,
    away_actual_goals_avg: float,
    line: float,
    is_over: bool,
    opening_odds: float,
    current_odds: float,
    glicko_uncertainty: float,
    simulations: int = 10000
):
    np.random.seed(42)
    home_ewma_xg = calculate_ewma(home_xg_list, alpha=0.40)
    away_ewma_xg = calculate_ewma(away_xg_list, alpha=0.40)

    home_overperf = home_actual_goals_avg - home_ewma_xg
    away_overperf = away_actual_goals_avg - away_ewma_xg

    adj_home_xg = home_ewma_xg - (home_overperf * 0.25 if home_overperf > 0.4 else 0.0)
    adj_away_xg = away_ewma_xg - (away_overperf * 0.25 if away_overperf > 0.4 else 0.0)

    lambda_home = ((adj_home_xg + away_xga_avg) / 2.0) * 1.07
    lambda_away = ((adj_away_xg + home_xga_avg) / 2.0) * 0.95

    h_sim = np.random.poisson(lam=max(0.1, lambda_home), size=simulations)
    a_sim = np.random.poisson(lam=max(0.1, lambda_away), size=simulations)

    for i in range(simulations):
        if h_sim[i] == 1 and a_sim[i] == 0 and np.random.rand() < 0.05:
            h_sim[i] = 0

    tot_sim = h_sim + a_sim
    win_prob = float(np.mean(tot_sim > line) if is_over else np.mean(tot_sim < line))
    btts_prob = float(np.mean((h_sim > 0) & (a_sim > 0))) * 100.0
    implied_prob = 1.0 / current_odds
    edge = (win_prob - implied_prob) * 100.0
