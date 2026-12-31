import streamlit as st
from PIL import Image
from google import genai
from google.genai import types
import numpy as np
import pandas as pd
import sqlite3
import json
import re
import datetime

# ==============================================================================
# 1. SAYFA AYARLARI VE PROFESYONEL KARANLIK TEMA
# ==============================================================================
st.set_page_config(
    page_title="Spor Analiz Motoru v8.0 Enterprise",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    .main { background-color: #0b0f19; color: #f8fafc; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; flex-wrap: wrap; }
    .stTabs [data-baseweb="tab"] {
        height: 52px;
        background-color: #1e293b;
        border-radius: 10px 10px 0px 0px;
        padding: 8px 18px;
        font-size: 15px;
        font-weight: 700;
        color: #cbd5e1;
    }
    .stTabs [aria-selected="true"] {
        background-color: #00c853 !important;
        color: #ffffff !important;
    }
    .header-box {
        padding: 18px;
        border-radius: 12px;
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border-left: 6px solid #00e676;
        margin-bottom: 15px;
    }
    </style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. KALICI VERİTABANI KATMANI (SQLITE BACKTEST & KASA GÜNLÜĞÜ)
# ==============================================================================
DB_FILE = "spor_analiz_v8.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS bets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            sport TEXT,
            league TEXT,
            match_name TEXT,
            selection TEXT,
            odds REAL,
            stake_pct REAL,
            ai_confidence REAL,
            trap_risk INTEGER,
            status TEXT DEFAULT 'BEKLEMEDE'
        )
    """)
    conn.commit()
    conn.close()

def add_bet_to_db(sport, league, match_name, selection, odds, stake_pct, ai_conf, trap_risk):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        INSERT INTO bets (created_at, sport, league, match_name, selection, odds, stake_pct, ai_confidence, trap_risk)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        sport, league, match_name, selection, odds, stake_pct, ai_conf, trap_risk
    ))
    conn.commit()
    conn.close()

def update_bet_status(bet_id, new_status):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("UPDATE bets SET status = ? WHERE id = ?", (new_status, bet_id))
    conn.commit()
    conn.close()

def load_bets_df():
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT * FROM bets ORDER BY id DESC", conn)
    conn.close()
    return df

init_db()

# ==============================================================================
# 3. KUANTUM MATEMATİK ÇEKİRDEĞİ (MONTE CARLO, EWMA, BAYES, Z-SKOR, DIXON-COLES)
# ==============================================================================

def calculate_ewma(scores: list, alpha: float = 0.40) -> float:
    if not scores:
        return 0.0
    ewma = scores[0]
    for s in scores[1:]:
        ewma = alpha * s + (1 - alpha) * ewma
    return float(ewma)

def calculate_z_score_anomaly(scores: list, line: float) -> float:
    """Tarihi serinin kırılma sınırına (Z-skoru) ne kadar yakın olduğunu ölçer."""
    if len(scores) < 2:
        return 0.0
    mean = np.mean(scores)
    std = np.std(scores)
    if std == 0:
        return 0.0
    return float((line - mean) / std)

def bayesian_probability_update(prior_prob: float, trap_score: int, live_momentum_factor: float = 1.0) -> float:
    """
    Bayes Teoremi yaklaşımıyla Monte Carlo ön olasılığını (prior),
    tuzak riski ve canlı maç momentumu kanıtlarıyla (likelihood) günceller.
    """
    prior_prob = np.clip(prior_prob, 0.01, 0.99)
    odds_prior = prior_prob / (1.0 - prior_prob)
    # Tuzak riski yükseldikçe olabilirlik oranını (Likelihood Ratio) aşağı çek
    trap_lr = max(0.35, 1.0 - (trap_score / 130.0))
    posterior_odds = odds_prior * trap_lr * live_momentum_factor
    return float(posterior_odds / (1.0 + posterior_odds))

def kelly_criterion(win_prob: float, odds: float, fraction: float = 0.25) -> float:
    if odds <= 1.0 or win_prob <= 0.0:
        return 0.0
    b = odds - 1.0
    p = win_prob
    q = 1.0 - p
    full_kelly = ((b * p) - q) / b
    return max(0.0, round(full_kelly * fraction * 100, 2))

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
    z_score = calculate_z_score_anomaly(recent_scores, line)

    expected_pace = (team_pace * 0.55) + (opp_pace * 0.45)
    pace_factor = expected_pace / 80.0
    def_factor = opp_def_rating / 105.0
    usage_penalty = 1.0 - (missing_usage_pct / 100.0) * 0.35
    fatigue_penalty = 0.95 if rest_days <= 2 else 1.0

    projected_mean = ewma_score * pace_factor * def_factor * usage_penalty * fatigue_penalty

    # Negatif Binom / Üçlük Varyans Katsayısı
    volatility_multiplier = 1.0 + max(0.0, (three_pt_reliance - 0.33) * 1.5)
    adjusted_std = max(2.5, std_dev * volatility_multiplier)

    sim_results = np.random.normal(loc=projected_mean, scale=adjusted_std, size=simulations)
    sim_results = np.maximum(sim_results, 0)

    raw_mc_prob = float(np.mean(sim_results > line) if is_over else np.mean(sim_results < line))

    # Tuzak Skorlaması
    trap_score = 0
    warnings = []

    if is_over and (raw_avg > line + 1.5) and (projected_mean - line < 1.0):
        trap_score += 35
        warnings.append(f"TARİHİ SERİ TUZAĞI (Z-Skor: {z_score:.2f}): Eski ortalama ({raw_avg:.1f}) yüksek olsa da tempo/savunma beklentisi ({projected_mean:.1f}) barem ({line}) sınırında.")

    if opp_pace < 75.0 and team_pace > 80.0:
        trap_score += 25
        warnings.append(f"TEMPO DARALMASI: Rakip oyunu yavaşlatıyor (Pace: {opp_pace}). Pozisyon sayısı azalacağı için skor düşebilir.")

    if current_odds - opening_odds >= 0.12:
        trap_score += 25
        warnings.append(f"TERS ORAN HAREKETİ (CLV): Oran {opening_odds} -> {current_odds} yükseldi; profesyonel piyasa bu tercihin karşısında.")

    if abs(h2h_avg_margin) >= 20.0:
        trap_score += 20
        warnings.append(f"H2H FARK REHAVETİ: Önceki maçlarda ortalama {abs(h2h_avg_margin):.0f} sayı fark oluşmuş; rehavet/motivasyon tersliği riski var.")

    if missing_usage_pct >= 20.0:
        trap_score += 25
        warnings.append(f"KADRO KULLANIM KAYBI: Hücumların %{missing_usage_pct:.0f}'ini kullanan skorer eksik.")

    if three_pt_reliance >= 0.42:
        trap_score += 15
        warnings.append("YÜKSEK ÜÇLÜK VARYANSI (Negatif Binom): Dış şut yüzdesi düşerse skor aniden çökebilir.")

    trap_score = min(100, trap_score)
    bayesian_prob = bayesian_probability_update(raw_mc_prob, trap_score)
    implied_prob = 1.0 / current_odds
    edge = (bayesian_prob - implied_prob) * 100.0
    kelly_pct = kelly_criterion(bayesian_prob, current_odds)

    return {
        "ewma_score": round(ewma_score, 2),
        "projected_mean": round(projected_mean, 2),
        "z_score": round(z_score, 2),
        "raw_mc_prob": round(raw_mc_prob * 100, 1),
        "bayesian_prob": round(bayesian_prob * 100, 1),
        "implied_prob": round(implied_prob * 100, 1),
        "edge": round(edge, 1),
        "kelly_pct": kelly_pct,
        "trap_score": trap_score,
        "warnings": warnings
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

    adj_home_xg = home_ewma_xg - (home_overperf * 0.25 if home_overperf > 0.4 else 0)
    adj_away_xg = away_ewma_xg - (away_overperf * 0.25 if away_overperf > 0.4 else 0)

    lambda_home = ((adj_home_xg + away_xga_avg) / 2.0) * 1.07
    lambda_away = ((adj_away_xg + home_xga_avg) / 2.0) * 0.95

    h_sim = np.random.poisson(lam=max(0.1, lambda_home), size=simulations)
    a_sim = np.random.poisson(lam=max(0.1, lambda_away), size=simulations)

    # Dixon-Coles Düşük Skor Korelasyon Düzeltmesi
    rho = -0.08
    for i in range(simulations):
        if h_sim[i] == 1 and a_sim[i] == 0 and np.random.rand() < abs(rho) * 0.6:
            h_sim[i] = 0

    tot_sim = h_sim + a_sim
    raw_mc_prob = float(np.mean(tot_sim > line) if is_over else np.mean(tot_sim < line))
    btts_prob = float(np.mean((h_sim > 0) & (a_sim > 0))) * 100.0

    trap_score = 0
    warnings = []
    if home_overperf > 0.50 or away_overperf > 0.50:
        trap_score += 30
        warnings.append("xG BİTİRİCİLİK SAPMASI: Takım(lar) son maçlarda xG beklentisinin üzerinde şans golü bulmuş; regresyon riski var.")
    if glicko_uncertainty >= 70:
        trap_score += 25
