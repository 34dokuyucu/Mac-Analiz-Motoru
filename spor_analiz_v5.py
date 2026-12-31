import streamlit as st
from PIL import Image
import google.generativeai as genai
import numpy as np
import pandas as pd
import sqlite3
import datetime

st.set_page_config(
    page_title="Spor Analiz Motoru v10.5",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    .main { background-color: #0b0f19; color: #f8fafc; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; flex-wrap: wrap; }
    .stTabs [data-baseweb="tab"] {
        height: 50px; background-color: #1e293b; border-radius: 10px 10px 0px 0px;
        padding: 10px 16px; font-size: 14px; font-weight: bold; color: #cbd5e1;
    }
    .stTabs [aria-selected="true"] { background-color: #00c853 !important; color: #ffffff !important; }
    .header-box {
        padding: 18px 22px; border-radius: 12px;
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border-left: 6px solid #00e676; margin-bottom: 16px;
    }
    </style>
""", unsafe_allow_html=True)

DB_FILE = "quant_bet_tracker_v10.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "CREATE TABLE IF NOT EXISTS predictions ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, sport TEXT, league TEXT, "
        "match_name TEXT, market TEXT, odds REAL, win_prob REAL, trap_score INTEGER, "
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

def load_predictions_df():
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)
    conn.close()
    return df

init_db()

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
    recent_scores, team_pace, opp_pace, opp_def_rating, line, is_over,
    opening_odds, current_odds, missing_usage_pct, three_pt_reliance,
    rest_days, h2h_avg_margin, simulations=10000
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

    sim_results = np.maximum(np.random.normal(loc=projected_mean, scale=adjusted_std, size=simulations), 0)
    win_prob = float(np.mean(sim_results > line) if is_over else np.mean(sim_results < line))
    implied_prob = 1.0 / current_odds
    edge = (win_prob - implied_prob) * 100.0
    kelly_pct = kelly_criterion(win_prob, current_odds)

    trap_score = 0
    warnings = list()
    if is_over and (raw_avg > line + 1.5) and (projected_mean - line < 1.0):
        trap_score += 35
        warnings.append(f"TARİHİ SERİ TUZAĞI: Eski ort. ({raw_avg:.1f}) yüksek ama güncel beklenti ({projected_mean:.1f}) barem ({line}) sınırında.")
    if opp_pace < 75.0 and team_pace > 80.0:
        trap_score += 25
        warnings.append(f"TEMPO BOĞULMASI: Rakip oyunu yavaşlatıyor (Pace: {opp_pace}).")
    if current_odds - opening_odds >= 0.12:
        trap_score += 25
        warnings.append(f"TERS ORAN HAREKETİ: Oran {opening_odds} -> {current_odds} yükseldi.")
    if abs(h2h_avg_margin) >= 20.0:
        trap_score += 20
        warnings.append(f"H2H FARK REHAVETİ: Önceki maçlarda ort. {abs(h2h_avg_margin):.0f} fark oluşmuş.")
    if missing_usage_pct >= 20.0:
        trap_score += 25
        warnings.append(f"KADRO KAYBI: Hücumların %{missing_usage_pct:.0f}'ini kullanan skorer eksik.")
    if three_pt_reliance >= 0.42:
        trap_score += 15
        warnings.append("YÜKSEK ÜÇLÜK VARYANSI: Dış şut bağımlılığı yüksek.")

    return {
        "ewma_score": round(ewma_score, 2), "projected_mean": round(projected_mean, 2),
        "win_prob": round(win_prob * 100.0, 1), "edge": round(edge, 1),
        "kelly_pct": kelly_pct, "trap_score": min(100, trap_score),
        "warnings": warnings, "sim_distribution": sim_results
    }

def run_football_quant_sim(
    home_xg_list, away_xg_list, home_xga_avg, away_xga_avg,
    home_actual_goals_avg, away_actual_goals_avg, line, is_over,
    opening_odds, current_odds, glicko_uncertainty, simulations=10000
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
    kelly_pct = kelly_criterion(win_prob, current_odds)

    trap_score = 0
    warnings = list()
    if home_overperf > 0.50 or away_overperf > 0.50:
        trap_score += 30
        warnings.append("xG BİTİRİCİLİK SAPMASI: xG beklentisinin çok üzerinde gol atılmış.")
    if glicko_uncertainty >= 75:
        trap_score += 25
        warnings.append(f"GLICKO-2 BELİRSİZLİK ({glicko_uncertainty}/100): Kadro/form istikrarsız.")
    if current_odds - opening_odds >= 0.12:
        trap_score += 25
        warnings.append(f"TERS ORAN HAREKETİ: Oran {opening_odds} -> {current_odds} yükseldi.")

    return {
        "total_xg": round(lambda_home + lambda_away, 2), "btts_prob": round(btts_prob, 1),
        "win_prob": round(win_prob * 100.0, 1), "edge": round(edge, 1),
        "kelly_pct": kelly_pct, "trap_score": min(100, trap_score),
        "warnings": warnings, "sim_distribution": tot_sim
    }

BASKETBALL_PROMPT = """[BASKETBOL KUANTUM ANALİZ VE TUZAK MOTORU v10.5]
Yüklenen bültendeki TÜM basketbol maçlarını lig lig ayır, internet aramasıyla sakat/kadro dışı oyuncuları doğrula, 40 dk / 48 dk süre farkını ve Tempo (Pace) daralmasını kontrol et. Her maç için Güven Skoru (X.X/10), Tuzak Riski (%XX), Ana Tercih, Tahmini Periyot & Maç Skoru ve tek cümlelik Kuantum Gerekçe yaz. En sona Banko 3'lü ve Tuzak Maçları ekle."""

FOOTBALL_PROMPT = """[FUTBOL xG, DIXON-COLES VE DEVRE ANALİZ MOTORU v10.5]
Yüklenen bültendeki TÜM futbol maçlarını lig lig ayır, internet aramasıyla sakat/cezalı oyuncuları doğrula, xG sapmalarını ve 0-0 / 1-0 düşük skor ihtimallerini kontrol et. Her maç için Güven Skoru (X.X/10), Tuzak Riski (%XX), Ana Tercih, Tahmini xG, İY/MS Skoru ve Kuantum Gerekçe yaz. En sona Banko 3'lü ve Tuzak Maçları ekle."""

LIVE_INPLAY_PROMPT = """[CANLI MAÇ MOMENTUM VE FAUL ANALİZİ v10.5]
Yüklenen canlı maç ekran görüntüsünü incele: kalan sürede gereken sayı/gol hızını (PPM/GPM), erken faul/kart problemine giren yıldız oyuncuları ve en mantıklı canlı baremi hesapla."""

st.markdown('<div class="header-box"><h2 style="margin:0; color:#00e676;">🏆 Spor Analiz Motoru v10.5 Omega</h2><p style="margin:4px 0 0 0; color:#cbd5e1;">Canlı Kadro • Monte Carlo • EWMA • Dixon-Coles • Kombine Risk & Kasa Günlüğü</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Motor Ayarları")
    default_key = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
    api_key = st.text_input("Google Gemini API Anahtarı", value=default_key, type="password")
    model_secimi = st.selectbox("Model", ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"], index=0)
    use_web_search = st.checkbox("🌐 Canlı Kadro Web Taraması", value=True)
    sim_sayisi = st.slider("Monte Carlo Simülasyon", 5000, 50000, 10000, 5000)

def run_gemini_vision(prompt_text, images, extra_note=""):
    genai.configure(api_key=api_key)
    final_prompt = prompt_text + (f"\nEK TALİMAT: {extra_note}" if extra_note else "")
    payload = [final_prompt] + images
    if use_web_search:
        try:
            return genai.GenerativeModel(model_secimi, tools="google_search_retrieval").generate_content(payload).text
        except Exception:
            return genai.GenerativeModel(model_secimi).generate_content(payload).text
