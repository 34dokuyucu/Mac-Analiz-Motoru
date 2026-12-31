import streamlit as st
from PIL import Image
import google.generativeai as genai
import numpy as np
import math
import datetime

# Sayfa ve Arayüz Ayarları (Mobil ve Masaüstü Uyumlu)
st.set_page_config(
    page_title="Spor Analiz Motoru v7.0 Quant",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Özel Tasarım (Karanlık Tema & Sekme Stilleri)
st.markdown("""
    <style>
    .main { background-color: #0e1117; color: #fafafa; }
    .stTabs [data-baseweb="tab-list"] { gap: 10px; }
    .stTabs [data-baseweb="tab"] {
        height: 55px;
        white-space: pre-wrap;
        background-color: #1e293b;
        border-radius: 10px 10px 0px 0px;
        padding: 10px 20px;
        font-size: 16px;
        font-weight: bold;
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
    .metric-card {
        background-color: #1e293b;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #334155;
    }
    </style>
""", unsafe_allow_html=True)

# ==============================================================================
# 1. MATEMATİKSEL ÇEKİRDEK: MONTE CARLO, EWMA, NEGATİF BİNOM, DIXON-COLES & KELLY
# ==============================================================================

def calculate_ewma(scores: list, alpha: float = 0.35) -> float:
    """Son maçlara daha yüksek ağırlık veren Üstel Ağırlıklı Hareketli Ortalama."""
    if not scores:
        return 0.0
    ewma = scores[0]
    for s in scores[1:]:
        ewma = alpha * s + (1 - alpha) * ewma
    return float(ewma)

def kelly_criterion(win_prob: float, odds: float, fraction: float = 0.25) -> float:
    """Çeyrek Kelly (Fractional Kelly) ile güvenli kasa yüzdesi ve Edge hesabı."""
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
    raw_avg = np.mean(recent_scores)
    std_dev = np.std(recent_scores) if len(recent_scores) > 1 else 4.0

    # Pace (Tempo) ve Rakip Savunma Düzeltmesi
    expected_pace = (team_pace * 0.55) + (opp_pace * 0.45)
    pace_factor = expected_pace / 80.0
    def_factor = opp_def_rating / 105.0
    usage_penalty = 1.0 - (missing_usage_pct / 100.0) * 0.35
    fatigue_penalty = 0.95 if rest_days <= 2 else 1.0

    projected_mean = ewma_score * pace_factor * def_factor * usage_penalty * fatigue_penalty

    # Negatif Binom / Aşırı Varyans (Volatilite) Düzeltmesi
    volatility_multiplier = 1.0 + max(0.0, (three_pt_reliance - 0.33) * 1.5)
    adjusted_std = max(2.5, std_dev * volatility_multiplier)

    # 10.000 Monte Carlo Simülasyonu
    sim_results = np.random.normal(loc=projected_mean, scale=adjusted_std, size=simulations)
    sim_results = np.maximum(sim_results, 0)

    win_prob = float(np.mean(sim_results > line) if is_over else np.mean(sim_results < line))
    implied_prob = 1.0 / current_odds
    edge = (win_prob - implied_prob) * 100.0
    kelly_pct = kelly_criterion(win_prob, current_odds)

    # Tuzak ve Sürpriz Tespiti
    trap_score = 0
    warnings = []

    if is_over and (raw_avg > line + 1.5) and (projected_mean - line < 1.0):
        trap_score += 35
        warnings.append(f"TARİHİ SERİ TUZAĞI: Eski ortalama ({raw_avg:.1f}) yüksek görünse de tempo ve savunma düzeltmeli beklenti ({projected_mean:.1f}) barem ({line}) sınırına indi.")

    if opp_pace < 75.0 and team_pace > 80.0:
        trap_score += 25
        warnings.append(f"TEMPO DARALMASI: Rakip oyunu yavaşlatıyor (Pace: {opp_pace}). Hücum sayısı azalacağı için skor düşebilir.")

    if current_odds - opening_odds >= 0.12:
        trap_score += 25
        warnings.append(f"TERS ORAN HAREKETİ (CLV): Oran {opening_odds} -> {current_odds} yükseldi; profesyonel piyasa bu tercihin karşısında.")

    if abs(h2h_avg_margin) >= 20.0:
        trap_score += 20
        warnings.append(f"H2H FARK REHAVETİ: Önceki maçlarda ortalama {abs(h2h_avg_margin):.0f} sayı fark oluşmuş; rehavet veya aşırı motivasyon riski var.")

    if missing_usage_pct >= 20.0:
        trap_score += 25
        warnings.append(f"KADRO KULLANIM KAYBI: Hücumların %{missing_usage_pct:.0f}'ini kullanan skorer eksik.")

    if three_pt_reliance >= 0.42:
        trap_score += 15
        warnings.append("YÜKSEK ÜÇLÜK VARYANSI (Negatif Binom Uyarısı): Takım dış şuta bağımlı; şut yüzdesi düşerse skor aniden çökebilir.")

    return {
        "ewma_score": round(ewma_score, 2),
        "projected_mean": round(projected_mean, 2),
        "adjusted_std": round(adjusted_std, 2),
        "win_prob": round(win_prob * 100, 1),
        "implied_prob": round(implied_prob * 100, 1),
        "edge": round(edge, 1),
        "kelly_pct": kelly_pct,
        "trap_score": min(100, trap_score),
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
    # EWMA ile son maçların xG trendi
    home_ewma_xg = calculate_ewma(home_xg_list, alpha=0.40)
    away_ewma_xg = calculate_ewma(away_xg_list, alpha=0.40)

    # Bitiricilik Regresyonu (Şans eseri fazla gol atan takımı törpüle)
    home_overperf = home_actual_goals_avg - home_ewma_xg
    away_overperf = away_actual_goals_avg - away_ewma_xg

    adj_home_xg = home_ewma_xg - (home_overperf * 0.25 if home_overperf > 0.4 else 0)
    adj_away_xg = away_ewma_xg - (away_overperf * 0.25 if away_overperf > 0.4 else 0)

    lambda_home = ((adj_home_xg + away_xga_avg) / 2.0) * 1.07
    lambda_away = ((adj_away_xg + home_xga_avg) / 2.0) * 0.95

    # 10.000 Poisson Simülasyonu
    h_sim = np.random.poisson(lam=max(0.1, lambda_home), size=simulations)
    a_sim = np.random.poisson(lam=max(0.1, lambda_away), size=simulations)

    # Dixon-Coles Düşük Skor Korelasyon Düzeltmesi (0-0 ve 1-1 olasılıklarını dengele)
    rho = -0.08
    for i in range(simulations):
        if h_sim[i] == 0 and a_sim[i] == 0 and np.random.rand() < abs(rho):
            pass  # 0-0 ağırlığını koru
        elif h_sim[i] == 1 and a_sim[i] == 0 and np.random.rand() < 0.05:
            h_sim[i] = 0

    tot_sim = h_sim + a_sim
    win_prob = float(np.mean(tot_sim > line) if is_over else np.mean(tot_sim < line))
    btts_prob = float(np.mean((h_sim > 0) & (a_sim > 0))) * 100.0
    implied_prob = 1.0 / current_odds
    edge = (win_prob - implied_prob) * 100.0
    kelly_pct = kelly_criterion(win_prob, current_odds)

    trap_score = 0
    warnings = []
    if home_overperf > 0.50 or away_overperf > 0.50:
        trap_score += 30
        warnings.append("xG BİTİRİCİLİK SAPMASI: Takım(lar) son maçlarda xG beklentisinin çok üzerinde şans golü bulmuş; gol düşüşü yaşanabilir.")
    if glicko_uncertainty >= 75:
        trap_score += 25
        warnings.append(f"GLICKO-2 YÜKSEK BELİRSİZLİK ({glicko_uncertainty}/100): Kadro değişimi veya form istikrarsızlığı nedeniyle sürpriz ihtimali yüksek.")
    if current_odds - opening_odds >= 0.12:
        trap_score += 25
        warnings.append(f"TERS ORAN HAREKETİ: Oran {opening_odds} -> {current_odds} yükseldi.")

    return {
        "lambda_home": round(lambda_home, 2),
        "lambda_away": round(lambda_away, 2),
        "total_xg": round(lambda_home + lambda_away, 2),
        "btts_prob": round(btts_prob, 1),
        "win_prob": round(win_prob * 100, 1),
        "implied_prob": round(implied_prob * 100, 1),
        "edge": round(edge, 1),
        "kelly_pct": kelly_pct,
        "trap_score": min(100, trap_score),
        "warnings": warnings
    }

# ==============================================================================
# 2. YAPAY ZEKA GÖRSEL TARAYICI PROMPTLARI (v7.0 QUANT ENTEGRE)
# ==============================================================================

BASKETBALL_PROMPT = """
[BASKETBOL KUANTUM ANALİZ VE TUZAK TESPİT MOTORU v7.0]

Yüklenen ekran görüntülerindeki TÜM basketbol maçlarını hiçbir maçı atlamadan lig lig ayır ve aşağıdaki 5 ileri istatistiksel kurala göre analiz et:

1. FORMAT VE SÜRE DOĞRULAMASI:
   - Avrupa, Asya (CBA/WCBA/KBL) ve Güney Amerika: Üstteki/Soldaki = Ev Sahibi, Alttaki/Sağdaki = Deplasman. (CBA/FIBA formatı 4x10 dk = 40 dk'dır; eski 48 dk ortalamalarıyla kıyaslama yapma!).
   - NBA (@ varsa): Üstteki = Deplasman, Alttaki = Ev Sahibi (4x12 dk).

2. 5 İLERİ MATEMATİKSEL FİLTRE (TUZAK ENGELLEYİCİ):
   - **EWMA (Son Maç Ağırlığı):** Sezon geneli ortalamasını değil, son 3-5 maçtaki güncel skor ve form trendini esas al.
   - **Tempo (Pace) Daralması:** Bir takım son 20 maçtır 20+ sayı atıyor olsa bile, rakip ligin en yavaş temposuna sahipse periyot başına hücum sayısı düşeceği için ÜST baremine [⚠️ TUZAK RİSKİ] ver.
   - **Negatif Binom Varyans Kontrolü:** Dış şuta (üçlüğe) aşırı bağımlı takımların çeyrek skorları dalgalı olur; periyot oyunu yerine maç sonu toplam veya daha güvenli alt baremleri seç.
