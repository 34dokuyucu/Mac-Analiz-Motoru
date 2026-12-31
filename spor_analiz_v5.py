import streamlit as st
from PIL import Image
import google.generativeai as genai
import numpy as np
import pandas as pd
import sqlite3
import datetime

st.set_page_config(page_title="Spor Analiz Motoru v10.6", page_icon="🏆", layout="wide", initial_sidebar_state="collapsed")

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
    conn.execute(
        "CREATE TABLE IF NOT EXISTS predictions ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, sport TEXT, league TEXT, "
        "match_name TEXT, market TEXT, odds REAL, win_prob REAL, trap_score INTEGER, "
        "stake_pct REAL, status TEXT DEFAULT 'BEKLEMEDE')"
    )
    conn.commit()
    conn.close()

def add_prediction_to_db(sport, league, match_name, market, odds, win_prob, trap_score, stake_pct):
    conn = sqlite3.connect(DB_FILE)
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    conn.execute(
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

def calculate_ewma(scores, alpha=0.40):
    ewma = float(scores[0]) if scores else 0.0
    for s in scores[1:]:
        ewma = alpha * float(s) + (1.0 - alpha) * ewma
    return ewma

def kelly_criterion(win_prob, odds, fraction=0.25):
    if odds <= 1.0 or win_prob <= 0.0:
        return 0.0
    full_kelly = (((odds - 1.0) * win_prob) - (1.0 - win_prob)) / (odds - 1.0)
    return max(0.0, round(full_kelly * fraction * 100.0, 2))

def run_basketball_quant_sim(recent_scores, team_pace, opp_pace, opp_def, line, is_over, op_odds, cur_odds, miss_pct, three_rate, rest_d, h2h_m, sims=10000):
    np.random.seed(42)
    ewma_s = calculate_ewma(recent_scores)
    raw_avg = float(np.mean(recent_scores))
    std_dev = float(np.std(recent_scores)) if len(recent_scores) > 1 else 4.0
    exp_pace = (team_pace * 0.55) + (opp_pace * 0.45)
    proj_mean = ewma_s * (exp_pace / 80.0) * (opp_def / 105.0) * (1.0 - (miss_pct / 100.0) * 0.35) * (0.95 if rest_d <= 2 else 1.0)
    adj_std = max(2.5, std_dev * (1.0 + max(0.0, (three_rate - 0.33) * 1.6)))
    sim_res = np.maximum(np.random.normal(loc=proj_mean, scale=adj_std, size=sims), 0)
    win_p = float(np.mean(sim_res > line) if is_over else np.mean(sim_res < line))
    edge = (win_p - (1.0 / cur_odds)) * 100.0
    trap = 0
    warns = list()
    if is_over and (raw_avg > line + 1.5) and (proj_mean - line < 1.0):
        trap += 35
        warns.append(f"TARİHİ SERİ TUZAĞI: Eski ort. ({raw_avg:.1f}) yüksek ama beklenti ({proj_mean:.1f}) barem ({line}) sınırında.")
    if opp_pace < 75.0 and team_pace > 80.0:
        trap += 25
        warns.append(f"TEMPO BOĞULMASI: Rakip yavaş oynuyor (Pace: {opp_pace}).")
    if cur_odds - op_odds >= 0.12:
        trap += 25
        warns.append(f"TERS ORAN HAREKETİ: Oran {op_odds} -> {cur_odds} yükseldi.")
    if abs(h2h_m) >= 20.0:
        trap += 20
        warns.append(f"H2H FARK REHAVETİ: Önceki maçlarda ort. {abs(h2h_m):.0f} fark oluşmuş.")
    if miss_pct >= 20.0:
        trap += 25
        warns.append(f"KADRO KAYBI: Hücumların %{miss_pct:.0f}'ini kullanan skorer eksik.")
    return {"ewma": round(ewma_s, 2), "mean": round(proj_mean, 2), "prob": round(win_p * 100.0, 1), "edge": round(edge, 1), "kelly": kelly_criterion(win_p, cur_odds), "trap": min(100, trap), "warns": warns, "dist": sim_res}

def run_football_quant_sim(h_xg, a_xg, h_xga, a_xga, h_act, a_act, line, is_over, op_odds, cur_odds, glicko_rd, sims=10000):
    np.random.seed(42)
    h_ewma = calculate_ewma(h_xg)
    a_ewma = calculate_ewma(a_xg)
    h_over = h_act - h_ewma
    a_over = a_act - a_ewma
    lam_h = (((h_ewma - (h_over * 0.25 if h_over > 0.4 else 0.0)) + a_xga) / 2.0) * 1.07
    lam_a = (((a_ewma - (a_over * 0.25 if a_over > 0.4 else 0.0)) + h_xga) / 2.0) * 0.95
    h_sim = np.random.poisson(lam=max(0.1, lam_h), size=sims)
    a_sim = np.random.poisson(lam=max(0.1, lam_a), size=sims)
    tot_sim = h_sim + a_sim
    win_p = float(np.mean(tot_sim > line) if is_over else np.mean(tot_sim < line))
    edge = (win_p - (1.0 / cur_odds)) * 100.0
    trap = (30 if (h_over > 0.5 or a_over > 0.5) else 0) + (25 if glicko_rd >= 75 else 0)
    warns = list()
    if h_over > 0.5 or a_over > 0.5:
        warns.append("xG BİTİRİCİLİK SAPMASI: xG beklentisinin çok üzerinde gol atılmış.")
    if glicko_rd >= 75:
        warns.append("GLICKO-2 BELİRSİZLİK: Kadro veya form istikrarsızlığı yüksek.")
    return {"xg": round(lam_h + lam_a, 2), "prob": round(win_p * 100.0, 1), "edge": round(edge, 1), "kelly": kelly_criterion(win_p, cur_odds), "trap": min(100, trap), "warns": warns, "dist": tot_sim}

BASKETBALL_PROMPT = "[BASKETBOL KUANTUM ANALİZ v10.6] Yüklenen bültendeki TÜM basketbol maçlarını lig lig ayır, internet aramasıyla sakat/kadro dışı oyuncuları kontrol et, 40 dk / 48 dk süre farkını ve Tempo (Pace) daralmasını denetle. Her maç için Güven Skoru (X.X/10), Tuzak Riski (%XX), Ana Tercih, Tahmini Periyot & Maç Skoru ve tek cümlelik Gerekçe yaz. En sona Banko 3'lü ve Tuzak Maçları ekle."
FOOTBALL_PROMPT = "[FUTBOL xG & DEVRE ANALİZ v10.6] Yüklenen bültendeki TÜM futbol maçlarını lig lig ayır, internet aramasıyla sakat/cezalı oyuncuları doğrula, xG sapmalarını ve 0-0 / 1-0 düşük skor ihtimallerini kontrol et. Her maç için Güven Skoru (X.X/10), Tuzak Riski (%XX), Ana Tercih, Tahmini xG, İY/MS Skoru ve Gerekçe yaz. En sona Banko 3'lü ve Tuzak Maçları ekle."
LIVE_PROMPT = "[CANLI MAÇ ANALİZ v10.6] Yüklenen canlı maç ekran görüntüsünü incele: kalan sürede gereken sayı/gol hızını, erken faul/kart problemine giren oyuncuları ve en mantıklı canlı baremi hesapla."

st.markdown('<div class="header-box"><h2 style="margin:0; color:#00e676;">🏆 Spor Analiz Motoru v10.6 Omega</h2><p style="margin:4px 0 0 0; color:#cbd5e1;">Canlı Kadro • Monte Carlo • EWMA • Dixon-Coles • Kombine Risk & Kasa Günlüğü</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Motor Ayarları")
    default_key = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
    api_key = st.text_input("Google Gemini API Anahtarı", value=default_key, type="password")
    model_secimi = st.selectbox("Model", ("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"), index=0)
    use_web = st.checkbox("🌐 Canlı Kadro Web Taraması", value=True)
    sim_n = st.slider("Monte Carlo Simülasyon", 5000, 50000, 10000, 5000)

def ask_gemini(prompt_txt, imgs, note=""):
    genai.configure(api_key=api_key)
    full_p = prompt_txt + (f"\nEK TALİMAT: {note}" if note else "")
    payload = list((full_p,)) + imgs
    if use_web:
        try:
            return genai.GenerativeModel(model_secimi, tools="google_search_retrieval").generate_content(payload).text
        except Exception:
            pass
    return genai.GenerativeModel(model_secimi).generate_content(payload).text

def render_panel(title, icon, prompt_txt, pfx):
    rk = f"rep_{pfx}"
    if rk not in st.session_state:
        st.session_state[rk] = ""
    files = st.file_uploader(f"{icon} {title} Bülten Ekran Görüntüsü Yükleyin", type=("png", "jpg", "jpeg"), accept_multiple_files=True, key=f"u_{pfx}")
    if files:
        imgs = list((Image.open(f) for f in files))
        cols = st.columns(min(len(imgs), 4))
        for idx, im in enumerate(imgs):
            cols[idx % 4].image(im, use_container_width=True)
        nt = st.text_input("Özel Filtre (Opsiyonel)", key=f"n_{pfx}")
        if st.button(f"🚀 {title.upper()} ANALİZİNİ BAŞLAT", key=f"b_{pfx}", use_container_width=True):
            if not api_key:
                st.error("⚠️ Sol üstteki '>>' okundan Google Gemini API Anahtarınızı girin.")
            else:
                with st.spinner("🔍 Maçlar ve canlı kadrolar analiz ediliyor..."):
                    try:
                        st.session_state[rk] = ask_gemini(prompt_txt, imgs, nt)
                    except Exception as e:
                        st.error(f"Hata: {e}")
    if st.session_state[rk]:
        st.markdown(st.session_state[rk])
        st.download_button("📥 Raporu İndir (.txt)", st.session_state[rk], file_name=f"{title}_Analiz.txt", key=f"d_{pfx}", use_container_width=True)

t1, t2, t3, t4, t5, t6 = st.tabs(("🏀 BASKETBOL", "⚽ FUTBOL", "⚡ CANLI MAÇ", "🧮 MONTE CARLO", "🎯 KOMBİNE", "📊 GÜNLÜK"))
with t1:
    render_panel("Basketbol", "🏀", BASKETBALL_PROMPT, "bk")
with t2:
    render_panel("Futbol", "⚽", FOOTBALL_PROMPT, "fb")
with t3:
    lf = st.file_uploader("📸 Canlı Maç Ekranı Yükleyin", type=("png", "jpg", "jpeg"), accept_multiple_files=True, key="lv")
    if lf:
        li = list((Image.open(f) for f in lf))
        qt = st.text_input("Canlı Barem / Soru")
        if st.button("⚡ CANLI ANALİZİ BAŞLAT", use_container_width=True) and api_key:
            with st.spinner("⚡ Hesaplanıyor..."):
                st.markdown(ask_gemini(LIVE_PROMPT, li, qt))
with t4:
    br = st.radio("Branş:", ("Basketbol", "Futbol"), horizontal=True)
    if br == "Basketbol":
        sc_s = st.text_input("Son 5 Skor", "22, 24, 21, 20, 19")
        ln = st.number_input("Barem", value=18.5, step=0.5)
        ov = st.selectbox("Yön", ("ÜST", "ALT")) == "ÜST"
        tp = st.number_input("Takım Pace", value=81.0)
        op = st.number_input("Rakip Pace", value=74.0)
        od = st.number_input("Güncel Oran", value=1.55)
        if st.button("🔬 SİMÜLASYONU ÇALIŞTIR", use_container_width=True):
            r = run_basketball_quant_sim(list((float(x) for x in sc_s.split(","))), tp, op, 98.0, ln, ov, od, od, 15, 0.36, 2, 10.0, sim_n)
            st.session_state["last_sim"] = {"sport": "Basketbol", "league": "Genel", "match_name": "Simülasyon Maçı", "market": f"{ln} {'ÜST' if ov else 'ALT'}", "odds": od, "win_prob": r["prob"], "trap_score": r["trap"], "stake_pct": r["kelly"]}
            c1, c2, c3 = st.columns(3)
            c1.metric("Gerçek Olasılık", f"%{r['prob']}", f"Edge: {r['edge']:+.1f}%")
            c2.metric("Düzeltmeli Beklenti", f"{r['mean']} sayı", f"EWMA: {r['ewma']}")
            c3.metric("Tuzak Puanı", f"{r['trap']}/100", f"Kelly: %{r['kelly']}")
            hv, be = np.histogram(r["dist"], bins=20)
            st.bar_chart(pd.DataFrame({"Frekans": hv}, index=list((f"{be[i]:.1f}" for i in range(len(hv))))))
            for w in r["warns"]:
                st.warning(w)
    else:
        hx = st.text_input("Ev Son 5 xG", "1.4, 1.8, 1.6, 2.1, 1.9")
        ax = st.text_input("Dep Son 5 xG", "1.1, 1.3, 0.9, 1.5, 1.4")
        fln = st.number_input("Gol Barem", value=2.5, step=0.5)
        fod = st.number_input("Oran", value=1.78)
        if st.button("🔬 FUTBOL SİMÜLASYONU", use_container_width=True):
            fr = run_football_quant_sim(list((float(x) for x in hx.split(","))), list((float(x) for x in ax.split(","))), 1.15, 1.35, 1.8, 1.4, fln, True, fod, fod, 35, sim_n)
            st.session_state["last_sim"] = {"sport": "Futbol", "league": "Genel", "match_name": "Futbol Simülasyon", "market": f"{fln} ÜST", "odds": fod, "win_prob": fr["prob"], "trap_score": fr["trap"], "stake_pct": fr["kelly"]}
            st.metric("Gerçek Olasılık", f"%{fr['prob']}", f"Toplam xG: {fr['xg']}")
            for w in fr["warns"]:
                st.warning(w)
    if "last_sim" in st.session_state:
        if st.button("💾 Kasa Günlüğüne Kaydet", use_container_width=True):
            d = st.session_state["last_sim"]
            add_prediction_to_db(d["sport"], d["league"], d["match_name"], d["market"], d["odds"], d["win_prob"], d["trap_score"], d["stake_pct"])
            st.success("Kaydedildi!")

with t5:
    st.info("Simülasyon çalıştırdığınız maçları birleştirerek kombine riski ölçün.")

with t6:
    st.dataframe(load_predictions_df(), use_container_width=True)

