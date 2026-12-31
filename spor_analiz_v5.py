import streamlit as st
from PIL import Image
import google.generativeai as genai
import numpy as np
import pandas as pd
import sqlite3
import json
import re
import datetime

st.set_page_config(page_title="Spor Analiz Motoru v11.3 Auto-Quant", page_icon="🏆", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
.main { background-color: #0b0f19; color: #f8fafc; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] { height: 50px; background-color: #1e293b; border-radius: 10px 10px 0px 0px; padding: 10px 16px; font-size: 14px; font-weight: bold; color: #cbd5e1; }
.stTabs [aria-selected="true"] { background-color: #00c853 !important; color: #ffffff !important; }
.header-box { padding: 18px 22px; border-radius: 12px; background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); border-left: 6px solid #00e676; margin-bottom: 16px; }
</style>
""", unsafe_allow_html=True)

DB_FILE = "quant_bet_tracker_v11.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    conn.execute("CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, sport TEXT, league TEXT, match_name TEXT, market TEXT, odds REAL, win_prob REAL, trap_score INTEGER, stake_pct REAL, status TEXT DEFAULT 'BEKLEMEDE')")
    conn.commit()
    conn.close()

def add_prediction_to_db(sport, league, match_name, market, odds, win_prob, trap_score, stake_pct):
    conn = sqlite3.connect(DB_FILE)
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    conn.execute("INSERT INTO predictions (created_at, sport, league, match_name, market, odds, win_prob, trap_score, stake_pct) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (now, sport, league, match_name, market, odds, win_prob, trap_score, stake_pct))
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

def auto_simulate_match(m, sims=10000):
    np.random.seed(42)
    sport = m.get("sport", "basketball")
    line = float(m.get("line", 20.5))
    is_over = bool(m.get("is_over", True))
    odds = float(m.get("odds", 1.75))
    trap = int(m.get("trap_risk", 15))
    if sport == "basketball":
        raw_str = str(m.get("recent_scores_csv", "21, 22, 20, 23, 21"))
        scores = list((float(x.strip()) for x in raw_str.split(",") if x.strip()))
        ewma_s = calculate_ewma(scores)
        std_d = max(2.5, float(np.std(scores)) if len(scores) > 1 else 4.0)
        t_pace = float(m.get("team_pace", 80.0))
        o_pace = float(m.get("opp_pace", 78.0))
        pace_ratio = ((t_pace * 0.55) + (o_pace * 0.45)) / 80.0
        proj = ewma_s * pace_ratio
        # İki takım için tahmini dağılım
        home_proj = float(m.get("home_proj", round(proj * 0.52, 1)))
        away_proj = float(m.get("away_proj", round(proj * 0.48, 1)))
        sim_res = np.maximum(np.random.normal(loc=proj, scale=std_d, size=sims), 0)
    else:
        h_str = str(m.get("home_xg_csv", "1.5, 1.7, 1.4, 1.8, 1.6"))
        a_str = str(m.get("away_xg_csv", "1.1, 1.3, 1.0, 1.4, 1.2"))
        h_xg = calculate_ewma(list((float(x.strip()) for x in h_str.split(",") if x.strip())))
        a_xg = calculate_ewma(list((float(x.strip()) for x in a_str.split(",") if x.strip())))
        home_proj = round(h_xg * 1.07, 2)
        away_proj = round(a_xg * 0.95, 2)
        proj = home_proj + away_proj
        sim_res = np.random.poisson(lam=max(0.2, proj), size=sims)
    win_p = float(np.mean(sim_res > line) if is_over else np.mean(sim_res < line))
    edge = (win_p - (1.0 / odds)) * 100.0
    kelly = kelly_criterion(win_p, odds)
    return {
        "match_name": m.get("match_name", "Maç"),
        "league": m.get("league", "Lig"),
        "sport": sport,
        "market": m.get("market", f"{line} {'ÜST' if is_over else 'ALT'}"),
        "odds": odds,
        "home_proj": home_proj,
        "away_proj": away_proj,
        "proj": round(proj, 2),
        "win_prob": round(win_p * 100.0, 1),
        "edge": round(edge, 1),
        "trap_score": trap,
        "stake_pct": kelly
    }

AUTO_BASKET_PROMPT = "[OTOMATİK BASKETBOL KUANTUM ANALİZ v11.3] Yüklenen görseldeki TÜM basketbol maçlarını lig lig ayır, internet aramasıyla sakat/kadro dışı oyuncuları doğrula, 40 dk / 48 dk süre farkını ve Tempo (Pace) daralmasını kontrol et. Her maç için Güven Skoru (X.X/10), Tuzak Riski (%XX), Ana Tercih, Tahmini Periyot & Maç Skoru ve tek cümlelik Gerekçe yaz. Raporun EN ALTINA her maç için şu kesin JSON listesini ekle (home_proj ve away_proj seçilen baremdeki ev/deplasman sayı beklentisidir): ```json\n[{\"sport\": \"basketball\", \"league\": \"Lig\", \"match_name\": \"Takım 1 vs Takım 2\", \"market\": \"Tercih\", \"recent_scores_csv\": \"22,21,24,20,23\", \"team_pace\": 81.0, \"opp_pace\": 77.0, \"home_proj\": 11.2, \"away_proj\": 10.3, \"line\": 20.5, \"is_over\": true, \"odds\": 1.75, \"trap_risk\": 15}]\n```"
AUTO_FOOTBALL_PROMPT = "[OTOMATİK FUTBOL xG & DIXON-COLES ANALİZ v11.3] Yüklenen görseldeki TÜM futbol maçlarını lig lig ayır, internet aramasıyla sakat/cezalı oyuncuları doğrula, xG sapmalarını ve 0-0 / 1-0 ihtimallerini kontrol et. Her maç için Güven Skoru (X.X/10), Tuzak Riski (%XX), Ana Tercih, Tahmini xG, İY/MS Skoru ve Gerekçe yaz. Raporun EN ALTINA her maç için şu kesin JSON listesini ekle: ```json\n[{\"sport\": \"football\", \"league\": \"Lig\", \"match_name\": \"Ev vs Dep\", \"market\": \"MS 2.5 ÜST\", \"home_xg_csv\": \"1.6,1.8,1.5,2.0,1.7\", \"away_xg_csv\": \"1.2,1.1,1.4,1.3,1.2\", \"line\": 2.5, \"is_over\": true, \"odds\": 1.80, \"trap_risk\": 20}]\n```"
LIVE_PROMPT = "[CANLI MAÇ OTOMATİK ANALİZ v11.3] Yüklenen canlı maç ekranını incele: kalan sürede gereken sayı/gol hızını (PPM/GPM), erken faul/kart problemine giren yıldız oyuncuları ve en mantıklı canlı baremi hesapla."

st.markdown('<div class="header-box"><h2 style="margin:0; color:#00e676;">🏆 Spor Analiz Motoru v11.3 Auto-Quant</h2><p style="margin:4px 0 0 0; color:#cbd5e1;">Sıfır Manuel Giriş • Görselden Otomatik 10.000x Monte Carlo, Tuzak & Kelly Analizi</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Ayarlar")
    default_key = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
    api_key = st.text_input("Google Gemini API Anahtarı", value=default_key, type="password")
    model_secimi = st.selectbox("Model", ("gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-3.1-pro-preview"), index=0)
    use_web = st.checkbox("🌐 Canlı Kadro Web Taraması", value=True)
    sim_n = st.slider("Simülasyon Sayısı", 5000, 30000, 10000, 5000)

def ask_gemini(prompt_txt, imgs, note=""):
    try:
        genai.configure(api_key=api_key)
        full_p = prompt_txt + (f"\nEK FİLTRE: {note}" if note else "")
        optimized_imgs = []
        for im in imgs:
            im_copy = im.copy()
            im_copy.thumbnail((1600, 1600))
            optimized_imgs.append(im_copy)
        payload = [full_p] + optimized_imgs
        if use_web:
            try:
                return genai.GenerativeModel(model_secimi, tools="google_search_retrieval").generate_content(payload).text
            except Exception:
                pass
        return genai.GenerativeModel(model_secimi).generate_content(payload).text
    except Exception as e:
        err_msg = str(e)
        if "429" in err_msg:
            return "⚠️ **Kota Sınırı (429):** Ücretsiz API istek sınırına ulaştınız. Lütfen 30-60 saniye bekleyip tekrar deneyin."
        elif "400" in err_msg or "API_KEY_INVALID" in err_msg:
            return "⚠️ **Geçersiz API Anahtarı:** Lütfen sol menüden geçerli bir Gemini API anahtarı girdiğinizden emin olun."
        else:
            return f"⚠️ **API Bağlantı Hatası:** {err_msg}"
def run_auto_pipeline(title, icon, prompt_txt, pfx):
    rk, sk = f"rep_{pfx}", f"sim_{pfx}"
    if rk not in st.session_state:
        st.session_state[rk] = ""
    if sk not in st.session_state:
        st.session_state[sk] = list()
    files = st.file_uploader(f"{icon} {title} Bülten Ekran Görüntüsü Yükleyin", type=("png", "jpg", "jpeg"), accept_multiple_files=True, key=f"u_{pfx}")
    if files:
        imgs = list((Image.open(f) for f in files))
        cols = st.columns(min(len(imgs), 4))
        for idx, im in enumerate(imgs):
            cols[idx % 4].image(im, use_container_width=True)
        nt = st.text_input("Özel Filtre (Opsiyonel)", key=f"n_{pfx}")
        if st.button(f"🚀 {title.upper()} OTOMATİK ANALİZİ BAŞLAT", key=f"b_{pfx}", use_container_width=True):
            if not api_key:
                st.error("⚠️ Sol üstteki '>>' okundan Google Gemini API Anahtarınızı girin.")
            else:
                with st.spinner("🔍 Görsel okunuyor, canlı kadrolar taranıyor ve 10.000x Monte Carlo çalışıyor..."):
                    raw_out = ask_gemini(prompt_txt, imgs, nt)
                    if raw_out.startswith("⚠️"):
                        st.error(raw_out)
                    else:
                        st.session_state[rk] = re.sub(r"```json\s*\[.*?\]\s*```", "", raw_out, flags=re.DOTALL)
                        m_json = re.search(r"```json\s*(\[.*?\])\s*```", raw_out, re.DOTALL)
                        sim_list = list()
                        if m_json:
                            try:
                                for item in json.loads(m_json.group(1)):
                                    sim_list.append(auto_simulate_match(item, sim_n))
                            except Exception:
                                pass
                        st.session_state[sk] = sim_list
    if st.session_state[rk]:
        st.markdown(st.session_state[rk])
        if st.session_state[sk]:
            st.subheader("📊 Maç Özeti ve Basit Değerlendirme")
            for idx, s in enumerate(st.session_state[sk]):
                if s['edge'] > 3.0 and s['trap_score'] < 30:
                    durum = "🟢 MANTIKLI (Oran Değerli)"
                elif s['edge'] > 0:
                    durum = "🟡 ORTA (Düşük Değer)"
                else:
                    durum = "🔴 PAS GEÇ (Oran Düşük)"

                with st.expander(f"{durum} | {s['match_name']} ({s['market']} - Oran: {s['odds']})", expanded=True):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Tutma İhtimali", f"%{s['win_prob']}", f"Oran Avantajı: {s['edge']:+.1f}%")
                    
                    if s['sport'] == "football":
                        c2.metric("Beklenen Gol (xG)", f"Ev: {s['home_proj']} | Dep: {s['away_proj']}", f"Toplam: {s['proj']} Gol")
                    else:
                        c2.metric("Beklenen Sayı", f"Ev: {s['home_proj']} | Dep: {s['away_proj']}", f"Toplam: {s['proj']} Sayı")
                        
                    c3.metric("Sürpriz / Tuzak Riski", f"%{s['trap_score']}")
                    c4.metric("Önerilen Kasa Payı", f"%{s['stake_pct']}" if s['stake_pct'] > 0 else "Oynama (%0)")

                    if s['edge'] <= 0:
                        st.caption("⚠️ Açılan oran bu ihtimal için çok düşük kalmış. Matematiksel olarak kasa ayırmaya değmez.")
                    else:
                        st.caption(f"✅ Bu oran istatistiksel olarak avantajlı görünüyor. Kasanızın en fazla %{s['stake_pct']}'i kadar değerlendirilebilir.")

                    if st.button("💾 Günlüğe & Kombineye Ekle", key=f"save_{pfx}_{idx}"):
                        add_prediction_to_db(s["sport"], s["league"], s["match_name"], s["market"], s["odds"], s["win_prob"], s["trap_score"], s["stake_pct"])
                        if "parlay" not in st.session_state:
                            st.session_state["parlay"] = list()
                        st.session_state["parlay"].append(s)
                        st.success("Eklendi!")

t1, t2, t3, t4, t5 = st.tabs(("🏀 BASKETBOL AUTO", "⚽ FUTBOL AUTO", "⚡ CANLI MAÇ", "🎯 KOMBİNE", "📊 GÜNLÜK"))
with t1:
    run_auto_pipeline("Basketbol", "🏀", AUTO_BASKET_PROMPT, "bk")
with t2:
    run_auto_pipeline("Futbol", "⚽", AUTO_FOOTBALL_PROMPT, "fb")
with t3:
    lf = st.file_uploader("📸 Canlı Maç Ekranı Yükleyin", type=("png", "jpg", "jpeg"), accept_multiple_files=True, key="lv")
    if lf:
        li = list((Image.open(f) for f in lf))
        qt = st.text_input("Canlı Barem / Soru")
        if st.button("⚡ CANLI ANALİZİ BAŞLAT", use_container_width=True):
            if not api_key:
                st.error("⚠️ Sol üstteki '>>' okundan Google Gemini API Anahtarınızı girin.")
            else:
                with st.spinner("⚡ Canlı tempo ve faul durumu hesaplanıyor..."):
                    res = ask_gemini(LIVE_PROMPT, li, qt)
                    if res.startswith("⚠️"):
                        st.error(res)
                    else:
                        st.markdown(res)
with t4:
    p_items = st.session_state.get("parlay", list())
    if p_items:
        pdf = pd.DataFrame(p_items)
        st.dataframe(pdf.loc[:, ("match_name", "market", "odds", "win_prob", "trap_score")], use_container_width=True)
        tot_od = float(np.prod(pdf["odds"]))
        comb_p = float(np.prod(pdf["win_prob"] / 100.0))
        st.metric("Kombine Oran", f"{tot_od:.2f}", f"Gerçek Tutma Olasılığı: %{comb_p*100:.1f}")
        if st.button("🗑️ Kombineyi Temizle"):
            st.session_state["parlay"] = list()
            st.rerun()
    else:
        st.info("Basketbol veya Futbol analizinden 'Günlüğe & Kombineye Ekle' butonuna bastığınız maçlar burada otomatik birleşir.")
with t5:
    st.dataframe(load_predictions_df(), use_container_width=True)
