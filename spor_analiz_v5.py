import streamlit as st
from PIL import Image
import google.generativeai as genai
import datetime
import numpy as np
import random

# Sayfa ve Arayüz Ayarları (Mobil ve Masaüstü Uyumlu)
st.set_page_config(
    page_title="Spor Analiz Motoru v7.0 Pro",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Özel Tasarım (Karanlık Tema & Sekme Stilleri)
st.markdown("""
    <style>
    .main { background-color: #0e1117; color: #fafafa; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 55px;
        white-space: pre-wrap;
        background-color: #1e293b;
        border-radius: 10px 10px 0px 0px;
        gap: 8px;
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
        border-left: 6px solid #00c853;
        margin-bottom: 15px;
    }
    </style>
""", unsafe_allow_html=True)

# BASKETBOL MOTORU (v7.0 - CANLI VERİ + TUZAK DEDEKTÖRÜ + MONTE CARLO MANTIĞI)
BASKETBALL_PROMPT = """
[BASKETBOL DERİN ANALİZ, PACE & SERİ KIRILMA TUZAĞI MOTORU v7.0]

Sen profesyonel bir niceliksel spor analistisin. Yüklenen ekran görüntülerindeki TÜM basketbol maçlarını hiçbir maçı atlamadan lig lig ayır. 
Her maç için canlı web araması (Sofascore, Flashscore, lig resmi siteleri) yaparak GÜNCEL kadro eksiklerini, son 5 maç skorlarını, çeyrek ortalamalarını ve maç temposunu (Pace) doğrula.

1. FORMAT VE TARAF DOĞRULAMASI:
   - Avrupa, Asya ve Güney Amerika liglerinde: Üstteki/Soldaki Takım = Ev Sahibi, Alttaki/Sağdaki Takım = Deplasman.
   - NBA ekranlarında (@ işareti varsa): Üstteki Takım = Deplasman, Alttaki Takım = Ev Sahibi.
   - Her lig başlığının altına bu format bilgisini ve periyot süresini (10 dk veya 12 dk - örn: CBA/WCBA güncel 10 dk formatı) ekle.

2. TARİHİ SERİ KIRILMA TUZAĞI DEDEKTÖRÜ (ZORUNLU DENETİM):
   Bir takımın geçmişte hep belli bir sayının (örn: 18.5 / 20.5) üzerinde atıyor olması tek başına "garanti" değildir. Şu 5 tuzak filtresini her maça uygula:
   - FİLTRE 1 (Tempo Boğulması / Pace): Rakip takım topu 22-24 saniye tutup maçı yavaşlatıyorsa, yüksek ortalamalı takım bile hücum sayısı azalacağı için standardının 3-4 sayı altında kalır.
   - FİLTRE 2 (Usage Rate / Yıldız Eksikliği): Takımın ana skoreri veya oyun kurucusu sakat/dinlendiriliyorsa (Usage Rate kaybı > %20), yedek kadro aynı periyot ortalamasını çıkaramaz.
   - FİLTRE 3 (H2H Aşırı Fark Rehaveti): İki takımın önceki maçında 20+ sayı fark oluşmuşsa, favori takımda rehavet ve zayıf tarafta ekstra savunma direnci oluşur (Deplasman handikap tuzağı).
   - FİLTRE 4 (İlk 5 Ev Sahibi Direnci): Lig lideri dahi olsa, ligde ilk 5 sırada yer alan bir ev sahibine konuk olan düşük oranlı (1.25 - 1.45) deplasman favorilerini tuzak adayı olarak işaretle.
   - FİLTRE 5 (Barem Mühendisliği): Bahis sitesi bir takımın sürekli aştığı sınırı tam ortalamasının 0.5 altında (örn: 18.5) sabitlediyse ve seyahat/back-to-back yorgunluğu varsa "Seri Kırılma Riski" uyarısı ver.

3. OYUN TÜRÜ VE İSTİKRAR KARARI:
   - Standart sapması düşük, temposu uyumlu ve kadrosu eksiksiz takımlarda: "1. Periyot ÜST/ALT", "1. Yarı ÜST/ALT" veya "1. Yarı [Takım Adı] ÜST / Handikap" ver.
   - Çeyrek skorları aşırı dalgalı (üçlük yüzdesine bağımlı) maçlarda periyot oyununu ele; "Maç Sonu Toplam ÜST/ALT" veya güvenli handikap ver.
   - Tuzak filtresine takılan maçları [⚠️ TUZAK RİSKİ], matematiksel değeri yüksek olanları [💎 DEĞER] etiketiyle işaretle.

4. ZORUNLU ÇIKTI ŞABLONU (HER MAÇ İÇİN BİREBİR UYGULA):
   * **[Saat] | [Takım 1] – [Takım 2]** (NBA ise `@` kullan) | **Güven: [X.X/10]** [Varsa: 💎 DEĞER / ⚠️ TUZAK RİSKİ]
       * **Ana Tercih:** [Seçilen Oyun Türü ve İstikrar Etiketi]
       * **Kadro & Tempo (Pace) Durumu:** [Güncel sakat/eksik oyuncular + Oyun temposu analizi]
       * **Tahmini Periyot & Maç Skoru:** 1P: `XX - XX` | İY: `XX - XX` | **MS:** `XXX - XXX` (Toplam: ~XXX)
       * **Tuzak & Veri Gerekçesi:** [Seri kırılma riski olup olmadığını, periyot istikrarını ve oran uyumunu açıklayan net teknik gerekçe.]

5. KAPANIŞ ÖZETİ:
   - En sona "🏆 Basketbolda Günün En Güvenli 3 Tercihi" ve "⚠️ Seri Kırılma / Tuzak Riski Taşıyan Maçlar" özetini ekle.
"""

# FUTBOL MOTORU (v7.0 - SOFASCORE xG/xGA + BİTİRİCİLİK REGRESYONU + DEVRE İSTİKRARI)
FOOTBALL_PROMPT = """
[FUTBOL SOFASCORE xG, DEVRE İSTİKRARI VE TUZAK ANALİZ MOTORU v7.0]

Sen profesyonel bir futbol veri analistisin. Yüklenen ekran görüntülerindeki TÜM futbol maçlarını hiçbir maçı atlamadan lig lig ayır.
Her maç için canlı web araması (Sofascore, Understat, FBref, Flashscore) yaparak GÜNCEL xG (Gol Beklentisi), xGA (Yenilen Gol Beklentisi), son 5 maç skorları ve eksik oyuncuları (as forvet, stoper, kaleci) kontrol et.

1. FORMAT VE TARAF DOĞRULAMASI:
   - Standart bültenlerde: Üstteki/Soldaki Takım = Ev Sahibi, Alttaki/Sağdaki Takım = Deplasman.
   - ABD/MLS ekranlarında (@ işareti varsa): Üstteki Takım = Deplasman, Alttaki Takım = Ev Sahibi.
   - Her lig başlığının altına format bilgisini ve ligin gol karakterini (Yüksek Tempolu / Dengeli / Kapalı Savunma) ekle.

2. SOFASCORE xG SAPMA & TUZAK DEDEKTÖRÜ (ZORUNLU DENETİM):
   - xG REGRESYONU (Şans Sapması): Bir takım son 5 maçta çok gol atmış görünse bile, Sofascore xG verisi attığı gollerin çok altındaysa (örn: 10 gol atmış ama xG'si 5.2 ise) o takım aşırı bitiricilik şansı yakalamıştır ve bu maçta kısır kalma (ALT) riski yüksektir. Tam tersi, gol atamayan ama xG'si 1.80+ olan takımlar patlama adayıdır.
   - KRİTİK EKSİK KONTROLÜ: Takımın en golcü forveti veya oyun kurucusu yoksa önceki gol ortalamalarını geçersiz say.
   - ORAN TUZAĞI: Deplasmanda 1.30 - 1.45 oran açılan favoriler, savunma disiplini yüksek (düşük xGA'lı) ev sahiplerine karşı sıkça puan kaybeder.

3. DEVRE İSTİKRARI VE OYUN TÜRÜ SEÇİMİ:
   - İlk 45 dakikadaki xG ve gol üretimi istikrarlıysa: "İY 0.5 ÜST", "İY 1.5 ÜST" veya "İY [Takım Adı] 0.5 ÜST" ver.
   - İlk yarıları kontrollü geçip 60. dakikadan sonra açılan maçlarda: "2Y 0.5 ÜST / 1.5 ÜST" veya "En Çok Gol 2. Yarı" ver.
   - Devre dağılımı düzensiz ama toplam xG 2.75 üzerindeyse "MS 2.5 ÜST" veya "KG VAR"; toplam xG 1.95 altındaysa "MS 2.5 ALT" ver.
   - Tuzak maçları [⚠️ TUZAK RİSKİ], yüksek değer sunanları [💎 DEĞER] etiketiyle işaretle.

4. ZORUNLU ÇIKTI ŞABLONU (HER MAÇ İÇİN BİREBİR UYGULA):
   * **[Saat] | [Takım 1] – [Takım 2]** (MLS ise `@` kullan) | **Güven: [X.X/10]** [Varsa: 💎 DEĞER / ⚠️ TUZAK RİSKİ]
       * **Ana Tercih:** [Seçilen Oyun Türü ve İstikrar Etiketi]
       * **Sofascore xG & Kadro Durumu:** [Beklenen Gol (xG) projeksiyonu + Kritik eksik/sakat oyuncular]
       * **Tahmini Devre & Maç Skoru:** İY: `X - X` | **MS:** `X - X` (Toplam Gol: ~X)
       * **Tuzak & Veri Gerekçesi:** [xG uyumu, gol dakikaları yoğunluğu, kadro eksikleri ve devre istikrarını açıklayan net teknik gerekçe.]

5. KAPANIŞ ÖZETİ:
   - En sona "🏆 Futbolda Günün En Güvenli 3 Tercihi" ve "⚠️ xG Sapması / Tuzak Riski Taşıyan Maçlar" özetini ekle.
"""

# Üst Başlık
st.markdown("""
    <div class="header-box">
        <h2 style="margin:0; color:#00e676;">🏆 Spor Analiz Motoru v7.0 Pro (Dual + Monte Carlo)</h2>
        <p style="margin:4px 0 0 0; color:#cbd5e1;">Canlı Web/Sofascore xG Taraması • Seri Kırılma Tuzağı Dedektörü • 10.000x Monte Carlo Simülatörü</p>
    </div>
""", unsafe_allow_html=True)

# Yan Menü (API Anahtarı & Model Seçimi)
with st.sidebar:
    st.header("⚙️ Motor Ayarları")
    default_key = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
    api_key = st.text_input(
        "Google Gemini API Anahtarı",
        value=default_key,
        type="password",
        help="Google AI Studio'dan aldığınız anahtarı girin."
    )
    model_secimi = st.selectbox(
        "Yapay Zeka Modeli",
        options=["gemini-2.5-pro", "gemini-2.5-flash", "gemini-3.8-pro", "gemini-3.8-flash"],
        index=0,
        help="Derin analiz ve canlı arama için Pro modeller önerilir."
    )
    canli_arama = st.checkbox(
        "🌐 Canlı Web / Sofascore / Kadro Taraması Aktif",
        value=True,
        help="Modelin güncel sakatlık, xG ve son maç skorlarını internetten doğrulamasını sağlar."
    )
    st.caption("📱 Mobil kullanımda sol üstteki '>' simgesine dokunarak ayarları açabilirsiniz.")

# Ortak Analiz Çalıştırma Fonksiyonu
def analiz_paneli(spor_adi, ikon, sistem_komutu, key_prefix):
    rapor_key = f"rapor_{key_prefix}"
    if rapor_key not in st.session_state:
        st.session_state[rapor_key] = ""

    uploaded_files = st.file_uploader(
        f"{ikon} {spor_adi} Bülten Ekran Görüntülerini Yükleyin",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key=f"uploader_{key_prefix}"
    )

    if uploaded_files:
        cols = st.columns(min(len(uploaded_files), 4))
        images = []
        for idx, file in enumerate(uploaded_files):
            img = Image.open(file)
            images.append(img)
            with cols[idx % 4]:
                st.image(img, caption=f"{spor_adi} #{idx+1}", use_container_width=True)

        ek_not = st.text_input(
            "Opsiyonel Özel Filtre / Odak Maç",
            placeholder="Örn: Özellikle 1. Çeyrek ve 1. Yarı baremlerindeki tuzakları kontrol et...",
            key=f"note_{key_prefix}"
        )

        if st.button(f"🚀 {spor_adi.upper()} v7.0 ANALİZİNİ BAŞLAT", key=f"btn_{key_prefix}", use_container_width=True):
            if not api_key:
                st.error("⚠️ Lütfen sol menüden (sol üst '>' okundan) Google Gemini API Anahtarınızı girin.")
            else:
