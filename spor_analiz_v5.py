import streamlit as st
from PIL import Image
import google.generativeai as genai
import datetime

# Sayfa ve Arayüz Ayarları (Mobil ve Masaüstü Uyumlu)
st.set_page_config(
    page_title="Spor Analiz Motoru v6.0 Dual",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Özel Tasarım (Karanlık Tema & Sekme Stilleri)
st.markdown("""
    <style>
    .main { background-color: #0e1117; color: #fafafa; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 55px;
        white-space: pre-wrap;
        background-color: #1e293b;
        border-radius: 10px 10px 0px 0px;
        gap: 8px;
        padding: 10px 24px;
        font-size: 18px;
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

# BASKETBOL MOTORU (v6.0)
BASKETBALL_PROMPT = """
[BASKETBOL PERİYOT İSTİKRARI VE SKOR ANALİZ MOTORU v6.0]

Yüklenen ekran görüntülerindeki TÜM basketbol maçlarını hiçbir maçı atlamadan lig lig ayır ve aşağıdaki teknik kurallara göre şablonu bozmadan listele:

1. FORMAT VE TARAF DOĞRULAMASI:
   - Avrupa, Asya ve Güney Amerika liglerinde: Üstteki/Soldaki Takım = Ev Sahibi, Alttaki/Sağdaki Takım = Deplasman.
   - NBA ekranlarında (@ işareti varsa): Üstteki Takım = Deplasman, Alttaki Takım = Ev Sahibi.
   - Her lig başlığının altına bu format bilgisini ve periyot süresini (10 dk veya 12 dk) ekle.

2. PERİYOT İSTİKRARI VE OYUN TÜRÜ SEÇİMİ:
   - Takımların 1. ve 2. periyot skor ortalamalarını, kadro derinliklerini, sakatlık/dinlendirme durumlarını (back-to-back) ve maç temposunu kontrol et.
   - KARAR KURALI A (İstikrarlı Periyotlar): İki takımın veya favori takımın 1. ya da 2. çeyrek skorları istikrarlıysa "1. Periyot ÜST/ALT", "2. Periyot ÜST/ALT" veya takım bazlı "1. Periyot [Takım Adı] ÜST / Handikap" tercihini ver.
   - KARAR KURALI B (Dengesiz Periyotlar): Çeyrek skorları aşırı dalgalıysa periyot oyununu ele; "Maç Sonu Toplam ÜST (Periyot Dengesiz)" veya "Maç Sonu Toplam ALT (Periyot Dengesiz)" tercihini ver.
   - Oran-veri uyumuna göre 10 üzerinden Güven Skoru ata; tuzak barındıran düşük oranlı maçları [⚠️ TUZAK RİSKİ], yüksek değer sunanları [💎 DEĞER] etiketiyle işaretle.

3. ZORUNLU ÇIKTI ŞABLONU (HER MAÇ İÇİN BİREBİR UYGULA):
   * **[Saat] | [Takım 1] – [Takım 2]** (NBA ise `@` kullan) | **Güven: [X.X/10]** [Varsa: 💎 DEĞER / ⚠️ TUZAK RİSKİ]
       * **Ana Tercih:** [Seçilen Oyun Türü ve İstikrar Etiketi]
       * **Maç Karakteri (Alt/Üst):** [Hücum Ağırlıklı → ÜST / Savunma Ağırlıklı → ALT]
       * **Tahmini Periyot & Maç Skoru:** 1P: `XX - XX` | 2P: `XX - XX` | **MS:** `XXX - XXX` (Toplam: ~XXX)
       * **Özet Sebep:** [Oyun temposu, periyot istikrarı, kadro durumu ve oran uyumunu açıklayan tek cümlelik net gerekçe.]

4. KAPANIŞ ÖZETİ:
   - En sona "🏆 Basketbolda Günün Banko 3'lüsü" ve "⚠️ Uzak Durulması Gereken Tuzak Maçlar" özetini ekle.
"""

# FUTBOL MOTORU (v6.0)
FOOTBALL_PROMPT = """
[FUTBOL DEVRE İSTİKRARI VE GOL ANALİZ MOTORU v6.0]

Yüklenen ekran görüntülerindeki TÜM futbol maçlarını hiçbir maçı atlamadan lig lig ayır ve aşağıdaki teknik kurallara göre şablonu bozmadan listele:

1. FORMAT VE TARAF DOĞRULAMASI:
   - Standart bültenlerde: Üstteki/Soldaki Takım = Ev Sahibi, Alttaki/Sağdaki Takım = Deplasman.
   - ABD/MLS ekranlarında (@ işareti varsa): Üstteki Takım = Deplasman, Alttaki Takım = Ev Sahibi.
   - Her lig başlığının altına bu format bilgisini ve ligin genel gol karakterini (Yüksek Tempolu / Dengeli / Kapalı Savunma) ekle.

2. DEVRE İSTİKRARI VE OYUN TÜRÜ SEÇİMİ:
   - Takımların İlk Yarı (İY) ve İkinci Yarı (2Y) gol ortalamalarını, kadro eksiklerini (forvet/as stoper/kaleci) ve fikstür yoğunluğunu kontrol et.
   - KARAR KURALI A (İstikrarlı İlk Yarı): İlk 45 dakikadaki gol üretimi/yeme istikrarı yüksekse "İY 0.5 ÜST", "İY 1.5 ÜST", "İY [Takım Adı] 0.5 ÜST" veya "İY [Takım Adı] Galibiyeti" tercihini ver.
   - KARAR KURALI B (İstikrarlı İkinci Yarı): İlk yarıları kontrollü geçip 60. dakikadan sonra açılan maçlarda "2Y 0.5 ÜST / 1.5 ÜST" veya "En Çok Gol 2. Yarı" tercihini ver.
   - KARAR KURALI C (Dengesiz Devreler): Devre dağılımları düzensiz ama genel tempo belirginse "MS 2.5 ÜST", "MS 2.5 ALT", "KG VAR" veya "MS [Takım Adı] 1.5 ÜST" tercihini ver.
   - Oran-veri uyumuna göre 10 üzerinden Güven Skoru ata; tuzak maçları [⚠️ TUZAK RİSKİ], yüksek değer sunanları [💎 DEĞER] etiketiyle işaretle.

3. ZORUNLU ÇIKTI ŞABLONU (HER MAÇ İÇİN BİREBİR UYGULA):
   * **[Saat] | [Takım 1] – [Takım 2]** (MLS ise `@` kullan) | **Güven: [X.X/10]** [Varsa: 💎 DEĞER / ⚠️ TUZAK RİSKİ]
       * **Ana Tercih:** [Seçilen Oyun Türü ve İstikrar Etiketi]
       * **Maç Karakteri (Alt/Üst & KG):** [Hücum Ağırlıklı → 2.5 ÜST / Savunma Ağırlıklı → 2.5 ALT | KG VAR / KG YOK]
       * **Tahmini Devre & Maç Skoru:** İY: `X - X` | **MS:** `X - X` (Toplam Gol: ~X)
       * **Özet Sebep:** [Oyun temposu, gol dakikaları yoğunluğu, kadro eksikleri ve devre istikrarını açıklayan tek cümlelik net gerekçe.]

4. KAPANIŞ ÖZETİ:
   - En sona "🏆 Futbolda Günün Banko 3'lüsü" ve "⚠️ Uzak Durulması Gereken Tuzak Maçlar" özetini ekle.
"""

# Üst Başlık
st.markdown("""
    <div class="header-box">
        <h2 style="margin:0; color:#00e676;">🏆 Spor Analiz Motoru v6.0 Dual</h2>
        <p style="margin:4px 0 0 0; color:#cbd5e1;">Basketbol & Futbol Ayrı Modüllü Periyot/Devre İstikrar Analiz Paneli</p>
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
        options=["gemini-2.5-pro", "gemini-2.5-flash"],
        index=0,
        help="Pro modeli derin analiz, Flash modeli hızlı sonuç üretir."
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
            "Opsiyonel Özel Filtre",
            placeholder="Örn: Sadece saat 18:00 sonrası maçları değerlendir...",
            key=f"note_{key_prefix}"
        )

        if st.button(f"🚀 {spor_adi.upper()} ANALİZİNİ BAŞLAT", key=f"btn_{key_prefix}", use_container_width=True):
            if not api_key:
                st.error("⚠️ Lütfen sol menüden (sol üst '>' okundan) Google Gemini API Anahtarınızı girin.")
            else:
                with st.spinner(f"🔍 {spor_adi} maçları taranıyor, istikrar ve skor projeksiyonları hesaplanıyor..."):
                    try:
                        genai.configure(api_key=api_key)
                        model = genai.GenerativeModel(model_secimi)

                        final_prompt = sistem_komutu
                        if ek_not:
                            final_prompt += f"\n\nEK KULLANICI TALİMATI: {ek_not}"

                        response = model.generate_content([final_prompt] + images)
                        st.session_state[rapor_key] = response.text
                    except Exception as e:
                        st.error(f"❌ Hata oluştu: {str(e)}")

    if st.session_state[rapor_key]:
        st.success(f"✅ {spor_adi} Analizi Hazır!")
        st.markdown(st.session_state[rapor_key])

        col_dl, col_clr = st.columns([3, 1])
        with col_dl:
            tarih_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")
            st.download_button(
                label=f"📥 {spor_adi} Raporunu İndir (.txt)",
                data=st.session_state[rapor_key],
                file_name=f"{spor_adi}_Analizi_{tarih_str}.txt",
                mime="text/plain",
                key=f"dl_{key_prefix}",
                use_container_width=True
            )
        with col_clr:
            if st.button("🗑️ Temizle", key=f"clr_{key_prefix}", use_container_width=True):
                st.session_state[rapor_key] = ""
                st.rerun()

# İKİ AYRI SPOR DALI SEKMESİ
tab_basketbol, tab_futbol = st.tabs(["🏀 BASKETBOL MOTORU", "⚽ FUTBOL MOTORU"])

with tab_basketbol:
    analiz_paneli("Basketbol", "🏀", BASKETBALL_PROMPT, "basket")

with tab_futbol:
    analiz_paneli("Futbol", "⚽", FOOTBALL_PROMPT, "futbol")

