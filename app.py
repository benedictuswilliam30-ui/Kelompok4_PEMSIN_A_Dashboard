import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# ==============================================================================
# 1. KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Academic Performance Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    /* Menghilangkan padding berlebih dari Streamlit */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        padding-left: 3rem;
        padding-right: 3rem;
    }
    
    /* Styling Tombol Utama */
    .stButton>button {
        background: linear-gradient(135deg, #4A00E0 0%, #8E2DE2 100%);
        color: white;
        border: none;
        padding: 14px 28px;
        border-radius: 10px;
        font-weight: 700;
        font-size: 16px;
        box-shadow: 0 4px 15px rgba(142, 45, 226, 0.25);
        transition: all 0.2s ease;
        margin-top: 10px;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(142, 45, 226, 0.4);
        color: white;
    }
    
    /* Mencegah tab terlihat terlalu sempit */
    .stTabs [data-baseweb="tab"] {
        height: 45px;
        font-size: 15px;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. LOAD ARTIFACTS MODEL
# ==============================================================================
@st.cache_resource
def load_artifacts():
    with open('model_lr.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('label_encoders.pkl', 'rb') as f:
        label_encoders = pickle.load(f)
    with open('le_target.pkl', 'rb') as f:
        le_target = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, label_encoders, le_target, scaler

try:
    model, label_encoders, le_target, scaler = load_artifacts()
except FileNotFoundError:
    st.error("❌ File model (.pkl) tidak ditemukan di folder yang sama dengan app.py.")
    st.stop()

# Konfigurasi Translasi & Visual Hasil
label_translation = {'Rendah': 'Low', 'Sedang': 'Medium', 'Tinggi': 'High'}
label_color = {'Low': '#E74C3C', 'Medium': '#F39C12', 'High': '#27AE60'}
label_bg_color = {'Low': '#FDEDEC', 'Medium': '#FEF9E7', 'High': '#EAFAF1'}
label_emoji = {'Low': '🚨', 'Medium': '⚡', 'High': '🏆'}

categorical_columns = ['gender', 'part_time_job', 'diet_quality',
                        'parental_education_level', 'internet_quality',
                        'extracurricular_participation']

numerical_columns = ['age', 'study_hours_per_day', 'social_media_hours',
                      'netflix_hours', 'attendance_percentage', 'sleep_hours',
                      'exercise_frequency', 'mental_health_rating']

# ==============================================================================
# 3. HEADER UTAMA (WIDE STYLE)
# ==============================================================================
st.markdown("""
    <div style="background: white; padding: 20px 30px; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,0.03); margin-bottom: 25px;">
        <h1 style="color: #2D3748; font-weight: 800; font-size: 2.2rem; margin: 0 0 5px 0;">
            🎓 Student Academic Performance Analytics Dashboard
        </h1>
        <p style="color: #718096; font-size: 1rem; margin: 0;">
            Sistem Prediksi Real-Time: Menganalisis pengaruh manajemen waktu, kualitas hidup, dan kesehatan mental terhadap capaian akademik mahasiswa.
        </p>
    </div>
""", unsafe_allow_html=True)

# ==============================================================================
# 4. TATA LETAK UTAMA: MEMBAGI MENJADI 2 KOLOM (KIRI & KANAN)
# ==============================================================================
main_col_left, main_col_right = st.columns([1.1, 0.9], gap="large")

# ------------------------------------------------------------------------------
# KOLOM KIRI: FORM INPUT DATA
# ------------------------------------------------------------------------------
with main_col_left:
    st.markdown("""
        <div style="background: white; padding: 25px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.02); border: 1px solid #E2E8F0;">
            <h3 style="color:#2D3748; margin-top:0; margin-bottom:20px; font-size:1.3rem;">📋 Input Parameter Kebiasaan</h3>
        </div>
    """, unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["🕒 Manajemen Waktu Harian", "🧬 Profil & Kesehatan"])
    
    with tab1:
        st.markdown("<br>", unsafe_allow_html=True)
        st.caption("💡 Petunjuk Waktu: Jam bisa diketik langsung secara manual. Contoh: 1.5 sama dengan 1 jam 30 menit.")
        
        col1, col2 = st.columns(2)
        with col1:
            study_hours_per_day = st.number_input("📚 Jam Belajar Efektif (Per Hari - jam)", min_value=0.0, max_value=24.0, value=3.5, step=0.5, format="%0.2f")
            social_media_hours = st.number_input("📱 Waktu Main Sosial Media (Per Hari - jam)", min_value=0.0, max_value=24.0, value=2.5, step=0.5, format="%0.2f")
            netflix_hours = st.number_input("🎬 Streaming Film/Netflix (Per Hari - jam)", min_value=0.0, max_value=24.0, value=1.5, step=0.5, format="%0.2f")
        with col2:
            attendance_percentage = st.number_input("🏫 Persentase Kehadiran Kelas (%)", min_value=0, max_value=100, value=85, step=1, format="%d")
            sleep_hours = st.number_input("😴 Durasi Tidur Malam (jam)", min_value=0.0, max_value=24.0, value=6.5, step=0.5, format="%0.2f")
            exercise_frequency = st.number_input("🏃 Frekuensi Olahraga (hari/minggu)", min_value=0, max_value=7, value=3, step=1, format="%d")

    with tab2:
        st.markdown("<br>", unsafe_allow_html=True)
        col3, col4 = st.columns(2)
        with col3:
            age = st.number_input("👤 Usia (Tahun)", min_value=16, max_value=30, value=20, step=1)
            gender = st.selectbox("🚻 Jenis Kelamin", ["Male", "Female", "Other"])
            part_time_job = st.selectbox("💼 Punya Pekerjaan Sampingan?", ["No", "Yes"])
        with col4:
            diet_quality = st.selectbox("🥗 Kualitas Pola Makan", ["Poor", "Fair", "Good"])
            internet_quality = st.selectbox("🌐 Kualitas Koneksi Internet", ["Poor", "Average", "Good"])
            parental_education_level = st.selectbox("👨‍👩‍👦 Pendidikan Orang Tua", ["High School", "Bachelor", "Master", "Unknown"])
            
        mental_health_rating = st.select_slider("🧠 Rating Kesehatan Mental Mandiri", options=list(range(1, 11)), value=5)
        extracurricular_participation = st.selectbox("🧩 Ikut Kegiatan Ekstrakurikuler/UKM?", ["No", "Yes"])

    st.markdown("<br>", unsafe_allow_html=True)
    btn_kalkulasi = st.button("🔍 Jalankan Kalkulasi & Prediksi", use_container_width=True)

# ------------------------------------------------------------------------------
# KOLOM KANAN: TEMPAT LIVE PREDIKSI (SAMPING-SAMPINGAN)
# ------------------------------------------------------------------------------
with main_col_right:
    if not btn_kalkulasi and 'calculated' not in st.session_state:
        st.markdown("""
            <div style="background: #F8F9FA; border: 2px dashed #CBD5E0; border-radius: 12px; padding: 40px; text-align: center; margin-top: 10px;">
                <h4 style="color: #718096; margin: 0;">📊 Menunggu Analisis</h4>
                <p style="color: #A0AEC0; font-size: 14px; margin-top: 8px;">
                    Silakan isi data parameter di sebelah kiri, kemudian klik tombol <strong>"Jalankan Kalkulasi & Prediksi"</strong> untuk melihat hasil analisis AI langsung di panel ini.
                </p>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.session_state['calculated'] = True

        input_dict = {
            'age': age, 'gender': gender, 'study_hours_per_day': study_hours_per_day,
            'social_media_hours': social_media_hours, 'netflix_hours': netflix_hours,
            'part_time_job': part_time_job, 'attendance_percentage': attendance_percentage,
            'sleep_hours': sleep_hours, 'diet_quality': diet_quality,
            'exercise_frequency': exercise_frequency, 'parental_education_level': parental_education_level,
            'internet_quality': internet_quality, 'mental_health_rating': mental_health_rating,
            'extracurricular_participation': extracurricular_participation
        }

        input_df = pd.DataFrame([input_dict])

        # Preprocessing Data
        for col in categorical_columns:
            le = label_encoders[col]
            if input_df[col].iloc[0] in le.classes_:
                input_df[col] = le.transform(input_df[col])
            else:
                input_df[col] = le.transform([le.classes_[0]])

        input_df[numerical_columns] = scaler.transform(input_df[numerical_columns])
        
        expected_columns = ['age', 'gender', 'study_hours_per_day', 'social_media_hours',
                             'netflix_hours', 'part_time_job', 'attendance_percentage',
                             'sleep_hours', 'diet_quality', 'exercise_frequency',
                             'parental_education_level', 'internet_quality',
                             'mental_health_rating', 'extracurricular_participation']
        input_df = input_df[expected_columns]

        # Inference Model
        pred_encoded = model.predict(input_df)[0]
        pred_label_id = le_target.inverse_transform([pred_encoded])[0]
        pred_label_en = label_translation[pred_label_id]

        pred_proba = model.predict_proba(input_df)[0]
        proba_df = pd.DataFrame({
            'Category': [label_translation[c] for c in le_target.classes_],
            'Probability': pred_proba
        })

        color = label_color[pred_label_en]
        bg_color = label_bg_color[pred_label_en]
        emoji = label_emoji[pred_label_en]

        # Komponen Card Output Hasil Prediksi
        st.markdown(
            f"""
            <div style="
                background-color: {bg_color};
                border-left: 6px solid {color};
                border-radius: 12px;
                padding: 22px;
                margin-bottom: 20px;
                box-shadow: 0 4px 10px rgba(0, 0, 0, 0.04);
            ">
                <h3 style="color:{color}; margin:0; font-weight:700; display:flex; align-items:center; gap:10px; font-size:1.35rem;">
                    {emoji} Hasil Analisis Performa: {pred_label_en}
                </h3>
                <p style="margin-top:8px; font-size:15px; color:#4A5568; line-height:1.5;">
                    Berdasarkan model Machine Learning, tingkat pencapaian nilai/akademikmu diproyeksikan masuk ke dalam kategori <strong style="color:{color}; font-size:16px;">{pred_label_en}</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Bagian Visualisasi Tingkat Keyakinan Model & Tips Berdampingan Kecil
        st.markdown("<p style='font-weight:700; color:#2D3748; margin-bottom:5px; font-size:15px;'>📊 Tingkat Akurasi Prediksi (Confidence Level)</p>", unsafe_allow_html=True)
        
        # Pembuatan Chart Horizontal yang Minimalis & Bersih
        fig, ax = plt.subplots(figsize=(5.5, 2.3))
        fig.patch.set_facecolor('#ffffff')
        ax.set_facecolor('#ffffff')
        
        colors_bar = [label_color[c] for c in proba_df['Category']]
        bars = ax.barh(proba_df['Category'], proba_df['Probability'], color=colors_bar, height=0.5, edgecolor='none')
        
        ax.set_xlim(0, 1.15)
        ax.xaxis.grid(True, linestyle='--', alpha=0.5, color='#E2E8F0')
        ax.set_axisbelow(True)
        
        for spine in ['top', 'right', 'left', 'bottom']:
            ax.spines[spine].set_visible(False)
            
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 0.02, bar.get_y() + bar.get_height()/2, f"{width*100:.1f}%", 
                    va='center', ha='left', fontsize=9.5, fontweight='bold', color='#4A5568')
            
        plt.tight_layout()
        st.pyplot(fig)

        # Panel Tips Rekomendasi Pintar di Bagian Bawah Kolom Kanan
        st.markdown("<p style='font-weight:700; color:#2D3748; margin-top:15px; margin-bottom:10px; font-size:15px;'>💡 Rekomendasi Strategis Berdasarkan Polamu</p>", unsafe_allow_html=True)
        
        tips = []
        if study_hours_per_day < 3:
            tips.append("📚 Porsi Belajar: Tambah durasi belajar mandiri sekitar 30-60 menit sehari untuk memperkuat fondasi pemahaman.")
        if social_media_hours > 4:
            tips.append("📱 Manajemen Medsom: Batasi waktu gulir media sosial agar energi fokus harian tidak cepat terkuras habis.")
        if sleep_hours < 6:
            tips.append("😴 Restorasi Otak: Kurang tidur menghambat daya ingat jangka panjang. Upayakan istirahat konstan minimal 6-7 jam.")
        if attendance_percentage < 75:
            tips.append("🏫 Atensi Kelas: Persentase kehadiranmu tergolong rentan. Sempatkan hadir agar tidak tertinggal materi krusial.")
        if mental_health_rating <= 4:
            tips.append("🧠 Keseimbangan Mental: Jangan ragu meluangkan waktu sejenak untuk relaksasi atau bercerita ke rekan dekat demi mereduksi beban pikiran.")

        if not tips:
            st.success("🎉 Seluruh indikator kebiasaan harianmu sudah menunjukkan tren yang sangat positif dan seimbang. Pertahankan ritme luar biasa ini!")
        else:
            for tip in tips:
                st.markdown(f"<div style='background-color:#F8F9FA; padding:10px 14px; border-radius:8px; margin-bottom:8px; border: 1px solid #E2E8F0; font-size:13.5px; color:#4A5568; line-height:1.4;'>{tip}</div>", unsafe_allow_html=True)

# Footer Disclaimer (Wide Style)
st.markdown("<hr style='margin-top:30px; border:0.5px solid #E2E8F0;'>", unsafe_allow_html=True)
st.caption(
    "⚠️ Catatan: Dashboard analitik ini menggunakan pemodelan statistik berbasis Machine Learning untuk keperluan refleksi diri akademis mahasiswa "
    "dan tidak ditujukan sebagai penentu mutlak nilai kelulusan maupun rekam jejak formal."
)