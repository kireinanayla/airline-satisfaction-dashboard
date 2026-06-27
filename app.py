import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import LabelEncoder

# ==================== KONFIGURASI HALAMAN ====================
st.set_page_config(
    page_title="Prediksi Kepuasan Penumpang Maskapai",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CSS ====================
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a3e 0%, #0a0a1a 100%);
        padding: 1.5rem 2rem;
        border-radius: 15px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(100,149,237,0.3);
    }
    .result-satisfied {
        background: linear-gradient(135deg, #0d2b1a, #0a1f12);
        border: 2px solid #00cc66;
        border-radius: 15px;
        padding: 2rem;
        text-align: center;
    }
    .result-dissatisfied {
        background: linear-gradient(135deg, #2b0d0d, #1f0a0a);
        border: 2px solid #ff4444;
        border-radius: 15px;
        padding: 2rem;
        text-align: center;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a3e 0%, #0f0f25 100%);
        border: 1px solid rgba(100,149,237,0.25);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .section-title {
        color: #6495ED;
        font-size: 1.1rem;
        font-weight: bold;
        border-bottom: 1px solid rgba(100,149,237,0.3);
        padding-bottom: 0.4rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ==================== LOAD MODEL ====================
@st.cache_resource
def load_model():
    model = joblib.load('model_xgboost.pkl')
    return model

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"⚠️ Model tidak ditemukan. Pastikan file `model_xgboost.pkl` ada di folder yang sama. Error: {e}")

# ==================== FUNGSI ENCODING ====================
def encode_inputs(gender, customer_type, type_of_travel, flight_class):
    # Sesuai urutan LabelEncoder (alphabetical)
    gender_enc = 0 if gender == "Female" else 1
    customer_enc = 0 if customer_type == "disloyal Customer" else 1
    travel_enc = 0 if type_of_travel == "Business travel" else 1
    class_enc = {"Business": 0, "Eco": 1, "Eco Plus": 2}[flight_class]
    return gender_enc, customer_enc, travel_enc, class_enc

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("## ✈️ Navigasi")
    menu = st.radio("", ["🔮 Prediksi Kepuasan", "📊 Tentang Model"], index=0)
    st.markdown("---")
    st.markdown("""
    <div style="font-size:13px; color: rgba(255,255,255,0.5);">
    <b>Dataset:</b> Airline Passenger Satisfaction (Kaggle)<br><br>
    <b>Model:</b> XGBoost Classifier<br><br>
    <b>Metode Perbandingan:</b><br>
    • Regresi Logistik Biner<br>
    • Random Forest<br>
    • XGBoost ✓ (terbaik)
    </div>
    """, unsafe_allow_html=True)

# ==================== HEADER ====================
st.markdown("""
<div class="main-header">
    <h1 style="margin:0; color:white;">✈️ Prediksi Kepuasan Penumpang Maskapai Penerbangan</h1>
    <p style="margin:0.4rem 0 0 0; color:rgba(255,255,255,0.6);">
        Menggunakan model XGBoost — terbaik dari perbandingan Regresi Logistik Biner, Random Forest, dan XGBoost
    </p>
</div>
""", unsafe_allow_html=True)

# ==================== MENU: PREDIKSI ====================
if menu == "🔮 Prediksi Kepuasan":

    st.markdown("### 📋 Masukkan Data Penumpang")
    st.markdown("Isi seluruh informasi berikut, lalu klik tombol **Prediksi** di bawah.")

    # ---------- BARIS 1: Info Pribadi ----------
    st.markdown('<div class="section-title">👤 Informasi Penumpang</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
    with c2:
        customer_type = st.selectbox("Customer Type", ["Loyal Customer", "disloyal Customer"])
    with c3:
        age = st.number_input("Age", min_value=1, max_value=100, value=30)
    with c4:
        type_of_travel = st.selectbox("Type of Travel", ["Business travel", "Personal Travel"])

    # ---------- BARIS 2: Info Penerbangan ----------
    st.markdown('<div class="section-title">🛫 Informasi Penerbangan</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        flight_class = st.selectbox("Class", ["Business", "Eco", "Eco Plus"])
    with c2:
        flight_distance = st.number_input("Flight Distance (km)", min_value=0, max_value=10000, value=1000)
    with c3:
        departure_delay = st.number_input("Departure Delay (menit)", min_value=0, max_value=1500, value=0)
    with c4:
        arrival_delay = st.number_input("Arrival Delay (menit)", min_value=0, max_value=1500, value=0)

    # ---------- BARIS 3: Rating Layanan ----------
    st.markdown('<div class="section-title">⭐ Penilaian Layanan (skala 0–5)</div>', unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        wifi = st.slider("Inflight Wifi Service", 0, 5, 3)
        departure_time = st.slider("Departure/Arrival Time Convenient", 0, 5, 3)
        online_booking = st.slider("Ease of Online Booking", 0, 5, 3)
        gate_loc = st.slider("Gate Location", 0, 5, 3)
        food_drink = st.slider("Food and Drink", 0, 5, 3)
        online_boarding = st.slider("Online Boarding", 0, 5, 3)

    with col_b:
        seat_comfort = st.slider("Seat Comfort", 0, 5, 3)
        entertainment = st.slider("Inflight Entertainment", 0, 5, 3)
        onboard_service = st.slider("On-board Service", 0, 5, 3)
        leg_room = st.slider("Leg Room Service", 0, 5, 3)

    with col_c:
        baggage = st.slider("Baggage Handling", 0, 5, 3)
        checkin = st.slider("Checkin Service", 0, 5, 3)
        inflight_service = st.slider("Inflight Service", 0, 5, 3)
        cleanliness = st.slider("Cleanliness", 0, 5, 3)

    st.markdown("---")

    # ---------- TOMBOL PREDIKSI ----------
    if st.button("🔮 Prediksi Kepuasan", use_container_width=True, type="primary"):
        if not model_loaded:
            st.error("Model belum ter-load. Pastikan file model_xgboost.pkl tersedia.")
        else:
            gender_enc, customer_enc, travel_enc, class_enc = encode_inputs(
                gender, customer_type, type_of_travel, flight_class
            )

            input_data = pd.DataFrame([[
                gender_enc, customer_enc, age, travel_enc, class_enc,
                flight_distance, wifi, departure_time, online_booking,
                gate_loc, food_drink, online_boarding, seat_comfort,
                entertainment, onboard_service, leg_room, baggage,
                checkin, inflight_service, cleanliness,
                departure_delay, arrival_delay
            ]], columns=[
                'Gender', 'Customer Type', 'Age', 'Type of Travel', 'Class',
                'Flight Distance', 'Inflight wifi service',
                'Departure/Arrival time convenient', 'Ease of Online booking',
                'Gate location', 'Food and drink', 'Online boarding',
                'Seat comfort', 'Inflight entertainment', 'On-board service',
                'Leg room service', 'Baggage handling', 'Checkin service',
                'Inflight service', 'Cleanliness',
                'Departure Delay in Minutes', 'Arrival Delay in Minutes'
            ])

            prediction = model.predict(input_data)[0]
            proba = model.predict_proba(input_data)[0]

            st.markdown("---")
            st.markdown("### 🎯 Hasil Prediksi")

            col_res, col_prob = st.columns([1, 1])

            with col_res:
                if prediction == 1:
                    st.markdown("""
                    <div class="result-satisfied">
                        <div style="font-size: 4rem;">😊</div>
                        <div style="font-size: 1.8rem; font-weight: bold; color: #00cc66; margin: 0.5rem 0;">
                            SATISFIED
                        </div>
                        <div style="color: rgba(255,255,255,0.7);">
                            Penumpang diprediksi <b>puas</b> dengan layanan maskapai.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="result-dissatisfied">
                        <div style="font-size: 4rem;">😞</div>
                        <div style="font-size: 1.8rem; font-weight: bold; color: #ff4444; margin: 0.5rem 0;">
                            NEUTRAL / DISSATISFIED
                        </div>
                        <div style="color: rgba(255,255,255,0.7);">
                            Penumpang diprediksi <b>tidak puas</b> dengan layanan maskapai.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            with col_prob:
                fig = go.Figure(go.Pie(
                    labels=["Neutral/Dissatisfied", "Satisfied"],
                    values=[proba[0] * 100, proba[1] * 100],
                    hole=0.6,
                    marker_colors=["#ff4444", "#00cc66"],
                    textinfo="label+percent",
                    textfont_size=13,
                ))
                fig.update_layout(
                    title="Probabilitas Prediksi",
                    template="plotly_dark",
                    height=320,
                    margin=dict(t=50, b=10, l=10, r=10),
                    showlegend=False,
                )
                fig.add_annotation(
                    text=f"{max(proba)*100:.1f}%",
                    x=0.5, y=0.5,
                    font_size=26, font_color="white",
                    showarrow=False
                )
                st.plotly_chart(fig, use_container_width=True)

            # Radar chart faktor layanan
            st.markdown("### 📡 Profil Layanan yang Diinput")
            categories = [
                "Wifi", "Dep/Arr Time", "Online Booking", "Gate Loc",
                "Food & Drink", "Online Boarding", "Seat Comfort",
                "Entertainment", "Onboard Svc", "Leg Room",
                "Baggage", "Checkin", "Inflight Svc", "Cleanliness"
            ]
            values_radar = [
                wifi, departure_time, online_booking, gate_loc,
                food_drink, online_boarding, seat_comfort,
                entertainment, onboard_service, leg_room,
                baggage, checkin, inflight_service, cleanliness
            ]
            fig_radar = go.Figure(go.Scatterpolar(
                r=values_radar + [values_radar[0]],
                theta=categories + [categories[0]],
                fill='toself',
                line_color='#6495ED',
                fillcolor='rgba(100,149,237,0.2)',
            ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 5])),
                template="plotly_dark",
                height=420,
                margin=dict(t=30, b=30),
            )
            st.plotly_chart(fig_radar, use_container_width=True)

# ==================== MENU: TENTANG MODEL ====================
elif menu == "📊 Tentang Model":
    st.markdown("### 📊 Perbandingan Performa Model")
    st.markdown("Berikut adalah ringkasan hasil evaluasi ketiga model yang dibandingkan dalam penelitian ini.")

    # Tabel perbandingan (isi dengan nilai aktual dari notebook)
    df_metrics = pd.DataFrame({
        "Model": ["Regresi Logistik Biner", "Random Forest", "XGBoost"],
        "Accuracy": [0.872, 0.963, 0.969],
        "Precision": [0.871, 0.963, 0.969],
        "Recall": [0.872, 0.963, 0.969],
        "F1-Score": [0.871, 0.963, 0.969],
    })

    st.dataframe(df_metrics.style.highlight_max(
        subset=["Accuracy", "Precision", "Recall", "F1-Score"],
        color="#1a4a1a"
    ), use_container_width=True)

    st.info("⚠️ Nilai di atas adalah placeholder. Ganti dengan nilai aktual dari notebook kamu ya!")

    # Bar chart perbandingan
    fig = go.Figure()
    metrics_cols = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors = ["#6495ED", "#00cc66", "#ffaa00"]

    for i, row in df_metrics.iterrows():
        fig.add_trace(go.Bar(
            name=row["Model"],
            x=metrics_cols,
            y=[row[m] for m in metrics_cols],
            marker_color=colors[i],
        ))

    fig.update_layout(
        barmode="group",
        template="plotly_dark",
        title="Perbandingan Metrik Evaluasi Antar Model",
        yaxis=dict(range=[0.8, 1.0], title="Score"),
        xaxis_title="Metrik",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 🏆 Mengapa XGBoost?")
    st.markdown("""
    XGBoost dipilih sebagai model terbaik karena:
    - **Accuracy tertinggi** dibandingkan Regresi Logistik Biner dan Random Forest
    - **Gradient boosting** yang efisien untuk data tabular berskala besar
    - Mampu menangani **missing value** secara otomatis
    - Waktu training yang **relatif cepat** dengan performa optimal
    """)

# ==================== FOOTER ====================
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:rgba(255,255,255,0.3); font-size:12px; padding: 0.5rem;">
    ✈️ Dashboard Prediksi Kepuasan Penumpang Maskapai | EAS Pembelajaran Mesin 2025/2026
</div>
""", unsafe_allow_html=True)
