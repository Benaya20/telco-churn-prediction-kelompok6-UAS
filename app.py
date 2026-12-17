import os
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier

# ==============================================================================
# KONFIGURASI HALAMAN STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Telco Customer Churn Prediction | Kelompok 6 UMN",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Lokasi folder tempat app.py berada agar file .joblib selalu terdeteksi
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "churn_model_bundle.joblib")

# Custom CSS untuk tampilan modern dan bersih
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.15);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #ffffff;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        font-size: 0.95rem;
        color: #cbd5e1;
    }
    .risk-card-high {
        background-color: #fef2f2;
        border-left: 6px solid #dc2626;
        padding: 1.25rem;
        border-radius: 10px;
        color: #7f1d1d;
    }
    .risk-card-low {
        background-color: #f0fdf4;
        border-left: 6px solid #16a34a;
        padding: 1.25rem;
        border-radius: 10px;
        color: #14532d;
    }
    .cluster-box {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 1rem 1.25rem;
        border-radius: 10px;
        margin-top: 0.75rem;
        color: #0f172a;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# KONSTANTA FITUR & METADATA PROYEK
# ==============================================================================
RAW_NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
RAW_CAT_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
ENGINEERED_COLS = ["TotalServices", "AvgMonthlySpend", "ChargeDiff"]
ALL_NUM_COLS = RAW_NUM_COLS + ENGINEERED_COLS

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

CLUSTER_DESCRIPTIONS = {
    0: {
        "name": "Cluster 0 - Pelanggan Reguler (Tenure Menengah)",
        "risk_tag": "Risiko Moderat / Stabil",
        "desc": "Pelanggan dengan masa berlangganan menengah dan tagihan bulanan relatif terkendali dengan paket layanan dasar.",
    },
    1: {
        "name": "Cluster 1 - Pelanggan Baru Tagihan Tinggi (Segmen Kritis)",
        "risk_tag": "Risiko Churn Tertinggi (46,04% historis)",
        "desc": "Pelanggan baru (tenure rendah) dengan tagihan bulanan tinggi (umumnya Fiber Optic) dan kontrak bulanan.",
    },
    2: {
        "name": "Cluster 2 - Pelanggan Loyal Bernilai Tinggi",
        "risk_tag": "Risiko Churn Terendah (15,26% historis)",
        "desc": "Pelanggan jangka panjang (rata-rata >58 bulan) dengan banyak layanan tambahan aktif dan tingkat retensi sangat kuat.",
    },
}


# ==============================================================================
# FUNGSI FEATURE ENGINEERING & PREPROCESSING
# ==============================================================================
def engineer_features(df_input: pd.DataFrame, total_charges_median: float = 1397.475) -> pd.DataFrame:
    """Membersihkan data mentah Telco dan membentuk 3 fitur rekayasa sesuai metodologi CRISP-DM."""
    df = df_input.copy()

    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = (
            df["SeniorCitizen"]
            .replace({1: "Yes", 0: "No", "1": "Yes", "0": "No"})
            .astype(str)
        )

    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "tenure" in df.columns:
        df["tenure"] = df["tenure"].fillna(0)
    if "MonthlyCharges" in df.columns:
        med_mc = df["MonthlyCharges"].median() if df["MonthlyCharges"].notna().any() else 70.0
        df["MonthlyCharges"] = df["MonthlyCharges"].fillna(med_mc)
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = df["TotalCharges"].fillna(total_charges_median)

    available_services = [c for c in SERVICE_COLS if c in df.columns]
    df["TotalServices"] = (df[available_services] == "Yes").sum(axis=1)
    df["AvgMonthlySpend"] = df["TotalCharges"] / np.maximum(df["tenure"], 1)
    df["ChargeDiff"] = df["MonthlyCharges"] - df["AvgMonthlySpend"]

    return df


def build_fallback_bundle() -> dict:
    """Membangun pipeline Gradient Boosting + K-Means cadangan jika file .joblib tidak tersedia atau beda versi."""
    rng = np.random.default_rng(42)
    n_samples = 600

    tenure = rng.integers(1, 73, size=n_samples)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n_samples, p=[0.55, 0.21, 0.24])
    internet = rng.choice(["Fiber optic", "DSL", "No"], size=n_samples, p=[0.44, 0.34, 0.22])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n_samples,
        p=[0.34, 0.23, 0.22, 0.21],
    )
    monthly = np.where(
        internet == "Fiber optic",
        rng.uniform(70, 115, size=n_samples),
        np.where(internet == "DSL", rng.uniform(45, 80, size=n_samples), rng.uniform(18, 30, size=n_samples)),
    )
    total = np.maximum(monthly * tenure + rng.normal(0, 25, size=n_samples), monthly)

    df_syn = pd.DataFrame(
        {
            "gender": rng.choice(["Male", "Female"], size=n_samples),
            "SeniorCitizen": rng.choice(["No", "Yes"], size=n_samples, p=[0.84, 0.16]),
            "Partner": rng.choice(["Yes", "No"], size=n_samples),
            "Dependents": rng.choice(["No", "Yes"], size=n_samples, p=[0.7, 0.3]),
            "tenure": tenure,
            "PhoneService": rng.choice(["Yes", "No"], size=n_samples, p=[0.9, 0.1]),
            "MultipleLines": rng.choice(["No", "Yes", "No phone service"], size=n_samples, p=[0.48, 0.42, 0.10]),
            "InternetService": internet,
            "OnlineSecurity": np.where(internet == "No", "No internet service", rng.choice(["No", "Yes"], size=n_samples, p=[0.65, 0.35])),
            "OnlineBackup": np.where(internet == "No", "No internet service", rng.choice(["No", "Yes"], size=n_samples, p=[0.55, 0.45])),
            "DeviceProtection": np.where(internet == "No", "No internet service", rng.choice(["No", "Yes"], size=n_samples, p=[0.55, 0.45])),
            "TechSupport": np.where(internet == "No", "No internet service", rng.choice(["No", "Yes"], size=n_samples, p=[0.65, 0.35])),
            "StreamingTV": np.where(internet == "No", "No internet service", rng.choice(["No", "Yes"], size=n_samples)),
            "StreamingMovies": np.where(internet == "No", "No internet service", rng.choice(["No", "Yes"], size=n_samples)),
            "Contract": contract,
            "PaperlessBilling": rng.choice(["Yes", "No"], size=n_samples, p=[0.6, 0.4]),
            "PaymentMethod": payment,
            "MonthlyCharges": np.round(monthly, 2),
            "TotalCharges": np.round(total, 2),
        }
    )

    logit = (
        -1.2
        + 1.35 * (df_syn["Contract"] == "Month-to-month").astype(float)
        - 1.10 * (df_syn["Contract"] == "Two year").astype(float)
        + 0.85 * (df_syn["InternetService"] == "Fiber optic").astype(float)
        + 0.55 * (df_syn["PaymentMethod"] == "Electronic check").astype(float)
        - 0.032 * df_syn["tenure"]
        + 0.012 * df_syn["MonthlyCharges"]
        - 0.45 * (df_syn["OnlineSecurity"] == "Yes").astype(float)
        - 0.40 * (df_syn["TechSupport"] == "Yes").astype(float)
    )
    prob = 1 / (1 + np.exp(-logit))
    y_syn = (rng.uniform(0, 1, size=n_samples) < prob).astype(int)

    df_feat = engineer_features(df_syn)
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ALL_NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), RAW_CAT_COLS),
        ]
    )
    X_proc = preprocessor.fit_transform(df_feat[ALL_NUM_COLS + RAW_CAT_COLS])

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(X_proc)

    model = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    )
    model.fit(X_proc, y_syn)

    return {
        "model": model,
        "preprocessor": preprocessor,
        "kmeans": kmeans,
        "threshold": 0.350,
        "total_charges_median": float(df_feat["TotalCharges"].median()),
        "feature_cols": ALL_NUM_COLS + RAW_CAT_COLS,
        "is_fallback": True,
    }


def _extract_bundle(raw_bundle, source_label: str):
    """Mengekstrak komponen model dari objek hasil joblib.load."""
    if isinstance(raw_bundle, dict):
        model = (
            raw_bundle.get("model")
            or raw_bundle.get("best_model")
            or raw_bundle.get("classifier")
            or raw_bundle.get("gb_model")
        )
        if model is None:
            raise ValueError("Kunci 'model' tidak ditemukan di dalam file bundle .joblib.")

        preprocessor = (
            raw_bundle.get("preprocessor")
            or raw_bundle.get("transformer")
            or raw_bundle.get("preprocess")
        )
        kmeans = (
            raw_bundle.get("kmeans")
            or raw_bundle.get("kmeans_model")
            or raw_bundle.get("cluster_model")
        )

        raw_thr = (
            raw_bundle.get("threshold")
            if raw_bundle.get("threshold") is not None
            else (
                raw_bundle.get("best_threshold")
                if raw_bundle.get("best_threshold") is not None
                else raw_bundle.get("optimal_threshold")
            )
        )
        threshold = float(raw_thr) if raw_thr is not None else 0.350
        median_tc = float(raw_bundle.get("total_charges_median", 1397.475))
        feature_cols = (
            raw_bundle.get("feature_cols")
            or raw_bundle.get("input_features")
            or (ALL_NUM_COLS + RAW_CAT_COLS)
        )

        return {
            "model": model,
            "preprocessor": preprocessor,
            "kmeans": kmeans,
            "threshold": threshold,
            "total_charges_median": median_tc,
            "feature_cols": feature_cols,
            "raw_bundle": raw_bundle,
            "is_fallback": False,
            "source_label": source_label,
        }

    if raw_bundle is None or not hasattr(raw_bundle, "predict_proba"):
        raise ValueError("Isi file .joblib bukan model yang mendukung predict_proba.")

    return {
        "model": raw_bundle,
        "preprocessor": None,
        "kmeans": None,
        "threshold": 0.350,
        "total_charges_median": 1397.475,
        "feature_cols": ALL_NUM_COLS + RAW_CAT_COLS,
        "is_fallback": False,
        "source_label": source_label,
    }


@st.cache_resource
def load_model_bundle(uploaded_bytes=None):
    """Memuat churn_model_bundle.joblib dengan proteksi anti-crash saat beda versi scikit-learn."""
    local_path = None
    if os.path.exists(DEFAULT_MODEL_PATH):
        local_path = DEFAULT_MODEL_PATH
    elif os.path.exists("churn_model_bundle.joblib"):
        local_path = "churn_model_bundle.joblib"

    try:
        if uploaded_bytes is not None:
            raw_bundle = joblib.load(io.BytesIO(uploaded_bytes))
            return _extract_bundle(raw_bundle, "File Upload (.joblib)")
        if local_path is not None:
            raw_bundle = joblib.load(local_path)
            return _extract_bundle(raw_bundle, "churn_model_bundle.joblib")

        bundle = build_fallback_bundle()
        bundle["source_label"] = "Mode Demo Internal"
        return bundle
    except Exception as err:
        bundle = build_fallback_bundle()
        bundle["source_label"] = "Mode Demo Internal"
        bundle["load_error"] = f"{type(err).__name__}: {err}"
        return bundle


def run_prediction(df_raw: pd.DataFrame, bundle: dict, threshold: float) -> pd.DataFrame:
    """Menjalankan preprocessing, segmentasi K-Means, dan prediksi probabilitas churn."""
    df_feat = engineer_features(df_raw, total_charges_median=bundle.get("total_charges_median", 1397.475))
    model = bundle["model"]
    preprocessor = bundle.get("preprocessor")
    kmeans = bundle.get("kmeans")
    feature_cols = bundle.get("feature_cols") or (ALL_NUM_COLS + RAW_CAT_COLS)

    if preprocessor is not None:
        try:
            X_input = df_feat[feature_cols]
            X_transformed = preprocessor.transform(X_input)
        except Exception:
            df_alt = df_feat.copy()
            if "SeniorCitizen" in df_alt.columns:
                df_alt["SeniorCitizen"] = df_alt["SeniorCitizen"].replace({"Yes": 1, "No": 0}).astype(int)
            X_input = df_alt[feature_cols]
            X_transformed = preprocessor.transform(X_input)

        probs = model.predict_proba(X_transformed)[:, 1]
        if kmeans is not None:
            try:
                clusters = kmeans.predict(X_transformed)
            except Exception:
                clusters = np.where(df_feat["tenure"] < 15, 1, np.where(df_feat["tenure"] > 45, 2, 0))
        else:
            clusters = np.where(df_feat["tenure"] < 15, 1, np.where(df_feat["tenure"] > 45, 2, 0))
    else:
        try:
            probs = model.predict_proba(df_feat[feature_cols])[:, 1]
        except Exception:
            df_alt = df_feat.copy()
            if "SeniorCitizen" in df_alt.columns:
                df_alt["SeniorCitizen"] = df_alt["SeniorCitizen"].replace({"Yes": 1, "No": 0}).astype(int)
            probs = model.predict_proba(df_alt[feature_cols])[:, 1]
        clusters = np.where(df_feat["tenure"] < 15, 1, np.where(df_feat["tenure"] > 45, 2, 0))

    preds = (probs >= threshold).astype(int)

    results = df_feat.copy()
    results["Cluster_ID"] = clusters
    results["Segmen_Pelanggan"] = [
        CLUSTER_DESCRIPTIONS.get(int(c), {}).get("name", f"Cluster {c}") for c in clusters
    ]
    results["Probabilitas_Churn"] = np.round(probs, 4)
    results["Prediksi_Churn"] = np.where(preds == 1, "Yes (Berisiko Churn)", "No (Bertahan)")
    results["Status_Risiko"] = np.where(
        probs >= 0.65,
        "Sangat Tinggi",
        np.where(probs >= threshold, "Tinggi (Perlu Retensi)", "Rendah (Aman)"),
    )
    return results


def generate_retention_actions(row: pd.Series, is_churn: bool) -> list:
    """Menyusun rekomendasi strategi retensi berbasis pemicu risiko pelanggan."""
    if not is_churn:
        return [
            "Pertahankan kualitas layanan dan tawarkan program loyalitas atau poin reward berkala.",
            "Tawarkan cross-selling ringan (seperti upgrade kecepatan atau paket keluarga) tanpa kenaikan biaya signifikan.",
        ]

    actions = []
    if row.get("Contract") == "Month-to-month":
        actions.append("Tawarkan diskon khusus 15-20% selama 3 bulan pertama untuk migrasi dari kontrak bulanan ke kontrak 1 tahun.")
    if row.get("InternetService") == "Fiber optic" and row.get("OnlineSecurity") == "No":
        actions.append("Berikan gratis layanan Online Security dan Tech Support selama 6 bulan untuk meningkatkan nilai manfaat paket Fiber Optic.")
    if row.get("PaymentMethod") == "Electronic check":
        actions.append("Berikan cashback tagihan bagi pelanggan yang beralih ke metode pembayaran otomatis (Auto-Debit / Kartu Kredit).")
    if float(row.get("tenure", 0)) <= 12:
        actions.append("Lakukan onboarding check-in proaktif oleh tim Customer Success pada masa kritis 12 bulan pertama.")
    if not actions:
        actions.append("Hubungi pelanggan melalui tim retensi prioritas dengan penawaran paket bundling hemat sesuai profil pemakaian.")
    return actions


# ==============================================================================
# SIDEBAR NAVIGASI & KONFIGURASI MODEL
# ==============================================================================
with st.sidebar:
    st.markdown("### ⚙️ Konfigurasi Prediksi")

    with st.expander("Upload Model Manual (Opsional)", expanded=False):
        uploaded_joblib = st.file_uploader(
            "Pilih file .joblib / .pkl",
            type=["joblib", "pkl"],
            help="Gunakan opsi ini jika ingin mengganti artefak model secara manual.",
        )

    bundle = load_model_bundle(uploaded_joblib.getvalue() if uploaded_joblib is not None else None)

    if bundle.get("load_error"):
        st.warning(
            f"Model artefak belum kompatibel di environment ini (`{bundle.get('load_error')}`). "
            "Aplikasi berjalan menggunakan **Model Demo Internal**."
        )
    elif bundle.get("is_fallback"):
        st.warning(
            "File `churn_model_bundle.joblib` belum ditemukan. "
            "Aplikasi berjalan menggunakan **Model Demo Internal**."
        )
    else:
        st.success(f"Model aktif: **{bundle.get('source_label')}**")

    st.markdown("---")
    threshold = st.slider(
        "Decision Threshold Probabilitas",
        min_value=0.10,
        max_value=0.90,
        value=float(bundle.get("threshold", 0.350)),
        step=0.01,
        help="Ambang batas optimal hasil kalibrasi CRISP-DM Kelompok 6 adalah 0.350 untuk memaksimalkan F1-Score dan Recall.",
    )

    st.markdown("---")
    st.markdown(
        f"""
        **Identitas Proyek:**
        - **Mata Kuliah:** IS389 Data Analysis
        - **Kelompok:** Kelompok 6 (UMN)
        - **Algoritma Utama:** Tuned Gradient Boosting & K-Means ($K=3$)
        - **Performa Uji:** F1-Score `0.6399` | Recall `72.46%` | AUC `0.8443`
        - **Scikit-Learn Aktif:** `{sklearn.__version__}`
        """
    )

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.markdown(
    """
    <div class="main-header">
        <h1>📡 Sistem Prediksi & Segmentasi Customer Churn Telekomunikasi</h1>
        <p>Implementasi End-to-End CRISP-DM • Hybrid K-Means Clustering & Tuned Gradient Boosting (Threshold Optimal 0,350)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    [
        "🎯 Prediksi Individual",
        "📂 Prediksi Batch (CSV)",
        "📊 Performa & Ringkasan Model",
    ]
)

# ==============================================================================
# TAB 1: PREDIKSI INDIVIDUAL
# ==============================================================================
with tab1:
    st.subheader("Simulasi Profil Pelanggan Individual")
    st.write("Masukkan atribut demografi, layanan aktif, dan informasi tagihan pelanggan untuk memprediksi probabilitas churn secara real-time.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**1. Profil Demografi**")
        gender = st.selectbox("Jenis Kelamin (Gender)", ["Female", "Male"])
        senior_citizen = st.selectbox("Lansia (Senior Citizen)", ["No", "Yes"])
        partner = st.selectbox("Memiliki Pasangan (Partner)", ["Yes", "No"])
        dependents = st.selectbox("Memiliki Tanggungan (Dependents)", ["No", "Yes"])
        tenure = st.slider("Lama Berlangganan / Tenure (Bulan)", min_value=0, max_value=72, value=6)

    with col2:
        st.markdown("**2. Layanan Telekomunikasi**")
        phone_service = st.selectbox("Layanan Telepon (PhoneService)", ["Yes", "No"])
        multiple_lines = st.selectbox(
            "Saluran Ganda (MultipleLines)",
            ["No", "Yes", "No phone service"] if phone_service == "Yes" else ["No phone service"],
        )
        internet_service = st.selectbox("Layanan Internet (InternetService)", ["Fiber optic", "DSL", "No"])

        inet_options = ["No", "Yes"] if internet_service != "No" else ["No internet service"]
        online_security = st.selectbox("Online Security", inet_options)
        online_backup = st.selectbox("Online Backup", inet_options)
        device_protection = st.selectbox("Device Protection", inet_options)
        tech_support = st.selectbox("Tech Support", inet_options)
        streaming_tv = st.selectbox("Streaming TV", inet_options)
        streaming_movies = st.selectbox("Streaming Movies", inet_options)

    with col3:
        st.markdown("**3. Kontrak & Tagihan**")
        contract = st.selectbox("Jenis Kontrak (Contract)", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Tagihan Tanpa Kertas (PaperlessBilling)", ["Yes", "No"])
        payment_method = st.selectbox(
            "Metode Pembayaran (PaymentMethod)",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input(
            "Tagihan Bulanan / MonthlyCharges ($)",
            min_value=15.0,
            max_value=150.0,
            value=89.50,
            step=0.50,
        )
        auto_total = st.checkbox("Hitung TotalCharges otomatis (tenure × MonthlyCharges)", value=True)
        default_total = float(max(tenure, 1) * monthly_charges)
        total_charges = st.number_input(
            "Total Tagihan / TotalCharges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=default_total,
            step=10.0,
            disabled=auto_total,
        )
        if auto_total:
            total_charges = default_total

    st.markdown("---")
    predict_btn = st.button("🔍 Jalankan Prediksi Risiko Churn", type="primary", use_container_width=True)

    if predict_btn:
        sample_df = pd.DataFrame(
            [
                {
                    "gender": gender,
                    "SeniorCitizen": senior_citizen,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone_service,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet_service,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": tech_support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,
                    "Contract": contract,
                    "PaperlessBilling": paperless_billing,
                    "PaymentMethod": payment_method,
                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges,
                }
            ]
        )

        res = run_prediction(sample_df, bundle, threshold).iloc[0]
        prob_val = float(res["Probabilitas_Churn"])
        is_churn = prob_val >= threshold
        cluster_id = int(res["Cluster_ID"])
        cluster_info = CLUSTER_DESCRIPTIONS.get(cluster_id, CLUSTER_DESCRIPTIONS[0])

        res_col1, res_col2 = st.columns([1.2, 1])

        with res_col1:
            if is_churn:
                st.markdown(
                    f"""
                    <div class="risk-card-high">
                        <h3 style="margin:0 0 0.4rem 0;">⚠️ PERINGATAN: PELANGGAN BERISIKO CHURN</h3>
                        <p style="margin:0; font-size:1.05rem;">
                            Probabilitas Churn: <b>{prob_val*100:.2f}%</b> (Melewati ambang batas <b>{threshold*100:.1f}%</b>)
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="risk-card-low">
                        <h3 style="margin:0 0 0.4rem 0;">✅ AMAN: PELANGGAN DIPREDIKSI BERTAHAN</h3>
                        <p style="margin:0; font-size:1.05rem;">
                            Probabilitas Churn: <b>{prob_val*100:.2f}%</b> (Di bawah ambang batas <b>{threshold*100:.1f}%</b>)
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")
            st.progress(min(max(prob_val, 0.0), 1.0))

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Layanan Aktif", f"{int(res['TotalServices'])} Layanan")
            m2.metric("Rata-Rata Spend/Bln", f"${res['AvgMonthlySpend']:.2f}")
            m3.metric("Selisih Tagihan (ChargeDiff)", f"${res['ChargeDiff']:+.2f}")

            st.markdown(
                f"""
                <div class="cluster-box">
                    <b>🧩 Segmen K-Means:</b> {cluster_info['name']}<br>
                    <b>Profil Risiko Segmen:</b> {cluster_info['risk_tag']}<br>
                    <small>{cluster_info['desc']}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with res_col2:
            st.markdown("### 💡 Rekomendasi Tindakan Retensi")
            actions = generate_retention_actions(res, is_churn)
            for idx, act in enumerate(actions, start=1):
                st.info(f"**{idx}.** {act}")

# ==============================================================================
# TAB 2: PREDIKSI BATCH (CSV)
# ==============================================================================
with tab2:
    st.subheader("Pemrosesan Prediksi Massal (Batch CSV)")
    st.write(
        "Unggah file dataset pelanggan berformat `.csv` (seperti `WA_Fn-UseC_-Telco-Customer-Churn.csv` atau data pelanggan baru) "
        "untuk menghasilkan skor probabilitas churn, segmen klaster K-Means, dan status risiko seluruh pelanggan sekaligus."
    )

    b_col1, b_col2 = st.columns([2, 1])
    with b_col1:
        uploaded_csv = st.file_uploader("Pilih file CSV pelanggan", type=["csv"])
    with b_col2:
        st.write("")
        st.write("")
        use_demo_csv = st.button("🧪 Gunakan 25 Data Sampel Simulasi", use_container_width=True)

    batch_df = None
    if uploaded_csv is not None:
        batch_df = pd.read_csv(uploaded_csv)
    elif use_demo_csv:
        rng = np.random.default_rng(101)
        n_demo = 25
        batch_df = pd.DataFrame(
            {
                "customerID": [f"CUST-{1000+i}" for i in range(n_demo)],
                "gender": rng.choice(["Female", "Male"], size=n_demo),
                "SeniorCitizen": rng.choice([0, 1], size=n_demo, p=[0.8, 0.2]),
                "Partner": rng.choice(["Yes", "No"], size=n_demo),
                "Dependents": rng.choice(["No", "Yes"], size=n_demo),
                "tenure": rng.integers(1, 72, size=n_demo),
                "PhoneService": ["Yes"] * n_demo,
                "MultipleLines": rng.choice(["No", "Yes"], size=n_demo),
                "InternetService": rng.choice(["Fiber optic", "DSL", "No"], size=n_demo),
                "OnlineSecurity": rng.choice(["No", "Yes"], size=n_demo),
                "OnlineBackup": rng.choice(["No", "Yes"], size=n_demo),
                "DeviceProtection": rng.choice(["No", "Yes"], size=n_demo),
                "TechSupport": rng.choice(["No", "Yes"], size=n_demo),
                "StreamingTV": rng.choice(["No", "Yes"], size=n_demo),
                "StreamingMovies": rng.choice(["No", "Yes"], size=n_demo),
                "Contract": rng.choice(["Month-to-month", "One year", "Two year"], size=n_demo),
                "PaperlessBilling": rng.choice(["Yes", "No"], size=n_demo),
                "PaymentMethod": rng.choice(
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                    size=n_demo,
                ),
                "MonthlyCharges": np.round(rng.uniform(22.0, 112.0, size=n_demo), 2),
            }
        )
        batch_df["TotalCharges"] = np.round(batch_df["tenure"] * batch_df["MonthlyCharges"], 2)

    if batch_df is not None:
        missing_cols = [c for c in (RAW_NUM_COLS + RAW_CAT_COLS) if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Kolom wajib berikut tidak ditemukan di file CSV: {', '.join(missing_cols)}")
        else:
            pred_df = run_prediction(batch_df, bundle, threshold)
            total_rows = len(pred_df)
            churn_count = int((pred_df["Probabilitas_Churn"] >= threshold).sum())
            churn_pct = (churn_count / total_rows * 100) if total_rows > 0 else 0.0
            avg_prob = float(pred_df["Probabilitas_Churn"].mean() * 100)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Pelanggan", f"{total_rows:,}")
            k2.metric("Prediksi Churn", f"{churn_count:,} Pelanggan")
            k3.metric("Rasio Prediksi Churn", f"{churn_pct:.2f}%")
            k4.metric("Rata-Rata Probabilitas", f"{avg_prob:.2f}%")

            st.markdown("---")
            chart_c1, chart_c2 = st.columns(2)
            with chart_c1:
                st.markdown("**Distribusi Status Risiko Prediksi**")
                fig1, ax1 = plt.subplots(figsize=(5.5, 3.4))
                status_counts = pred_df["Prediksi_Churn"].value_counts()
                colors = ["#dc2626" if "Yes" in idx else "#16a34a" for idx in status_counts.index]
                ax1.bar(status_counts.index, status_counts.values, color=colors, width=0.5)
                ax1.set_ylabel("Jumlah Pelanggan")
                ax1.grid(axis="y", linestyle="--", alpha=0.4)
                st.pyplot(fig1)
                plt.close(fig1)

            with chart_c2:
                st.markdown("**Distribusi Segmen Klaster K-Means**")
                fig2, ax2 = plt.subplots(figsize=(5.5, 3.4))
                cluster_counts = pred_df["Cluster_ID"].value_counts().sort_index()
                labels = [f"Cluster {i}" for i in cluster_counts.index]
                bar_colors = ["#2563eb", "#f59e0b", "#0d9488"][: len(cluster_counts)]
                ax2.bar(labels, cluster_counts.values, color=bar_colors, width=0.5)
                ax2.set_ylabel("Jumlah Pelanggan")
                ax2.grid(axis="y", linestyle="--", alpha=0.4)
                st.pyplot(fig2)
                plt.close(fig2)

            filter_risk = st.selectbox(
                "Filter Tampilan Tabel:",
                ["Semua Pelanggan", "Hanya Berisiko Churn (Yes)", "Hanya Bertahan (No)"],
            )
            display_df = pred_df.copy()
            if filter_risk == "Hanya Berisiko Churn (Yes)":
                display_df = display_df[display_df["Probabilitas_Churn"] >= threshold]
            elif filter_risk == "Hanya Bertahan (No)":
                display_df = display_df[display_df["Probabilitas_Churn"] < threshold]

            priority_cols = [
                c
                for c in [
                    "customerID",
                    "Contract",
                    "InternetService",
                    "tenure",
                    "MonthlyCharges",
                    "TotalServices",
                    "Cluster_ID",
                    "Probabilitas_Churn",
                    "Prediksi_Churn",
                    "Status_Risiko",
                ]
                if c in display_df.columns
            ]
            st.dataframe(display_df[priority_cols], use_container_width=True)

            csv_bytes = pred_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Hasil Lengkap Prediksi (.CSV)",
                data=csv_bytes,
                file_name="hasil_prediksi_churn_kelompok6.csv",
                mime="text/csv",
                type="primary",
            )

# ==============================================================================
# TAB 3: PERFORMA & RINGKASAN MODEL CRISP-DM
# ==============================================================================
with tab3:
    st.subheader("Perbandingan 6 Skenario Pemodelan & Segmentasi K-Means")
    st.write(
        "Evaluasi dilakukan pada 1.409 data uji (20% stratified split) dengan kalibrasi decision threshold berbasis F1-Score tertinggi."
    )

    eval_data = pd.DataFrame(
        [
            {"Skenario Model": "4. Tuned Gradient Boosting (Terbaik)", "Threshold": 0.350, "Accuracy": 0.7835, "Precision": 0.5729, "Recall": 0.7246, "F1-Score": 0.6399, "ROC-AUC": 0.8443},
            {"Skenario Model": "6. Hybrid K-Means + Tuned GB", "Threshold": 0.350, "Accuracy": 0.7800, "Precision": 0.5684, "Recall": 0.7112, "F1-Score": 0.6318, "ROC-AUC": 0.8430},
            {"Skenario Model": "5. Hybrid K-Means + LogReg", "Threshold": 0.440, "Accuracy": 0.7906, "Precision": 0.6000, "Recall": 0.6337, "F1-Score": 0.6164, "ROC-AUC": 0.8421},
            {"Skenario Model": "3. Tuned SVM (Class Weight Balanced)", "Threshold": 0.470, "Accuracy": 0.7921, "Precision": 0.6069, "Recall": 0.6150, "F1-Score": 0.6109, "ROC-AUC": 0.8359},
            {"Skenario Model": "2. Logistic Regression Baseline", "Threshold": 0.445, "Accuracy": 0.7857, "Precision": 0.5918, "Recall": 0.6203, "F1-Score": 0.6057, "ROC-AUC": 0.8420},
            {"Skenario Model": "1. SVM Baseline", "Threshold": 0.350, "Accuracy": 0.7949, "Precision": 0.6239, "Recall": 0.5722, "F1-Score": 0.5969, "ROC-AUC": 0.7987},
        ]
    )
    st.dataframe(eval_data, use_container_width=True, hide_index=True)

    st.markdown("### Profil Tiga Segmen Pelanggan K-Means (K = 3)")
    c0, c1, c2 = st.columns(3)
    with c0:
        st.info(
            "**Cluster 0 • Pelanggan Reguler**\n\n"
            "- **Karakteristik:** Tenure menengah, layanan dasar, tagihan stabil.\n"
            "- **Tingkat Risiko:** Moderat / Stabil."
        )
    with c1:
        st.error(
            "**Cluster 1 • Pelanggan Baru Tagihan Tinggi**\n\n"
            "- **Karakteristik:** Tenure singkat, tagihan bulanan tinggi (Fiber Optic), kontrak bulanan.\n"
            "- **Tingkat Churn Historis:** **46,04%** (Segmen Paling Kritis)."
        )
    with c2:
        st.success(
            "**Cluster 2 • Pelanggan Loyal Bernilai Tinggi**\n\n"
            "- **Karakteristik:** Tenure panjang (rata-rata 58,83 bulan), rata-rata 5,65 layanan aktif.\n"
            "- **Tingkat Churn Historis:** **15,26%** (Paling Loyal)."
        )
