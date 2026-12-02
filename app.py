from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Konfigurasi Halaman & Gaya Visual
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Biaya Asuransi Kesehatan",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }
        .prediction-card {
            background: linear-gradient(135deg, #0F766E 0%, #115E59 100%);
            color: #FFFFFF;
            padding: 1.5rem 1.75rem;
            border-radius: 14px;
            box-shadow: 0 8px 20px rgba(15, 118, 110, 0.16);
            margin-bottom: 1rem;
        }
        .prediction-label {
            font-size: 0.92rem;
            opacity: 0.9;
            margin-bottom: 0.25rem;
            letter-spacing: 0.02em;
        }
        .prediction-value {
            font-size: 2.35rem;
            font-weight: 700;
            line-height: 1.15;
            margin: 0.15rem 0 0.35rem 0;
        }
        .prediction-sub {
            font-size: 0.88rem;
            opacity: 0.9;
        }
        .metric-box {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        .disclaimer-box {
            background-color: #FEF3C7;
            border-left: 4px solid #D97706;
            color: #78350F;
            padding: 0.85rem 1rem;
            border-radius: 8px;
            font-size: 0.9rem;
            margin-top: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Path & Konstanta Domain
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model_gb.pkl"
SCALER_PATH = BASE_DIR / "model" / "scaler.pkl"
FEATURES_PATH = BASE_DIR / "model" / "kolom_fitur.pkl"
DATA_PATH = BASE_DIR / "data" / "insurance.csv"

NUMERIC_SCALE_COLS = ["age", "bmi", "children"]
BMI_BINS = [0, 18.5, 25, 30, 100]
BMI_LABELS = ["underweight", "normal", "overweight", "obese"]
AGE_BINS = [17, 30, 45, 60, 100]
AGE_LABELS = ["18-30", "31-45", "46-60", ">60"]

SEX_OPTIONS = ["male", "female"]
SMOKER_OPTIONS = ["no", "yes"]
REGION_OPTIONS = ["northeast", "northwest", "southeast", "southwest"]

SEX_DISPLAY = {
    "male": "Laki-laki (male)",
    "female": "Perempuan (female)",
}
SMOKER_DISPLAY = {
    "yes": "Ya, Perokok (yes)",
    "no": "Tidak Merokok (no)",
}
REGION_DISPLAY = {
    "northeast": "Timur Laut (northeast)",
    "northwest": "Barat Laut (northwest)",
    "southeast": "Tenggara (southeast)",
    "southwest": "Barat Daya (southwest)",
}
BMI_CATEGORY_DESC = {
    "underweight": "Underweight (Kurus, BMI ≤ 18,5)",
    "normal": "Normal (Ideal, 18,5 < BMI ≤ 25)",
    "overweight": "Overweight (Berlebih, 25 < BMI ≤ 30)",
    "obese": "Obese (Obesitas, BMI > 30)",
}
AGE_GROUP_DESC = {
    "18-30": "Dewasa Muda (18–30 tahun)",
    "31-45": "Dewasa Produktif (31–45 tahun)",
    "46-60": "Pra-Lansia (46–60 tahun)",
    ">60": "Lansia (>60 tahun)",
}

MODEL_EVALUATION_METRICS = {
    "MAE": "2.006,39",
    "RMSE": "4.205,27",
    "R2": "0,904",
}

DISCLAIMER_TEXT = (
    "Catatan: Hasil prediksi pada aplikasi ini hanya merupakan estimasi statistik "
    "untuk keperluan pembelajaran dan demonstrasi machine learning, bukan penawaran "
    "polis resmi, diagnosis medis, maupun nasihat finansial."
)


# ---------------------------------------------------------------------------
# Utilitas Pemuatan Artefak & Dataset
# ---------------------------------------------------------------------------
def get_missing_model_files() -> list[Path]:
    """Mengembalikan daftar file artefak model yang belum tersedia."""
    required = [MODEL_PATH, SCALER_PATH, FEATURES_PATH]
    return [path for path in required if not path.exists()]


@st.cache_resource
def load_model_artifacts() -> tuple[Any, Any, list[str]]:
    """Memuat model Gradient Boosting, StandardScaler, dan urutan kolom fitur."""
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_columns = list(joblib.load(FEATURES_PATH))
    return model, scaler, feature_columns


@st.cache_data
def load_insurance_data(path: Path) -> pd.DataFrame:
    """Memuat dataset insurance.csv."""
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Validasi, Preprocessing & Formatting
# ---------------------------------------------------------------------------
def format_usd(amount: float) -> str:
    """Format angka dolar AS dengan pemisah ribuan yang rapi."""
    return f"${amount:,.2f}"


def validate_inputs(
    age: Any,
    sex: str,
    bmi: Any,
    children: Any,
    smoker: str,
    region: str,
) -> list[str]:
    """Memvalidasi seluruh input pengguna dan mengembalikan daftar pesan error."""
    errors: list[str] = []

    if age is None or not np.isfinite(age):
        errors.append("Usia harus berupa angka yang valid.")
    else:
        if not float(age).is_integer():
            errors.append("Usia harus berupa bilangan bulat.")
        if age < 18 or age > 100:
            errors.append("Usia harus berada dalam rentang 18 hingga 100 tahun.")

    if sex not in SEX_OPTIONS:
        errors.append("Jenis kelamin harus dipilih antara 'male' atau 'female'.")

    if bmi is None or not np.isfinite(bmi):
        errors.append("BMI harus berupa angka desimal yang valid.")
    elif bmi < 10.0 or bmi > 60.0:
        errors.append("BMI harus berada dalam rentang 10,0 hingga 60,0.")

    if children is None or not np.isfinite(children):
        errors.append("Jumlah anak harus berupa angka yang valid.")
    else:
        if not float(children).is_integer():
            errors.append("Jumlah anak harus berupa bilangan bulat.")
        if children < 0 or children > 10:
            errors.append("Jumlah anak harus berada dalam rentang 0 hingga 10.")

    if smoker not in SMOKER_OPTIONS:
        errors.append("Status perokok harus dipilih antara 'yes' atau 'no'.")

    if region not in REGION_OPTIONS:
        errors.append(
            "Wilayah harus dipilih dari: northeast, northwest, southeast, atau southwest."
        )

    return errors


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Menerapkan feature engineering yang konsisten untuk prediksi dan eksplorasi."""
    processed = df.copy()
    processed["sex"] = processed["sex"].map({"male": 1, "female": 0})
    processed["smoker"] = processed["smoker"].map({"yes": 1, "no": 0})

    processed["bmi_category"] = pd.cut(
        processed["bmi"],
        bins=BMI_BINS,
        labels=BMI_LABELS,
    )
    processed["age_group"] = pd.cut(
        processed["age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
    )
    processed["smoker_obese"] = np.where(
        (processed["smoker"] == 1) & (processed["bmi"] >= 30),
        1,
        0,
    )
    return processed


def preprocess_for_prediction(
    age: int,
    sex: str,
    bmi: float,
    children: int,
    smoker: str,
    region: str,
    scaler: Any,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Menjalankan preprocessing yang identik dengan pipeline training."""
    raw_df = pd.DataFrame(
        [
            {
                "age": int(age),
                "sex": sex,
                "bmi": float(bmi),
                "children": int(children),
                "smoker": smoker,
                "region": region,
            }
        ]
    )

    engineered = engineer_features(raw_df)
    bmi_cat = str(engineered["bmi_category"].iloc[0])
    age_grp = str(engineered["age_group"].iloc[0])
    smoker_obese_flag = int(engineered["smoker_obese"].iloc[0])

    encoded = pd.get_dummies(
        engineered,
        columns=["region", "bmi_category", "age_group"],
        dtype=int,
    )
    encoded = encoded.reindex(columns=feature_columns, fill_value=0)

    encoded[NUMERIC_SCALE_COLS] = encoded[NUMERIC_SCALE_COLS].astype(float)
    scale_input = (
        encoded[NUMERIC_SCALE_COLS]
        if hasattr(scaler, "feature_names_in_")
        else encoded[NUMERIC_SCALE_COLS].to_numpy()
    )
    encoded[NUMERIC_SCALE_COLS] = scaler.transform(scale_input)

    metadata = {
        "bmi_category": bmi_cat,
        "age_group": age_grp,
        "smoker_obese": smoker_obese_flag,
    }
    return encoded, metadata


def render_missing_files_alert(missing_files: list[Path]) -> None:
    """Menampilkan pesan error yang informatif jika artefak model belum tersedia."""
    file_list = "\n".join(
        f"- `{path.relative_to(BASE_DIR).as_posix()}`" for path in missing_files
    )
    st.error(
        "File model atau pendukung belum ditemukan. Pastikan file berikut sudah "
        "ditempatkan sesuai struktur folder proyek:\n"
        f"{file_list}"
    )


def render_disclaimer() -> None:
    """Menampilkan catatan pembelajaran secara konsisten."""
    st.markdown(
        f'<div class="disclaimer-box">ℹ️ <strong>{DISCLAIMER_TEXT}</strong></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Halaman 1: Prediksi
# ---------------------------------------------------------------------------
def render_prediction_page() -> None:
    st.title("🏥 Prediksi Biaya Asuransi Kesehatan")
    st.write(
        "Masukkan profil nasabah di bawah ini untuk menghitung estimasi biaya medis "
        "tahunan (dalam Dolar AS / USD) menggunakan model **Gradient Boosting**."
    )

    missing_files = get_missing_model_files()
    if missing_files:
        render_missing_files_alert(missing_files)
        render_disclaimer()
        return

    try:
        model, scaler, feature_columns = load_model_artifacts()
    except Exception as exc:
        st.error(f"Gagal memuat artefak model: {exc}")
        render_disclaimer()
        return

    with st.form("form_prediksi"):
        st.subheader("Data Profil & Kesehatan")
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Usia (tahun)",
                min_value=0,
                max_value=150,
                value=30,
                step=1,
                help="Rentang valid: 18 hingga 100 tahun.",
            )
            sex = st.selectbox(
                "Jenis Kelamin",
                options=SEX_OPTIONS,
                format_func=lambda val: SEX_DISPLAY[val],
            )
            bmi = st.number_input(
                "Indeks Massa Tubuh / BMI",
                min_value=0.0,
                max_value=100.0,
                value=24.50,
                step=0.1,
                format="%.2f",
                help="Rentang valid: 10,0 hingga 60,0.",
            )

        with col2:
            children = st.number_input(
                "Jumlah Anak / Tanggungan",
                min_value=-5,
                max_value=20,
                value=0,
                step=1,
                help="Rentang valid: 0 hingga 10 anak.",
            )
            smoker = st.selectbox(
                "Status Perokok",
                options=SMOKER_OPTIONS,
                format_func=lambda val: SMOKER_DISPLAY[val],
            )
            region = st.selectbox(
                "Wilayah Tempat Tinggal (AS)",
                options=REGION_OPTIONS,
                format_func=lambda val: REGION_DISPLAY[val],
            )

        submitted = st.form_submit_button(
            "Prediksi",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        errors = validate_inputs(age, sex, bmi, children, smoker, region)
        if errors:
            st.error("Input tidak valid. Periksa kembali data berikut:")
            for err in errors:
                st.error(f"• {err}")
            render_disclaimer()
            return

        try:
            X_ready, meta = preprocess_for_prediction(
                age=int(age),
                sex=sex,
                bmi=float(bmi),
                children=int(children),
                smoker=smoker,
                region=region,
                scaler=scaler,
                feature_columns=feature_columns,
            )
            model_input = (
                X_ready if hasattr(model, "feature_names_in_") else X_ready.to_numpy()
            )
            pred_log = model.predict(model_input)
            pred_usd = float(np.expm1(pred_log)[0])
        except Exception as exc:
            st.error(f"Terjadi kesalahan saat memproses prediksi: {exc}")
            render_disclaimer()
            return

        st.markdown("---")
        st.subheader("Hasil Estimasi Biaya Medis")

        st.markdown(
            f"""
            <div class="prediction-card">
                <div class="prediction-label">Estimasi Biaya Asuransi Kesehatan Tahunan</div>
                <div class="prediction-value">{format_usd(pred_usd)}</div>
                <div class="prediction-sub">
                    Dihitung dari transformasi balik <code>np.expm1()</code> pada output model Gradient Boosting.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        with m1:
            bmi_label = meta["bmi_category"]
            st.metric(
                label="Kategori BMI",
                value=bmi_label.upper(),
                help=BMI_CATEGORY_DESC.get(bmi_label, ""),
            )
            st.caption(BMI_CATEGORY_DESC.get(bmi_label, ""))
        with m2:
            age_label = meta["age_group"]
            st.metric(
                label="Kelompok Usia",
                value=f"{age_label} tahun",
                help=AGE_GROUP_DESC.get(age_label, ""),
            )
            st.caption(AGE_GROUP_DESC.get(age_label, ""))
        with m3:
            risk_text = "Aktif (1)" if meta["smoker_obese"] == 1 else "Tidak Aktif (0)"
            st.metric(
                label="Faktor Risiko Perokok + Obesitas",
                value=risk_text,
            )
            st.caption(
                "Bernilai 1 jika perokok dan BMI ≥ 30."
            )

        if meta["smoker_obese"] == 1:
            st.warning(
                "Kombinasi status perokok dan BMI ≥ 30 (`smoker_obese = 1`) merupakan "
                "faktor interaksi yang berkorelasi kuat dengan kenaikan estimasi biaya medis."
            )

        with st.expander("Lihat Vektor Fitur Hasil Preprocessing (18 Kolom)"):
            st.caption(
                "Nilai `age`, `bmi`, dan `children` telah distandardisasi menggunakan `scaler.pkl`."
            )
            st.dataframe(X_ready, use_container_width=True)

    render_disclaimer()


# ---------------------------------------------------------------------------
# Halaman 2: Eksplorasi Data
# ---------------------------------------------------------------------------
def render_eda_page() -> None:
    st.title("📊 Eksplorasi Data Asuransi Kesehatan")
    st.write(
        "Ringkasan statistik dan visualisasi distribusi biaya medis (`charges`) "
        "dari dataset `data/insurance.csv`."
    )

    if not DATA_PATH.exists():
        st.error(
            "Dataset `data/insurance.csv` belum ditemukan. Silakan letakkan file "
            "`insurance.csv` di dalam folder `data/` terlebih dahulu."
        )
        render_disclaimer()
        return

    try:
        df = load_insurance_data(DATA_PATH)
    except Exception as exc:
        st.error(f"Gagal membaca dataset `insurance.csv`: {exc}")
        render_disclaimer()
        return

    required_cols = {"age", "sex", "bmi", "children", "smoker", "region", "charges"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        st.error(
            "Format `insurance.csv` tidak sesuai. Kolom yang belum tersedia: "
            f"{', '.join(sorted(missing_cols))}"
        )
        return

    # KPI Ringkasan Dataset
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Baris", f"{len(df):,}")
    c2.metric("Jumlah Kolom", f"{df.shape[1]}")
    c3.metric("Rata-rata Charges", format_usd(float(df["charges"].mean())))
    c4.metric("Median Charges", format_usd(float(df["charges"].median())))

    st.markdown("---")
    st.subheader("1. Ringkasan Statistik Deskriptif")

    tab_num, tab_cat, tab_raw = st.tabs(
        ["Statistik Numerik", "Distribusi Kategorikal", "Pratinjau & Kualitas Data"]
    )

    with tab_num:
        desc_df = df.describe().T.rename(
            columns={
                "count": "Jumlah",
                "mean": "Rata-rata",
                "std": "Simpangan Baku",
                "min": "Minimum",
                "25%": "Kuartil 1 (25%)",
                "50%": "Median (50%)",
                "75%": "Kuartil 3 (75%)",
                "max": "Maksimum",
            }
        )
        st.dataframe(desc_df.style.format("{:,.2f}"), use_container_width=True)

    with tab_cat:
        cat_col1, cat_col2, cat_col3 = st.columns(3)
        with cat_col1:
            st.markdown("**Jenis Kelamin (`sex`)**")
            st.dataframe(
                df["sex"].value_counts().rename_axis("Kategori").to_frame("Jumlah"),
                use_container_width=True,
            )
        with cat_col2:
            st.markdown("**Status Perokok (`smoker`)**")
            st.dataframe(
                df["smoker"].value_counts().rename_axis("Kategori").to_frame("Jumlah"),
                use_container_width=True,
            )
        with cat_col3:
            st.markdown("**Wilayah (`region`)**")
            st.dataframe(
                df["region"].value_counts().rename_axis("Kategori").to_frame("Jumlah"),
                use_container_width=True,
            )

    with tab_raw:
        st.markdown("**10 Baris Pertama Dataset**")
        st.dataframe(df.head(10), use_container_width=True)
        missing_summary = df.isna().sum().rename_axis("Kolom").to_frame("Nilai Hilang")
        st.markdown("**Pemeriksaan Nilai Hilang (*Missing Values*)**")
        st.dataframe(missing_summary.T, use_container_width=True)

    st.markdown("---")
    st.subheader("2. Distribusi Biaya Medis & Perbandingan Status Perokok")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        fig_hist = px.histogram(
            df,
            x="charges",
            nbins=40,
            title="Histogram Distribusi Biaya Medis (charges)",
            labels={"charges": "Biaya Medis (USD)", "count": "Frekuensi"},
            color_discrete_sequence=["#0F766E"],
            opacity=0.88,
        )
        mean_val = float(df["charges"].mean())
        median_val = float(df["charges"].median())
        fig_hist.add_vline(
            x=mean_val,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text=f"Rata-rata: {format_usd(mean_val)}",
            annotation_position="top right",
        )
        fig_hist.add_vline(
            x=median_val,
            line_dash="dot",
            line_color="#1D4ED8",
            annotation_text=f"Median: {format_usd(median_val)}",
            annotation_position="top left",
        )
        fig_hist.update_layout(
            xaxis_tickprefix="$",
            xaxis_tickformat=",.0f",
            yaxis_title="Jumlah Nasabah",
            margin=dict(t=55, b=40, l=20, r=20),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with chart_col2:
        df_box = df.copy()
        df_box["Status Perokok"] = df_box["smoker"].map(
            {"yes": "Perokok (yes)", "no": "Bukan Perokok (no)"}
        )
        fig_box = px.box(
            df_box,
            x="Status Perokok",
            y="charges",
            color="Status Perokok",
            title="Boxplot Biaya Medis Berdasarkan Status Perokok",
            labels={"charges": "Biaya Medis (USD)", "Status Perokok": "Status Perokok"},
            color_discrete_map={
                "Perokok (yes)": "#DC2626",
                "Bukan Perokok (no)": "#0F766E",
            },
        )
        fig_box.update_layout(
            yaxis_tickprefix="$",
            yaxis_tickformat=",.0f",
            showlegend=False,
            margin=dict(t=55, b=40, l=20, r=20),
        )
        st.plotly_chart(fig_box, use_container_width=True)

    st.markdown("---")
    st.subheader("3. Rata-rata Charges per Kelompok")

    df_grouped_src = df.copy()
    df_grouped_src["bmi_category"] = pd.cut(
        df_grouped_src["bmi"], bins=BMI_BINS, labels=BMI_LABELS
    ).astype(str)
    df_grouped_src["age_group"] = pd.cut(
        df_grouped_src["age"], bins=AGE_BINS, labels=AGE_LABELS
    ).astype(str)

    group_options = {
        "smoker": "Status Perokok (smoker)",
        "region": "Wilayah (region)",
        "sex": "Jenis Kelamin (sex)",
        "children": "Jumlah Anak (children)",
        "bmi_category": "Kategori BMI (bmi_category)",
        "age_group": "Kelompok Usia (age_group)",
    }

    selected_group = st.selectbox(
        "Pilih variabel pengelompokan:",
        options=list(group_options.keys()),
        format_func=lambda key: group_options[key],
    )

    summary_group = (
        df_grouped_src.groupby(selected_group, observed=False)["charges"]
        .agg(
            Jumlah_Data="count",
            Rata_Rata="mean",
            Median="median",
            Minimum="min",
            Maksimum="max",
        )
        .reset_index()
    )
    summary_group[selected_group] = summary_group[selected_group].astype(str)

    fig_bar = px.bar(
        summary_group.sort_values("Rata_Rata", ascending=False),
        x=selected_group,
        y="Rata_Rata",
        text="Rata_Rata",
        color="Rata_Rata",
        color_continuous_scale="Teal",
        title=f"Rata-rata Biaya Medis per {group_options[selected_group]}",
        labels={
            selected_group: group_options[selected_group],
            "Rata_Rata": "Rata-rata Biaya Medis (USD)",
        },
    )
    fig_bar.update_traces(
        texttemplate="$%{text:,.0f}",
        textposition="outside",
        hovertemplate="Kelompok: %{x}<br>Rata-rata: $%{y:,.2f}<extra></extra>",
    )
    fig_bar.update_layout(
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        coloraxis_showscale=False,
        margin=dict(t=55, b=40, l=20, r=20),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.dataframe(
        summary_group.rename(
            columns={
                selected_group: "Kelompok",
                "Jumlah_Data": "Jumlah Data",
                "Rata_Rata": "Rata-rata (USD)",
                "Median": "Median (USD)",
                "Minimum": "Minimum (USD)",
                "Maksimum": "Maksimum (USD)",
            }
        ).style.format(
            {
                "Jumlah Data": "{:,}",
                "Rata-rata (USD)": "${:,.2f}",
                "Median (USD)": "${:,.2f}",
                "Minimum (USD)": "${:,.2f}",
                "Maksimum (USD)": "${:,.2f}",
            }
        ),
        use_container_width=True,
    )

    render_disclaimer()


# ---------------------------------------------------------------------------
# Halaman 3: Tentang Model
# ---------------------------------------------------------------------------
@st.cache_data
def run_optional_three_model_benchmark(path: Path) -> pd.DataFrame:
    """Menjalankan simulasi evaluasi 3 model secara opsional dari insurance.csv."""
    df = pd.read_csv(path)
    engineered = engineer_features(df)

    X_raw = engineered.drop(columns=["charges"])
    y_log = np.log1p(engineered["charges"].values)

    X_encoded = pd.get_dummies(
        X_raw,
        columns=["region", "bmi_category", "age_group"],
        dtype=int,
    )

    X_train, X_test, y_train_log, y_test_log = train_test_split(
        X_encoded, y_log, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[NUMERIC_SCALE_COLS] = scaler.fit_transform(
        X_train[NUMERIC_SCALE_COLS].astype(float)
    )
    X_test[NUMERIC_SCALE_COLS] = scaler.transform(
        X_test[NUMERIC_SCALE_COLS].astype(float)
    )

    y_test_actual = np.expm1(y_test_log)

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    rows = []
    for name, est in candidates.items():
        est.fit(X_train, y_train_log)
        preds_actual = np.expm1(est.predict(X_test))
        mae = mean_absolute_error(y_test_actual, preds_actual)
        rmse = float(np.sqrt(mean_squared_error(y_test_actual, preds_actual)))
        r2 = r2_score(y_test_actual, preds_actual)
        rows.append(
            {
                "Model": name,
                "MAE (USD)": mae,
                "RMSE (USD)": rmse,
                "R² Uji": r2,
            }
        )

    return pd.DataFrame(rows)


def render_about_model_page() -> None:
    st.title("🧠 Tentang Model & Metodologi")
    st.write(
        "Dokumentasi singkat alur persiapan data, performa evaluasi model terpilih, "
        "perbandingan tiga kandidat model regresi, serta fitur paling berpengaruh."
    )

    # 1. Alur Persiapan Data
    st.subheader("1. Alur Persiapan Data (Preprocessing Pipeline)")
    st.markdown(
        """
        Setiap data masukan melalui tahapan preprocessing yang **identik antara fase training dan prediksi**:
        1. **Encoding Biner**: `sex` (`male = 1`, `female = 0`) dan `smoker` (`yes = 1`, `no = 0`).
        2. **Feature Engineering Kategori & Interaksi**:
           - `bmi_category`: pengelompokan BMI dengan batas `[0, 18.5, 25, 30, 100]` (`underweight`, `normal`, `overweight`, `obese`).
           - `age_group`: pengelompokan usia dengan batas `[17, 30, 45, 60, 100]` (`18-30`, `31-45`, `46-60`, `>60`).
           - `smoker_obese`: bernilai `1` jika `smoker == 1` dan `bmi >= 30`, selain itu `0`.
        3. **One-Hot Encoding & Penyelarasan Kolom**: variabel `region`, `bmi_category`, dan `age_group` diubah menjadi fitur one-hot, lalu di-`reindex` ke tepat **18 kolom** sesuai `kolom_fitur.pkl` (`fill_value=0`).
        4. **Standardisasi Fitur Numerik**: `StandardScaler` (`scaler.pkl`) diterapkan hanya pada `['age', 'bmi', 'children']` menggunakan parameter hasil training (*transform only*).
        5. **Transformasi Target**: saat training, target diubah menjadi `log(1 + charges)` untuk menstabilkan sebaran data miring (*right-skewed*); saat inferensi, hasil model dikembalikan ke skala dolar dengan `np.expm1()`.
        """
    )

    st.markdown("---")
    # 2. Metrik Evaluasi Model Terpilih
    st.subheader("2. Metrik Evaluasi Model Terpilih (Gradient Boosting)")
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE (Mean Absolute Error)", f"${MODEL_EVALUATION_METRICS['MAE']}")
    m2.metric("RMSE (Root Mean Squared Error)", f"${MODEL_EVALUATION_METRICS['RMSE']}")
    m3.metric("R² Skor Data Uji", MODEL_EVALUATION_METRICS["R2"])
    st.caption(
        "Nilai R² sebesar 0,904 menunjukkan bahwa model Gradient Boosting mampu menjelaskan "
        "sekitar 90,4% variasi biaya medis pada data uji."
    )

    st.markdown("---")
    # 3. Perbandingan Tiga Model
    st.subheader("3. Perbandingan Tiga Model Regresi")
    comparison_df = pd.DataFrame(
        [
            {
                "Model": "Linear Regression",
                "Karakteristik Utama": "Model linear parametrik sebagai baseline awal.",
                "Kemampuan Pola Non-Linear": "Terbatas pada hubungan linear; kurang fleksibel menangkap lonjakan biaya antar kelompok risiko.",
                "Status dalam Proyek": "Baseline pembanding",
            },
            {
                "Model": "Random Forest",
                "Karakteristik Utama": "Ensemble banyak decision tree secara paralel (bagging).",
                "Kemampuan Pola Non-Linear": "Baik dalam menangkap interaksi fitur dan relasi non-linear tanpa asumsi distribusi ketat.",
                "Status dalam Proyek": "Kandidat ensemble pembanding",
            },
            {
                "Model": "Gradient Boosting",
                "Karakteristik Utama": "Ensemble tree sekuensial yang memperbaiki error residual tahap sebelumnya (boosting).",
                "Kemampuan Pola Non-Linear": "Sangat kuat memodelkan interaksi kompleks (seperti smoker × obesitas & usia) dengan generalisasi tinggi.",
                "Status dalam Proyek": "Model Terpilih (MAE 2.006,39 | RMSE 4.205,27 | R² 0,904)",
            },
        ]
    )
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    if DATA_PATH.exists():
        with st.expander(
            "Opsional: Jalankan Simulasi Benchmark 3 Model Langsung pada insurance.csv"
        ):
            st.caption(
                "Simulasi ini melatih ulang ketiga model dengan konfigurasi standar pada "
                "pembagian 80% latih / 20% uji dari `data/insurance.csv` hanya untuk perbandingan edukatif."
            )
            if st.button("Hitung Benchmark 3 Model Sekarang"):
                with st.spinner("Menjalankan evaluasi pembanding..."):
                    bench_df = run_optional_three_model_benchmark(DATA_PATH)
                st.dataframe(
                    bench_df.style.format(
                        {
                            "MAE (USD)": "${:,.2f}",
                            "RMSE (USD)": "${:,.2f}",
                            "R² Uji": "{:.3f}",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                fig_bench = px.bar(
                    bench_df,
                    x="Model",
                    y="R² Uji",
                    text="R² Uji",
                    color="Model",
                    title="Perbandingan R² Uji pada Simulasi Lokal insurance.csv",
                    color_discrete_sequence=["#94A3B8", "#38BDF8", "#0F766E"],
                )
                fig_bench.update_traces(texttemplate="%{text:.3f}", textposition="outside")
                fig_bench.update_layout(showlegend=False, yaxis_range=[0, 1.05])
                st.plotly_chart(fig_bench, use_container_width=True)

    st.markdown("---")
    # 4. Fitur Terpenting
    st.subheader("4. Fitur Terpenting (*Feature Importance*)")
    missing_files = get_missing_model_files()
    if missing_files:
        st.info(
            "Grafik fitur terpenting akan ditampilkan secara otomatis setelah file "
            "`model/model_gb.pkl` dan `model/kolom_fitur.pkl` tersedia."
        )
    else:
        try:
            model, _, feature_columns = load_model_artifacts()
            if hasattr(model, "feature_importances_"):
                importances = np.asarray(model.feature_importances_, dtype=float)
                if len(importances) == len(feature_columns):
                    fi_df = (
                        pd.DataFrame(
                            {
                                "Fitur": feature_columns,
                                "Tingkat Kepentingan": importances,
                            }
                        )
                        .sort_values("Tingkat Kepentingan", ascending=True)
                        .reset_index(drop=True)
                    )
                    fi_df["Persentase (%)"] = fi_df["Tingkat Kepentingan"] * 100

                    fig_fi = px.bar(
                        fi_df,
                        x="Persentase (%)",
                        y="Fitur",
                        orientation="h",
                        text="Persentase (%)",
                        title="Kontribusi Fitur pada Model Gradient Boosting (model_gb.pkl)",
                        color="Persentase (%)",
                        color_continuous_scale="Teal",
                    )
                    fig_fi.update_traces(
                        texttemplate="%{text:.2f}%",
                        textposition="outside",
                        hovertemplate="Fitur: %{y}<br>Kontribusi: %{x:.2f}%<extra></extra>",
                    )
                    fig_fi.update_layout(
                        height=max(420, len(fi_df) * 28),
                        coloraxis_showscale=False,
                        xaxis_title="Kontribusi Relatif (%)",
                        yaxis_title="Nama Fitur",
                        margin=dict(t=55, b=40, l=20, r=40),
                    )
                    st.plotly_chart(fig_fi, use_container_width=True)

                    top3 = fi_df.sort_values(
                        "Tingkat Kepentingan", ascending=False
                    ).head(3)
                    top3_str = ", ".join(
                        f"`{row['Fitur']}` ({row['Persentase (%)']:.1f}%)"
                        for _, row in top3.iterrows()
                    )
                    st.info(f"Tiga fitur paling dominan dalam model: {top3_str}.")
                else:
                    st.warning(
                        "Jumlah fitur pada `model_gb.pkl` tidak cocok dengan panjang `kolom_fitur.pkl`."
                    )
            else:
                st.info(
                    "Model yang dimuat tidak memiliki atribut `feature_importances_`."
                )
        except Exception as exc:
            st.error(f"Gagal membaca feature importance dari model: {exc}")

    render_disclaimer()


# ---------------------------------------------------------------------------
# Navigasi Sidebar & Router Utama
# ---------------------------------------------------------------------------
def main() -> None:
    with st.sidebar:
        st.header("🏥 Asuransi Kesehatan")
        st.caption("Aplikasi Prediksi Biaya Medis (Gradient Boosting)")

        selected_page = st.radio(
            "Navigasi Halaman",
            options=["Prediksi", "Eksplorasi Data", "Tentang Model"],
            index=0,
        )

        st.markdown("---")
        st.markdown("**Status File Sistem**")
        model_ready = len(get_missing_model_files()) == 0
        data_ready = DATA_PATH.exists()

        st.write(f"• Artefak Model (`.pkl`): {'✅ Siap' if model_ready else '⚠️ Belum lengkap'}")
        st.write(f"• Dataset (`insurance.csv`): {'✅ Siap' if data_ready else '⚠️ Belum tersedia'}")

        st.markdown("---")
        st.info(DISCLAIMER_TEXT)

    if selected_page == "Prediksi":
        render_prediction_page()
    elif selected_page == "Eksplorasi Data":
        render_eda_page()
    else:
        render_about_model_page()


if __name__ == "__main__":
    main()
