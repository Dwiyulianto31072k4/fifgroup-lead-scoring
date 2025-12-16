"""
FIFGROUP Lead Scoring System
Two-Stage Machine Learning untuk Prioritas Follow-up Telesales

Author: Data Science Team - FIFGROUP
Version: 2.0.0
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import io
import os

# Import local modules
from config import (
    APP_TITLE, APP_ICON, APP_VERSION,
    REQUIRED_INPUT_COLS, OPTIONAL_INPUT_COLS,
    NUM_COLS, CAT_COLS,
    PRIORITY_COLORS, DEFAULT_VALUES, DROPDOWN_OPTIONS,
    MODEL_PATHS
)
from utils.preprocessing import (
    feature_engineering, 
    prepare_features, 
    validate_input_data
)
from utils.prediction import (
    predict_batch, 
    predict_single, 
    calculate_summary_stats,
    calculate_lift_by_decile
)

# ==============================================
# PAGE CONFIG
# ==============================================
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================
# CUSTOM CSS
# ==============================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 0.5rem 0;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .priority-high { background-color: #ff4d4d; color: white; padding: 5px 15px; border-radius: 20px; font-weight: bold; }
    .priority-medium { background-color: #ffa500; color: white; padding: 5px 15px; border-radius: 20px; font-weight: bold; }
    .priority-low { background-color: #90ee90; color: #333; padding: 5px 15px; border-radius: 20px; font-weight: bold; }
    .stMetric { background-color: #f8f9fa; padding: 1rem; border-radius: 8px; }
    div[data-testid="stMetricValue"] { font-size: 1.8rem; }
</style>
""", unsafe_allow_html=True)


# ==============================================
# LOAD MODELS
# ==============================================
@st.cache_resource
def load_models():
    """Load trained models"""
    try:
        with open(MODEL_PATHS['stage1'], 'rb') as f:
            stage1_model = pickle.load(f)
        with open(MODEL_PATHS['stage2'], 'rb') as f:
            stage2_model = pickle.load(f)
        
        # Load preprocessor config if exists
        preprocessor_config = None
        if os.path.exists(MODEL_PATHS['preprocessor']):
            with open(MODEL_PATHS['preprocessor'], 'rb') as f:
                preprocessor_config = pickle.load(f)
        
        return stage1_model, stage2_model, preprocessor_config
    except FileNotFoundError as e:
        return None, None, None


# ==============================================
# HELPER FUNCTIONS
# ==============================================
def create_template_csv():
    """Create CSV template for download"""
    template_data = {
        'CUST_NO': ['CUST001', 'CUST002'],
        'CUST_SEX': ['M', 'F'],
        'MARITAL_STAT': ['M', 'S'],
        'USIA': [35, 28],
        'EDU_TYPE': ['S1', 'SMA'],
        'NO_OF_DEPEND': [2, 0],
        'OCPT_CODE': [4.0, 3.0],
        'HOUSE_STAT': ['H01', 'H02'],
        'SALARY': [8000000, 5000000],
        'OBJ_BRAND': ['HONDA', 'YAMAHA'],
        'OBJ_TAHUN': [2020, 2022],
        'TOP': [24, 12],
        'PRINCIPAL': [15000000, 8000000],
        'MONTH_INST': [750000, 800000],
        'GRS_DP': [3000000, 2000000],
        'BUSS_UNIT': ['NMC', 'REFI'],
        'BPKB_SAME_NAME': ['S', 'D'],
        'CUST_PROV': ['PROV JAWA BARAT', 'PROV DKI JAKARTA'],
        'CUST_KEC': ['BANDUNG', 'JAKARTA SELATAN'],
        'PENAWARAN BU': ['NMC', 'REFI'],
        'CUST_KEL': ['COBLONG', 'KEBAYORAN']
    }
    return pd.DataFrame(template_data)


def style_priority(val):
    """Style priority column"""
    if val == 'HIGH':
        return 'background-color: #ff4d4d; color: white; font-weight: bold'
    elif val == 'MEDIUM':
        return 'background-color: #ffa500; color: white; font-weight: bold'
    else:
        return 'background-color: #90ee90; color: #333; font-weight: bold'


def create_priority_pie(results):
    """Create priority distribution pie chart"""
    priority_counts = results['Priority'].value_counts()
    fig = px.pie(
        values=priority_counts.values,
        names=priority_counts.index,
        title="Distribusi Priority",
        color=priority_counts.index,
        color_discrete_map=PRIORITY_COLORS,
        hole=0.4
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(showlegend=True, height=400)
    return fig


def create_score_histogram(results):
    """Create final score distribution histogram"""
    fig = px.histogram(
        results,
        x='Final_Score',
        nbins=30,
        title="Distribusi Final Score",
        labels={'Final_Score': 'Final Score (%)', 'count': 'Jumlah Leads'},
        color_discrete_sequence=['#1f77b4']
    )
    fig.add_vline(x=10, line_dash="dash", line_color="red", annotation_text="HIGH threshold")
    fig.add_vline(x=5, line_dash="dash", line_color="orange", annotation_text="MEDIUM threshold")
    fig.update_layout(height=400)
    return fig


def create_stage_scatter(results):
    """Create scatter plot Stage1 vs Stage2"""
    fig = px.scatter(
        results,
        x='Stage1_Contactability',
        y='Stage2_Booking',
        color='Priority',
        color_discrete_map=PRIORITY_COLORS,
        title="Stage 1 (Contactability) vs Stage 2 (Booking)",
        labels={
            'Stage1_Contactability': 'Contactability (%)',
            'Stage2_Booking': 'Booking Probability (%)'
        },
        hover_data=['CUST_NO', 'Final_Score']
    )
    fig.update_layout(height=450)
    return fig


# ==============================================
# PAGE: BATCH PREDICTION
# ==============================================
def page_batch_prediction():
    st.markdown('<div class="main-header">📁 Batch Lead Scoring</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload file CSV/Excel untuk prediksi batch</div>', unsafe_allow_html=True)
    
    # Load models
    stage1_model, stage2_model, preprocessor_config = load_models()
    
    if stage1_model is None:
        st.error("⚠️ Model files tidak ditemukan! Pastikan folder `models/` berisi file yang diperlukan.")
        st.info("📂 Files yang dibutuhkan:\n- `models/stage1_model.pkl`\n- `models/stage2_model.pkl`\n- `models/preprocessor.pkl` (opsional)")
        return
    
    # Step 1: Download Template
    st.markdown("### 📥 Step 1: Download Template")
    template_df = create_template_csv()
    
    col1, col2 = st.columns([1, 3])
    with col1:
        st.download_button(
            label="⬇️ Download Template CSV",
            data=template_df.to_csv(index=False),
            file_name="lead_template.csv",
            mime="text/csv",
            use_container_width=True
        )
    with col2:
        with st.expander("👀 Preview Template"):
            st.dataframe(template_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Step 2: Upload File
    st.markdown("### 📤 Step 2: Upload Data Leads")
    uploaded_file = st.file_uploader(
        "Pilih file CSV atau Excel",
        type=['csv', 'xlsx', 'xls'],
        help="Maksimal 50,000 leads per upload"
    )
    
    if uploaded_file:
        # Load data
        try:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.success(f"✅ Berhasil load **{len(df):,}** leads!")
            
            # Preview
            with st.expander("👀 Preview Data (10 baris pertama)"):
                st.dataframe(df.head(10), use_container_width=True)
            
            # Validate
            is_valid, missing_cols, error_msg = validate_input_data(df, REQUIRED_INPUT_COLS)
            
            if not is_valid:
                st.error(f"❌ {error_msg}")
                st.info("💡 Download template di atas untuk melihat format yang benar")
                return
            
            st.markdown("---")
            
            # Step 3: Process
            st.markdown("### 🚀 Step 3: Proses Prediksi")
            
            if st.button("🔮 MULAI PREDIKSI", type="primary", use_container_width=True):
                with st.spinner("⏳ Memproses prediksi... Mohon tunggu"):
                    start_time = datetime.now()
                    
                    # Feature engineering
                    df_engineered = feature_engineering(df)
                    
                    # Prepare features
                    if preprocessor_config:
                        X_prepared, _, _, _ = prepare_features(
                            df_engineered,
                            num_medians=preprocessor_config.get('num_medians'),
                            cat_modes=preprocessor_config.get('cat_modes'),
                            cat_mappings=preprocessor_config.get('cat_mappings'),
                            fit=False
                        )
                    else:
                        X_prepared, _, _, _ = prepare_features(df_engineered, fit=True)
                    
                    # Predict
                    results = predict_batch(df, X_prepared, stage1_model, stage2_model)
                    
                    processing_time = (datetime.now() - start_time).total_seconds()
                
                # Store results in session state
                st.session_state['results'] = results
                st.session_state['processing_time'] = processing_time
                
                st.success("✅ Prediksi selesai!")
                st.rerun()
        
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            return
    
    # Display results if available
    if 'results' in st.session_state:
        results = st.session_state['results']
        processing_time = st.session_state.get('processing_time', 0)
        
        st.markdown("---")
        st.markdown("### 📊 Hasil Prediksi")
        
        # Summary metrics
        stats = calculate_summary_stats(results)
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Leads", f"{stats['total_leads']:,}")
        col2.metric("🔴 HIGH Priority", f"{stats['high_priority']['count']:,}", f"{stats['high_priority']['percentage']}%")
        col3.metric("🟡 MEDIUM Priority", f"{stats['medium_priority']['count']:,}", f"{stats['medium_priority']['percentage']}%")
        col4.metric("⚪ LOW Priority", f"{stats['low_priority']['count']:,}", f"{stats['low_priority']['percentage']}%")
        
        st.info(f"⏱️ Processing time: **{processing_time:.2f} detik** | "
                f"📞 Expected contactable: **{stats['expected_contactable']:,}** | "
                f"📝 Potential booking: **{stats['potential_booking']:,}**")
        
        # Visualizations
        st.markdown("#### 📈 Visualisasi")
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(create_priority_pie(results), use_container_width=True)
        with col2:
            st.plotly_chart(create_score_histogram(results), use_container_width=True)
        
        st.plotly_chart(create_stage_scatter(results), use_container_width=True)
        
        # Results table
        st.markdown("#### 📋 Data Hasil (Top 50)")
        styled_results = results.head(50).style.applymap(
            style_priority, subset=['Priority']
        )
        st.dataframe(styled_results, use_container_width=True, hide_index=True)
        
        # Download buttons
        st.markdown("#### 📥 Download Hasil")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.download_button(
                "⬇️ Download Semua Hasil",
                results.to_csv(index=False),
                f"lead_scores_all_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv",
                use_container_width=True
            )
        
        with col2:
            high_results = results[results['Priority'] == 'HIGH']
            st.download_button(
                f"⬇️ Download HIGH Only ({len(high_results):,})",
                high_results.to_csv(index=False),
                f"lead_scores_HIGH_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv",
                use_container_width=True
            )
        
        with col3:
            high_med = results[results['Priority'].isin(['HIGH', 'MEDIUM'])]
            st.download_button(
                f"⬇️ Download HIGH + MEDIUM ({len(high_med):,})",
                high_med.to_csv(index=False),
                f"lead_scores_HIGH_MED_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv",
                use_container_width=True
            )


# ==============================================
# PAGE: SINGLE PREDICTION
# ==============================================
def page_single_prediction():
    st.markdown('<div class="main-header">🔬 Single Lead Test</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Input manual untuk testing atau demo</div>', unsafe_allow_html=True)
    
    # Load models
    stage1_model, stage2_model, preprocessor_config = load_models()
    
    if stage1_model is None:
        st.error("⚠️ Model files tidak ditemukan!")
        return
    
    st.warning("⚠️ Fitur ini untuk testing/demo. Untuk production, gunakan Batch Prediction.")
    
    with st.form("single_prediction_form"):
        st.markdown("#### 👤 Informasi Customer")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            cust_no = st.text_input("Customer No", "TEST001")
            cust_sex = st.selectbox("Gender", DROPDOWN_OPTIONS['CUST_SEX'], index=0)
            marital_stat = st.selectbox("Status Pernikahan", DROPDOWN_OPTIONS['MARITAL_STAT'], index=0)
            usia = st.number_input("Usia", min_value=18, max_value=80, value=DEFAULT_VALUES['USIA'])
        
        with col2:
            edu_type = st.selectbox("Pendidikan", DROPDOWN_OPTIONS['EDU_TYPE'], index=2)
            no_of_depend = st.number_input("Jumlah Tanggungan", min_value=0, max_value=10, value=DEFAULT_VALUES['NO_OF_DEPEND'])
            ocpt_code = st.number_input("Kode Pekerjaan", min_value=1.0, max_value=30.0, value=DEFAULT_VALUES['OCPT_CODE'])
            house_stat = st.selectbox("Status Rumah", DROPDOWN_OPTIONS['HOUSE_STAT'], index=0)
        
        with col3:
            salary = st.number_input("Gaji Bulanan (Rp)", min_value=0, value=DEFAULT_VALUES['SALARY'], step=500000)
            obj_brand = st.selectbox("Brand Motor", DROPDOWN_OPTIONS['OBJ_BRAND'], index=0)
            obj_tahun = st.number_input("Tahun Motor", min_value=2010, max_value=2025, value=DEFAULT_VALUES['OBJ_TAHUN'])
            bpkb_same_name = st.selectbox("BPKB Atas Nama", DROPDOWN_OPTIONS['BPKB_SAME_NAME'], index=0)
        
        st.markdown("#### 💰 Informasi Pinjaman")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            buss_unit = st.selectbox("Business Unit", DROPDOWN_OPTIONS['BUSS_UNIT'], index=0)
        with col2:
            top = st.number_input("Tenor (bulan)", min_value=3, max_value=48, value=DEFAULT_VALUES['TOP'])
        with col3:
            principal = st.number_input("Principal (Rp)", min_value=0, value=DEFAULT_VALUES['PRINCIPAL'], step=1000000)
        with col4:
            grs_dp = st.number_input("Down Payment (Rp)", min_value=0, value=DEFAULT_VALUES['GRS_DP'], step=500000)
        
        month_inst = st.number_input("Cicilan Bulanan (Rp)", min_value=0, value=DEFAULT_VALUES['MONTH_INST'], step=100000)
        
        st.markdown("#### 📍 Lokasi")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            cust_prov = st.text_input("Provinsi", DEFAULT_VALUES['CUST_PROV'])
        with col2:
            cust_kec = st.text_input("Kecamatan", DEFAULT_VALUES['CUST_KEC'])
        with col3:
            penawaran_bu = st.selectbox("Penawaran BU", DROPDOWN_OPTIONS['PENAWARAN BU'], index=0)
        
        submitted = st.form_submit_button("🔮 PREDIKSI", use_container_width=True)
        
        if submitted:
            # Prepare input data
            input_data = {
                'CUST_NO': cust_no,
                'CUST_SEX': cust_sex,
                'MARITAL_STAT': marital_stat,
                'USIA': usia,
                'EDU_TYPE': edu_type,
                'NO_OF_DEPEND': no_of_depend,
                'OCPT_CODE': ocpt_code,
                'HOUSE_STAT': house_stat,
                'SALARY': salary,
                'OBJ_BRAND': obj_brand,
                'OBJ_TAHUN': obj_tahun,
                'TOP': top,
                'PRINCIPAL': principal,
                'MONTH_INST': month_inst,
                'GRS_DP': grs_dp,
                'BUSS_UNIT': buss_unit,
                'BPKB_SAME_NAME': bpkb_same_name,
                'CUST_PROV': cust_prov,
                'CUST_KEC': cust_kec,
                'PENAWARAN BU': penawaran_bu,
                'CUST_KEL': 'UNKNOWN'
            }
            
            df_input = pd.DataFrame([input_data])
            
            try:
                # Feature engineering
                df_engineered = feature_engineering(df_input)
                
                # Prepare features
                if preprocessor_config:
                    X_prepared, _, _, _ = prepare_features(
                        df_engineered,
                        num_medians=preprocessor_config.get('num_medians'),
                        cat_modes=preprocessor_config.get('cat_modes'),
                        cat_mappings=preprocessor_config.get('cat_mappings'),
                        fit=False
                    )
                else:
                    X_prepared, _, _, _ = prepare_features(df_engineered, fit=True)
                
                # Predict
                result = predict_single(input_data, X_prepared, stage1_model, stage2_model)
                
                # Display results
                st.markdown("---")
                st.markdown("### 🎯 Hasil Prediksi")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Stage 1 (Contactability)", f"{result['stage1_prob']*100:.1f}%")
                col2.metric("Stage 2 (Booking)", f"{result['stage2_prob']*100:.1f}%")
                col3.metric("Final Score", f"{result['final_score']*100:.2f}%")
                
                # Priority badge
                priority = result['priority']
                if priority == 'HIGH':
                    st.success(f"### 🔴 Priority: {priority}")
                elif priority == 'MEDIUM':
                    st.warning(f"### 🟡 Priority: {priority}")
                else:
                    st.info(f"### ⚪ Priority: {priority}")
                
                st.info(f"**Rekomendasi:** {result['recommendation']}")
                
                col1, col2 = st.columns(2)
                col1.write(f"**Expected Contact:** {result['expected_contact']}")
                col2.write(f"**Expected Booking:** {result['expected_booking']}")
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")


# ==============================================
# PAGE: DASHBOARD
# ==============================================
def page_dashboard():
    st.markdown('<div class="main-header">📊 Dashboard Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Visualisasi hasil prediksi batch</div>', unsafe_allow_html=True)
    
    if 'results' not in st.session_state:
        st.warning("⚠️ Belum ada data prediksi. Silakan lakukan Batch Prediction terlebih dahulu.")
        return
    
    results = st.session_state['results']
    stats = calculate_summary_stats(results)
    
    # KPI Cards
    st.markdown("### 📈 Key Performance Indicators")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Leads", f"{stats['total_leads']:,}")
    col2.metric("Avg Contactability", f"{stats['avg_stage1']}%")
    col3.metric("Avg Booking Prob", f"{stats['avg_stage2']}%")
    col4.metric("Avg Final Score", f"{stats['avg_final_score']}%")
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Priority Distribution")
        st.plotly_chart(create_priority_pie(results), use_container_width=True)
    
    with col2:
        st.markdown("#### Score Distribution")
        st.plotly_chart(create_score_histogram(results), use_container_width=True)
    
    st.markdown("#### Stage 1 vs Stage 2 Analysis")
    st.plotly_chart(create_stage_scatter(results), use_container_width=True)
    
    # Lift Analysis
    st.markdown("#### 📊 Lift Analysis by Decile")
    
    try:
        lift_table = calculate_lift_by_decile(results)
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=lift_table['Decile'].astype(str),
            y=lift_table['Lift'],
            marker_color=['#2ca02c' if x > 1.5 else '#1f77b4' if x > 1 else '#d62728' for x in lift_table['Lift']],
            text=lift_table['Lift'].round(2),
            textposition='outside'
        ))
        fig.add_hline(y=1, line_dash="dash", line_color="red", annotation_text="Baseline")
        fig.update_layout(
            title="Lift by Decile (10 = Highest Score)",
            xaxis_title="Decile",
            yaxis_title="Lift",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        with st.expander("📋 Lift Table Detail"):
            st.dataframe(lift_table, use_container_width=True, hide_index=True)
    
    except Exception as e:
        st.warning(f"Could not calculate lift analysis: {e}")


# ==============================================
# PAGE: GUIDE
# ==============================================
def page_guide():
    st.markdown('<div class="main-header">📖 Panduan Penggunaan</div>', unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["🚀 Quick Start", "📊 Interpretasi", "❓ FAQ", "🔧 Technical"])
    
    with tab1:
        st.markdown("""
        ## Quick Start Guide
        
        ### 1️⃣ Batch Prediction (Recommended)
        1. Download template CSV dari halaman Batch Prediction
        2. Isi data leads sesuai format template
        3. Upload file CSV/Excel
        4. Klik tombol **MULAI PREDIKSI**
        5. Download hasil prediksi
        
        ### 2️⃣ Single Lead Test
        1. Buka halaman Single Lead Test
        2. Isi form dengan data customer
        3. Klik **PREDIKSI**
        4. Lihat hasil di bawah form
        
        ### 3️⃣ Dashboard
        - Otomatis menampilkan visualisasi setelah batch prediction
        - Lihat distribusi priority, score, dan lift analysis
        """)
    
    with tab2:
        st.markdown("""
        ## Interpretasi Hasil
        
        ### Two-Stage Model
        
        | Stage | Prediksi | Deskripsi |
        |-------|----------|-----------|
        | Stage 1 | Contactability | Probabilitas lead bisa dihubungi |
        | Stage 2 | Booking | Probabilitas booking jika sudah dihubungi |
        | Final Score | Combined | Stage1 × Stage2 |
        
        ### Priority Levels
        
        🔴 **HIGH Priority (≥ 10%)**
        - Hubungi dalam 24 jam
        - Expected conversion rate tinggi
        - Alokasikan 70% effort di sini
        
        🟡 **MEDIUM Priority (5-10%)**
        - Hubungi dalam 2-3 hari
        - Conversion rate sedang
        - Alokasikan 25% effort
        
        ⚪ **LOW Priority (< 5%)**
        - Follow-up opsional
        - Conversion rate rendah
        - Gunakan untuk training atau downtime
        """)
    
    with tab3:
        st.markdown("""
        ## Frequently Asked Questions
        
        **Q: Berapa maksimal leads yang bisa diproses?**  
        A: ~50,000 leads per upload (file size max 10 MB)
        
        **Q: Format file apa yang didukung?**  
        A: CSV, XLSX, XLS
        
        **Q: Bagaimana jika ada missing values?**  
        A: System akan handle otomatis dengan median/mode imputation
        
        **Q: Apakah hasil 100% akurat?**  
        A: Tidak ada model yang 100% akurat. Model ini memiliki AUC ~0.70-0.82
        
        **Q: Bagaimana cara update model?**  
        A: Hubungi Data Science team untuk periodic retraining
        """)
    
    with tab4:
        st.markdown("""
        ## Technical Information
        
        ### Model Architecture
        - **Stage 1**: XGBoost Classifier (Contactability)
        - **Stage 2**: XGBoost Classifier (Booking Prediction)
        - **Final Score**: P(Delivered) × P(Booking|Delivered)
        
        ### Features Used
        
        **Numerical (10):**
        - USIA, NO_OF_DEPEND, SALARY, OBJ_TAHUN, TOP
        - PRINCIPAL, MONTH_INST, GRS_DP
        - Dependents_Per_Income, Loan_to_Income_Ratio
        
        **Categorical (17):**
        - PENAWARAN BU, CUST_SEX, BUSS_UNIT, MARITAL_STAT
        - EDU_TYPE, OCPT_CODE, HOUSE_STAT, CUST_KEL
        - CUST_PROV, OBJ_BRAND, BPKB_SAME_NAME
        - Age_Segment, Salary_Bracket, Tenor_Bracket
        - Principal_Bracket, CUST_KEC_CLEAN
        - Dependents_Category, Financial_Stress
        
        ### Thresholds
        - Stage 1 Classification: 0.45
        - Stage 2 Classification: 0.15
        - HIGH Priority: ≥ 10%
        - MEDIUM Priority: ≥ 5%
        """)


# ==============================================
# MAIN APP
# ==============================================
def main():
    # Sidebar
    st.sidebar.title(f"{APP_ICON} FIFGROUP")
    st.sidebar.markdown("### Lead Scoring System")
    st.sidebar.markdown("---")
    
    # Navigation
    page = st.sidebar.radio(
        "Navigation",
        ["📁 Batch Prediction", "🔬 Single Test", "📊 Dashboard", "📖 Guide"],
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("---")
    
    # Model status
    stage1, stage2, _ = load_models()
    if stage1 is not None:
        st.sidebar.success("✅ Models loaded")
    else:
        st.sidebar.error("❌ Models not found")
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **Two-Stage ML Model**
    - Stage 1: Contactability
    - Stage 2: Booking Probability
    - Final: Combined Score
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Version:** {APP_VERSION}")
    st.sidebar.markdown(f"**Updated:** Dec 2024")
    
    # Route pages
    if page == "📁 Batch Prediction":
        page_batch_prediction()
    elif page == "🔬 Single Test":
        page_single_prediction()
    elif page == "📊 Dashboard":
        page_dashboard()
    else:
        page_guide()


if __name__ == "__main__":
    main()
