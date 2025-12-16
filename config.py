"""
Configuration file untuk FIFGROUP Lead Scoring System
"""

# ==============================================
# COLUMN DEFINITIONS
# ==============================================

# Kolom numerik untuk model
NUM_COLS = [
    'USIA',
    'NO_OF_DEPEND',
    'SALARY',
    'OBJ_TAHUN',
    'TOP',
    'PRINCIPAL',
    'MONTH_INST',
    'GRS_DP',
    'Dependents_Per_Income',
    'Loan_to_Income_Ratio'
]

# Kolom kategorikal untuk model
CAT_COLS = [
    'PENAWARAN BU',
    'CUST_SEX',
    'BUSS_UNIT',
    'MARITAL_STAT',
    'EDU_TYPE',
    'OCPT_CODE',
    'HOUSE_STAT',
    'CUST_KEL',
    'CUST_PROV',
    'OBJ_BRAND',
    'BPKB_SAME_NAME',
    'Age_Segment',
    'Salary_Bracket',
    'Tenor_Bracket',
    'Principal_Bracket',
    'CUST_KEC_CLEAN',
    'Dependents_Category',
    'Financial_Stress'
]

# Kolom wajib dari input user
REQUIRED_INPUT_COLS = [
    'CUST_NO',
    'CUST_SEX',
    'MARITAL_STAT',
    'USIA',
    'EDU_TYPE',
    'NO_OF_DEPEND',
    'OCPT_CODE',
    'HOUSE_STAT',
    'SALARY',
    'OBJ_BRAND',
    'OBJ_TAHUN',
    'TOP',
    'PRINCIPAL',
    'MONTH_INST',
    'GRS_DP',
    'BUSS_UNIT',
    'BPKB_SAME_NAME',
    'CUST_PROV',
    'CUST_KEC'
]

# Kolom opsional
OPTIONAL_INPUT_COLS = [
    'PENAWARAN BU',
    'CUST_KEL'
]

# ==============================================
# THRESHOLD DEFINITIONS
# ==============================================

# Priority thresholds (dalam persentase)
PRIORITY_THRESHOLDS = {
    'HIGH': 10.0,      # >= 10% → HIGH
    'MEDIUM': 5.0,     # >= 5% → MEDIUM
    'LOW': 0.0         # < 5% → LOW
}

# Stage 1 threshold untuk prediction class
STAGE1_THRESHOLD = 0.45

# Stage 2 threshold untuk prediction class  
STAGE2_THRESHOLD = 0.15

# ==============================================
# FEATURE ENGINEERING BINS
# ==============================================

# Age segments
AGE_BINS = [0, 25, 35, 45, 55, 100]
AGE_LABELS = ['18-25', '26-35', '36-45', '46-55', '55+']

# Salary brackets (dalam juta)
SALARY_BINS = [0, 3, 5, 7, 10, 1000]
SALARY_LABELS = ['<3M', '3-5M', '5-7M', '7-10M', '>10M']

# Tenor brackets (dalam bulan)
TENOR_BINS = [0, 12, 18, 24, 30, 100]
TENOR_LABELS = ['≤12 months', '13-18 months', '19-24 months', '25-30 months', '>30 months']

# Principal brackets (dalam juta)
PRINCIPAL_BINS = [0, 5, 10, 15, 20, 1000]
PRINCIPAL_LABELS = ['<5M', '5-10M', '10-15M', '15-20M', '>20M']

# Dependents categories
DEPENDENTS_BINS = [-1, 0, 2, 4, 100]
DEPENDENTS_LABELS = ['No Dependents', '1-2 Dependents', '3-4 Dependents', '5+ Dependents']

# ==============================================
# UI CONFIGURATION
# ==============================================

# Warna priority
PRIORITY_COLORS = {
    'HIGH': '#ff4d4d',
    'MEDIUM': '#ffa500', 
    'LOW': '#90ee90'
}

# App info
APP_TITLE = "FIFGROUP Lead Scoring System"
APP_ICON = "🎯"
APP_VERSION = "2.0.0"

# ==============================================
# MODEL PATHS
# ==============================================

MODEL_PATHS = {
    'stage1': 'models/stage1_model.pkl',
    'stage2': 'models/stage2_model.pkl',
    'preprocessor': 'models/preprocessor.pkl'  # Optional: jika pakai sklearn pipeline
}

# ==============================================
# DEFAULT VALUES FOR SINGLE PREDICTION
# ==============================================

DEFAULT_VALUES = {
    'CUST_SEX': 'M',
    'MARITAL_STAT': 'M',
    'USIA': 35,
    'EDU_TYPE': 'SMA',
    'NO_OF_DEPEND': 2,
    'OCPT_CODE': 4.0,
    'HOUSE_STAT': 'H01',
    'SALARY': 5000000,
    'OBJ_BRAND': 'HONDA',
    'OBJ_TAHUN': 2020,
    'TOP': 24,
    'PRINCIPAL': 15000000,
    'MONTH_INST': 800000,
    'GRS_DP': 3000000,
    'BUSS_UNIT': 'NMC',
    'BPKB_SAME_NAME': 'S',
    'CUST_PROV': 'PROV JAWA BARAT',
    'CUST_KEC': 'BANDUNG',
    'PENAWARAN BU': 'REFI',
    'CUST_KEL': 'COBLONG'
}

# Dropdown options untuk single prediction
DROPDOWN_OPTIONS = {
    'CUST_SEX': ['M', 'F'],
    'MARITAL_STAT': ['M', 'S', 'D', 'W'],
    'EDU_TYPE': ['SD', 'SMP', 'SMA', 'D1', 'D3', 'SA', 'S1', 'S2', 'S3'],
    'HOUSE_STAT': ['H01', 'H02', 'H03', 'H04', 'H05'],
    'OBJ_BRAND': ['HONDA', 'YAMAHA', 'SUZUKI', 'KAWASAKI', 'TVS', 'LAINNYA'],
    'BUSS_UNIT': ['NMC', 'REFI', 'UFC'],
    'BPKB_SAME_NAME': ['S', 'D'],
    'PENAWARAN BU': ['NMC', 'REFI', 'UFC']
}
