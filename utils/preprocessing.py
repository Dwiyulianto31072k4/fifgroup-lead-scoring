"""
Preprocessing & Feature Engineering untuk FIFGROUP Lead Scoring
"""

import pandas as pd
import numpy as np
from config import (
    NUM_COLS, CAT_COLS,
    AGE_BINS, AGE_LABELS,
    SALARY_BINS, SALARY_LABELS,
    TENOR_BINS, TENOR_LABELS,
    PRINCIPAL_BINS, PRINCIPAL_LABELS,
    DEPENDENTS_BINS, DEPENDENTS_LABELS
)


def clean_kecamatan(kec_series: pd.Series) -> pd.Series:
    """Bersihkan dan standardisasi nama kecamatan"""
    return (
        kec_series
        .astype(str)
        .str.replace('Kec ', '', case=False, regex=False)
        .str.replace('KEC ', '', case=False, regex=False)
        .str.strip()
        .str.upper()
    )


def clean_provinsi(prov_series: pd.Series) -> pd.Series:
    """Bersihkan dan standardisasi nama provinsi"""
    return prov_series.astype(str).str.upper().str.strip()


def create_age_segment(usia_series: pd.Series) -> pd.Series:
    """Buat segment usia"""
    return pd.cut(
        usia_series,
        bins=AGE_BINS,
        labels=AGE_LABELS,
        include_lowest=True
    ).astype(str)


def create_salary_bracket(salary_series: pd.Series) -> pd.Series:
    """Buat bracket gaji (input dalam rupiah)"""
    salary_in_millions = salary_series / 1_000_000
    return pd.cut(
        salary_in_millions,
        bins=SALARY_BINS,
        labels=SALARY_LABELS,
        include_lowest=True
    ).astype(str)


def create_tenor_bracket(tenor_series: pd.Series) -> pd.Series:
    """Buat bracket tenor"""
    return pd.cut(
        tenor_series,
        bins=TENOR_BINS,
        labels=TENOR_LABELS,
        include_lowest=True
    ).astype(str)


def create_principal_bracket(principal_series: pd.Series) -> pd.Series:
    """Buat bracket principal (input dalam rupiah)"""
    principal_in_millions = principal_series / 1_000_000
    return pd.cut(
        principal_in_millions,
        bins=PRINCIPAL_BINS,
        labels=PRINCIPAL_LABELS,
        include_lowest=True
    ).astype(str)


def create_dependents_category(dependents_series: pd.Series) -> pd.Series:
    """Buat kategori jumlah tanggungan"""
    return pd.cut(
        dependents_series,
        bins=DEPENDENTS_BINS,
        labels=DEPENDENTS_LABELS,
        include_lowest=True
    ).astype(str)


def create_financial_stress(salary: pd.Series, month_inst: pd.Series) -> pd.Series:
    """
    Kategorikan financial stress berdasarkan rasio cicilan terhadap gaji
    """
    ratio = month_inst / (salary + 1)  # +1 untuk avoid division by zero
    
    conditions = [
        ratio < 0.2,
        (ratio >= 0.2) & (ratio < 0.3),
        (ratio >= 0.3) & (ratio < 0.4),
        ratio >= 0.4
    ]
    choices = ['Low', 'Moderate', 'High', 'Very High']
    
    return pd.Series(
        np.select(conditions, choices, default='Unknown'),
        index=salary.index
    )


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lakukan semua feature engineering yang diperlukan
    
    Args:
        df: DataFrame dengan kolom input mentah
        
    Returns:
        DataFrame dengan fitur tambahan
    """
    df = df.copy()
    
    # 1. Clean geographic columns
    if 'CUST_KEC' in df.columns:
        df['CUST_KEC_CLEAN'] = clean_kecamatan(df['CUST_KEC'])
    elif 'CUST_KEC_CLEAN' not in df.columns:
        df['CUST_KEC_CLEAN'] = 'UNKNOWN'
    
    if 'CUST_PROV' in df.columns:
        df['CUST_PROV'] = clean_provinsi(df['CUST_PROV'])
    
    # 2. Create derived numerical features
    df['Dependents_Per_Income'] = df['NO_OF_DEPEND'] / (df['SALARY'] / 1_000_000 + 0.1)
    df['Loan_to_Income_Ratio'] = df['PRINCIPAL'] / (df['SALARY'] * 12 + 1)
    
    # 3. Create categorical segments/brackets
    df['Age_Segment'] = create_age_segment(df['USIA'])
    df['Salary_Bracket'] = create_salary_bracket(df['SALARY'])
    df['Tenor_Bracket'] = create_tenor_bracket(df['TOP'])
    df['Principal_Bracket'] = create_principal_bracket(df['PRINCIPAL'])
    df['Dependents_Category'] = create_dependents_category(df['NO_OF_DEPEND'])
    df['Financial_Stress'] = create_financial_stress(df['SALARY'], df['MONTH_INST'])
    
    # 4. Handle missing PENAWARAN BU
    if 'PENAWARAN BU' not in df.columns:
        df['PENAWARAN BU'] = df.get('BUSS_UNIT', 'NMC')
    
    # 5. Handle missing CUST_KEL
    if 'CUST_KEL' not in df.columns:
        df['CUST_KEL'] = 'UNKNOWN'
    else:
        df['CUST_KEL'] = df['CUST_KEL'].astype(str).str.upper().str.strip()
    
    # 6. Convert OCPT_CODE to string (for categorical encoding)
    df['OCPT_CODE'] = df['OCPT_CODE'].astype(str)
    
    return df


def prepare_features(df: pd.DataFrame, 
                     num_medians: dict = None,
                     cat_modes: dict = None,
                     cat_mappings: dict = None,
                     fit: bool = False) -> tuple:
    """
    Prepare features untuk model prediction
    
    Args:
        df: DataFrame yang sudah di-feature engineering
        num_medians: Dictionary median untuk imputation numerik
        cat_modes: Dictionary mode untuk imputation kategorikal
        cat_mappings: Dictionary mapping untuk encoding kategorikal
        fit: Jika True, akan fit (hitung) medians/modes/mappings dari data
        
    Returns:
        Tuple of (prepared_array, num_medians, cat_modes, cat_mappings)
    """
    df = df.copy()
    
    # Initialize if fitting
    if fit:
        num_medians = {}
        cat_modes = {}
        cat_mappings = {}
    
    # 1. Handle numerical columns
    for col in NUM_COLS:
        if col not in df.columns:
            df[col] = 0
        
        if fit:
            num_medians[col] = df[col].median()
        
        df[col] = df[col].fillna(num_medians.get(col, 0))
        
        # Handle infinity
        df[col] = df[col].replace([np.inf, -np.inf], num_medians.get(col, 0))
    
    # 2. Handle categorical columns
    for col in CAT_COLS:
        if col not in df.columns:
            df[col] = 'UNKNOWN'
        
        df[col] = df[col].astype(str).fillna('UNKNOWN')
        
        if fit:
            mode_val = df[col].mode()
            cat_modes[col] = mode_val.iloc[0] if len(mode_val) > 0 else 'UNKNOWN'
            
            # Create mapping
            codes, uniques = pd.factorize(df[col], sort=True)
            cat_mappings[col] = {cat: code for code, cat in enumerate(uniques)}
        
        df[col] = df[col].fillna(cat_modes.get(col, 'UNKNOWN'))
        
        # Apply encoding
        mapping = cat_mappings.get(col, {})
        df[col + '_encoded'] = df[col].map(mapping).fillna(-1).astype(int)
    
    # 3. Combine into final array
    num_values = df[NUM_COLS].values
    cat_encoded_cols = [col + '_encoded' for col in CAT_COLS]
    cat_values = df[cat_encoded_cols].values
    
    prepared_array = np.concatenate([num_values, cat_values], axis=1)
    
    return prepared_array, num_medians, cat_modes, cat_mappings


def validate_input_data(df: pd.DataFrame, required_cols: list) -> tuple:
    """
    Validasi data input
    
    Returns:
        Tuple of (is_valid, missing_cols, error_message)
    """
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        return False, missing_cols, f"Kolom yang hilang: {', '.join(missing_cols)}"
    
    # Check for completely empty required columns
    empty_cols = []
    for col in required_cols:
        if df[col].isna().all():
            empty_cols.append(col)
    
    if empty_cols:
        return False, empty_cols, f"Kolom kosong: {', '.join(empty_cols)}"
    
    return True, [], ""
