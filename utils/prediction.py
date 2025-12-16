"""
Prediction functions untuk FIFGROUP Lead Scoring System
"""

import pandas as pd
import numpy as np
from config import PRIORITY_THRESHOLDS, STAGE1_THRESHOLD, STAGE2_THRESHOLD


def calculate_final_score(stage1_prob: np.ndarray, stage2_prob: np.ndarray) -> np.ndarray:
    """
    Hitung final score dengan perkalian probabilitas
    
    P(Booking) = P(Delivered) × P(Booking | Delivered)
    """
    return stage1_prob * stage2_prob


def assign_priority(final_scores: np.ndarray) -> list:
    """
    Assign priority berdasarkan final score
    
    Args:
        final_scores: Array of final scores (dalam desimal, 0-1)
        
    Returns:
        List of priority labels
    """
    # Convert to percentage for comparison
    scores_pct = final_scores * 100
    
    priorities = []
    for score in scores_pct:
        if score >= PRIORITY_THRESHOLDS['HIGH']:
            priorities.append('HIGH')
        elif score >= PRIORITY_THRESHOLDS['MEDIUM']:
            priorities.append('MEDIUM')
        else:
            priorities.append('LOW')
    
    return priorities


def get_recommendation(priority: str) -> str:
    """Generate rekomendasi berdasarkan priority"""
    recommendations = {
        'HIGH': '🔴 PRIORITAS! Hubungi dalam 24 jam',
        'MEDIUM': '🟡 Hubungi dalam 2-3 hari',
        'LOW': '⚪ Prioritas rendah / Follow-up opsional'
    }
    return recommendations.get(priority, 'Unknown')


def get_expected_contact(prob: float) -> str:
    """Prediksi kemungkinan bisa dihubungi"""
    if prob >= 0.6:
        return 'Likely'
    elif prob >= 0.4:
        return 'Maybe'
    else:
        return 'Unlikely'


def get_expected_booking(prob: float) -> str:
    """Prediksi kemungkinan booking"""
    if prob >= 0.15:
        return 'High Chance'
    elif prob >= 0.08:
        return 'Maybe'
    else:
        return 'Unlikely'


def predict_batch(df: pd.DataFrame, 
                  X_prepared: np.ndarray,
                  stage1_model, 
                  stage2_model) -> pd.DataFrame:
    """
    Batch prediction untuk multiple leads
    
    Args:
        df: DataFrame original dengan CUST_NO
        X_prepared: Prepared feature array
        stage1_model: Trained Stage 1 model
        stage2_model: Trained Stage 2 model
        
    Returns:
        DataFrame dengan hasil prediksi
    """
    # Stage 1: Contactability prediction
    stage1_probs = stage1_model.predict_proba(X_prepared)[:, 1]
    
    # Stage 2: Booking prediction
    stage2_probs = stage2_model.predict_proba(X_prepared)[:, 1]
    
    # Calculate final scores
    final_scores = calculate_final_score(stage1_probs, stage2_probs)
    
    # Assign priorities
    priorities = assign_priority(final_scores)
    
    # Build results DataFrame
    results = pd.DataFrame({
        'CUST_NO': df['CUST_NO'].values,
        'Stage1_Contactability': (stage1_probs * 100).round(2),
        'Stage2_Booking': (stage2_probs * 100).round(2),
        'Final_Score': (final_scores * 100).round(2),
        'Priority': priorities,
        'Recommendation': [get_recommendation(p) for p in priorities],
        'Expected_Contact': [get_expected_contact(p) for p in stage1_probs],
        'Expected_Booking': [get_expected_booking(p) for p in stage2_probs]
    })
    
    # Sort by final score descending
    results = results.sort_values('Final_Score', ascending=False).reset_index(drop=True)
    
    # Add rank
    results.insert(0, 'Rank', range(1, len(results) + 1))
    
    return results


def predict_single(input_data: dict,
                   X_prepared: np.ndarray,
                   stage1_model,
                   stage2_model) -> dict:
    """
    Single prediction untuk satu lead
    
    Args:
        input_data: Dictionary dengan input values
        X_prepared: Prepared feature array (1 row)
        stage1_model: Trained Stage 1 model
        stage2_model: Trained Stage 2 model
        
    Returns:
        Dictionary dengan hasil prediksi
    """
    # Predictions
    stage1_prob = stage1_model.predict_proba(X_prepared)[0, 1]
    stage2_prob = stage2_model.predict_proba(X_prepared)[0, 1]
    final_score = stage1_prob * stage2_prob
    
    # Priority
    priority = assign_priority(np.array([final_score]))[0]
    
    return {
        'stage1_prob': stage1_prob,
        'stage2_prob': stage2_prob,
        'final_score': final_score,
        'priority': priority,
        'recommendation': get_recommendation(priority),
        'expected_contact': get_expected_contact(stage1_prob),
        'expected_booking': get_expected_booking(stage2_prob),
        'stage1_class': 'Delivered' if stage1_prob >= STAGE1_THRESHOLD else 'Undelivered',
        'stage2_class': 'Booking' if stage2_prob >= STAGE2_THRESHOLD else 'No Booking'
    }


def calculate_summary_stats(results: pd.DataFrame) -> dict:
    """
    Hitung summary statistics dari hasil prediksi
    """
    total = len(results)
    
    high_count = len(results[results['Priority'] == 'HIGH'])
    medium_count = len(results[results['Priority'] == 'MEDIUM'])
    low_count = len(results[results['Priority'] == 'LOW'])
    
    return {
        'total_leads': total,
        'high_priority': {
            'count': high_count,
            'percentage': round(high_count / total * 100, 1) if total > 0 else 0
        },
        'medium_priority': {
            'count': medium_count,
            'percentage': round(medium_count / total * 100, 1) if total > 0 else 0
        },
        'low_priority': {
            'count': low_count,
            'percentage': round(low_count / total * 100, 1) if total > 0 else 0
        },
        'avg_stage1': round(results['Stage1_Contactability'].mean(), 2),
        'avg_stage2': round(results['Stage2_Booking'].mean(), 2),
        'avg_final_score': round(results['Final_Score'].mean(), 2),
        'expected_contactable': len(results[results['Expected_Contact'] == 'Likely']),
        'potential_booking': len(results[results['Expected_Booking'].isin(['High Chance', 'Maybe'])])
    }


def calculate_lift_by_decile(results: pd.DataFrame) -> pd.DataFrame:
    """
    Hitung lift analysis by decile
    """
    df = results.copy()
    
    # Create deciles based on Final_Score
    df['Decile'] = pd.qcut(
        df['Final_Score'].rank(method='first'), 
        q=10, 
        labels=range(10, 0, -1),
        duplicates='drop'
    )
    
    # For simulation: assume some conversion rate correlation with score
    # In real scenario, this would use actual booking data
    baseline_rate = 0.10  # 10% baseline conversion
    
    # Group by decile
    lift_table = df.groupby('Decile').agg({
        'Final_Score': ['count', 'mean']
    }).reset_index()
    
    lift_table.columns = ['Decile', 'Lead_Count', 'Avg_Score']
    lift_table['Expected_Conversion'] = lift_table['Avg_Score'] / 100
    lift_table['Lift'] = lift_table['Expected_Conversion'] / baseline_rate
    
    return lift_table.sort_values('Decile')
