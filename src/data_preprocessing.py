import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_data(filepath: str) -> pd.DataFrame:
    """Load dataset from raw CSV path."""
    return pd.read_csv(filepath)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop zero-variance and uninformative columns."""
    df_clean = df.copy()
    columns_to_drop = ['TBG', 'TBG measured', 'referral source']
    df_clean.drop(columns=columns_to_drop, inplace=True, errors='ignore')
    return df_clean

def encode_features(df: pd.DataFrame, target_col: str = 'binaryClass'):
    """Label encode all categorical object columns and target column."""
    df_encoded = df.copy()
    label_encoders = {}
    
    for col in df_encoded.columns:
        if df_encoded[col].dtype == 'object':
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            label_encoders[col] = le
            
    X = df_encoded.drop(columns=[target_col])
    y = df_encoded[target_col]
    return X, y, label_encoders

def prepare_data_pipeline(filepath: str, test_size: float = 0.2, random_state: int = 42):
    """Full execution pipeline for loading, cleaning, encoding, splitting, and scaling."""
    df = load_data(filepath)
    df_cleaned = clean_data(df)
    X, y, encoders = encode_features(df_cleaned)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns)
    
    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler, df_cleaned
