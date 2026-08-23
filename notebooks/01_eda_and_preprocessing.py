# Exploratory Data Analysis & Preprocessing Walkthrough
import sys
sys.path.append('..')

from src.data_preprocessing import load_data, clean_data, encode_features
from src.visualization import plot_correlation_heatmap

# 1. Load Data
df_raw = load_data('../data/raw/Thyroid_Disease_Dataset.csv')
print("Raw Dataset Shape:", df_raw.shape)
print("Null Values Check:\n", df_raw.isnull().sum())

# 2. Clean Uninformative Columns
df_clean = clean_data(df_raw)
print("Cleaned Dataset Shape:", df_clean.shape)

# 3. Correlation Heatmap
plot_correlation_heatmap(df_clean, title="Criteria V - Correlation Heatmap")

# 4. Feature Encoding
X, y, encoders = encode_features(df_clean)
print("Features matrix shape:", X.shape)
print("Target distribution:\n", y.value_counts())
