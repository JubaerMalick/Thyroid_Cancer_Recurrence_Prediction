# Stacked Model TCD788 Analysis
import sys
sys.path.append('..')

from src.data_preprocessing import prepare_data_pipeline
from src.models import get_stacked_tcd788_model
from src.visualization import plot_confusion_matrix, plot_feature_importance, plot_learning_curve_custom
from sklearn.metrics import classification_report, accuracy_score

# 1. Prepare Data
X_train, X_test, _, _, y_train, y_test, _, _ = prepare_data_pipeline('../data/raw/Thyroid_Disease_Dataset.csv')

# 2. Train Stacked Model TCD788
tcd788 = get_stacked_tcd788_model()
tcd788.fit(X_train, y_train)

# 3. Predict & Evaluate
preds = tcd788.predict(X_test)
print(f"Stacked Model TCD788 Accuracy: {accuracy_score(y_test, preds):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, preds))

# 4. Confusion Matrix & Learning Curve
plot_confusion_matrix(tcd788, X_test, y_test, model_name="Stacked Model (TCD788)")
plot_learning_curve_custom(tcd788, X_train, y_train, title="Learning Curve - Stacked Model (TCD788)")

# 5. Extract Feature Importances from Base Learners
rf_base = tcd788.named_estimators_['rf']
gb_base = tcd788.named_estimators_['gb']

plot_feature_importance(rf_base, X_train.columns, model_name="Random Forest (Base Model of TCD788)")
plot_feature_importance(gb_base, X_train.columns, model_name="Gradient Boosting (Base Model of TCD788)")
