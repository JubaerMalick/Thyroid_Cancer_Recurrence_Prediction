# Baseline Model Benchmark
import sys
sys.path.append('..')

from src.data_preprocessing import prepare_data_pipeline
from src.models import get_baseline_models
from src.visualization import plot_confusion_matrix, plot_learning_curve_custom
from sklearn.metrics import classification_report, accuracy_score

# 1. Prepare Data
X_train, X_test, X_train_s, X_test_s, y_train, y_test, scaler, _ = prepare_data_pipeline('../data/raw/Thyroid_Disease_Dataset.csv')

# 2. Benchmark Baseline Classifiers
models = get_baseline_models()

for name, model in models.items():
    print(f"\n================ {name} ================")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print(f"{name} Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds))
    
    # Render Confusion Matrix
    plot_confusion_matrix(model, X_test, y_test, model_name=name)

# 3. Learning Curves for key baselines
plot_learning_curve_custom(models['AdaBoost'], X_train, y_train, title="Learning Curve - AdaBoost")
plot_learning_curve_custom(models['XGBoost'], X_train, y_train, title="Learning Curve - XGBoost")
