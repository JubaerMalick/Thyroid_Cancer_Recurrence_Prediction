import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from src.data_preprocessing import prepare_data_pipeline
from src.models import get_baseline_models, get_stacked_tcd788_model
from src.visualization import plot_confusion_matrix, plot_feature_importance

def main():
    data_path = 'data/raw/Thyroid_Disease_Dataset.csv'
    
    print("[1/4] Executing Data Preprocessing Pipeline...")
    X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler, df_cleaned = prepare_data_pipeline(data_path)
    
    print("[2/4] Training Baseline Models...")
    baseline_models = get_baseline_models()
    results = {}
    
    for name, model in baseline_models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results[name] = acc
        print(f" -> {name} Accuracy: {acc:.4f}")
        
    print("[3/4] Training Stacked Model TCD788...")
    tcd788 = get_stacked_tcd788_model()
    tcd788.fit(X_train, y_train)
    tcd788_preds = tcd788.predict(X_test)
    tcd788_acc = accuracy_score(y_test, tcd788_preds)
    results['Stacked Model TCD788'] = tcd788_acc
    
    print(f"\n -> Stacked Model TCD788 Accuracy: {tcd788_acc:.4f}")
    print("\nStacked Model TCD788 Classification Report:")
    print(classification_report(y_test, tcd788_preds))
    
    print("[4/4] Summary Results:")
    summary_df = pd.DataFrame(list(results.items()), columns=['Model', 'Accuracy'])
    summary_df['Test Error'] = 1 - summary_df['Accuracy']
    summary_df.sort_values(by='Accuracy', ascending=False, inplace=True)
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    main()
