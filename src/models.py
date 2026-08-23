from sklearn.ensemble import (
    AdaBoostClassifier, 
    RandomForestClassifier, 
    GradientBoostingClassifier, 
    StackingClassifier
)
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

def get_baseline_models(random_state: int = 42):
    """Return dictionary of instantiated baseline classifiers."""
    models = {
        'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=random_state),
        'XGBoost': xgb.XGBClassifier(random_state=random_state, eval_metric='logloss'),
        'LightGBM': lgb.LGBMClassifier(random_state=random_state, verbose=-1),
        'CatBoost': CatBoostClassifier(verbose=0, random_state=random_state),
        'Decision Tree': DecisionTreeClassifier(random_state=random_state),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=random_state),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=random_state)
    }
    return models

def get_stacked_tcd788_model(random_state: int = 42):
    """Instantiate custom Stacked Model TCD788 using Random Forest and Gradient Boosting base learners."""
    rf = RandomForestClassifier(n_estimators=100, random_state=random_state)
    gb = GradientBoostingClassifier(n_estimators=100, random_state=random_state)
    
    base_learners = [
        ('rf', rf),
        ('gb', gb)
    ]
    
    tcd788 = StackingClassifier(
        estimators=base_learners,
        final_estimator=RandomForestClassifier(random_state=random_state),
        passthrough=True
    )
    return tcd788
