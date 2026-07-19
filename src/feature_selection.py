from typing import List, Tuple
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

class FeatureSelector:

    def __init__(self, n_estimators: int=50, random_state: int=42) -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.feature_importances_: Optional[pd.DataFrame] = None

    def compute_target_correlations(self, X: pd.DataFrame, y: pd.Series) -> pd.Series:
        correlations = X.apply(lambda col: col.corr(y))
        sorted_corrs = correlations.reindex(correlations.abs().sort_values(ascending=False).index)
        return sorted_corrs

    def compute_feature_importance(self, X: pd.DataFrame, y: pd.Series, max_depth: int=15) -> pd.DataFrame:
        rf = RandomForestRegressor(n_estimators=self.n_estimators, max_depth=max_depth, random_state=self.random_state, n_jobs=-1)
        rf.fit(X, y)
        importances = rf.feature_importances_
        imp_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances}).sort_values(by='Importance', ascending=False)
        imp_df['Importance_Pct'] = (imp_df['Importance'] * 100).round(2)
        self.feature_importances_ = imp_df.reset_index(drop=True)
        return self.feature_importances_