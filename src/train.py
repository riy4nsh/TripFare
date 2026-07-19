from typing import Dict, Any, Tuple, Optional
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.base import BaseEstimator

class ModelTrainer:

    def __init__(self, random_state: int=42) -> None:
        self.random_state = random_state
        self.trained_models: Dict[str, BaseEstimator] = {}
        self.best_tuned_model: Optional[BaseEstimator] = None
        self.best_params_: Optional[Dict[str, Any]] = None
        self.best_cv_score_: float = 0.0

    def get_default_models(self) -> Dict[str, BaseEstimator]:
        return {'Linear Regression': LinearRegression(), 'Ridge Regression': Ridge(alpha=1.0, random_state=self.random_state), 'Lasso Regression': Lasso(alpha=0.1, random_state=self.random_state), 'Random Forest Regressor': RandomForestRegressor(n_estimators=100, max_depth=16, random_state=self.random_state, n_jobs=-1), 'Gradient Boosting Regressor': HistGradientBoostingRegressor(max_iter=100, random_state=self.random_state)}

    def train_all(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, BaseEstimator]:
        models = self.get_default_models()
        for name, model in models.items():
            model.fit(X_train, y_train)
            self.trained_models[name] = model
        return self.trained_models

    def tune_best_model(self, X_train: pd.DataFrame, y_train: pd.Series, n_iter: int=8, cv: int=5) -> Tuple[BaseEstimator, Dict[str, Any], float]:
        param_dist = {'learning_rate': [0.05, 0.1, 0.15], 'max_iter': [100, 150, 200], 'max_depth': [10, 15, 20], 'min_samples_leaf': [20, 30, 50], 'l2_regularization': [0.0, 0.1, 1.0]}
        base_estimator = HistGradientBoostingRegressor(random_state=self.random_state)
        search = RandomizedSearchCV(estimator=base_estimator, param_distributions=param_dist, n_iter=n_iter, cv=cv, scoring='r2', random_state=self.random_state, n_jobs=-1)
        search.fit(X_train, y_train)
        self.best_tuned_model = search.best_estimator_
        self.best_params_ = search.best_params_
        self.best_cv_score_ = float(search.best_score_)
        return (self.best_tuned_model, self.best_params_, self.best_cv_score_)