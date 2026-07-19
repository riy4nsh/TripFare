from pathlib import Path
from typing import Union, Dict, Any, List, Optional, Tuple
import json
import pandas as pd
import numpy as np
import joblib

class FarePredictor:

    def __init__(self, models_dir: Union[str, Path]='models') -> None:
        self.models_dir = Path(models_dir)
        self.model: Optional[Any] = None
        self.feature_columns: Optional[List[str]] = None
        self.metadata: Optional[Dict[str, Any]] = None
        self.is_loaded: bool = False

    def load_artifacts(self) -> None:
        model_path = self.models_dir / 'best_model.pkl'
        feature_path = self.models_dir / 'feature_columns.pkl'
        meta_path = self.models_dir / 'metadata.json'
        if not model_path.exists():
            raise FileNotFoundError(f'Serialized model artifact not found at: {model_path}')
        if not feature_path.exists():
            raise FileNotFoundError(f'Feature columns schema artifact not found at: {feature_path}')
        self.model = joblib.load(model_path)
        self.feature_columns = joblib.load(feature_path)
        if meta_path.exists():
            with open(meta_path, 'r') as f:
                self.metadata = json.load(f)
        self.is_loaded = True

    def preprocess_input(self, input_data: Union[Dict[str, Any], pd.DataFrame]) -> pd.DataFrame:
        if not self.is_loaded:
            self.load_artifacts()
        if isinstance(input_data, dict):
            df_raw = pd.DataFrame([input_data])
        else:
            df_raw = input_data.copy()
        X_aligned = pd.DataFrame(0, index=df_raw.index, columns=self.feature_columns)
        for col in self.feature_columns:
            if col in df_raw.columns:
                X_aligned[col] = df_raw[col]
        return X_aligned

    def predict_fare(self, input_data: Union[Dict[str, Any], pd.DataFrame]) -> Union[float, np.ndarray]:
        if not self.is_loaded:
            self.load_artifacts()
        X_prep = self.preprocess_input(input_data)
        predictions = self.model.predict(X_prep)
        if isinstance(input_data, dict) or len(predictions) == 1:
            return round(float(predictions[0]), 2)
        return np.round(predictions, 2)

def load_model(models_dir: str='models') -> FarePredictor:
    predictor = FarePredictor(models_dir=models_dir)
    predictor.load_artifacts()
    return predictor

def predict_fare(input_data: Union[Dict[str, Any], pd.DataFrame], models_dir: str='models') -> Union[float, np.ndarray]:
    predictor = load_model(models_dir)
    return predictor.predict_fare(input_data)