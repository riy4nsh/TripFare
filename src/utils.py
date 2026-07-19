import logging
import os
import random
from pathlib import Path
from typing import Any, Union
import joblib
import numpy as np
import pandas as pd

def setup_logger(name: str='TripFare', level: int=logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter('[%(asctime)s] %(levelname)s - %(name)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger

def set_seed(seed: int=42) -> None:
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

def load_dataframe(file_path: Union[str, Path]) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f'Dataset file not found at: {path}')
    return pd.read_csv(path)

def save_dataframe(df: pd.DataFrame, file_path: Union[str, Path]) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

def save_artifact(artifact: Any, file_path: Union[str, Path]) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)

def load_artifact(file_path: Union[str, Path]) -> Any:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f'Artifact not found at: {path}')
    return joblib.load(path)