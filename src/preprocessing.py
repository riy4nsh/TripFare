from pathlib import Path
from typing import Dict, Any, Tuple, Union
import pandas as pd
import numpy as np

class DataPreprocessor:

    def __init__(self) -> None:
        pass

    def load_dataset(self, file_path: Union[str, Path]) -> pd.DataFrame:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f'Raw dataset file not found at: {path}')
        df = pd.read_csv(path)
        return df

    def get_dataset_overview(self, df: pd.DataFrame) -> Dict[str, Any]:
        memory_usage_mb = round(df.memory_usage(deep=True).sum() / 1024 ** 2, 2)
        return {'shape': df.shape, 'num_rows': df.shape[0], 'num_columns': df.shape[1], 'column_names': df.columns.tolist(), 'data_types': df.dtypes.to_dict(), 'memory_usage_mb': memory_usage_mb, 'statistical_summary': df.describe()}

    def get_data_quality_report(self, df: pd.DataFrame) -> pd.DataFrame:
        null_counts = df.isnull().sum()
        null_percentages = round(null_counts / len(df) * 100, 4)
        dtypes = df.dtypes
        unique_counts = df.nunique()
        quality_report = pd.DataFrame({'Data Type': dtypes, 'Missing Values': null_counts, 'Null Percentage (%)': null_percentages, 'Unique Values': unique_counts})
        return quality_report

    def check_duplicates_and_invalids(self, df: pd.DataFrame) -> Dict[str, Any]:
        duplicate_rows = int(df.duplicated().sum())
        duplicate_cols = df.columns[df.columns.duplicated()].tolist()
        empty_string_counts = {}
        for col in df.select_dtypes(include=['object', 'string']).columns:
            empty_count = int((df[col].astype(str).str.strip() == '').sum())
            empty_string_counts[col] = empty_count
        return {'duplicate_rows': duplicate_rows, 'duplicate_columns': duplicate_cols, 'empty_string_counts': empty_string_counts}

    def convert_datatypes(self, df: pd.DataFrame) -> pd.DataFrame:
        df_converted = df.copy()
        if 'tpep_pickup_datetime' in df_converted.columns:
            df_converted['tpep_pickup_datetime'] = pd.to_datetime(df_converted['tpep_pickup_datetime'], errors='coerce')
        if 'tpep_dropoff_datetime' in df_converted.columns:
            df_converted['tpep_dropoff_datetime'] = pd.to_datetime(df_converted['tpep_dropoff_datetime'], errors='coerce')
        return df_converted

    def clean_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        initial_rows = len(df)
        df_clean = df.drop_duplicates().copy()
        duplicates_removed = initial_rows - len(df_clean)
        df_clean = self.convert_datatypes(df_clean)
        datetime_null_mask = df_clean['tpep_pickup_datetime'].isnull() | df_clean['tpep_dropoff_datetime'].isnull()
        null_datetime_rows = int(datetime_null_mask.sum())
        df_clean = df_clean[~datetime_null_mask].copy()
        invalid_time_mask = df_clean['tpep_dropoff_datetime'] < df_clean['tpep_pickup_datetime']
        invalid_time_rows = int(invalid_time_mask.sum())
        df_clean = df_clean[~invalid_time_mask].copy()
        total_rows_removed = initial_rows - len(df_clean)
        metrics = {'initial_rows': initial_rows, 'final_rows': len(df_clean), 'duplicates_removed': duplicates_removed, 'null_datetime_rows_removed': null_datetime_rows, 'invalid_time_rows_removed': invalid_time_rows, 'total_rows_removed': total_rows_removed}
        return (df_clean, metrics)

    def save_clean_dataset(self, df: pd.DataFrame, output_path: Union[str, Path]) -> Path:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(destination, index=False)
        return destination