from typing import Dict, Any, List
import pandas as pd
import numpy as np

class EDAAnalyzer:

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df

    def get_column_classification(self) -> Dict[str, List[str]]:
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        datetime_cols = self.df.select_dtypes(include=['datetime64']).columns.tolist()
        return {'numerical': numerical_cols, 'categorical': categorical_cols, 'datetime': datetime_cols}

    def compute_skewness(self, numerical_cols: List[str]) -> pd.DataFrame:
        skew_data = []
        for col in numerical_cols:
            if col in self.df.columns:
                skew_val = self.df[col].skew()
                kurt_val = self.df[col].kurtosis()
                skew_data.append({'Column': col, 'Skewness': round(skew_val, 4), 'Kurtosis': round(kurt_val, 4), 'Distribution': 'Right Skewed' if skew_val > 0.5 else 'Left Skewed' if skew_val < -0.5 else 'Symmetric'})
        return pd.DataFrame(skew_data)

    def calculate_correlation_matrix(self, numerical_cols: List[str]) -> pd.DataFrame:
        valid_cols = [c for c in numerical_cols if c in self.df.columns]
        return self.df[valid_cols].corr()

    def get_demand_summary(self) -> Dict[str, Any]:
        hourly_counts = self.df['pickup_hour'].value_counts().sort_index()
        weekday_counts = self.df['pickup_day_name'].value_counts()
        monthly_counts = self.df['pickup_month'].value_counts().sort_index()
        peak_hour = int(hourly_counts.idxmax())
        off_peak_hour = int(hourly_counts.idxmin())
        return {'peak_hour': peak_hour, 'peak_hour_trips': int(hourly_counts.max()), 'off_peak_hour': off_peak_hour, 'off_peak_hour_trips': int(hourly_counts.min()), 'busiest_day': weekday_counts.idxmax(), 'busiest_day_trips': int(weekday_counts.max()), 'weekend_trips': int(self.df['is_weekend'].sum()), 'weekday_trips': int((self.df['is_weekend'] == 0).sum())}

    def get_business_insights(self) -> List[str]:
        demand = self.get_demand_summary()
        avg_fare = round(self.df['fare_amount'].mean(), 2)
        median_fare = round(self.df['fare_amount'].median(), 2)
        avg_dist = round(self.df['trip_distance_km'].mean(), 2)
        insights = [f"1. **Peak Demand Timings**: Peak demand occurs at Hour {demand['peak_hour']} ({demand['peak_hour_trips']:,} trips), while off-peak minimum occurs at Hour {demand['off_peak_hour']} ({demand['off_peak_hour_trips']:,} trips).", f'2. **Fare Distribution**: Average trip fare is ${avg_fare} (median: ${median_fare}), indicating a right-skewed fare distribution with occasional long-distance high-fare trips.', f'3. **Trip Distance**: Mean Haversine trip distance is {avg_dist} km, with urban trips predominantly spanning under 10 km.', f"4. **Weekly Pattern**: Busiest day of the week is {demand['busiest_day']} ({demand['busiest_day_trips']:,} trips). Weekdays account for {demand['weekday_trips']:,} trips vs {demand['weekend_trips']:,} weekend trips.", '5. **Airport & Surcharge Dynamics**: Airport rate codes (Flat Rate $52 for JFK / Newark) exhibit distinct fare structures independent of exact distance, heavily influencing regression target variance.']
        return insights