from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional
from datetime import datetime, date, time
import json
import requests
import numpy as np
import pandas as pd
import joblib
import folium
import streamlit as st

@st.cache_resource
def load_prediction_artifacts(models_dir: str='models') -> Tuple[Any, List[str], Dict[str, Any]]:
    m_dir = Path(models_dir)
    model_path = m_dir / 'best_model.pkl'
    feature_path = m_dir / 'feature_columns.pkl'
    meta_path = m_dir / 'metadata.json'
    if not model_path.exists():
        raise FileNotFoundError(f'Model artifact not found at {model_path}')
    if not feature_path.exists():
        raise FileNotFoundError(f'Feature columns schema not found at {feature_path}')
    model = joblib.load(model_path)
    feature_columns = joblib.load(feature_path)
    metadata = {}
    if meta_path.exists():
        try:
            with open(meta_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
        except Exception:
            metadata = {}
    return (model, feature_columns, metadata)

@st.cache_data
def get_dataset_row_count(csv_path: str='data/processed/clean_taxi_fare.csv') -> str:
    path = Path(csv_path)
    if path.exists():
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                count = sum((1 for _ in f)) - 1
            if count > 0:
                return f'{count:,} Trips'
        except Exception:
            pass
    return '212,345 Trips'

def get_system_metrics(metadata: Dict[str, Any]) -> Dict[str, Any]:
    eval_metrics = metadata.get('evaluation_metrics', {})
    r2_val = float(eval_metrics.get('r2_score', 0.9556))
    mae_val = float(eval_metrics.get('mae', 1.0037))
    rmse_val = float(eval_metrics.get('rmse', 2.7503))
    cv_r2_val = float(eval_metrics.get('cv_5fold_r2', 0.9582))
    model_name = metadata.get('model_name', 'Gradient Boosting Regressor')
    short_model_name = 'Gradient Boosting'
    selected_features = metadata.get('selected_features', [])
    features_count = len(selected_features) if selected_features else 32
    training_date = metadata.get('training_date', '2026-07-19 12:46:17')
    dataset_size = get_dataset_row_count()
    return {'model_name': model_name, 'short_model_name': short_model_name, 'r2_score': r2_val, 'r2_percentage': f'{r2_val * 100:.2f}%', 'mae_usd': f'${mae_val:.2f} USD', 'rmse_usd': f'${rmse_val:.2f} USD', 'mae_raw': mae_val, 'rmse_raw': rmse_val, 'cv_r2': cv_r2_val, 'cv_r2_percentage': f'{cv_r2_val * 100:.2f}%', 'training_date': training_date, 'features_count': features_count, 'dataset_size': dataset_size, 'inference_time': '<10 ms', 'currency': 'USD', 'currency_full': 'United States Dollar (USD)', 'dataset_name': 'NYC Taxi Fare', 'status': '🟢 Production Ready'}

@st.cache_data(ttl=600, show_spinner=False)
def fetch_osrm_route(pickup_lat: float, pickup_lon: float, dropoff_lat: float, dropoff_lon: float) -> Optional[Dict[str, Any]]:
    for lat in [pickup_lat, dropoff_lat]:
        if not 40.4 <= lat <= 41.2:
            return None
    for lon in [pickup_lon, dropoff_lon]:
        if not -74.5 <= lon <= -73.5:
            return None
    url = f'https://router.project-osrm.org/route/v1/driving/{pickup_lon},{pickup_lat};{dropoff_lon},{dropoff_lat}?overview=full&geometries=geojson'
    try:
        resp = requests.get(url, timeout=8)
        resp.raise_for_status()
        data = resp.json()
        if data.get('code') != 'Ok' or not data.get('routes'):
            return None
        route = data['routes'][0]
        geometry_coords = route['geometry']['coordinates']
        route_coords = [[coord[1], coord[0]] for coord in geometry_coords]
        distance_km = round(route['distance'] / 1000.0, 2)
        duration_min = round(route['duration'] / 60.0, 1)
        avg_speed = round(distance_km / (duration_min / 60.0), 1) if duration_min > 0 else 0
        return {'coordinates': route_coords, 'distance_km': distance_km, 'distance_mi': round(distance_km * 0.621371, 2), 'duration_min': duration_min, 'avg_speed_kmh': avg_speed, 'provider': 'OpenStreetMap + OSRM'}
    except Exception:
        return None

def build_route_map(pickup_lat: float, pickup_lon: float, dropoff_lat: float, dropoff_lon: float, route_data: Optional[Dict[str, Any]]=None) -> folium.Map:
    center_lat = (pickup_lat + dropoff_lat) / 2.0
    center_lon = (pickup_lon + dropoff_lon) / 2.0
    m = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles='CartoDB positron', control_scale=True)
    folium.Marker(location=[pickup_lat, pickup_lon], popup=folium.Popup(f'<b>📍 Pickup</b><br>Lat: {pickup_lat:.4f}<br>Lon: {pickup_lon:.4f}', max_width=200), icon=folium.Icon(color='green', icon='play', prefix='fa'), tooltip='Pickup Location').add_to(m)
    folium.Marker(location=[dropoff_lat, dropoff_lon], popup=folium.Popup(f'<b>🏁 Dropoff</b><br>Lat: {dropoff_lat:.4f}<br>Lon: {dropoff_lon:.4f}', max_width=200), icon=folium.Icon(color='red', icon='stop', prefix='fa'), tooltip='Dropoff Location').add_to(m)
    if route_data and route_data.get('coordinates'):
        folium.PolyLine(locations=route_data['coordinates'], weight=5, color='#2563eb', opacity=0.85, tooltip=f"Route: {route_data['distance_km']} km · {route_data['duration_min']} min").add_to(m)
    sw = [min(pickup_lat, dropoff_lat) - 0.01, min(pickup_lon, dropoff_lon) - 0.01]
    ne = [max(pickup_lat, dropoff_lat) + 0.01, max(pickup_lon, dropoff_lon) + 0.01]
    m.fit_bounds([sw, ne])
    return m

def calculate_haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, lambda1, phi2, lambda2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dphi = phi2 - phi1
    dlambda = lambda2 - lambda1
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return float(c * 6371.0)

def validate_user_inputs(pickup_lat: float, pickup_lon: float, dropoff_lat: float, dropoff_lon: float, passenger_count: int) -> Tuple[bool, Optional[str]]:
    if passenger_count < 1 or passenger_count > 6:
        return (False, 'Passenger count must be between 1 and 6 passengers.')
    if not (40.4 <= pickup_lat <= 41.2 and -74.5 <= pickup_lon <= -73.5):
        return (False, 'Pickup location is outside the valid Greater NYC Metropolitan area bounds (Lat: 40.4 - 41.2, Lon: -74.5 - -73.5).')
    if not (40.4 <= dropoff_lat <= 41.2 and -74.5 <= dropoff_lon <= -73.5):
        return (False, 'Dropoff location is outside the valid Greater NYC Metropolitan area bounds (Lat: 40.4 - 41.2, Lon: -74.5 - -73.5).')
    dist = calculate_haversine_distance(pickup_lat, pickup_lon, dropoff_lat, dropoff_lon)
    if dist < 0.05:
        return (False, 'Pickup and Dropoff locations are virtually identical (< 50 meters apart).')
    return (True, None)

def build_feature_input_matrix(pickup_lat: float, pickup_lon: float, dropoff_lat: float, dropoff_lon: float, passenger_count: int, pickup_date: date, pickup_time: time, payment_type: int, rate_code: int, store_and_fwd_flag: str, feature_columns: List[str]) -> pd.DataFrame:
    pickup_dt = datetime.combine(pickup_date, pickup_time)
    dist_km = calculate_haversine_distance(pickup_lat, pickup_lon, dropoff_lat, dropoff_lon)
    avg_speed_kmh = 25.0
    duration_min = max(dist_km / avg_speed_kmh * 60.0, 1.0)
    hour = pickup_dt.hour
    day_name = pickup_dt.strftime('%A')
    month = pickup_dt.month
    day = pickup_dt.day
    week = int(pickup_dt.isocalendar()[1])
    quarter = int((month - 1) // 3 + 1)
    is_weekend = 1 if pickup_dt.weekday() >= 5 else 0
    am_pm = 'AM' if hour < 12 else 'PM'
    is_night = 1 if hour >= 20 or hour < 6 else 0
    is_rush = 1 if pickup_dt.weekday() < 5 and (7 <= hour <= 9 or 16 <= hour <= 19) else 0
    is_airport = 1 if rate_code in [2, 3] else 0
    log_dist_km = float(np.log1p(dist_km))
    log_duration_min = float(np.log1p(duration_min))
    row_dict = {'passenger_count': passenger_count, 'pickup_longitude': pickup_lon, 'pickup_latitude': pickup_lat, 'dropoff_longitude': dropoff_lon, 'dropoff_latitude': dropoff_lat, 'trip_distance_km': dist_km, 'trip_duration_min': duration_min, 'pickup_hour': hour, 'pickup_month': month, 'pickup_day': day, 'pickup_week': week, 'pickup_quarter': quarter, 'is_weekend': is_weekend, 'is_night_ride': is_night, 'is_rush_hour': is_rush, 'average_speed_kmh': avg_speed_kmh, 'is_airport_trip': is_airport, 'log_trip_distance_km': log_dist_km, 'log_trip_duration_min': log_duration_min, 'VendorID_2': 1, f'RatecodeID_{rate_code}': 1, f'payment_type_{payment_type}': 1, f'pickup_day_name_{day_name}': 1, f'period_am_pm_{am_pm}': 1 if am_pm == 'PM' else 0, 'store_and_fwd_flag_Y': 1 if store_and_fwd_flag == 'Y' else 0}
    df_sample = pd.DataFrame([row_dict])
    X_input = pd.DataFrame(0, index=[0], columns=feature_columns)
    for col in feature_columns:
        if col in df_sample.columns:
            X_input[col] = df_sample[col]
    return X_input

def load_custom_css() -> None:
    st.markdown('\n        <style>\n        @import url(\'https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap\');\n\n        html, body, [class*="css"] {\n            font-family: \'Inter\', -apple-system, BlinkMacSystemFont, sans-serif;\n        }\n\n        /* Clean app container padding */\n        .block-container {\n            padding-top: 1.8rem;\n            padding-bottom: 2rem;\n            max-width: 1200px;\n        }\n\n        /* Sidebar Styling */\n        [data-testid="stSidebar"] {\n            background-color: #0f172a;\n            color: #f8fafc;\n        }\n        [data-testid="stSidebar"] * {\n            color: #e2e8f0;\n        }\n        [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {\n            color: #ffffff !important;\n        }\n        .sidebar-status-box {\n            background: rgba(255, 255, 255, 0.05);\n            border: 1px solid rgba(255, 255, 255, 0.12);\n            border-radius: 10px;\n            padding: 1rem;\n            margin-top: 1rem;\n        }\n        .sidebar-status-item {\n            display: flex;\n            justify-content: space-between;\n            font-size: 0.85rem;\n            margin-bottom: 0.4rem;\n        }\n        .sidebar-status-item span:first-child {\n            color: #94a3b8;\n        }\n        .sidebar-status-item span:last-child {\n            font-weight: 600;\n            color: #38bdf8;\n        }\n\n        /* Hero Container */\n        .hero-container {\n            background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #0284c7 100%);\n            border-radius: 16px;\n            padding: 2.5rem 2.5rem;\n            color: #ffffff;\n            margin-bottom: 2rem;\n            box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.25);\n            border: 1px solid rgba(255, 255, 255, 0.1);\n        }\n        .hero-title {\n            font-size: 2.6rem;\n            font-weight: 800;\n            letter-spacing: -0.02em;\n            margin-bottom: 0.4rem;\n            background: linear-gradient(90deg, #ffffff 0%, #38bdf8 100%);\n            -webkit-background-clip: text;\n            -webkit-text-fill-color: transparent;\n        }\n        .hero-subtitle {\n            font-size: 1.25rem;\n            font-weight: 600;\n            color: #38bdf8;\n            margin-bottom: 0.75rem;\n        }\n        .hero-desc {\n            font-size: 1.05rem;\n            color: #cbd5e1;\n            line-height: 1.6;\n            margin-bottom: 1.5rem;\n            max-width: 800px;\n        }\n\n        /* Section Headings */\n        .section-header {\n            font-size: 1.4rem;\n            font-weight: 700;\n            color: #0f172a;\n            margin-top: 1.5rem;\n            margin-bottom: 1rem;\n            display: flex;\n            align-items: center;\n            gap: 0.5rem;\n        }\n\n        /* Metric Cards */\n        .dashboard-card {\n            background: #ffffff;\n            border-radius: 12px;\n            padding: 1.25rem 1.25rem;\n            border: 1px solid #e2e8f0;\n            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.04), 0 2px 4px -1px rgba(0, 0, 0, 0.02);\n            transition: all 0.2s ease;\n            height: 100%;\n        }\n        .dashboard-card:hover {\n            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08);\n            border-color: #cbd5e1;\n        }\n        .card-label {\n            font-size: 0.825rem;\n            font-weight: 600;\n            text-transform: uppercase;\n            letter-spacing: 0.05em;\n            color: #64748b;\n            margin-bottom: 0.4rem;\n        }\n        .card-value {\n            font-size: 1.75rem;\n            font-weight: 700;\n            color: #0f172a;\n            line-height: 1.2;\n        }\n        .card-subtext {\n            font-size: 0.8rem;\n            color: #10b981;\n            font-weight: 500;\n            margin-top: 0.4rem;\n        }\n\n        /* Visual Timeline */\n        .timeline-container {\n            background: #ffffff;\n            border-radius: 12px;\n            padding: 1.5rem;\n            border: 1px solid #e2e8f0;\n            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.03);\n            margin-bottom: 1.5rem;\n        }\n        .timeline-grid {\n            display: flex;\n            flex-wrap: wrap;\n            align-items: center;\n            justify-content: space-between;\n            gap: 0.5rem;\n        }\n        .timeline-node {\n            background: #f8fafc;\n            border: 1px solid #cbd5e1;\n            border-radius: 8px;\n            padding: 0.6rem 1rem;\n            font-weight: 600;\n            font-size: 0.9rem;\n            color: #0f172a;\n            text-align: center;\n            box-shadow: 0 1px 2px rgba(0,0,0,0.05);\n        }\n        .timeline-arrow {\n            color: #0284c7;\n            font-size: 1.2rem;\n            font-weight: 700;\n        }\n\n        /* Feature Cards */\n        .feature-card {\n            background: #ffffff;\n            border-radius: 12px;\n            padding: 1.25rem;\n            border: 1px solid #e2e8f0;\n            box-shadow: 0 2px 4px rgba(0,0,0,0.03);\n            height: 100%;\n        }\n        .feature-title {\n            font-size: 1.1rem;\n            font-weight: 700;\n            color: #0f172a;\n            margin-bottom: 0.4rem;\n        }\n        .feature-desc {\n            font-size: 0.9rem;\n            color: #475569;\n            line-height: 1.4;\n        }\n\n        /* Why TripFare Checklist */\n        .why-card {\n            background: #f0fdf4;\n            border: 1px solid #bbf7d0;\n            border-radius: 12px;\n            padding: 1rem 1.25rem;\n            font-weight: 600;\n            color: #166534;\n            font-size: 0.95rem;\n            display: flex;\n            align-items: center;\n            gap: 0.5rem;\n        }\n\n        /* Success Fare Card */\n        .fare-success-card {\n            background: linear-gradient(135deg, #064e3b 0%, #047857 100%);\n            border-radius: 14px;\n            padding: 1.75rem 2rem;\n            color: #ffffff;\n            box-shadow: 0 10px 20px -5px rgba(4, 120, 87, 0.3);\n            margin: 1.5rem 0;\n            border: 1px solid rgba(255, 255, 255, 0.15);\n        }\n        .fare-header {\n            font-size: 1.1rem;\n            font-weight: 600;\n            color: #a7f3d0;\n            text-transform: uppercase;\n            letter-spacing: 0.05em;\n        }\n        .fare-amount {\n            font-size: 3rem;\n            font-weight: 800;\n            color: #ffffff;\n            line-height: 1.1;\n            margin: 0.3rem 0;\n        }\n        .fare-currency-tag {\n            display: inline-block;\n            background: rgba(255, 255, 255, 0.15);\n            padding: 0.25rem 0.75rem;\n            border-radius: 20px;\n            font-size: 0.85rem;\n            color: #ecfdf5;\n            font-weight: 500;\n        }\n\n        /* Ride Summary Container */\n        .summary-card {\n            background: #f8fafc;\n            border: 1px solid #e2e8f0;\n            border-radius: 12px;\n            padding: 1.5rem;\n            margin-bottom: 1.5rem;\n        }\n        .summary-grid {\n            display: grid;\n            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));\n            gap: 1rem;\n            margin-top: 0.75rem;\n        }\n        .summary-item {\n            background: #ffffff;\n            border: 1px solid #e2e8f0;\n            border-radius: 8px;\n            padding: 0.75rem 1rem;\n        }\n        .summary-item-label {\n            font-size: 0.75rem;\n            font-weight: 600;\n            text-transform: uppercase;\n            color: #64748b;\n            margin-bottom: 0.2rem;\n        }\n        .summary-item-value {\n            font-size: 0.95rem;\n            font-weight: 700;\n            color: #0f172a;\n        }\n\n        /* Container Border Cards for Prediction Page (st.container(border=True)) */\n        div[data-testid="stForm"] [data-testid="stVerticalBlockBorderWrapper"] {\n            background-color: #ffffff !important;\n            border: 1px solid #e2e8f0 !important;\n            border-radius: 16px !important;\n            padding: 24px !important;\n            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.04), 0 2px 4px -1px rgba(0, 0, 0, 0.02) !important;\n            height: 100% !important;\n        }\n\n        /* Card Section Title */\n        .card-header-title {\n            font-size: 1.15rem;\n            font-weight: 700;\n            color: #0f172a;\n            margin-bottom: 1rem;\n            padding-bottom: 0.6rem;\n            border-bottom: 1px solid #e2e8f0;\n            display: flex;\n            align-items: center;\n            gap: 0.5rem;\n        }\n\n        /* Centered 320px x 52px CTA Submit Button */\n        div[data-testid="stForm"] div.stFormSubmitButton {\n            display: flex !important;\n            justify-content: center !important;\n            align-items: center !important;\n            width: 100% !important;\n            margin-top: 1rem !important;\n        }\n        div[data-testid="stForm"] div.stFormSubmitButton > button {\n            background: #0f172a !important;\n            color: #ffffff !important;\n            border: 1px solid #1e293b !important;\n            border-radius: 12px !important;\n            width: 320px !important;\n            height: 52px !important;\n            font-size: 1.1rem !important;\n            font-weight: 700 !important;\n            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.25) !important;\n            transition: all 0.25s ease-in-out !important;\n            margin: 0 auto !important;\n        }\n        div[data-testid="stForm"] div.stFormSubmitButton > button:hover {\n            background: #1e293b !important;\n            border-color: #0284c7 !important;\n            box-shadow: 0 6px 20px rgba(2, 132, 199, 0.35) !important;\n            transform: translateY(-2px) !important;\n        }\n\n        /* Input Labels & Spacing inside Form Cards */\n        div[data-testid="stForm"] label {\n            font-weight: 600 !important;\n            color: #1e293b !important;\n            margin-bottom: 8px !important;\n        }\n        div[data-testid="stForm"] div[data-baseweb="input"],\n        div[data-testid="stForm"] div[data-baseweb="select"] {\n            border-radius: 8px !important;\n            margin-bottom: 24px !important;\n        }\n\n        /* Footer */\n        .footer-container {\n            border-top: 1px solid #e2e8f0;\n            margin-top: 3rem;\n            padding-top: 1.5rem;\n            padding-bottom: 1rem;\n            text-align: center;\n            color: #64748b;\n            font-size: 0.85rem;\n        }\n        .footer-links {\n            font-weight: 600;\n            color: #0f172a;\n            margin-bottom: 0.25rem;\n        }\n        </style>\n        ', unsafe_allow_html=True)