# 🚖 TripFare — AI Powered Urban Taxi Fare Prediction System

> **An enterprise-grade, production-ready Machine Learning & Spatial Analytics Dashboard for real-time NYC Taxi Fare estimation.**

![TripFare Banner](assets/images/home.png)

---

## 🛡️ Badges

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3.0%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25.0%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-blue?style=for-the-badge&logo=google-cloud&logoColor=white)
![OSRM Routing](https://img.shields.io/badge/GIS-OSRM%20Driving%20Route-008000?style=for-the-badge&logo=openstreetmap&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen?style=for-the-badge)

---

## 📌 Project Overview

### 🎯 Problem Statement
Urban taxi and ride-hailing services face unpredictable fare fluctuations driven by dynamic traffic conditions, spatial distances, time-of-day tariffs, and complex airport flat rates. Traditional fixed-rate pricing fails to capture non-linear interactions between spatial coordinates, rush-hour congestion, and seasonal travel demand.

### 💼 Business Problem & Real-World Use Case
Ride-hailing providers (e.g., Uber, Lyft, Yellow Cab fleets) require accurate **upfront fare estimates** before a trip commences. Inaccurate predictions lead to customer dissatisfaction, loss of trust, and driver payout discrepancies. **TripFare** solves this by leveraging high-performance Gradient Boosting Machine Learning models to predict NYC taxi fares with **95.56% R² accuracy** and a low **Mean Absolute Error (MAE) of $1.00 USD**.

### 👤 Who Can Use This Project?
- **ML Engineers & Data Scientists**: Reference end-to-end pipeline implementation (Phase 1 Data Ingestion to Phase 5 Production Serving).
- **Recruiters & Interviewers**: Production-quality showcase project demonstrating modular software architecture, spatial feature engineering, hyperparameter tuning, and interactive Streamlit UI design.
- **Urban Mobility Analysts**: Insights into New York City taxi trip distributions, peak congestion hours, and spatial demand patterns.

---

## ✨ Features

- 🔮 **Real-Time Fare Prediction**: Predict NYC taxi fare instantly with inference latency under 10 milliseconds.
- 🗺️ **Interactive OSRM Driving Route Map**: Renders live Google Maps-style driving routes with turn-by-turn geometry using Open Source Routing Machine (OSRM) and Folium.
- 📊 **Dynamic SaaS Performance Dashboard**: Real-time evaluation metric cards (R², MAE, RMSE, 5-Fold CV) dynamically loaded from serialized model metadata.
- 📈 **Exploratory Data Analysis (EDA)**: Interactive distribution plots, correlation heatmaps, hourly demand curves, and business insights.
- 🎛️ **4-Card Input Architecture**: Streamlined Streamlit form layout organizing inputs logically into Pickup Details, Dropoff Details, Pickup Time, and Ride Information.
- 🛡️ **Graceful Fallbacks & Validation**: Comprehensive spatial boundary checking (NYC bounding box: Lat 40.4–41.2, Lon -74.5–-73.5) with automatic marker-only fallback if external routing APIs are unreachable.

---

## 🖼️ Application Preview

| Page / Component | Preview Screenshot | Description |
| :--- | :---: | :--- |
| **Home Dashboard** | ![Home](assets/images/home.png) | SaaS landing page featuring key metric cards, feature matrix, and system pipeline workflow. |
| **Prediction Input Form** | ![Prediction Input](assets/images/prediction_input.png) | Modern 2×2 grid with 4 structured input cards for spatial coordinates, pickup time, and trip metadata. |
| **Prediction Results & Summary** | ![Prediction Output](assets/images/prediction_output.png) | Gradient fare output card with confidence metrics, speed analysis, and detailed trip breakdown. |
| **Interactive OSRM Route Map** | ![Route Map](assets/images/route_map.png) | Real-time driving polyline rendered on CartoDB Positron maps with pickup and dropoff markers. |
| **Model Analytics & Metrics** | ![Model Info](assets/images/model_info.png) | Dynamic evaluation dashboard, feature importance breakdown, and error diagnostic distributions. |
| **Exploratory Data Analysis** | ![EDA](assets/images/eda.png) | High-resolution statistical plots, correlation matrices, and time-series demand patterns. |

---

## 🏗️ Project Architecture

```mermaid
flowchart TD
    subgraph UI ["Streamlit Web Frontend (Phase 5)"]
        A[User Input Form] -->|Coordinates & Time| B[Validation Engine]
        B -->|Validated Inputs| C[Feature Matrix Builder]
        C -->|Raw Matrix X| D[Model Artifact Loader]
    end

    subgraph FeatureEngineering ["Feature Pipeline (Phase 2 & 3)"]
        C --> E[Spatial Extractor: Haversine Distance & Log Dist]
        C --> F[Temporal Extractor: Hour, Day, Rush Hour, Night Flag]
        C --> G[Rate Code & Categorical One-Hot Encoder]
        E & F & G --> H[Aligned Feature Vector - 32 Features]
    end

    subgraph InferenceEngine ["ML Inference Engine (Phase 4)"]
        D -->|Serialized best_model.pkl| I[HistGradientBoostingRegressor]
        H --> I
        I -->|Raw Log/Linear Prediction| J[Fare Calculation & Post-Processing]
    end

    subgraph GIS ["OSRM GIS Routing Engine"]
        A -->|Pickup/Dropoff Coords| K[OSRM Public Routing API]
        K -->|GeoJSON Geometry| L[Folium Route Renderer]
    end

    J --> M[Render Fare & Summary Cards]
    L --> N[Render Interactive Map]
```

---

## 🔄 Project Workflow Pipeline

```mermaid
graph LR
    P1[Phase 1: Ingestion & Data Cleaning] --> P2[Phase 2: Feature Engineering & EDA]
    P2 --> P3[Phase 3: Transformation & Outlier Removal]
    P3 --> P4[Phase 4: Hyperparameter Tuning & Evaluation]
    P4 --> P5[Phase 5: Production Streamlit Dashboard]
```

---

## 📁 Folder Structure

```
TripFare/
├── assets/
│   └── images/                       # Application preview screenshots & diagrams
│       ├── eda.png
│       ├── home.png
│       ├── model_info.png
│       ├── prediction_input.png
│       ├── prediction_output.png
│       └── route_map.png
├── data/
│   ├── processed/                    # Cleaned & feature-engineered datasets
│   │   ├── clean_taxi_fare.csv
│   │   ├── featured_taxi_fare.csv
│   │   └── model_ready_data.csv
│   ├── raw/                          # Raw NYC Taxi trip CSV files
│   └── sample/                       # Lightweight sample test datasets
├── models/                           # Production serialized model artifacts
│   ├── best_model.pkl                # Trained HistGradientBoostingRegressor object
│   ├── feature_columns.pkl           # List of 32 aligned training feature column names
│   ├── metadata.json                 # Evaluation metrics & hyperparameter JSON
│   └── preprocessor.pkl              # Preprocessor pipeline metadata
├── notebooks/                        # Jupyter Notebooks for research & prototyping
│   └── TripFare.ipynb
├── reports/                          # Generated evaluation figures & outputs
│   ├── figures/                      # Publication-ready diagnostic plots (.png)
│   └── outputs/                      # Exported CSV evaluation summaries
├── src/                              # Core Python source package
│   ├── __init__.py                   # Package initialization
│   ├── config.py                     # Global paths, constants & hyperparameter settings
│   ├── eda.py                        # EDA statistical computations & demand analysis
│   ├── evaluate.py                   # Model evaluation metrics (R2, MAE, MSE, RMSE)
│   ├── feature_engineering.py        # Spatial, temporal & rate feature extraction
│   ├── feature_selection.py         # Correlation & tree-based feature importance
│   ├── predict.py                    # Production inference engine & FarePredictor class
│   ├── preprocessing.py              # Data cleaning, null handling & type casting
│   ├── train.py                      # Model training & 5-Fold RandomizedSearchCV
│   ├── transformation.py             # Outlier treatment, log transformation & One-Hot encoding
│   ├── utils.py                      # Logging, seed setting & file serialization I/O
│   └── visualization.py              # Matplotlib & Seaborn plotting class
├── streamlit_app/                    # Web Application Frontend
│   ├── app.py                        # Main Streamlit application entry point
│   └── utils/
│       └── ui_helpers.py             # UI CSS loader, OSRM router & Folium map builder
├── tests/                            # PyTest unit test suite
├── .gitignore                        # Git exclusion rules
├── LICENSE                           # MIT License
├── main.py                           # End-to-end execution script (Phases 1–4)
├── README.md                         # Repository documentation
└── requirements.txt                  # Python dependencies
```

---

## 📊 Dataset Specification

- **Dataset Source**: New York City Taxi and Limousine Commission (TLC) Trip Record Data.
- **Records**: ~212,345 records after outlier filtering and quality auditing.
- **Target Variable**: `total_amount` (Total trip charge in USD including fare, taxes, tolls, and surcharges).

### Feature Descriptions

| Feature Column | Data Type | Type | Description |
| :--- | :---: | :---: | :--- |
| `tpep_pickup_datetime` | Datetime | Temporal | Timestamp when taxi meter was engaged. |
| `tpep_dropoff_datetime` | Datetime | Temporal | Timestamp when taxi meter was disengaged. |
| `passenger_count` | Integer | Categorical | Number of passengers in vehicle (1–6). |
| `pickup_longitude` | Float | Spatial | Longitude coordinate of pickup location. |
| `pickup_latitude` | Float | Spatial | Latitude coordinate of pickup location. |
| `dropoff_longitude` | Float | Spatial | Longitude coordinate of dropoff location. |
| `dropoff_latitude` | Float | Spatial | Latitude coordinate of dropoff location. |
| `RatecodeID` | Integer | Categorical | Tariff code (1=Standard, 2=JFK Flat, 3=Newark, etc.). |
| `store_and_fwd_flag` | String | Binary | 'Y' if trip stored in memory before sending, else 'N'. |
| `payment_type` | Integer | Categorical | Payment method (1=Credit, 2=Cash, 3=No Charge, 4=Dispute). |
| `fare_amount` | Float | Continuous | Metered fare based on time and distance. |

---

## 📐 Feature Engineering

### 1. Spatial Features (Haversine Distance)
Computes the great-circle distance between pickup and dropoff points on the Earth's surface:

$$\text{d} = 2R \arcsin \left( \sqrt{ \sin^2\left(\frac{\Delta \phi}{2}\right) + \cos(\phi_1) \cos(\phi_2) \sin^2\left(\frac{\Delta \lambda}{2}\right) } \right)$$

- `trip_distance_km`: Haversine distance in kilometers ($R = 6371 \text{ km}$).
- `trip_distance_miles`: Haversine distance in miles ($\text{km} \times 0.621371$).
- `log_trip_distance_km`: Logarithmically scaled distance $\log(1 + \text{distance})$ to normalize right-skewed distance distributions.

### 2. Temporal Features
- `trip_duration_min`: Total trip duration calculated from pickup and dropoff timestamps.
- `pickup_hour`: Hour of day (0–23).
- `pickup_day_name`: Day of week (Monday–Sunday).
- `is_weekend`: Binary flag (1 if Saturday/Sunday, else 0).
- `is_night_ride`: Binary flag (1 if pickup between 8 PM and 6 AM, else 0).
- `is_rush_hour`: Binary flag (1 if weekday 7–9 AM or 4–7 PM, else 0).

### 3. Rate & Speed Metrics
- `average_speed_kmh`: Calculated trip velocity ($\text{distance\_km} / \text{duration\_hours}$).
- `is_airport_trip`: Binary indicator for JFK (Rate Code 2) or Newark (Rate Code 3) flat-rate tariffs.

---

## 📈 Exploratory Data Analysis (EDA) Insights

1. **Right-Skewed Fare Distribution**: Fare amounts exhibit a strong right skew (median: $10.50, mean: $13.20, max: $250.00). Log transformation ($\log(1+y)$) effectively stabilized target variance.
2. **Spatial Bounding**: Filtering out GPS noise outside NYC limits ($40.4 \le \text{Lat} \le 41.2$ and $-74.5 \le \text{Lon} \le -73.5$) eliminated coordinate anomalies in oceans or invalid coordinates.
3. **Peak Demand Timings**: Peak trip volumes occur during evening rush hours (5:00 PM – 7:00 PM) and Friday/Saturday nights.
4. **Airport Flat Rates**: Trips to JFK (Ratecode 2) display fixed $52.00 base fares regardless of travel time, creating discrete target clusters that gradient boosting trees capture superiorly over linear models.

---

## 🤖 Machine Learning Model Benchmark

Five regression algorithms were trained and benchmarked on an 80/20 train/test split:

1. **Linear Regression**: Baseline linear baseline model.
2. **Ridge Regression**: L2-regularized linear model ($\alpha=1.0$).
3. **Lasso Regression**: L1-regularized linear model ($\alpha=0.1$).
4. **Random Forest Regressor**: Ensemble of 100 decision trees (`max_depth=16`).
5. **HistGradientBoostingRegressor**: Histogram-based Gradient Boosting decision tree algorithm (Winning Model).

### Why HistGradientBoostingRegressor Won?
- **Superior Handling of Non-Linear Tariffs**: Natural partitioning for step-function pricing rules (such as airport flat rates and night surcharges).
- **High Computational Efficiency**: Binned numerical inputs dramatically accelerate tree construction on 200,000+ samples.
- **Robustness to Feature Scale**: No standard scaling required for non-linear decision boundaries.

---

## ⚙️ Hyperparameter Tuning

Optimized `HistGradientBoostingRegressor` using 5-Fold `RandomizedSearchCV` across 8 iterations:

```python
param_distributions = {
    "learning_rate": [0.05, 0.1, 0.15],
    "max_iter": [100, 150, 200],
    "max_depth": [10, 15, 20],
    "min_samples_leaf": [20, 30, 50],
    "l2_regularization": [0.0, 0.1, 1.0],
}
```

### Best Hyperparameters:
- `learning_rate`: `0.1`
- `max_iter`: `150`
- `max_depth`: `15`
- `min_samples_leaf`: `30`
- `l2_regularization`: `0.1`
- **5-Fold Cross-Validation R² Score**: **0.9582**

---

## 📊 Performance Evaluation Matrix

| Rank | Model | Test R² Score | 5-Fold CV R² | MAE ($) | MSE | RMSE ($) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 **1** | **Gradient Boosting (Tuned)** | **0.9556** | **0.9582** | **$1.00** | **7.56** | **$2.75** |
| 🥈 **2** | Random Forest Regressor | 0.9412 | 0.9430 | $1.18 | 9.95 | $3.15 |
| 🥉 **3** | Ridge Regression | 0.8120 | 0.8145 | $2.45 | 31.85 | $5.64 |
| 4 | Linear Regression | 0.8118 | 0.8142 | $2.46 | 31.89 | $5.65 |
| 5 | Lasso Regression | 0.7850 | 0.7890 | $2.82 | 36.43 | $6.04 |

---

## ⚡ Inference Prediction Pipeline

1. **Input Collection**: User inputs coordinates, pickup date/time, and ride details via Streamlit frontend.
2. **Spatial Distance Calculation**: Computes live Haversine distance and log-distance.
3. **Temporal Breakdown**: Extracts hour, day of week, rush hour, and night ride flags.
4. **Schema Alignment**: Preprocessor matches input vector against `feature_columns.pkl` schema, populating missing One-Hot encoded categories with 0.
5. **Model Predict**: Deserialized `best_model.pkl` executes prediction in $<10\text{ ms}$.
6. **OSRM Route Generation**: Fetches route coordinates from OSRM API and renders polyline map.

---

## 💻 Streamlit UI & Application Pages

- 🏠 **Home Page**: System summary, live model metric summary cards, feature showcase, and execution timeline.
- 🔮 **Fare Prediction Page**: Interactive 4-card grid (Pickup, Dropoff, Pickup Time, Ride Info), instant fare calculation, detailed summary breakdown, and live OSRM polyline map.
- 📊 **Model Performance Page**: Evaluation metrics loaded dynamically from `metadata.json`, feature importance table, and diagnostic residual charts.
- 📈 **Exploratory Data Analysis Page**: Multi-tab EDA workspace displaying distributions, correlation matrices, demand heatmaps, and business insights.

---

## 🛠️ Installation Guide

### Prerequisites
- Python 3.11 or higher
- Git

### Step-by-Step Setup

```bash
# 1. Clone the repository
git clone https://github.com/your-username/TripFare.git
cd TripFare

# 2. Create and activate a virtual environment
python -m venv venv

# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate

# 3. Install required dependencies
pip install -r requirements.txt

# 4. Run full pipeline training (Optional - model artifacts are pre-built)
python main.py

# 5. Launch the Streamlit Web Dashboard
streamlit run streamlit_app/app.py
```

The application will launch in your browser at `http://localhost:8501`.

---

## 💡 Usage Guide

1. Open the **Fare Prediction** page from the sidebar navigation.
2. Enter valid NYC Latitude (40.4 to 41.2) and Longitude (-74.5 to -73.5) coordinates, or use the pre-filled Times Square to JFK Airport defaults.
3. Select passenger count, payment method, and rate code.
4. Click **🚖 Predict Taxi Fare**.
5. View the predicted fare amount, confidence score, ride breakdown, and interactive OSRM driving route map.

---

## 🧪 Output Example

### Sample Scenario: Times Square to JFK Airport

```text
======================================================================
TRIPFARE PREDICTION OUTPUT
======================================================================
Pickup Coordinates     : 40.7589, -73.9851 (Times Square)
Dropoff Coordinates    : 40.6413, -73.7781 (JFK Airport)
Pickup Date & Time     : 2026-07-19 17:30:00 (Rush Hour Peak)
Passenger Count        : 1
Rate Code              : 2 (JFK Airport Flat Rate)
Payment Method         : Credit Card

RESULTS:
Estimated Taxi Fare    : $56.85 USD
Haversine Distance     : 20.91 km (12.99 miles)
OSRM Driving Distance  : 28.01 km (17.40 miles)
Estimated Duration     : 30.4 minutes
Inference Latency      : 8.24 ms
Model Confidence       : High (Test R² 95.56%)
OSRM Routing Status    : ✔ Driving Route Successfully Generated
======================================================================
```

---

## 🌟 Key Technical Highlights

- **Zero Target Leakage**: Stripped all post-trip billing fields (`tip_amount`, `tolls_amount`, `mta_tax`) from feature matrix $X$.
- **Real-Time GIS Integration**: Live OSRM polyline routing cached via `@st.cache_data` for performance optimization.
- **Dynamic Metadata Injection**: UI metric cards automatically reflect `models/metadata.json` values without hardcoding.
- **Robust Error Handling**: Out-of-bounds coordinate checks and automated map fallback to marker-only mode if routing API is offline.

---

## 🏢 Business Applications

- **Dynamic Pricing Systems**: Baseline algorithm for real-time ride-hailing pricing engines.
- **Fleet Analytics**: Optimize taxi dispatching based on hourly demand heatmaps.
- **Customer Transparency**: Upfront guaranteed fare quotes for passengers.

---

## 🚀 Future Improvements

- [ ] Incorporate real-time weather API features (precipitation, snow, temperature).
- [ ] Add deep learning baseline comparisons (XGBoost, LightGBM, CatBoost).
- [ ] Containerize application with Docker and Docker Compose.
- [ ] Implement CI/CD pipeline using GitHub Actions for automated pytest checks.

---

## 🛠️ Technology Stack

| Domain | Technologies Used |
| :--- | :--- |
| **Language** | Python 3.11+ |
| **Machine Learning** | Scikit-Learn, Joblib, NumPy, Pandas, SciPy |
| **Web Dashboard** | Streamlit, Streamlit-Folium |
| **GIS & Mapping** | Folium, Open Source Routing Machine (OSRM) API, Branca |
| **Data Visualization** | Matplotlib, Seaborn |

---

## 📋 Requirements

```text
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
scipy>=1.11.0
joblib>=1.3.0
streamlit>=1.25.0
folium>=0.14.0
streamlit-folium>=0.15.0
requests>=2.28.0
```

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.

---

## ✍️ Author & Acknowledgements

---

## 👨‍💻 Design & Developed By

**Chandrama Prasad Yadav**

**B.Tech (Computer Science & Engineering - Artificial Intelligence)**  
**3rd Year Student**  
**University of Lucknow, Uttar Pradesh, India**

**Role:** AI/ML Engineer | Full Stack Developer

This project was independently designed, developed, trained, evaluated, optimized, and deployed as an end-to-end Machine Learning application using Python, Scikit-learn, Streamlit, and Geospatial Analytics.

---
- **Dataset Attribution**: New York City Taxi & Limousine Commission (TLC).
- **Routing API**: Open Source Routing Machine (OSRM) & OpenStreetMap contributors.

---

## 🎯 Conclusion

**TripFare** bridges data science research and interactive web engineering. Featuring a **95.56% R² Gradient Boosting model**, enterprise GIS routing, and clean modular code, it demonstrates production-grade Machine Learning system design ready for deployment.
