"""
Data preprocessing pipeline for the Fault-Tolerant Real-Time Resource Allocation Framework.
Author: Penchala Siva Prasanth Kasa
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from datetime import datetime, timedelta
import random


INDIAN_CITIES = {
    'Mumbai':            (19.0760, 72.8777),
    'Delhi':             (28.6139, 77.2090),
    'Bengaluru':         (12.9716, 77.5946),
    'Chennai':           (13.0827, 80.2707),
    'Kolkata':           (22.5726, 88.3639),
    'Ahmedabad':         (23.0225, 72.5714),
    'Hyderabad':         (17.3850, 78.4867),
    'Pune':              (18.5204, 73.8567),
    'Surat':             (21.1702, 72.8311),
    'Kanpur':            (26.4499, 80.3319),
    'Lucknow':           (26.8467, 80.9462),
    'Nagpur':            (21.1458, 79.0882),
    'Indore':            (22.7196, 75.8577),
    'Bhopal':            (23.2599, 77.4126),
    'Visakhapatnam':     (17.6868, 83.2185),
    'Kochi':             ( 9.9312, 76.2673),
    'Thiruvananthapuram':( 8.5241, 76.9366),
    'Ranchi':            (23.3441, 85.3096),
    'Mysore':            (12.2958, 76.6394),
    'Patna':             (25.5941, 85.1376),
    'Jaipur':            (26.9124, 75.7873),
    'Srinagar':          (34.0837, 74.7973),
    'Guwahati':          (26.1445, 91.7362),
    'Bhubaneswar':       (20.2961, 85.8245),
    'Vadodara':          (22.3072, 73.1812),
    'Coimbatore':        (11.0168, 76.9558),
    'Agra':              (27.1767, 78.0081),
}

DISASTER_TYPES = ['Flood', 'Earthquake', 'Cyclone', 'Landslide', 'Fire', 'Drought']

FIRST_NAMES = [
    'Ramesh', 'Priya', 'Suresh', 'Anita', 'Vikram', 'Kavita', 'Arjun', 'Meena',
    'Ravi', 'Sunita', 'Amit', 'Pooja', 'Rohit', 'Neha', 'Arun', 'Geeta',
    'Sanjay', 'Rekha', 'Dinesh', 'Asha', 'Mohan', 'Laxmi', 'Kiran', 'Usha',
    'Prakash', 'Sarla', 'Mahesh', 'Pushpa', 'Vijay', 'Radha',
]

LAST_NAMES = [
    'Gupta', 'Sharma', 'Singh', 'Kumar', 'Patel', 'Verma', 'Rao', 'Reddy',
    'Nair', 'Pillai', 'Iyer', 'Menon', 'Joshi', 'Shah', 'Mehta', 'Pandey',
    'Mishra', 'Dubey', 'Tiwari', 'Yadav', 'Chauhan', 'Patil', 'Desai', 'Naidu',
]

IMPACT_EVENTS = [
    'Heavy rain', 'Flash flood', 'Strong winds', 'Building collapse',
    'Bridge damage', 'Road blockage', 'Power outage', 'Water contamination',
    'Landslide', 'Fire outbreak', 'Cyclone', 'Earthquake tremors',
]

NEED_TYPES = ['Food', 'Water', 'Shelter', 'Medical Aid', 'Rescue', 'Clothing', 'Transportation']

STATUS_OPTIONS = ['Critical', 'Moderate', 'Stable', 'Pending', 'Helped', 'In Progress']


def load_csv_data(filepath: str) -> pd.DataFrame:
    """Load the synthetic disaster CSV data."""
    df = pd.read_csv(filepath)
    if 'time_of_request' in df.columns:
        df['time_of_request'] = pd.to_datetime(df['time_of_request'])
    return df


def compute_priority_score(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute priority score using the framework's weighted formula."""
    df = df.copy()
    w_severity = 2.0
    w_local    = 1.5
    w_vuln     = 3.0
    w_num      = 0.5
    w_dist     = 1.0

    df['priority_score'] = (
        w_severity * df['user_reported_severity'] +
        w_local    * df['local_disaster_severity'] +
        w_vuln     * df['vulnerability_level'] +
        w_num      * np.log(df['number_of_affected_individuals'] + 1) -
        w_dist     * np.log(df['distance_to_resource_center_km'] + 1)
    )

    conditions = [
        (df['priority_score'] > 16),
        (df['priority_score'] >= 11) & (df['priority_score'] <= 16),
        (df['priority_score'] < 11),
    ]
    df['priority_label'] = np.select(conditions, ['High', 'Medium', 'Low'])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features used by the ML models."""
    df = df.copy()
    df['severity_adjusted_priority'] = (
        df['user_reported_severity'] * df['vulnerability_level'] + 1
    )
    df['log_affected'] = np.log(df['number_of_affected_individuals'] + 1)
    df['log_distance'] = np.log(df['distance_to_resource_center_km'] + 1)
    df['urgency_index'] = df['priority_score'] / (df['time_since_disaster_hours'] + 1)
    return df


def preprocess_for_model(df: pd.DataFrame):
    """Full preprocessing pipeline returning arrays ready for CNN + TabNet."""
    df = compute_priority_score(df)
    df = engineer_features(df)

    le = LabelEncoder()
    df['request_type_enc'] = le.fit_transform(df['request_type'])

    feature_cols = [
        'user_reported_severity',
        'local_disaster_severity',
        'vulnerability_level',
        'number_of_affected_individuals',
        'distance_to_resource_center_km',
        'time_since_disaster_hours',
        'latitude',
        'longitude',
        'request_type_enc',
        'severity_adjusted_priority',
        'log_affected',
        'log_distance',
        'urgency_index',
    ]

    X = df[feature_cols].values.astype(np.float32)
    y = df['priority_score'].values.astype(np.float32)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    label_enc = LabelEncoder()
    y_cls = label_enc.fit_transform(df['priority_label'])

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    return {
        'X_train': X_train,
        'X_test':  X_test,
        'y_train': y_train,
        'y_test':  y_test,
        'X_full':  X_scaled,
        'y_full':  y,
        'y_cls':   y_cls,
        'feature_names': feature_cols,
        'scaler':  scaler,
        'label_encoder': le,
    }


def generate_demo_cases(n: int = 26, seed: int = 42) -> pd.DataFrame:
    """Generate realistic Indian-city disaster cases for the live dashboard demo."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    cities = list(INDIAN_CITIES.keys())
    records = []
    base_time = datetime(2024, 6, 12, 10, 0, 0)

    for i in range(n):
        city  = rng.choice(cities)
        lat, lon = INDIAN_CITIES[city]
        lat  += np_rng.uniform(-0.5, 0.5)
        lon  += np_rng.uniform(-0.5, 0.5)

        name    = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        d_type  = rng.choice(DISASTER_TYPES)
        impact  = rng.choice(IMPACT_EVENTS)
        need    = rng.choice(NEED_TYPES)
        status  = rng.choice(STATUS_OPTIONS)

        sev_user  = rng.randint(1, 5)
        sev_local = rng.randint(0, 10)
        vuln      = rng.randint(0, 1)
        affected  = rng.randint(5, 100)
        dist_km   = round(np_rng.uniform(5, 80), 2)
        hours     = round(np_rng.uniform(1, 48), 2)

        w_s, w_l, w_v, w_n, w_d = 2.0, 1.5, 3.0, 0.5, 1.0
        score = (
            w_s * sev_user +
            w_l * sev_local +
            w_v * vuln +
            w_n * np.log(affected + 1) -
            w_d * np.log(dist_km + 1)
        )
        if score > 16:
            priority = 'High'
        elif score >= 11:
            priority = 'Medium'
        else:
            priority = 'Low'

        t = base_time + timedelta(hours=rng.uniform(0, 48))

        records.append({
            'id': i + 1,
            'name': name,
            'city': city,
            'disaster_type': d_type,
            'impact': impact,
            'need': need,
            'status': status,
            'priority': priority,
            'priority_score': round(score, 2),
            'user_reported_severity': sev_user,
            'local_disaster_severity': sev_local,
            'vulnerability_level': vuln,
            'number_of_affected_individuals': affected,
            'distance_to_resource_center_km': dist_km,
            'time_since_disaster_hours': hours,
            'latitude': round(lat, 6),
            'longitude': round(lon, 6),
            'reported': t.strftime('%d/%m/%Y, %I:%M:%S %p'),
        })

    df = pd.DataFrame(records)
    priority_order = {'High': 0, 'Medium': 1, 'Low': 2}
    df['_sort'] = df['priority'].map(priority_order)
    df = df.sort_values('_sort').drop(columns='_sort').reset_index(drop=True)
    return df


def get_resource_inventory() -> dict:
    """Return the initial resource inventory for fault-tolerance simulation."""
    return {
        'Medical Kits':        {'available': 1200, 'unit': 'kits',    'deployed': 340},
        'Water Supply':        {'available': 8000, 'unit': 'liters',  'deployed': 2500},
        'Shelter Materials':   {'available': 600,  'unit': 'units',   'deployed': 180},
        'Food Packets':        {'available': 3500, 'unit': 'packets', 'deployed': 1100},
        'Emergency Vehicles':  {'available': 45,   'unit': 'vehicles','deployed': 18},
        'Rescue Personnel':    {'available': 280,  'unit': 'persons', 'deployed': 95},
    }
