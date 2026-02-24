# Fault-Tolerant Real-Time Resource Allocation Framework for Disaster Response

**Author:** Penchala Siva Prasanth Kasa  
**Paper:** [A Fault-Tolerant Real-Time Resource Allocation Framework for Disaster Response and Critical Services in Mobile Cloud Platforms](https://www.researchgate.net/publication/388491555_A_Fault-Tolerant_Real-Time_Resource_Allocation_Framework_for_Disaster_Response_and_Critical_Services_in_Mobile_Cloud_Platforms)

---

## Overview

This repository contains the full implementation of the framework proposed in the paper above. The system integrates geospatial data, real-time IoT sensor inputs, and machine learning (CNN + TabNet) to dynamically allocate disaster-response resources based on severity, demand, and proximity — with a built-in fault-tolerance mechanism ensuring continuity even under resource failures or demand surges.

### Key Components

| Component | Description |
|-----------|-------------|
| **CNN Feature Extractor** | 1-D Convolutional Neural Network that learns hierarchical patterns from tabular disaster data |
| **TabNet Regressor** | Attention-based regression model that prioritises critical features for resource allocation |
| **Fault-Tolerant Manager** | Continuous resource monitoring with automatic fallback strategy activation |
| **Real-Time Dashboard** | Interactive Streamlit web app with geospatial maps, analytics, and live allocation |

---

## Architecture

```
Raw Data (IoT + Geospatial + Historical)
        ↓
  Data Preprocessing
  (normalise, encode, engineer features)
        ↓
  CNN Feature Extraction
  (1D Conv → ReLU → MaxPool → FC → 64-dim vector)
        ↓
  TabNet Regressor
  (attention-based priority score prediction)
        ↓
  Resource Allocation Engine
  (proximity + severity + demand optimisation)
        ↓
  Fault-Tolerant Mechanism        →  Alerts & Fallback
  (monitor → detect → redirect)
        ↓
  Interactive Dashboard
  (map + analytics + live allocation)
```

---

## Dataset

`synthetic_disaster_data.csv` — 2,000 synthetic disaster assistance requests with attributes:

| Column | Description |
|--------|-------------|
| `request_id` | Unique request identifier |
| `request_type` | Type of assistance (medical, food, water, rescue, shelter, infrastructure) |
| `user_reported_severity` | Severity as reported by the affected individual (1–5) |
| `local_disaster_severity` | Locally determined severity score (0–10) |
| `vulnerability_level` | Area/population vulnerability (0 or 1) |
| `number_of_affected_individuals` | Count of affected persons |
| `latitude` / `longitude` | Geospatial coordinates of the incident |
| `time_of_request` | Timestamp of the request |
| `time_since_disaster_hours` | Hours elapsed since disaster onset |
| `distance_to_resource_center_km` | Distance to nearest resource depot |
| `priority_score` | Computed weighted priority score |
| `priority_label` | Categorical priority: High / Medium / Low |

---

## Setup & Run

### Prerequisites

- Python 3.10 or later
- pip

### Installation

```bash
git clone https://github.com/prasanth-kps/Disaster_flood_Response.git
cd Disaster_flood_Response
pip install -r requirements.txt
```

### Run the Dashboard

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## Dashboard Pages

1. **Overview Dashboard** — KPI summary (total cases, critical emergencies, deployed teams, alerts) + colour-coded case table with real-time filters
2. **Live Response Map** — Interactive Folium map showing all disaster incidents across India, colour-coded by priority, with heatmap overlay and detailed pop-ups
3. **Analytics** — Five analytical views: request distribution, severity vs priority bubble plot, severity level histogram, response-time box plots, and feature correlation heatmap
4. **ML Models** — Train the CNN + TabNet pipeline in-browser; view accuracy metrics, actual vs predicted scatter plot, feature importance, and training loss curves
5. **Fault Tolerance** — Real-time resource inventory, depletion alerts, fallback activation log, demand-surge simulation, and live resource allocation simulator

---

## Results

The most common severity score across the test set:

| Metric | Value |
|--------|-------|
| Actual Severity (mode) | 19.33 |
| Predicted Severity | 19.58 |
| Difference | 0.25 |

This minimal difference confirms the framework's high accuracy in predicting disaster severity, validating its suitability for real-world deployment.

---

## Citation

```bibtex
@article{kasa2025fault,
  title   = {A Fault-Tolerant Real-Time Resource Allocation Framework for Disaster
             Response and Critical Services in Mobile Cloud Platforms},
  author  = {Kasa, Penchala Siva Prasanth},
  year    = {2025},
  url     = {https://www.researchgate.net/publication/388491555}
}
```
