# 🔥 GGDO: Fire Station Optimization Command Center

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://github.com/shyamsaran348/Fire-Station)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

A premium, conference-ready AI dashboard for strategic fire station placement in Tamil Nadu. This system utilizes **Graph Grammar-based Dijkstra Optimization (GGDO)** to identify critical infrastructure gaps and propose optimal station locations based on real-world population density and hazard vectors.

---

## 📈 Executive Overview

The GGDO Optimizer transforms raw GIS and demographic data into actionable strategic intelligence. By modeling the state of Tamil Nadu as a high-fidelity directed graph, the system simulates fire response dynamics with unprecedented accuracy.

![Command Center Home](assets/screenshots/home.png)

### Core Scientific Objectives
- **Strategic Asset Allocation**: Beyond simple proximity, GGDO identifies locations that maximize utility across diverse population centers.
- **Dynamic Response Modeling**: Differential thresholds for Urban (8 min) vs. Rural (15 min) zones.
- **Hazard Lifecycle Analysis**: Integration of seasonal hazard scores into the optimization cost function.

---

## 🚀 Key Features

### 1. Interactive Command Map
A high-performance geospatial interface built on the `Mapbox DarkMatter` engine, featuring:
- **Real-time Coverage Heatmaps**: Visualizing response latency across the entire network.
- **Grouped Strategic Legend**: Segregation of *Strategic Assets* (Facilities) from *Response Analysis* (Zones/Gaps).
- **Pulsing GGDO Nodes**: Dynamically generated candidate locations with integrated telemetry tooltips.

![Geospatial Analysis](assets/screenshots/map.png)

### 2. GGDO Optimization Engine
The heart of the system is the **Graph Grammar Dijkstra Engine**, which features:
- **Multi-Level Search Depth**: Adjustable lookahead for optimization iterations.
- **Population-Weighted Costing**: Prioritizing high-density centers without neglecting rural outskirts.
- **Recursive Grammar Refinement**: Nodes are iteratively tested and ranked based on their contribution to global coverage improvement.

### 3. Integrated Analytics Suite
Professional-grade dashboards providing:
- **Infrastructure Gap Audits**: Identification of "Extended Service Zones" where response times exceed safety thresholds.
- **District-Level Performance**: Comparative metrics for coverage across all Tamil Nadu districts.
- **Metric Grids**: Live-updating KPIs including *Coverage %*, *Optimal Station Count*, and *Response Variance*.

![Analytics Suite](assets/screenshots/coverage.png)

---

## 🛠️ Technical Architecture

### Tech Stack
- **Frontend**: Streamlit (Premium Custom Theme)
- **Geospatial**: Folium, Branca, Mapbox
- **Analytics**: Plotly Express, Pandas, NumPy
- **Algorithm**: NetworkX, Custom Graph Grammar Engine

### Optimization Logic
The system uses a custom **Graph Grammar** implementation:
1.  **Initial Graph Construction**: Conversion of Census 2011/2026 data and TNFRS records into an edge-weighted graph.
2.  **Baseline Evaluation**: Calculating the current "Service State" using localized Dijkstra runs.
3.  **GGDO Iteration**: 
    - Identifying "Infrastructure Gaps" (nodes with highest response times).
    - Simulating station placement at gap-adjacent nodes.
    - Ranking locations by **Network Utility Score (NUS)**.
4.  **Result Persistence**: Visualizing the optimized nodes as "Priority Candidate Facilities."

---

## 🎨 Design Philosophy: "Conference Premium"

This dashboard was designed to be shown to judges, stakeholders, and academic boards. 
- **Glassmorphism**: Subtle blur effects and semi-transparent layers for a modern "Control Room" feel.
- **Inter Typography**: Clean, variable-weight fonts for high readability.
- **JetBrains Mono**: Used for technical telemetry to emphasize the scientific nature of the tool.
- **Curated Color Palette**:
  - `Existing Facility`: #2563EB (Electric Blue)
  - `GGDO Node`: #F59E0B (Amber Glow)
  - `Infrastructure Gap`: #EF4444 (Emergency Red)

---

## ⚙️ Installation & Usage

### Prerequisites
- Python 3.9 or higher
- Git

### Setup
```bash
# Clone the repository
git clone https://github.com/shyamsaran348/Fire-Station.git
cd Fire-Station

# Install dependencies
pip install -r requirements.txt

# Run the command center
streamlit run dashboard/app.py
```

### Usage Instructions
1.  **Adjust Simulation Parameters**: Set Urban/Rural response limits in the sidebar (Default: 8m/15m).
2.  **Toggle Layers**: Use the map controls to switch between coverage zones and hazard heatmaps.
3.  **Execution**: Click **"🚀 EXECUTE GGDO OPTIMIZATION"** to run the AI engine on the current dataset.

---

## 📄 Licensing & Data Credits

- **Software License**: MIT
- **Data Sources**: 
  - *Census of India (2011/2026 projections)*
  - *Tamil Nadu Fire and Rescue Services (TNFRS) records*
  - *OpenStreetMap (Integrated Road Network)*

---

### Developed for Tamil Nadu Fire Safety Strategic Planning.
*© 2026 Fire Safety Intelligence Group*
