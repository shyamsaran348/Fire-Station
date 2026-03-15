# 🔥 GGDO Fire Station Location Optimization

**AI-Based Fire Station Location Optimization for Enhanced Fire and Rescue Coverage in Tamil Nadu**

Using **Graph Grammar-Guided Dijkstra Optimisation (GGDO)** — a novel AI framework combining symbolic AI, graph theory, and shortest-path algorithms.

---

## 👨‍🏫 What this System Does (Layman's Terms)

Imagine you are the **Chief of the Tamil Nadu Fire Department**. You have 87 million people to protect, but your fire trucks can't reach everyone in time because some areas are too far or traffic is too bad.

This system is your **"Smart Command Center"** to solve that problem:

1.  **Home Page (Scorecard):** Gives you a high-level report on of how many millions of people are in your care and what percentage you can reach in under 8-15 minutes.
2.  **Fire Station Map:** "Google Maps for Fire Trucks." Shows every station, marks **"Danger Zones"** (industrial areas, dense markets), and highlights gaps in help.
3.  **Coverage Analysis:** A "Safety Weather Map." **Green** is safe; **Red** areas are "Safety Deserts" where help is too far.
4.  **Station Rankings:** A "Leaderboard" showing which stations cover the most people and might be overwhelmed.
5.  **Algorithm Visualizer (The Brain):** Click **"Run Optimization"** and the AI starts thinking. It draws new station locations, testing thousands of combinations until it finds the **perfect spots** to build new stations to save the most lives.

---

## 🌍 Real-World Data Grounding

This project is not based on guesses; it is built on official government and geographic data for Tamil Nadu:

| Dataset | Source | Details |
| :--- | :--- | :--- |
| **Population** | **Census of India** | 2011 District-level population projected to **2026 estimates** (~87.5M people). |
| **Existing Stations** | **TNFRS** | Official coordinates from **Tamil Nadu Fire and Rescue Services** records. |
| **Hazard Zones** | **TNSDMA / SIPCOT** | GIS data for industrial parks (Manali, Cuddalore), fuel depots, and dense slums. |
| **Road Network** | **OpenStreetMap** | Real road topology, distances, and speed limits via **OSMnx**. |

---

## 🧠 Core Methodology: GGDO

The system uses a unique "Graph Grammar" approach to optimization:

-   **Graph Theory:** Road networks are modeled as weighted directed graphs $G = (V, E)$.
-   **Dijkstra's Algorithm:** Used to compute precise shortest-path response times across the road network.
-   **Grammar Rules (P1–P5):** Symbolic AI rules that "rewrite" the station map:
    -   **P1 (Seed):** Places stations at high-density uncovered nodes.
    -   **P2 (Pruning):** Removes overlapping or inefficient stations.
    -   **P3 (Hazard):** Prioritizes protection for high-risk industrial zones.
    -   **P4 (Corridor):** Ensures rural highway connectivity.
    -   **P5 (Convergence):** Finalizes the plan when safety is maximized.

---

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Optimization Pipeline
```bash
python run_simulation.py
```
*This downloads the road network for Tamil Nadu, loads the census data, and runs the full AI optimization.*

### 3. Launch Interactive Dashboard
```bash
streamlit run dashboard/app.py
```
*Access the command center at http://localhost:8501*

---

## 📁 Project Portfolio

- `src/`: Graph building and GGDO AI engine.
- `dashboard/`: Interactive visualization platform.
- `visualizations/`: Map generation (Folium) and data charts (Plotly).
- `outputs/`: Saved publication figures, metrics, and interactive map exports.

---

## 📜 Scientific Standards
The system adheres to **NFPA 1710** response time standards:
- **Urban Requirement:** ≤ 8 minutes
- **Rural Requirement:** ≤ 15 minutes
