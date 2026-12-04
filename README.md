# 🌌 StarWeb-CARA: Conjunction Assessment and Collision Risk Analysis

![StarWeb-CARA Live Simulation Interface](ui.png)

> *A Streamlit-based web application for Low Earth Orbit (LEO) conjunction screening, collision probability ($P_c$) modeling, fragmentation consequence estimation, and interactive 3D encounter visualization.*

[![YouTube Demo](https://img.shields.io/badge/YouTube-Demo%20Video-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://www.youtube.com/watch?v=KmHKbqzTG-4)

---

## 🎓 Academic Context & Credits

Developed as a **Graduation Project** in the **Space Sciences and Technologies** department, **StarWeb-CARA** focuses on conjunction assessment and collision risk analysis in increasingly congested LEO environments, with particular attention to megaconstellations such as **Starlink** and **OneWeb**.

* **Author:** Altay Çavuş — Lead Developer & Researcher, Department of Space Sciences and Technologies  
  * **Email:** altaycavuss@gmail.com  
  * **LinkedIn:** [linkedin.com/in/altaycavus](https://www.linkedin.com/in/altaycavus)  
  * **GitHub:** [github.com/altonythecoder](https://github.com/altonythecoder)
* **Academic Advisor:** Assoc. Prof. Burcu Özkarkeş — Project Supervisor, Department of Space Sciences and Technologies

---

## 🚀 Key Features

### 1. TLE Acquisition & Pre-Filtering
* **Live TLE Retrieval:** Fetches orbital data from **Space-Track GP** with automatic fallback to **CelesTrak**.
* **Constellation Presets:** Supports `STARLINK`, `ONEWEB`, `ISS`, `KUIPER`, `IRIDIUM-NEXT`, and `PLANET`, along with custom 2-line or 3-line manual TLE entry.
* **Apsis Filter Pre-Screening:** Filters non-overlapping altitude bands (`max(q₁, q₂) > min(Q₁, Q₂) + threshold`, default `50 km`) prior to propagation to reduce $O(N^2)$ pair evaluations.

### 2. Collision Probability & Risk Models
* **Chan (1997) Isotropic $P_c$:** Closed-form probability estimate assuming spherical position uncertainty.
* **Foster & Estes (1992) 2D-$P_c$:** Numerical integration over a circular Hard-Body Radius (HBR) on the encounter plane via `scipy.integrate.dblquad`.
* **Max-$P_c$ & Dilution Check:** Evaluates worst-case covariance sensitivity and flags potential probability dilution when wide uncertainty masks risk.
* **Mahalanobis Distance ($M_d$):** Assesses whether 2D linear encounter assumptions hold (`Md < 1.5` indicates 3D-$P_c$ / Monte Carlo is advisable).
* **Risk Tiers & Fragmentation Consequence:** Classifies conjunctions (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) and estimates specific kinetic energy $E_c$ ($\text{J/g}$) and rough debris count based on relative velocity and object masses.

### 3. Interactive Visualization & Reporting
* **Live Encounter Simulator (Three.js / WebGL):** Continuous time playback (`1x` to `1000x`, reverse/pause/scrub, `T` to jump to TCA), Earth day/night/specular rendering, ground-track map, and separation profile chart.
* **3D Orbits & Ground Tracks (Plotly):** Multi-satellite 3D trajectory view and 95-minute ground-track map.
* **Orbital Elements & CSV Export:** Keplerian element tables, altitude vs. inclination scatter view, and downloadable CSV reports for conjunctions and orbital profiles.

---

## 🧭 Application Tabs

| Tab | Purpose |
| :--- | :--- |
| **Dashboard** | Summary metrics, apsis filter reduction rate, dilution warnings, CSV export, and conjunction table |
| **Conjunction Analysis** | Pair-level distance profile, $P_c$ gauge, model comparison, Mahalanobis test, and fragmentation metrics |
| **Your Satellite** | Screens a manually loaded TLE against the active constellation fleet |
| **Live Simulation** | Interactive 3D encounter playback around Time of Closest Approach (TCA) |
| **3D Orbit & Ground Track** | 3D orbital view and ground-track visualization for loaded satellites |
| **Orbital Elements** | Keplerian elements overview, altitude/inclination plot, and single-satellite CSV export |
| **Methodology** | Mathematical formulations, assumptions, and reference background |

---

## 🔧 Technical Stack & Architecture

* **Propagator:** SGP4 / SDP4 via `Skyfield` (`EarthSatellite`)
* **Time & Frames:** UTC / TT timescales; ECI/TEME/ITRS/GAST transformations for propagation and ground-track/encounter rendering
* **Default Screening Parameters:** 5-minute discrete step scan over a `1–48 h` window (default `24 h`), conjunction distance reporting threshold `< 500 km`
* **Core Libraries:** `streamlit`, `numpy`, `pandas`, `plotly`, `scipy`, `skyfield`, `spacetrack`, `requests`, `Pillow`

---

## 💻 Installation & Usage

### Prerequisites
* Python 3.9+ and Git
* A [Space-Track.org](https://www.space-track.org) account (optional if relying on CelesTrak fallback)

### Setup & Run
`bash 

git clone [https://github.com/altonythecoder/StarWeb-CARA.git](https://github.com/altonythecoder/StarWeb-CARA.git)
cd StarWeb-CARA

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt
streamlit run starweb-cara.py

```markdown ``

## 📚 Key References

- Foster, J. L., & Estes, H. S. (1992). *A Parametric Analysis of Orbital Debris Collision Probability and Maneuver Rate for Space Vehicles*. NASA Technical Memorandum.
- Chan, F. K. (1997). *Spacecraft Collision Probability*. The Aerospace Press.
- Hoots, F. R., & Roehrich, R. L. (1980). *Models for Propagation of NORAD Element Sets*. Spacetrack Report No. 3.
- NASA (2023). *Spacecraft Conjunction Assessment and Collision Avoidance Best Practices Handbook* (CARA Handbook Rev. 1).
- NASA (2011). *Process for Limiting Orbital Debris* (`NASA-STD-8719.14A`).
- Alfriend, K. T., & Akella, M. R. (2000). *Probability of Collision Between Space Objects*. *Journal of Guidance, Control, and Dynamics*, 23(5), 769–772.
- ESA (2011). *Efficient All vs. All Collision Risk Analyses — Smart Sieve Algorithm*. ISSFD Proceedings.
- Vallado, D. A. (2013). *Fundamentals of Astrodynamics and Applications* (4th ed.). Microcosm Press.
- Hall, D. T., et al. (2023). *A Multistep Probability of Collision Computational Algorithm*. NASA NTRS.

---

## ⚠️ Disclaimer & Copyright

- **Intended Use:** Provided for educational and research analysis only; should not replace operational flight dynamics or collision avoidance systems.
- **Model Limitations:** Conjunction screening and collision probability outputs depend on TLE accuracy, covariance assumptions, and discrete time stepping.
- **Copyright:** © 2026 Altay Çavuş. All rights reserved. Unauthorized copying, modification, or distribution is prohibited unless explicitly permitted.

```
