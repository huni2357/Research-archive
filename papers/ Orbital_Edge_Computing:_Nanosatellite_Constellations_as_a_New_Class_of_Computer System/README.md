# Orbital Edge Computing: Nanosatellite Constellations as a New Class of Computer System
## Paper Information
- **Title:** Orbital Edge Computing: Nanosatellite Constellations as a New Class of Computer System
- **Authors:** Bradley Denby, Brandon Lucia
- **Affiliation:** Carnegie Mellon University
- **Venue:** ASPLOS '20 (Lausanne, Switzerland), 2020
- **DOI:** [10.1145/3373376.3378473](https://doi.org/10.1145/3373376.3378473)
- **PDF:** [CMU Abstract Lab](https://abstract.ece.cmu.edu/pubs/oec-asplos2020.pdf)
- **Note:** ASPLOS 2020 Best Paper Award

---

## 1. Problem
- LEO nanosatellite constellations are growing fast (hundreds → thousands of satellites)
- Most use a **bent-pipe** architecture:
  - Ground station sends commands up
  - Satellite sends raw data down, no onboard processing
- Bent pipe does not scale:
  - Downlink time, bitrate, and ground station locations are limited by physics
- Nanosatellites have tight energy, volume, and mass limits
  - Cannot just copy terrestrial edge computing

## 2. Key Terms
- **OEC:** Put compute on each camera satellite, process data onboard, downlink only useful results
- **Ground track:** Path on Earth's surface under the satellite
- **Ground track frame (GTF):** One segment of the ground track = one camera scene
- **GTF period (GTFP):** Time until a new, non-overlapping scene fills the camera view
- **GSD (Ground Sample Distance):** Ground distance between adjacent pixel centers (lower = better)
- **CNP (Computational Nanosatellite Pipeline):** A group of OEC satellites that splits sensing and processing
- **Intermittent computing:** Compute only when stored energy is enough, sleep to recharge otherwise
- **Intelligent early discard:** Drop uninteresting data onboard

## 3. Challenges (Sec. 3)
- **Data quality is physically limited**
  - 3U cubesat → short focal length → GSD 2.26 m/px (vs 0.3 m/px for large satellites, ~7.5x worse)
- **Data rate depends on orbit**
  - Satellite only sees a ground station for a short time per pass
- **Bitrate bottleneck**
  - 1000 satellites need ~112 ideal ground stations with bent pipe

Received power and max bitrate (link budget + Shannon):
```math
\begin{aligned}
C &= P \cdot L_l \cdot G_t \cdot G_r \cdot \left(\frac{\lambda}{4\pi S}\right)^2 \\
R_{\max} &= B \log_2\!\left(1 + \frac{C}{N}\right), \quad N = kTB
\end{aligned}
```
- $S$: satellite–ground distance → bitrate drops fast as distance grows

## 4. Orbital Edge Computing (Sec. 4)

### 4.1 Computational Nanosatellite
- Cubesat + camera + GPU (Jetson TX2) + supercapacitor energy system
- Supercapacitors: charge fast, tolerate temperature extremes better than batteries
- Power is limited by surface-mounted solar panels (~7.1 W peak)

### 4.2 Computational Nanosatellite Pipeline (CNP)
- Split work across satellites to hide processing latency
- **Spacing:**
  - Frame-spaced: satellites one GTF apart
  - Close-spaced: all satellites within one GTF
  - Orbit-spaced: evenly spread around the orbit
- **Parallelism:**
  - Frame-parallel: each satellite processes all tiles of its own frames
  - Tile-parallel: each satellite processes a subset of tiles of every frame
- Capture decisions are **position-based** → no cross-link coordination needed

## 5. cote: Model for Design and Control (Sec. 5)
- **cote-sim:** Physics-based simulator for mission design
  - Orbital mechanics (SGP4 + TLE), communication, energy, data collection
- **cote-lib:** Runtime on satellites and ground stations
  - Predicts link windows and energy
  - Decides: process now or downlink
  - Schedules autonomously

## 6. Evaluation Setup (Sec. 6)
- Polar orbit (97.3°), 250 or 1000 satellites (TLEs from Planet satellites)
- Ground stations: two rings at 87°N and 87°S
- Application: building-footprint detection (DetectNet CNN, SpaceNet data)
- Hardware: Jetson TX2, power and latency measured
- Metrics: downlink deficit, latency per GTF, coverage

## 7. Key Results (Sec. 7)
- **Bent pipes break down:** 1000 satellites need 3.5x more ground stations than 250
- **Ground infrastructure:** OEC reduces ground stations by **> 24x**
  - Same ground network works for both 250 and 1000 satellites
- **Data volume:** 15 GB raw per 10-min session → 0.75 GB after onboard inference → 30 s downlink
- **Latency:** Close-spaced, tile-parallel CNP reduces latency by **> 617x**
- **Coverage:**
  - Full coverage with ~100 satellites (deployable panels) or ~250 (surface-mounted)
  - Solar panel area has the biggest effect on coverage
- **Autonomy:** Bent-pipe reconfiguration takes hours to months → cote-lib onboard removes this delay

## 8. Key Contributions
- Physics-based simulator for OEC constellations
- Characterization of the physical design space of an OEC satellite
- CNP: organizing principle that hides latency (> 617x)
- Runtime service for autonomous sensing, communication, and compute without cross-links

## 9. Limitations
- Simulation-based, one application, one orbit type
- Energy and coverage strongly depend on panel area (limited by cubesat size)
- Close-spaced CNP needs formation flying → propulsion to fight drag
- Fixed antenna/link parameters assumed
- Radiation and hardware faults are not modeled

## 10. Future Work (from the paper)
- Energy collection and storage for OEC
- Radiation-hardened, energy-efficient ML accelerators that run intermittently
- Architectural vulnerability analysis of ML accelerators
- Heterogeneous systems and workloads, dynamic reconfiguration
- Federated learning to reduce model uplink cost

## 11. My Thoughts
- (draft) OEC avoids cross-links on purpose → simple and robust, but no satellite checks another satellite's result
- Energy, not compute, is the main limit → any fault-tolerance scheme must also be energy-cheap
- Future work explicitly asks for radiation-aware ML accelerators → direct link to Li et al. (SC17)

## 12. Research Questions
- If OEC satellites have soft errors, how much downlinked data is wrong without anyone knowing?
- Can a CNP reuse its spacing to cross-check results (e.g., overlapping tiles) without full cross-link coordination?
- How does intermittent computing (power loss, restart) interact with bit-flip protection?
- What is the energy cost of redundancy on a ~7 W satellite?

## 13. Further Reading
- Denby et al., "Kodan: Addressing the Computational Bottleneck in Space," ASPLOS 2023
- Li et al., "Understanding Error Propagation in DNN Accelerators and Applications," SC 2017
- Lucia et al., "Intermittent Computing: Challenges and Opportunities," SNAPL 2017
