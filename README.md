# 🧠 Drosophila Whole-Brain Connectome — 3x3x3 Rubik's Cube CFOP Solver & 3D Visualizer

[🇹🇷 Türkçe Dokümantasyon (README.tr.md)](./README.tr.md)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%2F%20CPU-ee4c2c?logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-GPU%20Hist-189fdd)
![Three.js](https://img.shields.io/badge/WebGL-Three.js%20r128-black?logo=three.js&logoColor=white)

This project combines **biological reservoir computing** using the real *Drosophila melanogaster* (fruit fly) Hemibrain connectome with **XGBoost heuristics** and **Batched Weighted A* Search (BWAS)** to solve the 3x3x3 Rubik's Cube via a 6-stage **CFOP** pipeline. It also includes a built-in, zero-dependency **3D WebGL Visualizer** that renders both the Rubik's Cube and real-time neural firing across the fly's brain in your browser.

---

## ✨ Key Features

* **Biological Reservoir Computing (GPU-CSR):** Loads the *Drosophila* connectome graph, filters synapses (`weight >= 5`), applies `log1p` scaling, and normalizes the spectral radius to `0.95`. Sensory cube states are injected into biological input neurons (`PN`, `ORN`, `LC`, `LPLC`, `VPN`) and read out from 512 high-degree motor/decision neurons (`DN`, `MBON`, `PFL`) after 3 recurrent `tanh` steps.
* **6-Stage CFOP Pipeline:**
  1. **Cross** (`0_Cross`)
  2. **F2L-1 to F2L-4** (`1_F2L_FR`, `2_F2L_FL`, `3_F2L_BR`, `4_F2L_BL`) with stage-specific move restrictions and F2L trigger sampling.
  3. **Last Layer (OLL + PLL)** (`5_LastLay_qtm_v2`) solved over a 19-macro action space (Sune, AntiSune, Niklas, T-Perm, Ua/Ub-Perm, etc.) trained on exact QTM-Dijkstra distances.
* **Live Model Benchmarking & Retention:** Automatically trains 6 `XGBRegressor` heuristic models and compares new candidates against previously saved models on a fixed test set (`TEST_SEED = 12345`), keeping only the best-performing model per stage based on $R^2$ and MAE.
* **Two-Pass Fallback BWAS Solver:** Uses Batched Weighted A* Search with an automatic fallback pass (higher heuristic weight & expansion budget) for high solve rates, followed by an algebraic QTM/HTM move simplifier.
* **Interactive 3D WebGL Visualizer:**
  * Side-by-side 3D animated Rubik's Cube and 3D *Drosophila* brain (~3,800 neurons & ~1,600 synapses).
  * **Attention Mask** toggle to highlight the exact stickers the brain is currently focusing on.
  * **Dynamic Change vs. Absolute Activation** visualization modes with per-region normalization.
  * Live region activity bars (Optic Lobe, Antennal Lobe, Mushroom Body, Central Complex, Motor Output, Interneurons) and a Top-8 active readout neurons telemetry table.
  * Custom WCA scramble input, continuous auto-solve mode, playback scrubber, and speed controls.

---

## 📋 Requirements

### Python Dependencies
```bash
pip install numpy pandas scipy torch scikit-learn xgboost
```
> **Note:** An NVIDIA GPU with CUDA-enabled PyTorch and XGBoost is strongly recommended for fast reservoir forward passes and training, though the code automatically falls back to CPU if no GPU is detected.

### Required Connectome Dataset
Place the following *Drosophila* Hemibrain CSV files in the same directory as `dnmAlt.py`:
1. `traced-total-connections.csv` (must contain `bodyId_pre`, `bodyId_post`, `weight`)
2. `traced-neurons.csv` (must contain `bodyId`, `type`, and optionally `somaLocation` for real 3D soma coordinates)

*(These files can be obtained from the Janelia FlyEM Hemibrain connectome dataset.)*

---

## 🚀 Usage

Run the script from your terminal:
```bash
python dnmAlt.py
```

1. **Model Loading / Training:**
   * On the first run, the script initializes input weights (`W_in`), generates stage datasets, trains all 6 XGBoost models, and saves them to `cfop_drosophila_models_v2/`.
   * On subsequent runs, you will be prompted whether to load existing models (`e`/`y`) or train new candidates and keep only the improved ones (`h`/`n`).

2. **Execution Modes:**
   ```text
   1) Terminal benchmark (20 / 100 cubes)
   2) Start 3D Visualizer server (opens in browser) [Default]
   3) Run terminal benchmark, then start 3D Visualizer
   ```

3. **3D Visualizer Controls:**
   * The local server starts on `http://127.0.0.1:8765` (auto-scans `8765–8774` if busy) and opens automatically in your browser.
   * **Shortcuts:** `Space` (Play/Pause), `Left/Right Arrows` (Step backward/forward), Mouse Drag (Orbit), Scroll (Zoom).

---

## 🏗️ Project Structure

```text
.
├── dnmAlt.py                     # Main script (Connectome, CFOP, BWAS, HTTP/WebGL Server)
├── traced-total-connections.csv  # Hemibrain synapse connectivity data (user-provided)
├── traced-neurons.csv            # Hemibrain neuron metadata (user-provided)
└── cfop_drosophila_models_v2/    # Auto-generated directory for saved models
    ├── cfop_meta.npz             # Saved reservoir input weights (W_in)
    ├── cfop_scores.json          # Best R² and MAE scores per stage
    └── 0_Cross.json ... 5_LastLay_qtm_v2.json
```
