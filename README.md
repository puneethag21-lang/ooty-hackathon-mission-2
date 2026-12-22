# Beyond the Canopy

**Open-set multimodal biodiversity discovery workbench** for montane and shola forest ecosystems (Western Ghats / Nilgiris).

Field bioacoustics and camera traps routinely encounter abiotic noise (wind, rain, streams), overlapping multi-species vocalizations, habitat-range shifts, and uncatalogued species. Standard closed-set classifiers force every novel sighting into a known label. **Beyond the Canopy** filters abiotic noise, splits overlapping calls into frequency bands, rejects uncatalogued sightings with calibrated open-set prototype gates, clusters recurring unknowns separately by modality, and pairs scientists with a stateful **Adaption AI** copilot grounded strictly in verified ML metrics.

---

## Key Capabilities

- **Learned Biophony Noise Gate:** 36-feature acoustic classifier (`artifacts/noise_clf.joblib` — spectral flatness, centroid, ZCR, rolloff, RMS, and 13 MFCC mean/std statistics over active frames) replaces brittle single-threshold flatness rules.
- **3-Band Spectral Splitter:** Butterworth bandpass separation isolates overlapping vocalizations across Low (`200–1500 Hz`), Mid (`1500–4500 Hz`), and High (`4500–10000 Hz`) bands with per-band RMS energy and wind-flatness checks.
- **Calibrated Multimodal Prototypes:** Cosine similarity + top-1/top-2 margin gates over **BioVITA** (`hf-hub:risashinoda/BioVITA`) vision embeddings and **CLAP** (`laion/clap-htsat-unfused`) audio embeddings (`artifacts/prototypes.joblib`).
- **4-Bucket Open-Set Router:** Routes every observation to `known`, `unknown`, `noise`, or `ambiguous` (cross-modal conflicts and known+unknown band overlaps), plus ecological habitat & elevation anomaly checks from `artifacts/known_species.json`.
- **Modality-Safe Discovery Clustering:** Projects audio and image unknowns in separate **UMAP** subspaces followed by **HDBSCAN** clustering and novelty/recurrence priority ranking to prevent cross-modal drift.
- **Grounded Adaption AI Copilot:** Multi-turn scientist copilot and per-cluster field investigation briefs powered by Adaption AI (`qwen3.5-397b`, dataset `ca172069-be9d-40db-81a6-9de11c451579`) with strict JSON grounding and `previous_response_id` continuity.
- **Zero-Build-Step Workbench UI:** Fast, matte dark-mode scientific interface served directly from FastAPI (`static/index.html`, `static/styles.css`, `static/app.js`) with an interactive split-space UMAP canvas, spectrogram inspector, live multimodal upload/demo runner, threshold calibration drawer, and scientist triage persistence (`artifacts/verified_discoveries.csv`).

---

## System Architecture

```mermaid
flowchart LR
    A["Field Inputs<br/>Audio (.wav/.mp3) &amp; Camera-Trap Image"] --> B["Noise Gate<br/>36-feat Classifier<br/>P(biophony) &ge; 0.50"]
    B -- "Abiotic Noise" --> N["Bucket: NOISE<br/>(Filtered + Spectrogram)"]
    B -- "Biophony" --> C["3-Band Spectral Splitter<br/>Low 200-1500 Hz | Mid 1.5-4.5 kHz | High 4.5-10 kHz"]
    A --> V["BioVITA Image Encoder<br/>(hf-hub:risashinoda/BioVITA)"]
    C --> D["CLAP Audio Encoder<br/>(laion/clap-htsat-unfused)"]
    V --> E["Calibrated Prototype Gates<br/>Vision: sim &ge; 0.79, margin &ge; 0.08<br/>Audio: sim &ge; 0.81, margin &ge; 0.12"]
    D --> E
    E --> R{"4-Bucket Open-Set Router<br/>+ Habitat/Elevation Check"}
    R --> K["Bucket: KNOWN<br/>(Species + Anomaly Flag)"]
    R --> AM["Bucket: AMBIGUOUS<br/>(Conflict / Known+Unknown Overlap)"]
    R --> U["Bucket: UNKNOWN"]
    U --> CL["Modality-Safe UMAP + HDBSCAN<br/>(Audio &amp; Image Projected Separately)"]
    CL --> PQ["Scientific Priority Queue<br/>Novelty + Recurrence Ranking"]
    PQ --> AI["Adaption AI Copilot &amp; Briefs<br/>(qwen3.5-397b, Stateful Thread)"]
    PQ --> T["Scientist Triage Loop<br/>Confirm New / Relabel / Dismiss"]
```

---

## Verified Evaluation Metrics

All metrics below are loaded directly from the preserved Colab evaluation artifacts (`artifacts/results.json`, `artifacts/noise_clf_report.json`, and `artifacts/calibration_report.json`).

### Pipeline & Clustering Summary (`artifacts/results.json`)

| Metric | Value | Notes |
| --- | ---: | --- |
| Total Observations | `65` | 5 known, 44 unknown, 15 noise, 1 ambiguous |
| Known Reference Species | `3` | `frog`, `crow`, `rooster` |
| Unknown Discovery Clusters | `5` | 3 audio (`C0`: 11, `C1`: 6, `C2`: 10), 2 image (`C3`: 9, `C4`: 8) |
| Mean Silhouette Score | `0.945` | Audio: `0.95`, Image: `0.94` (modality-safe subspaces) |
| Avg Cluster Purity | `1.0` | `1.0` across all 5 clusters vs held-out labels |
| Noise Gate 5-Fold CV Accuracy | `86.4%` | `0.864` (vs `0.600` baseline flatness rule) |
| Noise Gate ROC-AUC | `0.9349` | 75 biophony / 50 noise clips; 90% noise rejection |
| Audio Open-Set Known Accuracy | `100%` | `1.0` (`sim_th=0.81`, `margin_th=0.12`; baseline `0.9778`) |
| Audio Open-Set Unknown Recall | `100%` | `1.0` (`0` false knowns on 30 held-out unknowns) |
| Vision Open-Set Known Accuracy | `97.22%` | `0.9722` (`sim_th=0.79`, `margin_th=0.08`; baseline `0.9167`) |
| Vision Open-Set Unknown Recall | `100%` | `1.0` (`0` false knowns on 16 held-out unknowns) |
| Pool Unknown Audio Caught | `26/30` | End-to-end after noise gate & open-set routing |
| Pool Unknown Image Caught | `16/16` | End-to-end BioVITA open-set routing |
| Pool Noise Rejected | `10/10` | Abiotic field clips filtered before clustering |

---

## Verified Evaluation Plots

### Noise Gate Confusion Matrix & P(Biophony) Separation
![Noise Gate Confusion Matrix](artifacts/noise_confusion_matrix.png)

### Open-Set Calibration Plots (CLAP Audio & BioVITA Vision)
![Calibration Plots](artifacts/calibration_plots.png)

### Modality-Safe UMAP + HDBSCAN Discovery Map
![UMAP Discovery Map](artifacts/umap_discovery_map.png)

---

## Quickstart Setup & Run

### 1. Create environment and install dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and add your Adaption AI API key (optional — the workbench runs cleanly in offline mode without it):

```bash
cp .env.example .env
```

```env
ADAPTION_API_KEY=pt_live_your_api_key_here
```

### 3. Start the FastAPI server & Workbench UI

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser. Interactive OpenAPI docs are available at **http://127.0.0.1:8000/docs**.

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the Scientist Workbench UI (`static/index.html`) |
| `GET` | `/api/health` | Service health, observation/cluster counts, known species count, and Adaption AI readiness |
| `GET` | `/api/dashboard` | Returns `metrics`, `eval_metrics`, `known_species_count`, `observations`, and `umap_points` |
| `GET` | `/api/clusters` | Returns ranked unknown clusters with priority scores, sample IDs, statuses, and AI briefs |
| `GET` | `/api/config` | Returns active model thresholds, frequency bands, and clustering parameters |
| `PUT` | `/api/config` | Updates thresholds (`vision_sim`, `audio_sim`, `noise_prob_th`) and clustering params (`min_cluster_size`) live |
| `POST` | `/api/analyze` | Multipart upload of audio and/or image (`habitat`, `elevation_m`, `generate_brief`, `recluster_after`) |
| `POST` | `/api/analyze-demo` | One-click analysis of `artifacts/demo_overlap.wav` (`shola_forest`, `1900m`); accepts `generate_brief` query/form flag |
| `POST` | `/api/recluster` | Re-runs modality-safe UMAP + HDBSCAN clustering over precomputed and live unknown embeddings |
| `POST` | `/api/cluster-brief/{cluster_id}` | Generates and persists a grounded 3-bullet Adaption AI investigation brief for a cluster |
| `POST` | `/api/scientist-action` | Persists cluster triage (`confirm_new`, `relabel`, `dismiss_noise`) to `results.json` and `verified_discoveries.csv` |
| `POST` | `/api/copilot` | Stateful multi-turn Adaption AI copilot (`question`, optional `previous_response_id`) |
| `GET` | `/static/charts/{file}` | Serves preserved Colab evaluation PNGs (`umap_discovery_map.png`, `calibration_plots.png`, `noise_confusion_matrix.png`) |
| `GET` | `/static/spectrograms/{file}` | Serves generated mel-spectrogram PNGs with spectral-band detection overlays |

---

## Project Structure

```text
beyond-the-canopy/
├── app.py                     # FastAPI backend, REST routes, and Adaption AI integration
├── engine.py                  # Inference engine (noise gate, 3-band splitter, BioVITA/CLAP, UMAP/HDBSCAN)
├── static/
│   ├── index.html             # Zero-build-step Scientist Workbench layout
│   ├── styles.css             # Matte dark-mode scientific styling
│   ├── app.js                 # Live API wiring, interactive UMAP canvas, inspector, copilot
│   └── uploads/               # Runtime upload staging (.gitkeep tracked; uploads gitignored)
├── artifacts/                 # Preserved trained ML models, embeddings, charts, and verified metrics
│   ├── noise_clf.joblib
│   ├── prototypes.joblib
│   ├── results.json
│   ├── config.json
│   ├── known_species.json
│   ├── adaption_state.json
│   ├── demo_overlap.wav
│   ├── verified_discoveries.csv
│   ├── species_reference.csv
│   ├── umap_discovery_map.png
│   ├── calibration_plots.png
│   ├── noise_confusion_matrix.png
│   ├── obs_embs/
│   └── spectrograms/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```
