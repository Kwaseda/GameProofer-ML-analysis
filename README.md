# GameProofer: ML feasibility study

## Project summary

A feasibility study I made for a prospective collaboration with Latitude 64 around GameProofer, a disc-golf sensor concept. Nothing was delivered to them, and no throw data was available. I used the public Kaggle “Disc Flight Numbers and Dimensions” catalog as a stand-in to test the workflow and to work out what data real throw models would need.

Because the proxy dataset is **specs-only** (no throws/players/timestamps/quality labels), the goal is **methodology validation + clear data requirements**, not a final production model.

**Key proxy results (from notebooks):**

- `01_exploratory_analysis.ipynb`: data audit, domain checks, correlation analysis, hypothesis tests.
- `02_clustering_methodology.ipynb`: K-Means clustering with **K=4** and **silhouette=0.307** (+ PCA visualization).
- `03_classification_model.ipynb`: a Random Forest recovers the K-Means cluster labels (test accuracy 0.957, 5-fold CV 0.959 ± 0.009). The labels are K-Means clusters built from the same five flight numbers that the classifier reads, so this score shows that the cluster boundaries are easy to reproduce. It is not an independent test and it says nothing about player skill.
- `04_quality_prediction.ipynb`: predicts the manufacturer's `SPEED` rating from 10 physical dimension features (R² 0.950, MAE 0.585, RMSE 0.797 on 235 held-out discs). Rim width alone correlates 0.964 with SPEED over the full catalog, so a straight line on rim width would already explain about 93% of the variance. `SPEED` is a disc rating, not a measure of throw quality.

All figures and intermediate datasets are written to `data/processed/` so that they can be reviewed in one directory for supporting evidence.

---

## Quickstart (reproduce results)

1. Create a virtual environment and install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Download the Kaggle dataset into `data/raw/`:
   - Ensure Kaggle credentials exist at `~/.kaggle/kaggle.json`.
   - Run:

     ```bash
     python src/data_loading/download_kaggle_data.py
     ```

3. Run notebooks in order:
   - `notebooks/01_exploratory_analysis.ipynb`
   - `notebooks/02_clustering_methodology.ipynb`
   - `notebooks/03_classification_model.ipynb`
   - `notebooks/04_quality_prediction.ipynb`

When executed, notebooks write intermediate outputs to `data/processed/` and persist trained artifacts to `models/`.

---

## Repository structure

```
GameProofer-ML-analysis/
├── README.md
├── docs/
│   ├── 01_BUSINESS_UNDERSTANDING.md
│   ├── 02_DATA_UNDERSTANDING.md
│   ├── 03_EDA_FINDINGS_AND_ML_FEASIBILITY.md
│   ├── 04_ML_SOLUTIONS_RESEARCH.md
│   └── 05_GAMEPROOFER_ML_FEASIBILITY_ANALYSIS.md
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_clustering_methodology.ipynb
│   ├── 03_classification_model.ipynb
│   └── 04_quality_prediction.ipynb
├── data/
│   ├── raw/               # Kaggle CSV (after download)
│   └── processed/         # generated outputs (after running notebooks)
├── models/                # persisted sklearn artifacts (joblib)
├── src/
│   ├── analysis/
│   ├── common/
│   ├── data_loading/
│   └── preprocessing/
├── LICENSE
├── requirements.txt
└── .gitignore
```

---

## Documentation map

Suggested reading order (short complements to the notebooks):

- `docs/01_BUSINESS_UNDERSTANDING.md`: Business framing and updated scope after data discovery.
- `docs/02_DATA_UNDERSTANDING.md`: Kaggle catalog audit, data quality notes, cleaning steps.
- `docs/03_EDA_FINDINGS_AND_ML_FEASIBILITY.md`: Summary of exploratory analysis and feasibility decisions.
- `docs/04_ML_SOLUTIONS_RESEARCH.md`: Results-driven write-up for the five ML concepts.
- `docs/05_GAMEPROOFER_ML_FEASIBILITY_ANALYSIS.md`: What the proxy results show, and the data that throw models would need.

---

## Notebooks at a glance

- **`01_exploratory_analysis.ipynb`** – Data audit, newline fix, summary statistics, correlation analysis.
- **`02_clustering_methodology.ipynb`** – Feature scaling, elbow + silhouette search, PCA visualization, saved K-Means + scaler.
- **`03_classification_model.ipynb`** – Random Forest that recovers the cluster labels (pipeline check, not an independent test).
- **`04_quality_prediction.ipynb`** – Regression proxy predicting `SPEED`, residual diagnostics, saved regressor.

Run notebooks in order (they assume outputs from previous steps). All dependencies are listed in `requirements.txt`.

---

## Saved artifacts

The notebooks write models, scalers and feature lists to `models/` when you run them. Only `quality_feature_columns.json` and `quality_metrics.json` are committed. The files are:

- `disc_cluster_model.pkl`, `disc_cluster_scaler.pkl`, `disc_cluster_features.pkl`
- `quality_regressor.pkl`, `quality_feature_columns.json`, `quality_metrics.json`

Run the notebooks to create the `.pkl` files.

---

## If throw data becomes available

The docs describe the throw-level dataset this would need (player IDs, release metrics, quality labels, timestamps) and how the notebooks could be reused on it. That only happens if the collaboration goes ahead and such data becomes available.

---

## License

The code and text are under the MIT license, see `LICENSE`. The Kaggle dataset is not included here and has its own terms. GameProofer and Latitude 64 are names that belong to their owners, and this repository is not an official project of either.

---

*Last updated: 2026-12-25*
