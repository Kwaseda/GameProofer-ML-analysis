# Business Understanding: GameProofer feasibility study

## Purpose

I made this study for a prospective collaboration with Latitude 64 around planned GameProofer machine-learning features. The question was which approaches could suit the task and what data they would need. No GameProofer throw data was available, so I ran a proxy study on the Kaggle disc catalog. This document lists who the work could matter to, the objectives and the success criteria after the proxy analysis.

---

## Who this could matter to

- **Latitude 64 and the GameProofer team**, if the collaboration goes ahead: is it technically feasible, and what data would it take?
- **Players and coaches**, who would be the end users of throw feedback.
- **Me**: practise a full CRISP-DM study with reproducible code and clear documentation.


---

## Updated business context

1. The original scope assumed access to throw-level metrics (armSpeed, spin, wobble, launch, nose, hyzer, quality ratings, timestamps).
2. Data discovery confirmed only catalog-level information is available today (disc flight numbers and dimensions). No player identifiers, targets, or timestamps exist in the source file.
3. I changed the scope to a proof of concept:
   - Cluster disc archetypes to mimic skill segmentation.
   - Train a classifier on those clusters to validate the two-stage pipeline.
   - Predict disc speed from physical dimensions as a regression proxy for quality prediction.
4. Each notebook documents the adapted scope and preserves every artifact needed to re-run the analysis on throw data, if it becomes available.

---

## Business objectives (proxy study)

1. **Demonstrate methodology** – show that clustering, classification, and regression workflows execute cleanly and produce defensible metrics on the proxy dataset.
2. **Quantify data requirements** – translate lessons from the catalog data into rough throw counts for a first version and for later use.
3. **Support a decision** – describe the results, the limits and a possible order of work, so that someone could decide whether to continue.

---

## Success criteria

| Objective | Proxy Evidence | Real-Data Requirement |
|-----------|----------------|-----------------------|
| Skill clustering | K-Means selects **K=4** with **silhouette=0.307** (`02_clustering_methodology.ipynb`) | ≥50 players × 50 throws with armSpeed/spin/wobble
| Skill classification | Not tested. A Random Forest recovers disc cluster labels made from the same features, which checks the pipeline only (`03_classification_model.ipynb`) | ≥2,500 labeled throws for training + validation |
| Quality prediction | Not tested. The stand-in task (disc SPEED from dimensions) reaches R²=0.950, MAE=0.585, RMSE=0.797 (`04_quality_prediction.ipynb`) | Quality scores 1–5 with release metrics; target MAE <0.5 |
| Communication | README with quickstart and reading order | Keep the same structure if throw data becomes available |

---

## Risks and mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| No access to throw-level data | The real tasks stay untested | Keep the proxy pipeline runnable and the data requirements written down |
| Data quality gaps (missing quality labels, inconsistent metrics) | Reduces model accuracy | Apply the validated cleaning/validation steps captured in `src/preprocessing/clean_data.py` and Notebook 01 before modeling |
| Unclear priorities | Duplicated effort | Agree first that Solution 1 and Solution 2 are the focus |

---

## If throw data becomes available

1. Agree on access and confidentiality for a throw-level dataset (minimum 2,500 labeled throws).
2. Re-run the cleaning and EDA workflow (Notebook 01) on the new measurements and note where they differ from the proxy results.
3. Retrain the clustering, classification and quality models with real features. The proxy scores above are not a baseline for this, since the task is different.
4. Report the results with updated time and resource needs.

---

*Last updated: 2026-12-25*
