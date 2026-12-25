# GameProofer ML Feasibility Analysis

**Purpose:** Translate the proxy notebooks (01–04) into data requirements, risks and a possible plan for throw-level data. This was written for a prospective collaboration with Latitude 64. Nothing was delivered, and every target below is a target, not a result.

---

## Executive summary

1. Using the Kaggle disc catalog (specs-only), I ran the end-to-end workflow (EDA → clustering → classification → regression):
   - Clustering (Notebook 02): **K=4**, **silhouette=0.307**.
   - Classification (Notebook 03): a Random Forest recovers the cluster labels (test accuracy 0.957, 5-fold CV 0.959 ± 0.009). The labels are K-Means clusters built from the same five flight numbers that the classifier reads, so this score shows that the cluster boundaries are easy to reproduce. It is not an independent test and it says nothing about player skill.
   - Regression (Notebook 04, disc `SPEED` from dimensions): R²=0.950, MAE=0.585, RMSE=0.797. Rim width alone correlates 0.964 with SPEED over the full catalog, so a straight line on rim width would already explain about 93% of the variance.
2. These results are **methodology demos** (the proxy dataset has no throws/players). Whether this works for throws can only be tested with throw-level data (≥2,500 labeled throws) with release metrics, quality scores, player IDs, timestamps, and disc identifiers.
3. If the work continues, the order would be: data acquisition → rerun EDA/validation templates → retrain models on real features/targets.

---

## Proxy deliverables (what exists in this repo)

- `notebooks/01_exploratory_analysis.ipynb` – data cleaning + EDA, correlation analysis, hypothesis tests.
- `notebooks/02_clustering_methodology.ipynb` – K-Means clustering demo + PCA visualization; clustering artifacts saved to `models/`.
- `notebooks/03_classification_model.ipynb` – supervised classifier demo on cluster labels; classifier artifacts saved to `models/`.
- `notebooks/04_quality_prediction.ipynb` – regression workflow demo (proxy target: disc `SPEED`); regression artifacts saved to `models/`.

All intermediate CSVs/plots are written to `data/processed/` for review.

---

## Required datasets

| Scope | Players | Throws per player | Key fields | Use cases |
|-------|---------|-------------------|------------|-----------|
| **MVP (Phase 1–2)** | 50 | 50–100 | player_id, shotType, armSpeed, spin, wobble, launch, nose, hyzer, quality (1–5), timestamps | Retrain Notebooks 02–04, validate proxy metrics, build initial recommender. |
| **Production (Phase 3+)** | 300+ | 200+ | Above + weather, course, session metadata | Hybrid recommender, anomaly detection, trend analysis, consistency scoring. |

Minimum data quality expectations: numeric ranges validated at ingest, no missing values in release metrics or quality labels, consistent player/disc identifiers, synchronized timestamps per session.

| Feature | Type | Description | ML Value |
|---------|------|-------------|----------|
| `id` | Integer | Unique throw identifier | High - tracking |
| `shotType` | String | Disc model (e.g., Ballista, Explorer) | High - disc recommendation |
| `armSpeed` | Float | Throwing arm velocity | Critical - skill classification |
| `flightSpeed` | Float | Disc velocity in flight | High - quality prediction |
| `spin` | Float | Rotational velocity (RPM) | Critical - quality/stability |
| `flightTime` | Float | Time disc is airborne (seconds) | Medium - performance metric |
| `rollTime` | Float | Time disc rolls after landing | Low - secondary metric |
| `flight_distance` | Float | Airborne distance | High - primary outcome |
| `distance` | Float | Total throw distance | Critical - primary outcome |
| `launch` | Float | Launch angle (degrees) | Critical - technique analysis |
| `nose` | Float | Nose angle (degrees) | Critical - technique analysis |
| `hyzer` | Float | Disc tilt angle (degrees) | Critical - technique analysis |
| `wobble` | Float | Flight instability metric | Critical - quality indicator |
| `topG` | Float | Peak G-force | Medium - power metric |
| `quality` | Integer | Subjective rating (1-5) | Critical - target variable |

**Critical insight:** The proxy dataset is specs-only. The throw-level schema above is my proposal for the minimum needed to test the ideas on throws.

---

## 2. EDA Learnings Applied to GameProofer Data

### What the EDA Taught Us

#### A. Data Cleaning is Critical
**Kaggle Issue:** Embedded newline characters in MOLD column (`'Armadillo\n'`)

**GameProofer Application:**
- Expect similar string cleaning needs in `shotType` column
- Validate numeric ranges (e.g., launch angles -90° to 90°)
- Check for sensor errors (impossible spin values, negative distances)
- Handle missing values (sensor failures, incomplete throws)

**Recommendation:** Implement robust data validation pipeline before any ML work.

#### B. Distribution Analysis Reveals Patterns
**Kaggle Finding:** Disc types showed distinct flight characteristic distributions

- Analyze `quality` distribution - check for class imbalance
- Examine `armSpeed` distribution - identify skill level clusters
- Study `wobble` distribution - define "good" vs "bad" throw thresholds
- Investigate correlations: `spin` vs `quality`, `wobble` vs `distance`

**Status:** the steps run on the disc catalog. They have not been tried on throw data.

- H3: Turn varies by disc type (CONFIRMED)

**GameProofer Hypotheses to Test:**
- H1: Higher spin correlates with better quality
- H2: Lower wobble correlates with longer distance
- H3: Optimal launch angle exists for maximum distance
- H4: armSpeed alone doesn't predict quality (technique matters)
- H5: Different discs require different throwing techniques

**Recommendation:** Statistical validation before building models.

#### D. Feature Engineering Opportunities
**Kaggle Limitation:** Only had static disc specs

**GameProofer Advantage:** Can create physics-informed features
- **Efficiency Ratios:**
  - `distance_per_armSpeed` = distance / armSpeed (technique efficiency)
  - `spin_per_armSpeed` = spin / armSpeed (spin efficiency)
  - `stability_score` = spin / (wobble + 1) (flight stability)
  
- **Technique Indicators:**
  - `lift_indicator` = spin × launch (aerodynamic lift potential)
  - `angle_consistency` = std(launch, nose, hyzer) across throws
  - `power_index` = armSpeed × topG (raw power)

- **Performance Metrics:**
  - `flight_efficiency` = flight_distance / distance (carry vs roll)
  - `quality_per_power` = quality / armSpeed (technique over power)

**Recommendation:** Feature engineering is where we add the most value.

---

## 3. ML Solutions Feasibility Assessment

### Solution 1: Player Skill Classification (untested, needs throw data)

**Original Design:** Cluster players by throw statistics → train classifier

**With GameProofer Data:**
- **Input Features:** armSpeed, spin, wobble, launch, nose, hyzer, distance, quality
- **Clustering Approach:** K-Means on efficiency ratios (not raw power)
- **Expected Clusters:**
  - **Beginners:** Low armSpeed, high wobble, inconsistent angles
  - **Intermediate:** Moderate armSpeed, moderate wobble, improving consistency
  - **Advanced:** High armSpeed, low wobble, consistent technique
  - **Elite:** High efficiency ratios, optimal angles, consistent quality

**From the proxy study:** the clustering code runs on disc types. It says nothing about players.

**Data Requirements:**
- Minimum 50 throws per player for reliable aggregation
- Multiple players across skill levels
- Player identifiers to group throws

**Deliverable:** Classification model that assigns new players to skill groups

**Possible use:**
- Personalized coaching recommendations
- Progress tracking over time
- Benchmark against skill peers

---

### Solution 2: Throw Quality Prediction (untested, needs throw data)

**Original Design:** Predict quality from release metrics (real-time feedback)

**With GameProofer Data:**
- **Target Variable:** `quality` (1-5 rating), part of the planned schema
- **Input Features:** armSpeed, spin, launch, nose, hyzer, wobble (available at release)
- **Model:** Random Forest Regressor or XGBoost
- **Physics-Informed Features:**
  - `lift_indicator` = spin × launch
  - `stability` = spin / (wobble + 1)
  - `technique_score` = weighted combination of angles

**From the proxy study:** the regression workflow runs on a stand-in target (disc `SPEED`).

**Real-Time Inference:**
- Sensor captures release metrics
- Model predicts quality in <10ms
- Immediate feedback to player: "Good release!" or "Adjust nose angle down"

**Evaluation Metrics:**
- R² > 0.7 (explains 70% of quality variance)
- MAE < 0.5 (average error less than half a quality point)
- RMSE < 0.7

**Possible use:**
- Instant coaching feedback
- No need to wait for disc to land
- Accelerated learning

---

### Solution 3: Disc Recommendation System (untested, needs throw data)

**Original Design:** Hybrid recommender (collaborative + content-based)

**With GameProofer Data - TWO APPROACHES:**

#### Approach A: Content-Based (Disc Similarity)
- Use `shotType` to group throws by disc model
- Calculate average performance per disc
- Recommend similar discs based on flight characteristics
- **From the proxy study:** the catalog has the specs this needs. No recommender was built.

#### Approach B: Collaborative Filtering (Player-Disc Performance)
- Build player-disc performance matrix
- "Players like you performed well with these discs"
- Matrix factorization (SVD) or ALS
- Only possible with throw-level data

**Hybrid System:**
1. Classify player skill level
2. Filter to appropriate disc speed range
3. Collaborative: "Advanced players like you excel with Ballista"
4. Content-based: "Similar to your current disc but more stable"

**Data Requirements:**
- Multiple players throwing multiple disc types
- Performance outcomes (distance, quality) per player-disc pair

**Possible use:**
- Personalized disc recommendations
- Reduce player frustration (right disc for skill level)
- Data-driven product development

---

### Solution 4: Anomaly Detection (untested, needs throw data)

**Original Design:** Detect unusual throws (injury, fatigue, sensor errors)

**With GameProofer Data:**
- **Per-Player Baseline:** Model normal throw patterns for each player
- **Anomaly Indicators:**
  - Sudden drop in armSpeed (fatigue)
  - Unusual wobble spike (injury or technique breakdown)
  - Impossible sensor readings (equipment malfunction)
  - Quality drop despite good release metrics (mental game)

**Algorithm:** Isolation Forest or One-Class SVM

**From the proxy study:** nothing was tested here.

**Use Cases:**
1. **Injury Prevention:** "Your armSpeed dropped 15% - take a break"
2. **Equipment QA:** "Sensor readings inconsistent - check calibration"
3. **Performance Monitoring:** "Wobble increasing over session - fatigue detected"

**Possible use:**
- Player health and safety
- Equipment reliability
- Training optimization

---

### Solution 5: Performance Trend Analysis (untested, needs data over time)

**Original Design:** Time series analysis of player improvement

**With GameProofer Data:**
- **Requirement:** Timestamp for each throw
- **Analysis:**
  - Track quality improvement over weeks/months
  - Identify training plateaus
  - Predict future performance
  - Seasonal patterns (weather effects)

**Algorithms:** Prophet, ARIMA, LSTM

**Data Requirements:**
- Longitudinal data (multiple sessions per player)
- Timestamps for temporal ordering
- Minimum 3 months of data for trend detection

**Possible use:**
- Quantify coaching effectiveness
- Personalized training plans
- Motivation through progress visualization

---

## 4. Other ideas

### Opportunity 6: Optimal Technique Discovery

**Concept:** Use throw data to find good throwing techniques for each disc type

**Approach:**
1. Filter to high-quality throws (quality ≥ 4)
2. Analyze launch, nose, hyzer angle distributions
3. Identify "sweet spot" ranges per disc type
4. Compare to low-quality throws to find critical differences

**Example output (made up, to show the format):**
- "For Ballista (high-speed driver): optimal launch = 12-15°, nose = -2 to 0°, hyzer = 5-10°"
- "For Explorer (fairway driver): optimal launch = 10-13°, nose = 0 to 2°, hyzer = 3-7°"

**Possible use:**
- Evidence-based coaching guidelines
- Disc-specific technique recommendations
- Training program development

**From the proxy study:** disc types differ in their rated specs.

---

### Opportunity 7: Throw Consistency Scoring

**Concept:** Quantify player consistency (separate from skill level)

**Metrics:**
- **Angle Consistency:** Standard deviation of launch, nose, hyzer across throws
- **Power Consistency:** Coefficient of variation in armSpeed
- **Outcome Consistency:** Variance in distance and quality

**ML Application:**
- Predict tournament performance from consistency scores
- Identify players ready to move up skill levels
- Personalized practice focus: "Work on angle consistency"

**Possible use:**
- Tournament readiness assessment
- Targeted training recommendations
- Mental game insights

---

### Opportunity 8: Disc Design Optimization

**Concept:** Use throw data to inform disc design decisions

**Analysis:**
1. Identify underperforming disc models (low quality despite good technique)
2. Compare throw characteristics across disc types
3. Find gaps in product line (missing optimal combinations)
4. A/B test prototype discs with real players

**Example insights (made up):**
- "Players struggle with Ballista wobble - redesign rim for stability"
- "Gap exists: need mid-speed disc with high glide and low fade"
- "Explorer performs well across all skill levels - expand this line"

**Possible use:**
- Data-driven R&D
- Competitive advantage
- Reduced product development risk

**From the proxy study:** disc dimensions correlate with rated speed.

---

## 5. Data that throw models would need

### Minimum Viable Dataset (MVP)
For a proof of concept:

| Requirement | Specification | Purpose |
|-------------|---------------|---------|
| **Players** | 30-50 players | Statistical significance |
| **Skill Levels** | 10 beginners, 20 intermediate, 10 advanced, 10 elite | Balanced representation |
| **Throws per Player** | 50-100 throws | Reliable aggregation |
| **Disc Types** | 5-10 different models | Recommendation system |
| **Sessions** | 3-5 sessions per player | Temporal analysis |
| **Time Period** | 2-3 months | Trend detection |
| **Quality Labels** | All throws rated 1-5 | Supervised learning |

**Total Dataset Size:** ~2,500 - 5,000 throws

### Ideal Dataset (Full Deployment)
For a system in daily use:

| Requirement | Specification | Purpose |
|-------------|---------------|---------|
| **Players** | 500-1,000 players | Robust models |
| **Throws per Player** | 200-500 throws | Deep profiling |
| **Disc Types** | All models in the range | Complete recommendation |
| **Time Period** | 6-12 months | Seasonal patterns |
| **Additional Data** | Player demographics, tournament results | Enhanced insights |

**Total Dataset Size:** 100,000 - 500,000 throws

### Data Quality Requirements
Based on our EDA learnings:

1. **Completeness:** No missing values in critical features (armSpeed, spin, quality)
2. **Validity:** All numeric values within physically possible ranges
3. **Consistency:** Same player ID across sessions
4. **Accuracy:** Quality ratings from trained evaluators (inter-rater reliability)
5. **Metadata:** Timestamps, weather conditions, disc condition

---

## 6. Enhanced ML Opportunities with Additional Data

### With video data

**New Capability:** Computer vision analysis of throwing technique 

**Possible Analyses:**
1. **Stance Detection:**
   - Foot positioning
   - Weight distribution
   - Body alignment

2. **Motion Tracking:**
   - Arm path analysis
   - Hip rotation timing
   - Follow-through consistency

3. **Technique Classification:**
   - Backhand vs forehand
   - X-step vs standstill
   - Power grip vs fan grip

**ML Approach:**
- Pose estimation (OpenPose, MediaPipe)
- Action recognition (3D CNN, LSTM)
- Correlate visual features with sensor data

**Possible use:**
- Visual coaching feedback
- Technique comparison (beginner vs elite)
- Automated form analysis

**Feasibility:** HIGH if video data available

---

### With tournament data

**New Capability:** Performance prediction and player profiling

**Possible Analyses:**
1. **Tournament Performance Prediction:**
   - Predict scores from practice throw data
   - Identify pressure performance patterns
   - Optimal disc selection per course

2. **Player Profiling:**
   - Strengths/weaknesses analysis
   - Course type preferences
   - Weather adaptability

3. **Strategic Insights:**
   - When to use which disc
   - Risk vs reward decision-making
   - Mental game indicators

**Possible use:**
- Preparation before a tournament
- Choosing discs for a course

**Feasibility:** MEDIUM (depends on data availability)

---

## 7. A possible roadmap

None of this has started. It depends on the collaboration going ahead and on throw data. The months are rough estimates.

### Phase 1: Foundation (Months 1-2)
**Goal:** Check on throw data what the proxy study could not

**Tasks:**
1. Get access to throw data
2. Replicate EDA pipeline on throw-level data
3. Data quality assessment and cleaning
4. Hypothesis testing (5 hypotheses identified)
5. Feature engineering framework

**Deliverables:**
- Cleaned dataset
- EDA report with visualizations
- Feature engineering pipeline
- Statistical validation results

**Success Criteria:**
- Data quality > 95% complete
- Hypotheses tested with p-values
- 10-15 engineered features created

---

### Phase 2: MVP Models (Months 3-4)
**Goal:** Build proof-of-concept for top 2 solutions

**Priority 1: Throw Quality Prediction**
- Train Random Forest model
- Achieve R² > 0.7
- Real-time inference demo

**Priority 2: Player Skill Classification**
- K-Means clustering
- Random Forest classifier
- Skill level assignment tool

**Deliverables:**
- Two working ML models
- Model evaluation reports
- Demo application

**Success Criteria:**
- Quality prediction: R² > 0.7, MAE < 0.5
- Skill classification: Accuracy > 80%

---

### Phase 3: Advanced Solutions (Months 5-6)
**Goal:** Expand to remaining solutions

**Tasks:**
1. Disc recommendation system (hybrid)
2. Anomaly detection (per-player baselines)
3. Optimal technique discovery
4. Throw consistency scoring

**Deliverables:**
- Four additional ML models
- Integrated dashboard
- API for real-time predictions

**Success Criteria:**
- All models deployed
- End-to-end system functional
- User acceptance testing passed

---

### Phase 4: Deployment & Monitoring (Month 7+)
**Goal:** Production deployment and continuous improvement

**Tasks:**
1. Model deployment to cloud
2. Real-time inference pipeline
3. Monitoring and alerting
4. Model retraining pipeline
5. User feedback collection

**Deliverables:**
- Production ML system
- Monitoring dashboard
- Documentation
- Training materials

**Success Criteria:**
- System uptime > 99%
- Inference latency < 100ms
- User satisfaction > 4/5

---

## 8. Risk Assessment & Mitigation

### Technical Risks

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| Data quality issues | High | High | Robust validation pipeline, data cleaning protocols |
| Model overfitting | Medium | Medium | Cross-validation, regularization, hold-out test set |
| Real-time latency | Medium | High | Model optimization, edge deployment, caching |
| Sensor calibration drift | Medium | Medium | Regular recalibration, anomaly detection |

### Business Risks

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| Insufficient data volume | Medium | High | Start with MVP dataset, expand iteratively |
| Data confidentiality concerns | Low | High | NDA, secure data handling, anonymization |
| User adoption resistance | Medium | Medium | User testing, gradual rollout, training |
| ROI uncertainty | Medium | Medium | Phased approach, early wins, metrics tracking |

---

## 9. What it could be useful for

None of this was measured, so there are no numbers here.

- Players: faster feedback on a throw, and a way to follow their own progress.
- Coaches: a common way to describe technique and consistency.
- Disc makers: throw data as one more input when recommending or designing discs.

---

## 10. Conclusion

1. The workflow (cleaning, EDA, clustering, classification, regression) runs end to end on a public disc catalog.
2. The five ideas are plausible but untested. The catalog has no throws, players or quality ratings, so it cannot show that any of them works.
3. The useful result is the data specification: which fields to record for each throw, and at least 2,500 labeled throws for a first version.

### If the work continues

1. Agree on data access, confidentiality and what counts as success.
2. Start with Phase 1 on a small dataset and test the five hypotheses in section 2.
3. Go on to throw quality and player skill only if the data holds up.

---

## Appendix A: Comparison - Kaggle Data vs GameProofer Data

| Aspect | Kaggle Disc Catalog | GameProofer Throw Data (planned) |
|--------|---------------------|------------------------|
| **Granularity** | Disc model level | Individual throw level |
| **Rows** | 1,175 disc models | Potentially 100,000+ throws |
| **Target Variable** | None | Quality rating (1-5) |
| **Player Data** | No | Yes (player IDs) |
| **Performance Metrics** | No | Yes (distance, quality) |
| **Technique Data** | No | Yes (angles, spin, wobble) |
| **Temporal Data** | No | Yes (timestamps) |
| **What can be tested** | The workflow, content-based similarity | The five ideas above |

**Conclusion:** the ideas in this document can only be tested with throw data.

---

## Appendix B: Feature Engineering Catalog

### Efficiency Ratios
```python
# Technique efficiency (distance per unit of power)
distance_per_armSpeed = distance / armSpeed

# Spin efficiency (RPM per unit of arm speed)
spin_per_armSpeed = spin / armSpeed

# Flight stability (high spin, low wobble = stable)
stability_score = spin / (wobble + 1)

# Power efficiency (quality per unit of power)
quality_per_armSpeed = quality / armSpeed
```

### Physics-Informed Features
```python
# Aerodynamic lift potential
lift_indicator = spin * launch

# Total angle deviation (technique consistency)
angle_deviation = abs(launch) + abs(nose) + abs(hyzer)

# Power index (raw throwing power)
power_index = armSpeed * topG

# Flight efficiency (carry vs roll)
flight_efficiency = flight_distance / distance
```

### Aggregated Player Features
```python
# Per-player statistics (requires grouping)
player_avg_quality = df.groupby('player_id')['quality'].mean()
player_consistency = df.groupby('player_id')['armSpeed'].std()
player_best_distance = df.groupby('player_id')['distance'].max()
```

---

## Appendix C: Statistical Tests to Run

### Hypothesis Testing Plan

```python
# H1: Higher spin correlates with better quality
from scipy.stats import pearsonr
r, p = pearsonr(df['spin'], df['quality'])
print(f"Spin-Quality correlation: r={r:.3f}, p={p:.4f}")

# H2: Lower wobble correlates with longer distance
r, p = pearsonr(df['wobble'], df['distance'])
print(f"Wobble-Distance correlation: r={r:.3f}, p={p:.4f}")

# H3: Optimal launch angle exists
# Group by launch angle bins, find max average distance
launch_bins = pd.cut(df['launch'], bins=10)
avg_distance_by_launch = df.groupby(launch_bins)['distance'].mean()
optimal_launch = avg_distance_by_launch.idxmax()

# H4: armSpeed alone doesn't predict quality
# Compare R² of simple vs complex model
from sklearn.linear_model import LinearRegression
simple_model = LinearRegression().fit(df[['armSpeed']], df['quality'])
complex_model = LinearRegression().fit(
    df[['armSpeed', 'spin', 'wobble', 'launch', 'nose', 'hyzer']], 
    df['quality']
)
print(f"Simple R²: {simple_model.score():.3f}")
print(f"Complex R²: {complex_model.score():.3f}")

# H5: Different discs require different techniques
# ANOVA: test if optimal launch varies by disc type
from scipy.stats import f_oneway
disc_types = df['shotType'].unique()
groups = [df[df['shotType'] == dt]['launch'] for dt in disc_types]
f_stat, p = f_oneway(*groups)
print(f"Launch angle varies by disc: F={f_stat:.3f}, p={p:.4f}")
```

---

*Last updated: 2026-12-25*

</details>

*Last updated: 2026-12-25*
