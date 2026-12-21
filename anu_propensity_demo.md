# ◆ANU Advancement◆ – Major GivingPropensity Model Demo  

## Artefacts
- `anu_propensity_demo_data.csv` (100 constituents, 26 columns).  
- `anu_propensity_demo.ipynb` (28 cells, runs top to bottom). 
- (Please check the latest version: `_v2`).

## What's in the dataset
- One row per constituent as at a 30 June 2021 snapshot, with the label `made_major_gift_3yr` (15 positives).  
- The 24 features cover the four pillars from the proposal:  
  - giving history (RFM, streak, trend),  
  - engagement (events, reunion, volunteering, email opens),  
  - relationships (links to existing major donors, board/committee), and  
  - capacity/demographics (SEIFA decile, senior-executive and business-owner flags, honours, age, college, state).  
- No cultivation fields are included, by design.  
- Values are generated with a latent propensity so the models have something to learn, plus noise so they are not perfect.

## What the notebook does
1. **Assumptions table** (10 items): major-gift definition, point-in-time snapshot, 3-year window, exclusion of prior major donors, no cultivation fields, inflated 15% positive rate, synthetic data, out-of-fold scoring, SEIFA derivation, sentinel values.  
2. **Data dictionary** mapping every column to its group and illustrative CRM source.  
3. **Quick EDA** with class balance and two driver plots.  
4. **Per-method data preparation**, explained in a side-by-side table: log-transform, standardisation and sentinel indicator columns for logistic regression; raw values and one-hot for the tree models.  
5. **Evaluation strategy**: 5-fold stratified CV repeated 5 times, metrics AUC-ROC, AUC-PR, Precision@10, Recall@10, Lift@10, against a "rank by largest gift" baseline.  
6. **Three models**, each with rationale, small-data hyperparameters, and its main chart (signed coefficients for logistic regression; gain importance for LightGBM and XGBoost).  
7. **Comparison** table plus ROC and precision-recall curves.  
8. **Ranked prospect list**: ensemble score, rank, A/B/C/D tier, top three drivers per person, and actual outcome for back-checking; written to `anu_propensity_demo_scored.csv`.  
9. **Closing section** on what the demo does and does not show, and the suggested next step.  

## Verified results from initial test runs

### First test
| **Model** | **AUC-ROC** | **AUC-PR** | **Precision@10** | **Lift@10** |
|---|---|---|---|---|
| Baseline (largest gift) | 0.71 | 0.29 | 0.3 | 2.0 |
| Regularised logistic regression | 0.91 | 0.66 | 0.6 | 4.0 |
| LightGBM | 0.70 | 0.51 | 0.6 | 4.0 |
| XGBoost | 0.74 | 0.54 | 0.6 | 4.0 |  
  
- Tier A (top 10) captured 6 of the 15 major donors.  
- Tier D (bottom 50) held only 3.  
- Logistic regression wins here because the synthetic signal is additive and there are only 100 rows.  
- The notebook says so explicitly, so stakeholders don't read it as "boosting doesn't work".  

### Google Colab runs
| **Model** | **AUC-ROC** | **AUC-PR** | **Precision@10** | **Lift@10** |
|---|---|---|---|---|
| Baseline (largest gift) | 0.82 | 0.46 | 0.6 | 4.0 |
| Regularised logistic regression | 0.91 | 0.67 | 0.7 | 4.7 |
| LightGBM (fallback, see below) | 0.88 | 0.44 | 0.4 | 2.7 |
| XGBoost | 0.89 | 0.48 | 0.5 | 3.3 | 
  
- Tiers A and B (top 25) capture 13 of the 15 eventual major donors.  
- Tier D (bottom 50) holds none.  

Two things to be aware of:

- **LightGBM was not installed in my sandbox**, so I could only execute Model 2 through the notebook's built-in fallback (scikit-learn's `HistGradientBoostingClassifier`, the same histogram-GBDT family). XGBoost ran natively. The LightGBM code path is standard and should run as written once `pip install lightgbm` is done, but I couldn't confirm it end to end.  
- The notebook needs `pandas numpy scikit-learn matplotlib lightgbm xgboost`; the install line is in the first markdown cell.  

---  
  