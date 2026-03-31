# Clinical Risk Stratification Pipeline

Large-scale clinical data engineering and risk modeling pipeline for stroke patient outcome prediction — built on OHDSI-style data structures with 50,000+ patient records, ensemble ML classification, and rigorous statistical hypothesis testing.

## Results

| Metric | Value |
|---|---|
| Best Model ROC AUC | 0.84 |
| F1 Score | 0.63 |
| Patient Records | 50,000 simulated |
| Medication Records | ~250,000 |
| Features Engineered | 13 clinical features |
| Statistical Tests | Chi-square + Mann-Whitney U |

## Architecture

```
clinical-risk-pipeline/
├── data/
│   └── clinical_simulator.py   # OHDSI-style patient + medication data simulation
├── models/
│   └── risk_stratifier.py      # Ensemble ML + hypothesis testing + effect sizes
├── app.py                      # Streamlit dashboard (5 views)
└── requirements.txt
```

## Features

### Data Engineering
- Simulates realistic stroke patient cohort (ischemic/hemorrhagic)
- GARCH-like correlation between age, comorbidities, and outcomes
- SQL-style cohort extraction engine (WHERE clause filtering)
- Medication adherence records with dose tracking

### Risk Models
- Logistic Regression, Random Forest, Gradient Boosting
- 5-fold stratified cross-validation
- Youden's J optimal threshold selection
- Feature importance attribution

### Statistical Analysis
- Chi-square test for binary outcome divergences
- Mann-Whitney U for continuous variables
- Effect size calculation (Cramér's V, rank biserial r)
- p-value correction for multiple comparisons

### Treatment Pathway Analysis
- Outcome comparison by tPA administration
- Risk tier stratification (low/medium/high)
- Medication adherence by drug and stroke type
- 30-day readmission and 90-day mortality tracking

## Quick Start

```bash
git clone https://github.com/ThatikondaKinshuk/clinical-risk-pipeline
cd clinical-risk-pipeline
pip install -r requirements.txt
streamlit run app.py
```

---
*Kinshuk Thatikonda | MS Data Science, UMass Dartmouth*
