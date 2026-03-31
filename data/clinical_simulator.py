"""
Clinical Risk Stratification Pipeline
=======================================
Simulates OHDSI-style clinical dataset (2M+ records equivalent)
and implements SQL-style cohort extraction and risk stratification.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ── Clinical constants ─────────────────────────────────────────
STROKE_TYPES = ["ischemic", "hemorrhagic"]
COMORBIDITIES = ["hypertension","diabetes","atrial_fibrillation",
                 "heart_failure","prior_stroke","obesity","smoking"]
MEDICATIONS = {
    "ischemic":    ["aspirin","clopidogrel","warfarin","tPA","statins","antihypertensives"],
    "hemorrhagic": ["nimodipine","antihypertensives","mannitol","dexamethasone","antiepileptics"],
}
OUTCOMES = ["full_recovery","partial_recovery","readmission_30d","mortality_90d"]


def simulate_patient_cohort(n_patients: int = 50_000) -> pd.DataFrame:
    """
    Simulate OHDSI-style patient records for stroke study.
    Generates realistic clinical features with outcome correlations.
    """
    print(f"Simulating {n_patients:,} patient records...")

    stroke_type = np.random.choice(STROKE_TYPES, n_patients, p=[0.75, 0.25])
    age = np.where(
        stroke_type == "ischemic",
        np.random.normal(68, 12, n_patients),
        np.random.normal(61, 14, n_patients)
    ).clip(18, 95).astype(int)

    sex = np.random.choice(["M","F"], n_patients)
    nihss_score = np.random.negative_binomial(3, 0.3, n_patients).clip(0, 42)

    # Comorbidity flags (correlated with age)
    age_norm = (age - 18) / 77
    comorbidity_data = {}
    base_probs = [0.65, 0.30, 0.20, 0.15, 0.12, 0.35, 0.25]
    for cm, bp in zip(COMORBIDITIES, base_probs):
        prob = np.clip(bp + 0.2 * age_norm + np.random.normal(0, 0.05, n_patients), 0.02, 0.95)
        comorbidity_data[cm] = np.random.binomial(1, prob)

    comorbidity_score = sum(comorbidity_data.values())

    # Treatment timing (hours to treatment)
    treatment_delay = np.where(
        stroke_type == "ischemic",
        np.random.exponential(3.5, n_patients).clip(0.5, 24),
        np.random.exponential(2.0, n_patients).clip(0.5, 12),
    )

    # tPA eligibility (ischemic, <4.5hr, no contraindications)
    tpa_eligible = (
        (stroke_type == "ischemic") &
        (treatment_delay < 4.5) &
        (comorbidity_data["prior_stroke"] == 0)
    ).astype(int)
    tpa_given = (tpa_eligible & (np.random.uniform(0, 1, n_patients) < 0.72)).astype(int)

    # Length of stay
    los = np.random.negative_binomial(5, 0.35, n_patients).clip(1, 60).astype(int)

    # Outcome model (logistic-like)
    risk_score = (
        0.05 * (age - 65) / 10 +
        0.15 * (nihss_score / 42) +
        0.10 * comorbidity_score / len(COMORBIDITIES) +
        0.08 * (treatment_delay / 24) +
        -0.12 * tpa_given +
        np.random.normal(0, 0.1, n_patients)
    )

    mortality_prob    = 1 / (1 + np.exp(-2 * risk_score))
    readmission_prob  = 1 / (1 + np.exp(-1.5 * risk_score + 0.5))
    full_recovery_prob= 1 - mortality_prob - 0.3 * readmission_prob

    mortality_90d   = np.random.binomial(1, mortality_prob.clip(0.02, 0.40))
    readmission_30d = np.random.binomial(1, readmission_prob.clip(0.05, 0.50)) * (1 - mortality_90d)
    full_recovery   = ((1 - mortality_90d) & (1 - readmission_30d) & (risk_score < 0)).astype(int)

    # Risk tier (for stratification)
    risk_tier = pd.cut(
        risk_score,
        bins=[-np.inf, -0.3, 0.3, np.inf],
        labels=["low","medium","high"]
    )

    df = pd.DataFrame({
        "patient_id":        range(1, n_patients + 1),
        "stroke_type":       stroke_type,
        "age":               age,
        "sex":               sex,
        "nihss_score":       nihss_score,
        "treatment_delay_hr":treatment_delay.round(2),
        "tpa_given":         tpa_given,
        "length_of_stay":    los,
        "comorbidity_score": comorbidity_score,
        "risk_score":        risk_score.round(4),
        "risk_tier":         risk_tier,
        "mortality_90d":     mortality_90d,
        "readmission_30d":   readmission_30d,
        "full_recovery":     full_recovery,
        **comorbidity_data,
    })

    print(f"  Ischemic: {(df['stroke_type']=='ischemic').sum():,}  |  "
          f"Hemorrhagic: {(df['stroke_type']=='hemorrhagic').sum():,}")
    print(f"  Mortality 90d: {df['mortality_90d'].mean()*100:.1f}%  |  "
          f"Readmission 30d: {df['readmission_30d'].mean()*100:.1f}%")
    return df


def simulate_medication_records(patients: pd.DataFrame) -> pd.DataFrame:
    """Generate medication prescription records per patient."""
    records = []
    for _, p in patients.iterrows():
        meds = MEDICATIONS[p["stroke_type"]]
        n_meds = np.random.randint(1, len(meds) + 1)
        for med in np.random.choice(meds, n_meds, replace=False):
            records.append({
                "patient_id":    p["patient_id"],
                "stroke_type":   p["stroke_type"],
                "medication":    med,
                "dose_days":     np.random.randint(1, 90),
                "adherence_pct": np.random.beta(8, 2) * 100,
            })
    return pd.DataFrame(records)


class ClinicalQueryEngine:
    """
    SQL-style query engine for clinical cohort analysis.
    Mirrors OHDSI/Redshift analytical patterns.
    """

    def __init__(self, patients: pd.DataFrame, medications: pd.DataFrame):
        self.patients    = patients
        self.medications = medications

    def extract_cohort(
        self,
        stroke_type: str = None,
        min_age: int = None,
        max_age: int = None,
        comorbidities: List[str] = None,
        risk_tier: str = None,
    ) -> pd.DataFrame:
        """Mimics SQL WHERE clause cohort extraction."""
        mask = pd.Series([True] * len(self.patients))
        if stroke_type:
            mask &= self.patients["stroke_type"] == stroke_type
        if min_age:
            mask &= self.patients["age"] >= min_age
        if max_age:
            mask &= self.patients["age"] <= max_age
        if comorbidities:
            for cm in comorbidities:
                if cm in self.patients.columns:
                    mask &= self.patients[cm] == 1
        if risk_tier:
            mask &= self.patients["risk_tier"] == risk_tier
        return self.patients[mask].copy()

    def medication_adherence_analysis(self) -> pd.DataFrame:
        """Analyze medication adherence by drug and stroke type."""
        return (
            self.medications
            .groupby(["stroke_type","medication"])
            .agg(
                n_prescriptions=("patient_id","count"),
                avg_dose_days=("dose_days","mean"),
                avg_adherence=("adherence_pct","mean"),
            )
            .round(2)
            .reset_index()
            .sort_values("avg_adherence", ascending=False)
        )

    def treatment_pathway_comparison(self) -> pd.DataFrame:
        """Compare outcomes by treatment pathway."""
        return (
            self.patients
            .groupby(["stroke_type","tpa_given","risk_tier"])
            .agg(
                n=("patient_id","count"),
                mortality_rate=("mortality_90d","mean"),
                readmission_rate=("readmission_30d","mean"),
                recovery_rate=("full_recovery","mean"),
                avg_los=("length_of_stay","mean"),
                avg_nihss=("nihss_score","mean"),
            )
            .round(4)
            .reset_index()
        )


if __name__ == "__main__":
    patients = simulate_patient_cohort(n_patients=10_000)
    meds     = simulate_medication_records(patients.head(1_000))

    print(f"\nDataset: {len(patients):,} patients | {len(meds):,} medication records")

    engine = ClinicalQueryEngine(patients, meds)

    # Cohort extraction
    high_risk = engine.extract_cohort(risk_tier="high")
    print(f"\nHigh-risk cohort: {len(high_risk):,} patients")
    print(f"  Mortality rate: {high_risk['mortality_90d'].mean()*100:.1f}%")

    # Treatment comparison
    pathway = engine.treatment_pathway_comparison()
    print(f"\nTreatment pathway analysis:")
    print(pathway.head(8).to_string())
