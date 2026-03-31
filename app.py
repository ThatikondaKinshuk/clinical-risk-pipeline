"""
Clinical Risk Stratification Dashboard
========================================
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from data.clinical_simulator import simulate_patient_cohort, simulate_medication_records, ClinicalQueryEngine
from models.risk_stratifier import ClinicalRiskStratifier, StatisticalAnalyzer, FEATURES

st.set_page_config(page_title="Clinical Risk Pipeline", page_icon="🏥", layout="wide")
st.markdown("""
<style>
.section-header { color:#1a5276; font-size:17px; font-weight:600; border-bottom:2px solid #1a5276; padding-bottom:4px; margin:16px 0 10px; }
</style>""", unsafe_allow_html=True)

@st.cache_data
def load_data(n):
    patients = simulate_patient_cohort(n)
    meds = simulate_medication_records(patients.head(5000))
    return patients, meds

@st.cache_data
def train(n):
    patients, _ = load_data(n)
    stratifier = ClinicalRiskStratifier()
    results = stratifier.fit(patients)
    return stratifier, results

st.sidebar.markdown("## Clinical Risk Pipeline")
st.sidebar.markdown("*OHDSI-style cohort analysis & risk stratification*")
st.sidebar.divider()
n_patients = st.sidebar.select_slider("Patient Cohort Size", [5_000, 10_000, 25_000], value=10_000)
page = st.sidebar.radio("View", ["Cohort Overview","Risk Models","Hypothesis Testing","Treatment Pathways","Medication Analysis"])

with st.spinner("Loading clinical data..."):
    patients, meds = load_data(n_patients)
    stratifier, model_results = train(n_patients)
    query_engine = ClinicalQueryEngine(patients, meds)

if page == "Cohort Overview":
    st.title("🏥 Clinical Risk Stratification Pipeline")
    st.markdown(f"*{len(patients):,} patient records | OHDSI-style stroke pathway analysis*")
    st.divider()

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Patients", f"{len(patients):,}")
    c2.metric("Mortality 90d", f"{patients['mortality_90d'].mean()*100:.1f}%")
    c3.metric("Readmission 30d", f"{patients['readmission_30d'].mean()*100:.1f}%")
    c4.metric("Avg NIHSS", f"{patients['nihss_score'].mean():.1f}")
    st.divider()

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown('<p class="section-header">Stroke Type Distribution</p>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5,3))
        patients["stroke_type"].value_counts().plot.pie(
            autopct="%1.1f%%", ax=ax,
            colors=["#1a5276","#2e86c1"]
        )
        ax.set_ylabel("")
        st.pyplot(fig); plt.close()

    with col_r:
        st.markdown('<p class="section-header">Age Distribution by Stroke Type</p>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6,3))
        for st_type, color in [("ischemic","#1a5276"),("hemorrhagic","#c0392b")]:
            subset = patients[patients["stroke_type"]==st_type]["age"]
            ax.hist(subset, bins=30, alpha=0.6, color=color, label=st_type, density=True)
        ax.legend(); ax.set_xlabel("Age"); ax.spines[["top","right"]].set_visible(False)
        st.pyplot(fig); plt.close()

    st.markdown('<p class="section-header">Risk Tier Distribution</p>', unsafe_allow_html=True)
    risk_counts = patients["risk_tier"].value_counts()
    fig, ax = plt.subplots(figsize=(6,3))
    colors = {"low":"#27ae60","medium":"#e67e22","high":"#c0392b"}
    ax.bar(risk_counts.index, risk_counts.values, color=[colors.get(t,"gray") for t in risk_counts.index])
    ax.set_ylabel("N Patients"); ax.spines[["top","right"]].set_visible(False)
    st.pyplot(fig); plt.close()

elif page == "Risk Models":
    st.title("🤖 Risk Stratification Models")
    st.divider()

    st.markdown('<p class="section-header">Cross-Validation Results</p>', unsafe_allow_html=True)
    res_df = pd.DataFrame([{
        "Model": r.model_name,
        "CV AUC": f"{r.cv_auc:.4f}",
        "AUC Std": f"±{r.cv_auc_std:.4f}",
        "Optimal Threshold": f"{r.threshold_optimal:.4f}",
        "Best?": "YES" if r.model_name == stratifier.best_model_name else "",
    } for r in model_results.values()])
    st.dataframe(res_df, use_container_width=True, hide_index=True)

    eval_r = stratifier.evaluate_full(patients)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("ROC AUC",   eval_r["roc_auc"])
    c2.metric("Precision", eval_r["precision"])
    c3.metric("Recall",    eval_r["recall"])
    c4.metric("F1 Score",  eval_r["f1"])

    st.markdown('<p class="section-header">Feature Importance</p>', unsafe_allow_html=True)
    best = model_results[stratifier.best_model_name]
    fi = pd.Series(best.feature_importances).sort_values(ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(7,5))
    ax.barh(fi.index, fi.values, color="#1a5276")
    ax.set_xlabel("Importance"); ax.spines[["top","right"]].set_visible(False)
    st.pyplot(fig); plt.close()

elif page == "Hypothesis Testing":
    st.title("📊 Statistical Hypothesis Testing")
    st.markdown("*Chi-square and Mann-Whitney U tests for treatment pathway divergences*")
    st.divider()

    analyzer = StatisticalAnalyzer()
    tests = analyzer.compare_outcomes(
        patients, "stroke_type",
        ["mortality_90d","readmission_30d","length_of_stay","nihss_score","treatment_delay_hr"]
    )
    test_df = pd.DataFrame([{
        "Variable": t.variable,
        "Test": t.test_name,
        "Statistic": t.statistic,
        "p-value": t.p_value,
        "Significant (p<0.01)": "YES" if t.significant else "no",
        "Effect Size": t.effect_size,
    } for t in tests])
    st.dataframe(test_df, use_container_width=True, hide_index=True)

    st.markdown('<p class="section-header">Outcome Comparison by Stroke Type</p>', unsafe_allow_html=True)
    outcomes = ["mortality_90d","readmission_30d","full_recovery"]
    fig, axes = plt.subplots(1, 3, figsize=(12,4))
    for ax, outcome in zip(axes, outcomes):
        means = patients.groupby("stroke_type")[outcome].mean()
        ax.bar(means.index, means.values*100, color=["#1a5276","#c0392b"])
        ax.set_title(outcome.replace("_"," ").title()); ax.set_ylabel("%"); ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()

elif page == "Treatment Pathways":
    st.title("💊 Treatment Pathway Analysis")
    st.divider()
    pathway_df = query_engine.treatment_pathway_comparison()
    pathway_df = pathway_df.copy()
    pathway_df["mortality_rate"] = (pathway_df["mortality_rate"]*100).round(1)
    pathway_df["readmission_rate"] = (pathway_df["readmission_rate"]*100).round(1)
    pathway_df["recovery_rate"] = (pathway_df["recovery_rate"]*100).round(1)
    st.dataframe(pathway_df, use_container_width=True, hide_index=True)

elif page == "Medication Analysis":
    st.title("💉 Medication Adherence Analysis")
    st.divider()
    med_df = query_engine.medication_adherence_analysis()
    st.dataframe(med_df, use_container_width=True, hide_index=True)

    fig, ax = plt.subplots(figsize=(10,5))
    pivot = med_df.pivot(index="medication", columns="stroke_type", values="avg_adherence")
    pivot.plot.barh(ax=ax, color=["#1a5276","#c0392b"])
    ax.set_xlabel("Avg Adherence (%)"); ax.spines[["top","right"]].set_visible(False)
    st.pyplot(fig); plt.close()
