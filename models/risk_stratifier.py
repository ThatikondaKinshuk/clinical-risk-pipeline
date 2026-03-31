"""
Clinical Risk Stratification Model
=====================================
Implements risk scoring, ML-based stratification,
statistical hypothesis testing, and outcome attribution.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, classification_report, roc_curve
from sklearn.pipeline import Pipeline
from dataclasses import dataclass
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings("ignore")


FEATURES = [
    "age","nihss_score","treatment_delay_hr","tpa_given","comorbidity_score",
    "hypertension","diabetes","atrial_fibrillation","heart_failure",
    "prior_stroke","obesity","smoking","length_of_stay",
]

STROKE_TYPE_MAP = {"ischemic": 0, "hemorrhagic": 1}


@dataclass
class RiskModelResult:
    model_name: str
    cv_auc: float
    cv_auc_std: float
    feature_importances: Dict[str, float]
    threshold_optimal: float


@dataclass
class HypothesisTestResult:
    variable: str
    group_a: str
    group_b: str
    test_name: str
    statistic: float
    p_value: float
    significant: bool
    effect_size: float
    interpretation: str


class ClinicalRiskStratifier:
    """
    Builds and evaluates risk stratification models for
    clinical outcome prediction using ensemble methods.
    """

    def __init__(self):
        self.models: Dict[str, Pipeline] = {}
        self.results: Dict[str, RiskModelResult] = {}
        self.scaler = StandardScaler()
        self.best_model_name: str = None

    def _prepare(
        self,
        df: pd.DataFrame,
        target: str = "mortality_90d",
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        feats = [f for f in FEATURES if f in df.columns]
        X = df[feats].fillna(df[feats].median()).values
        y = df[target].values
        return X, y, feats

    def fit(
        self,
        df: pd.DataFrame,
        target: str = "mortality_90d",
    ) -> Dict[str, RiskModelResult]:
        """Train and cross-validate multiple classifiers."""
        X, y, feats = self._prepare(df, target)

        model_configs = {
            "Logistic Regression": LogisticRegression(
                max_iter=500, class_weight="balanced", C=0.1, random_state=42
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=100, max_depth=6, min_samples_leaf=30,
                class_weight="balanced", random_state=42, n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.05,
                subsample=0.8, random_state=42
            ),
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        best_auc = 0

        for name, clf in model_configs.items():
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", clf),
            ])

            aucs = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
            pipe.fit(X, y)
            self.models[name] = pipe

            # Feature importances
            if hasattr(clf, "feature_importances_"):
                imp = clf.feature_importances_
            elif hasattr(clf, "coef_"):
                imp = np.abs(clf.coef_[0])
            else:
                imp = np.ones(len(feats)) / len(feats)

            # Normalize
            imp = imp / (imp.sum() + 1e-9)

            # Optimal threshold (Youden's J)
            proba = pipe.predict_proba(X)[:, 1]
            fpr, tpr, thresholds = roc_curve(y, proba)
            j = tpr - fpr
            opt_thresh = float(thresholds[np.argmax(j)])

            result = RiskModelResult(
                model_name=name,
                cv_auc=float(aucs.mean()),
                cv_auc_std=float(aucs.std()),
                feature_importances=dict(zip(feats, imp)),
                threshold_optimal=opt_thresh,
            )
            self.results[name] = result

            if aucs.mean() > best_auc:
                best_auc = aucs.mean()
                self.best_model_name = name

        return self.results

    def predict_risk(
        self,
        df: pd.DataFrame,
        target: str = "mortality_90d",
        model_name: str = None,
    ) -> np.ndarray:
        """Return risk probabilities using best model."""
        name = model_name or self.best_model_name
        X, _, _ = self._prepare(df, target)
        return self.models[name].predict_proba(X)[:, 1]

    def evaluate_full(
        self,
        df: pd.DataFrame,
        target: str = "mortality_90d",
    ) -> Dict:
        """Full evaluation on test set."""
        name = self.best_model_name
        X, y, _ = self._prepare(df, target)
        proba = self.models[name].predict_proba(X)[:, 1]
        thresh = self.results[name].threshold_optimal
        pred = (proba >= thresh).astype(int)

        report = classification_report(y, pred, output_dict=True, zero_division=0)
        auc = roc_auc_score(y, proba)

        return {
            "model": name,
            "roc_auc": round(auc, 4),
            "precision": round(report.get("1", {}).get("precision", 0), 4),
            "recall": round(report.get("1", {}).get("recall", 0), 4),
            "f1": round(report.get("1", {}).get("f1-score", 0), 4),
            "accuracy": round(report.get("accuracy", 0), 4),
            "optimal_threshold": round(thresh, 4),
        }


class StatisticalAnalyzer:
    """
    Statistical hypothesis testing for clinical pathway analysis.
    Implements chi-square, Mann-Whitney U, and effect size calculations.
    """

    def compare_outcomes(
        self,
        df: pd.DataFrame,
        groupby: str,
        outcomes: List[str],
    ) -> List[HypothesisTestResult]:
        """Compare outcomes between two groups with hypothesis tests."""
        groups = df[groupby].unique()
        if len(groups) < 2:
            return []

        g_a, g_b = groups[0], groups[1]
        da = df[df[groupby] == g_a]
        db = df[df[groupby] == g_b]

        results = []
        for outcome in outcomes:
            if outcome not in df.columns:
                continue

            a_vals = da[outcome].dropna()
            b_vals = db[outcome].dropna()

            if df[outcome].nunique() <= 2:
                # Chi-square for binary
                ct = pd.crosstab(df[groupby], df[outcome])
                chi2, p, _, _ = stats.chi2_contingency(ct)
                test_name = "Chi-square"
                stat = float(chi2)
                # Cramer's V effect size
                n = len(df)
                effect = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))
            else:
                # Mann-Whitney U for continuous
                stat, p = stats.mannwhitneyu(a_vals, b_vals, alternative="two-sided")
                test_name = "Mann-Whitney U"
                # r effect size
                z = stats.norm.ppf(p / 2)
                effect = float(abs(z) / np.sqrt(len(a_vals) + len(b_vals)))

            sig = p < 0.01
            interp = (
                f"{outcome}: {g_a}={a_vals.mean():.3f} vs {g_b}={b_vals.mean():.3f}, "
                f"{'significant' if sig else 'not significant'} (p={p:.4f})"
            )

            results.append(HypothesisTestResult(
                variable=outcome,
                group_a=str(g_a),
                group_b=str(g_b),
                test_name=test_name,
                statistic=round(float(stat), 4),
                p_value=round(float(p), 6),
                significant=sig,
                effect_size=round(effect, 4),
                interpretation=interp,
            ))

        return results


if __name__ == "__main__":
    import sys; sys.path.insert(0, ".")
    from data.clinical_simulator import simulate_patient_cohort

    print("Simulating patients...")
    df = simulate_patient_cohort(n_patients=5_000)

    print("\nTraining risk models...")
    stratifier = ClinicalRiskStratifier()
    results = stratifier.fit(df, target="mortality_90d")

    print("\n=== Model Results ===")
    for name, r in results.items():
        print(f"  {name}: AUC={r.cv_auc:.4f} ± {r.cv_auc_std:.4f}")

    print(f"\nBest model: {stratifier.best_model_name}")
    eval_r = stratifier.evaluate_full(df)
    print(f"  ROC AUC:   {eval_r['roc_auc']}")
    print(f"  Precision: {eval_r['precision']}")
    print(f"  Recall:    {eval_r['recall']}")
    print(f"  F1:        {eval_r['f1']}")

    print("\n=== Hypothesis Tests ===")
    analyzer = StatisticalAnalyzer()
    tests = analyzer.compare_outcomes(
        df, "stroke_type",
        ["mortality_90d","readmission_30d","length_of_stay","nihss_score"]
    )
    for t in tests:
        print(f"  {t.interpretation}")
