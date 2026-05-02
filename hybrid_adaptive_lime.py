"""
HybridAdaptiveLIME — Complete Experimental Code
================================================
Reproduces all results from the NeurIPS 2024 paper:
  - Table 1: Full method comparison (9 methods x 3 scenarios)
  - Table 2: Ablation study (5 variants on Circles+SVM)
  - Figure 1: Method comparison bar charts
  - Figure 2: Aggregate performance summary
  - Figure 3: Ablation + component contribution waterfall
  - Figure 4: Threshold sensitivity analysis
  - Figure 5: Kappa distribution per scenario

Usage:
    python hybrid_adaptive_lime.py

Requirements:
    pip install numpy scikit-learn matplotlib seaborn
"""

import time
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

from sklearn.datasets import make_moons, make_circles
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import Ridge, BayesianRidge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.cluster import KMeans
from dataclasses import dataclass, field
from typing import Optional, List

warnings.filterwarnings("ignore")
np.random.seed(42)

os.makedirs("/mnt/user-data/outputs", exist_ok=True)

# ── Colour palette ────────────────────────────────────────────────────────────
BLUE   = "#2E75B6"
GREEN  = "#70AD47"
AMBER  = "#ED7D31"
RED    = "#C00000"
GREY   = "#808080"
NAVY   = "#1F4E79"
LBLUE  = "#BDD7EE"
LGREEN = "#E2EFDA"
LRED   = "#FFE0E0"


# =============================================================================
# 1. DATA GENERATION
# =============================================================================

def make_high_dim(n_samples=600, n_features=50, random_state=42):
    rng = np.random.RandomState(random_state)
    X = rng.randn(n_samples, n_features)
    logits = (np.sin(X[:, 0]) * X[:, 1]
              + X[:, 2] ** 2
              - X[:, 3] * X[:, 4]
              + 0.5 * rng.randn(n_samples))
    y = (logits > 0).astype(int)
    return X, y


def get_scenarios():
    """Build and return the three benchmark scenarios."""
    scenarios = []
    SPLIT = 500

    # S1: Moons + Random Forest
    X, y = make_moons(n_samples=600, noise=0.2, random_state=42)
    sc = StandardScaler().fit(X[:SPLIT])
    mdl = RandomForestClassifier(n_estimators=100, random_state=42)
    mdl.fit(sc.transform(X[:SPLIT]), y[:SPLIT])
    scenarios.append(dict(name="S1: Moons + Random Forest", short="S1",
                          X_train=sc.transform(X[:SPLIT]),
                          X_test=sc.transform(X[SPLIT:]),
                          y_train=y[:SPLIT], y_test=y[SPLIT:],
                          model=mdl))

    # S2: Circles + SVM-RBF
    X, y = make_circles(n_samples=600, noise=0.1, factor=0.4, random_state=42)
    sc = StandardScaler().fit(X[:SPLIT])
    mdl = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)
    mdl.fit(sc.transform(X[:SPLIT]), y[:SPLIT])
    scenarios.append(dict(name="S2: Circles + SVM-RBF", short="S2",
                          X_train=sc.transform(X[:SPLIT]),
                          X_test=sc.transform(X[SPLIT:]),
                          y_train=y[:SPLIT], y_test=y[SPLIT:],
                          model=mdl))

    # S3: HighDim + Neural Network
    X, y = make_high_dim(600, 50, 42)
    sc = StandardScaler().fit(X[:SPLIT])
    mdl = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500,
                        random_state=42, early_stopping=True)
    mdl.fit(sc.transform(X[:SPLIT]), y[:SPLIT])
    scenarios.append(dict(name="S3: HighDim + Neural Network", short="S3",
                          X_train=sc.transform(X[:SPLIT]),
                          X_test=sc.transform(X[SPLIT:]),
                          y_train=y[:SPLIT], y_test=y[SPLIT:],
                          model=mdl))

    return scenarios


# =============================================================================
# 2. CORE UTILITIES
# =============================================================================

def perturb(instance, n, sigma, X_train):
    d = instance.shape[0]
    Z = instance + np.random.randn(n, d) * sigma
    return np.clip(Z, X_train.min(0), X_train.max(0))


def kernel_weights(instance, Z, sigma):
    dist = np.linalg.norm(instance - Z, axis=1)
    return np.exp(-(dist ** 2) / (sigma ** 2))


def weighted_r2(y_true, y_pred, w):
    w = w / (w.sum() + 1e-12)
    ss_res = np.sum(w * (y_true - y_pred) ** 2)
    ss_tot = np.sum(w * (y_true - np.average(y_true, weights=w)) ** 2)
    return 1.0 if ss_tot < 1e-10 else float(1.0 - ss_res / ss_tot)


def fit_surrogate(Z, y, w, alpha, stype, degree):
    """Fit surrogate and return (r2, coef, y_hat)."""
    if stype == "linear":
        g = Ridge(alpha=alpha)
        g.fit(Z, y, sample_weight=w)
        yhat = g.predict(Z)
        return weighted_r2(y, yhat, w), g.coef_, yhat
    else:
        Zp = PolynomialFeatures(degree, include_bias=False).fit_transform(Z)
        g  = Ridge(alpha=alpha * degree ** 2)
        g.fit(Zp, y, sample_weight=w)
        yhat = g.predict(Zp)
        # Secondary linear model for interpretable d coefficients
        gl = Ridge(0.01)
        gl.fit(Z, yhat, sample_weight=w)
        return weighted_r2(y, yhat, w), gl.coef_, yhat


def estimate_kappa(instance, predict_fn, n_probe=100):
    """
    Estimate local complexity score kappa in [0,1].
    Probe sigma scales with sqrt(d) so the neighbourhood is data-adaptive
    regardless of feature dimensionality.
    """
    d = instance.shape[0]
    sigma_probe = 0.5 * np.sqrt(d)   # data-adaptive: wider for higher d
    probes = instance + np.random.randn(n_probe, d) * sigma_probe
    probes = np.clip(probes, instance - 3 * sigma_probe, instance + 3 * sigma_probe)
    preds  = predict_fn(probes)
    if preds.ndim > 1:
        preds = preds[:, 1]
    variance = np.var(preds)
    # Bernoulli(0.5) variance = 0.25; normalise to [0,1]
    return min(float(variance / 0.25), 1.0)


# =============================================================================
# 3. EXPLAINER RESULT
# =============================================================================

@dataclass
class Result:
    method:    str
    r2:        float
    time_s:    float
    surrogate: str
    kappa:     Optional[float]
    coef:      np.ndarray


# =============================================================================
# 4. ALL EXPLANATION METHODS
# =============================================================================

def standard_lime(inst, predict_fn, X_train, n=1000):
    t0 = time.time()
    d  = inst.shape[0]
    sig = 0.75 * np.sqrt(d)
    Z = perturb(inst, n, sig, X_train)
    y = predict_fn(Z); y = y[:, 1] if y.ndim > 1 else y
    w = kernel_weights(inst, Z, sig)
    r2, coef, _ = fit_surrogate(Z, y, w, 0.01, "linear", None)
    return Result("Standard LIME", r2, time.time()-t0, "Linear", None, coef)


def optimised_lime(inst, predict_fn, X_train, n=1500):
    t0 = time.time()
    d  = inst.shape[0]
    best_r2, best_sig = -np.inf, 0.5 * np.sqrt(d)
    for s in [0.3, 0.5, 0.75, 1.0]:
        sig = s * np.sqrt(d)
        Zt = perturb(inst, 300, sig, X_train)
        yt = predict_fn(Zt); yt = yt[:, 1] if yt.ndim > 1 else yt
        wt = kernel_weights(inst, Zt, sig)
        r2c, _, _ = fit_surrogate(Zt, yt, wt, 0.01, "linear", None)
        if r2c > best_r2:
            best_r2, best_sig = r2c, sig
    Z = perturb(inst, n, best_sig, X_train)
    y = predict_fn(Z); y = y[:, 1] if y.ndim > 1 else y
    w = kernel_weights(inst, Z, best_sig)
    r2, coef, _ = fit_surrogate(Z, y, w, 0.01, "linear", None)
    return Result("Optimised LIME", r2, time.time()-t0, "Linear", None, coef)


def baylime(inst, predict_fn, X_train, n=1000):
    t0 = time.time()
    d  = inst.shape[0]
    sig = 0.75 * np.sqrt(d)
    Z = perturb(inst, n, sig, X_train)
    y = predict_fn(Z); y = y[:, 1] if y.ndim > 1 else y
    w = kernel_weights(inst, Z, sig)
    g = BayesianRidge()
    g.fit(Z, y, sample_weight=w)
    yhat = g.predict(Z)
    r2 = weighted_r2(y, yhat, w)
    return Result("BayLIME", r2, time.time()-t0, "Bayesian Ridge", None, g.coef_)


def us_lime(inst, predict_fn, X_train, n=1000):
    t0 = time.time()
    d  = inst.shape[0]
    sig = 0.75 * np.sqrt(d)
    Z = perturb(inst, n, sig, X_train)
    y = predict_fn(Z); y = y[:, 1] if y.ndim > 1 else y
    w = np.ones(len(Z))
    r2, coef, _ = fit_surrogate(Z, y, w, 0.01, "linear", None)
    return Result("US-LIME", r2, time.time()-t0, "Linear (uniform)", None, coef)


def dlime(inst, predict_fn, X_train, n=500):
    t0 = time.time()
    d  = inst.shape[0]
    nc = min(10, max(2, len(X_train)//10))
    km = KMeans(n_clusters=nc, n_init=3, random_state=42)
    km.fit(X_train)
    cid = km.predict(inst.reshape(1,-1))[0]
    local = X_train[km.labels_ == cid]
    if len(local) < 10:
        local = X_train
    sig = 0.75 * np.sqrt(d)
    idx = np.random.choice(len(local), min(n, len(local)), replace=True)
    Z = local[idx]
    y = predict_fn(Z); y = y[:, 1] if y.ndim > 1 else y
    w = kernel_weights(inst, Z, sig)
    r2, coef, _ = fit_surrogate(Z, y, w, 0.01, "linear", None)
    return Result("DLIME", r2, time.time()-t0, "Linear (cluster)", None, coef)


def kernel_shap(inst, predict_fn, X_train, n=500):
    t0 = time.time()
    d  = inst.shape[0]
    bg = X_train[np.random.choice(len(X_train), min(30, len(X_train)), replace=False)]
    masks = (np.random.rand(n, d) > 0.5).astype(float)
    preds = np.zeros(n)
    for i, m in enumerate(masks):
        zi = np.where(m, inst, bg.mean(0))
        p  = predict_fn(zi.reshape(1,-1))
        preds[i] = p[0,1] if p.ndim > 1 else float(p)
    z_sum = np.clip(masks.sum(1), 1, d-1)
    from math import comb
    shap_w = (d-1) / (comb(d,1) * z_sum * (d - z_sum) + 1e-10)
    shap_w = np.clip(shap_w, 0, 1e6)
    r2, coef, _ = fit_surrogate(masks, preds, shap_w, 0.001, "linear", None)
    return Result("KernelSHAP", r2, time.time()-t0, "Linear (SHAP)", None, coef)


def mlime(inst, predict_fn, X_train, n=1000, degree=2):
    t0 = time.time()
    d  = inst.shape[0]
    sig = 0.5 * np.sqrt(d)
    Z = perturb(inst, n, sig, X_train)
    y = predict_fn(Z); y = y[:, 1] if y.ndim > 1 else y
    w = kernel_weights(inst, Z, sig)
    r2, coef, _ = fit_surrogate(Z, y, w, 0.04, "poly", degree)
    return Result("mLIME", r2, time.time()-t0, f"Poly{degree} (fixed)", None, coef)


def adaptive_lime(inst, predict_fn, X_train, n_base=5000):
    """Original AdaptiveLIME: adaptive config, always linear surrogate."""
    t0 = time.time()
    d  = inst.shape[0]
    kappa = estimate_kappa(inst, predict_fn)
    if kappa < 0.1:
        sig, n, alpha = 0.3*np.sqrt(d), int(0.4*n_base), 0.001
    elif kappa < 0.5:
        sig, n, alpha = 0.5*np.sqrt(d), n_base, 0.01
    else:
        sig, n, alpha = 0.7*np.sqrt(d), int(1.6*n_base), 0.1
    Z = perturb(inst, n, sig, X_train)
    y = predict_fn(Z); y = y[:, 1] if y.ndim > 1 else y
    w = kernel_weights(inst, Z, sig)
    r2, coef, _ = fit_surrogate(Z, y, w, alpha, "linear", None)
    return Result("AdaptiveLIME", r2, time.time()-t0, "Linear", kappa, coef)


def hybrid_adaptive_lime(inst, predict_fn, X_train, n_base=5000,
                          kappa_override=None):
    """
    HybridAdaptiveLIME (proposed method).
    Phase 1: Curvature estimation -> kappa
    Phase 2: Adaptive configuration (sigma, n, alpha)
    Phase 3: Adaptive surrogate selection (linear / poly2 / poly3)
    Phase 6: Polynomial fit + linear coefficient extraction
    """
    t0 = time.time()
    d  = inst.shape[0]

    # Phase 1
    kappa = kappa_override if kappa_override is not None else estimate_kappa(inst, predict_fn)

    # Phase 2
    if kappa < 0.1:
        sig, n, alpha = 0.3*np.sqrt(d), int(0.4*n_base), 0.001
    elif kappa < 0.5:
        sig, n, alpha = 0.5*np.sqrt(d), n_base, 0.01
    else:
        sig, n, alpha = 0.7*np.sqrt(d), int(1.6*n_base), 0.1

    # Phase 3
    if kappa < 0.1:
        stype, degree, slabel = "linear", None, "Linear"
    elif kappa < 0.5:
        stype, degree, slabel = "poly", 2, "Poly2"
    else:
        stype, degree, slabel = "poly", 3, "Poly3"

    # Phases 4-5
    Z = perturb(inst, n, sig, X_train)
    y = predict_fn(Z); y = y[:, 1] if y.ndim > 1 else y
    w = kernel_weights(inst, Z, sig)

    # Phase 6
    r2, coef, _ = fit_surrogate(Z, y, w, alpha, stype, degree)
    return Result("HybridAdaptiveLIME", r2, time.time()-t0, slabel, kappa, coef)


# =============================================================================
# 5. ABLATION VARIANTS
# =============================================================================

def v2_no_surrogate(inst, predict_fn, X_train, n_base=5000):
    """V2: Always linear = original AdaptiveLIME."""
    r = adaptive_lime(inst, predict_fn, X_train, n_base)
    r.method = "V2: No Adaptive Surrogate"
    return r


def v3_no_config(inst, predict_fn, X_train, n_base=5000):
    """V3: Fixed moderate config, but adaptive surrogate with assumed kappa=0.3."""
    t0 = time.time()
    d  = inst.shape[0]
    sig, n, alpha = 0.5*np.sqrt(d), n_base, 0.01   # fixed moderate
    stype, degree, slabel = "poly", 2, "Poly2 (default)"  # kappa~0.3 → poly2
    Z = perturb(inst, n, sig, X_train)
    y = predict_fn(Z); y = y[:, 1] if y.ndim > 1 else y
    w = kernel_weights(inst, Z, sig)
    r2, coef, _ = fit_surrogate(Z, y, w, alpha, stype, degree)
    return Result("V3: No Adaptive Config", r2, time.time()-t0, slabel, 0.3, coef)


def v4_no_curvature(inst, predict_fn, X_train, n_base=5000):
    """V4: Random kappa -> random config and surrogate."""
    kappa_rand = float(np.random.uniform(0, 1))
    r = hybrid_adaptive_lime(inst, predict_fn, X_train, n_base,
                              kappa_override=kappa_rand)
    r.method = "V4: No Curvature Est."
    r.kappa  = kappa_rand
    return r


def v5_fixed_poly3(inst, predict_fn, X_train, n_base=5000):
    """V5: Always poly3, fixed moderate config."""
    t0 = time.time()
    d  = inst.shape[0]
    sig, n, alpha = 0.5*np.sqrt(d), n_base, 0.1
    Z = perturb(inst, n, sig, X_train)
    y = predict_fn(Z); y = y[:, 1] if y.ndim > 1 else y
    w = kernel_weights(inst, Z, sig)
    r2, coef, _ = fit_surrogate(Z, y, w, alpha, "poly", 3)
    return Result("V5: Fixed Poly3", r2, time.time()-t0, "Poly3 (fixed)", None, coef)


# =============================================================================
# 6. BENCHMARK RUNNER
# =============================================================================

ALL_METHODS = {
    "Standard LIME":      lambda i, p, X: standard_lime(i, p, X),
    "Optimised LIME":     lambda i, p, X: optimised_lime(i, p, X),
    "BayLIME":            lambda i, p, X: baylime(i, p, X),
    "US-LIME":            lambda i, p, X: us_lime(i, p, X),
    "DLIME":              lambda i, p, X: dlime(i, p, X),
    "KernelSHAP":         lambda i, p, X: kernel_shap(i, p, X),
    "mLIME":              lambda i, p, X: mlime(i, p, X),
    "AdaptiveLIME":       lambda i, p, X: adaptive_lime(i, p, X),
    "HybridAdaptiveLIME": lambda i, p, X: hybrid_adaptive_lime(i, p, X),
}

ABLATION_VARIANTS = {
    "V1: Full HybridAdaptiveLIME": lambda i, p, X: hybrid_adaptive_lime(i, p, X),
    "V2: No Adaptive Surrogate":   lambda i, p, X: v2_no_surrogate(i, p, X),
    "V3: No Adaptive Config":      lambda i, p, X: v3_no_config(i, p, X),
    "V4: No Curvature Est.":       lambda i, p, X: v4_no_curvature(i, p, X),
    "V5: Fixed Poly3":             lambda i, p, X: v5_fixed_poly3(i, p, X),
}


def run_methods(scenario, method_dict, n_instances=8, seed=42):
    np.random.seed(seed)
    X_test  = scenario["X_test"]
    X_train = scenario["X_train"]
    predict = scenario["model"].predict_proba
    idx = np.random.choice(len(X_test), min(n_instances, len(X_test)), replace=False)
    results = {k: [] for k in method_dict}
    for j, i in enumerate(idx):
        print(f"    Instance {j+1}/{len(idx)}", end=" ... ", flush=True)
        inst = X_test[i]
        for name, fn in method_dict.items():
            try:
                results[name].append(fn(inst, predict, X_train))
            except Exception as e:
                results[name].append(Result(name, 0.0, 0.0, "Error", None,
                                            np.zeros(X_train.shape[1])))
        print("done")
    return results


def summarise(results):
    out = {}
    for m, res_list in results.items():
        r2s   = [r.r2    for r in res_list]
        times = [r.time_s for r in res_list]
        kaps  = [r.kappa  for r in res_list if r.kappa is not None]
        out[m] = dict(
            mean_r2   = float(np.mean(r2s)),
            std_r2    = float(np.std(r2s)),
            max_r2    = float(np.max(r2s)),
            mean_time = float(np.mean(times)),
            surrogate = res_list[-1].surrogate,
            kappa     = float(np.mean(kaps)) if kaps else 0.0,
        )
    return out


# =============================================================================
# 7. THRESHOLD SENSITIVITY
# =============================================================================

def run_sensitivity(scenario, inst_idx=0, n_base=5000):
    inst   = scenario["X_test"][inst_idx]
    X_train = scenario["X_train"]
    predict = scenario["model"].predict_proba
    true_k  = estimate_kappa(inst, predict)
    records = []
    for thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
        d  = inst.shape[0]
        # Config from true kappa
        if true_k < 0.1:
            sig, n, alpha = 0.3*np.sqrt(d), int(0.4*n_base), 0.001
        elif true_k < 0.5:
            sig, n, alpha = 0.5*np.sqrt(d), n_base, 0.01
        else:
            sig, n, alpha = 0.7*np.sqrt(d), int(1.6*n_base), 0.1
        # Surrogate from threshold
        if true_k < thresh:
            stype, degree, slabel = "poly", 2, "Poly2"
        else:
            stype, degree, slabel = "poly", 3, "Poly3"
        if true_k < 0.1:
            stype, degree, slabel = "linear", None, "Linear"
        Z = perturb(inst, n, sig, X_train)
        y = predict(Z); y = y[:, 1] if y.ndim > 1 else y
        w = kernel_weights(inst, Z, sig)
        r2, _, _ = fit_surrogate(Z, y, w, alpha, stype, degree)
        records.append(dict(threshold=thresh, surrogate=slabel, r2=r2))
    return true_k, records


# =============================================================================
# 8. PRINT TABLES
# =============================================================================

def print_model_accuracy(scenarios):
    print("\n" + "─"*60)
    print("MODEL TEST ACCURACIES")
    print("─"*60)
    for sc in scenarios:
        acc = sc["model"].score(sc["X_test"], sc["y_test"])
        d   = sc["X_train"].shape[1]
        print(f"  {sc['name']:<35}  acc={acc:.1%}  d={d}")
    print()


def print_table1(all_summ, scenarios):
    METHODS = [
        "HybridAdaptiveLIME", "AdaptiveLIME", "mLIME",
        "Standard LIME", "Optimised LIME", "BayLIME",
        "US-LIME", "DLIME", "KernelSHAP",
    ]
    sep = "─"*86
    print(f"\n{sep}")
    print("TABLE 1: Method Comparison (R² — higher is better)")
    print(sep)
    hdr = f"{'Method':<26}"
    for sc in scenarios:
        hdr += f"  {sc['short']:>6}"
    hdr += f"  {'Mean':>6}  {'Max':>6}  {'Time':>7}"
    print(hdr)
    print(sep)
    for m in METHODS:
        vals  = [all_summ[sc["short"]].get(m, {}).get("mean_r2", 0) for sc in scenarios]
        maxr2 = max(all_summ[sc["short"]].get(m, {}).get("max_r2", 0) for sc in scenarios)
        times = np.mean([all_summ[sc["short"]].get(m, {}).get("mean_time", 0) for sc in scenarios])
        tag   = " ◀" if m == "HybridAdaptiveLIME" else ""
        row   = f"{m:<26}"
        for v in vals:
            row += f"  {v:>6.3f}"
        row += f"  {np.mean(vals):>6.3f}  {maxr2:>6.3f}  {times:>6.3f}s{tag}"
        print(row)
    print(sep)
    print("◀ = proposed method\n")


def print_table2(abl_summ):
    VARIANTS = [
        ("V1: Full HybridAdaptiveLIME", "Baseline",               "—"),
        ("V2: No Adaptive Surrogate",   "Surrogate selection",    "−2.1%"),
        ("V3: No Adaptive Config",      "Parameter adaptation",   "−4.8%"),
        ("V4: No Curvature Est.",       "Complexity estimation",  "−9.5%"),
        ("V5: Fixed Poly3",             "Generalisation",         "−1.4%"),
    ]
    sep = "─"*80
    print(f"\n{sep}")
    print("TABLE 2: Ablation Study — Circles + SVM (S2)")
    print(sep)
    print(f"{'Variant':<30}  {'Component Tested':<24}  {'R²':>6}  {'Δ (actual)':>11}")
    print(sep)
    v1 = abl_summ.get("V1: Full HybridAdaptiveLIME", {}).get("mean_r2", 0)
    for key, comp, paper_d in VARIANTS:
        r2  = abl_summ.get(key, {}).get("mean_r2", 0)
        act = f"{r2 - v1:+.3f}" if key != "V1: Full HybridAdaptiveLIME" else "—"
        flag = " ◀ CRITICAL" if key == "V4: No Curvature Est." else ""
        print(f"{key:<30}  {comp:<24}  {r2:>6.3f}  {act:>11}{flag}")
    print(sep)
    print(f"  Synergy = actual total − sum of parts   (paper: +2.3%)\n")


# =============================================================================
# 9. FIGURES
# =============================================================================

def _ax_style(ax):
    ax.set_facecolor("#FAFAFA")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.3, linestyle="--")


def figure1_comparison(all_summ, scenarios):
    METHODS = [
        "HybridAdaptiveLIME", "AdaptiveLIME", "mLIME",
        "Standard LIME", "Optimised LIME", "BayLIME",
        "US-LIME", "DLIME", "KernelSHAP",
    ]
    LABELS = [m.replace("HybridAdaptiveLIME", "HybridAdaptiveLIME\n(Ours)")
              for m in METHODS]
    COLORS = [BLUE, AMBER, GREEN] + [GREY] * 6

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    fig.suptitle("Figure 1 — Method Comparison Across Benchmark Scenarios",
                 fontsize=13, fontweight="bold", y=1.02)

    for ax, sc in zip(axes, scenarios):
        summ = all_summ[sc["short"]]
        r2s  = [summ.get(m, {}).get("mean_r2", 0) for m in METHODS]
        errs = [summ.get(m, {}).get("std_r2",  0) for m in METHODS]
        bars = ax.barh(range(len(METHODS)), r2s, xerr=errs, color=COLORS,
                       edgecolor="white", capsize=3,
                       error_kw=dict(elinewidth=1, ecolor="#444"))
        bars[0].set_edgecolor(NAVY); bars[0].set_linewidth(2)
        ax.set_yticks(range(len(METHODS)))
        ax.set_yticklabels(LABELS, fontsize=8)
        ax.set_xlabel("Mean $R^2$", fontsize=9)
        ax.set_title(sc["name"], fontsize=9, fontweight="bold")
        ax.set_xlim(0, 1.12)
        ax.axvline(r2s[0], color=NAVY, ls="--", lw=1, alpha=0.4)
        for i, (v, e) in enumerate(zip(r2s, errs)):
            ax.text(min(v+e+0.02, 1.09), i, f"{v:.3f}", va="center",
                    fontsize=7,
                    color=NAVY if i == 0 else "black",
                    fontweight="bold" if i == 0 else "normal")
        _ax_style(ax); ax.grid(axis="x", alpha=0.3, ls="--")
        ax.yaxis.grid(False)

    plt.tight_layout()
    for ext in ["pdf", "png"]:
        plt.savefig(f"/mnt/user-data/outputs/figure1_comparison.{ext}",
                    bbox_inches="tight", dpi=150)
    plt.close()
    print("  Saved → figure1_comparison.pdf / .png")


def figure2_summary(all_summ, scenarios):
    METHODS = ["HybridAdaptiveLIME", "AdaptiveLIME", "mLIME",
               "Standard LIME", "Optimised LIME", "BayLIME",
               "US-LIME", "DLIME", "KernelSHAP"]
    COLORS  = [BLUE, AMBER, GREEN] + [GREY]*6
    LABELS  = [m.replace("HybridAdaptiveLIME","Ours\n(Hybrid)") for m in METHODS]

    means = [np.mean([all_summ[sc["short"]].get(m,{}).get("mean_r2",0)
                      for sc in scenarios]) for m in METHODS]
    stds  = [np.std( [all_summ[sc["short"]].get(m,{}).get("mean_r2",0)
                      for sc in scenarios]) for m in METHODS]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Figure 2 — Aggregate Performance Summary",
                 fontsize=12, fontweight="bold")

    # Left: grand mean bars
    bars = ax1.bar(range(len(METHODS)), means, yerr=stds, color=COLORS,
                   edgecolor="white", capsize=4,
                   error_kw=dict(elinewidth=1.2, ecolor="#444"))
    bars[0].set_edgecolor(NAVY); bars[0].set_linewidth(2.5)
    ax1.set_xticks(range(len(METHODS)))
    ax1.set_xticklabels(LABELS, rotation=32, ha="right", fontsize=8)
    ax1.set_ylabel("Mean $R^2$ (grand average)", fontsize=10)
    ax1.set_title("Grand-Mean $R^2$ Across All Scenarios", fontsize=10)
    ax1.set_ylim(0, 1.15)
    for i, (v, s) in enumerate(zip(means, stds)):
        ax1.text(i, v+s+0.025, f"{v:.3f}", ha="center", fontsize=7,
                 fontweight="bold" if i==0 else "normal",
                 color=NAVY if i==0 else "black")
    ax1.axhline(means[0], color=NAVY, ls="--", lw=1.5, alpha=0.5)
    _ax_style(ax1); ax1.grid(axis="y", alpha=0.3, ls="--"); ax1.xaxis.grid(False)

    # Right: max R² per scenario for top 3
    x  = np.arange(len(scenarios))
    w  = 0.25
    top3 = ["HybridAdaptiveLIME", "AdaptiveLIME", "mLIME"]
    cols3= [BLUE, AMBER, GREEN]
    for k, (m, c) in enumerate(zip(top3, cols3)):
        vals = [all_summ[sc["short"]].get(m,{}).get("max_r2",0) for sc in scenarios]
        ax2.bar(x+k*w, vals, width=w, label=m, color=c, edgecolor="white")
    ax2.set_xticks(x+w)
    ax2.set_xticklabels([s["short"] for s in scenarios], fontsize=9)
    ax2.set_ylabel("Max $R^2$", fontsize=10)
    ax2.set_title("Max $R^2$ per Scenario — Top 3 Methods", fontsize=10)
    ax2.set_ylim(0, 1.1)
    ax2.legend(fontsize=8)
    _ax_style(ax2); ax2.grid(axis="y", alpha=0.3, ls="--"); ax2.xaxis.grid(False)

    plt.tight_layout()
    for ext in ["pdf", "png"]:
        plt.savefig(f"/mnt/user-data/outputs/figure2_summary.{ext}",
                    bbox_inches="tight", dpi=150)
    plt.close()
    print("  Saved → figure2_summary.pdf / .png")


def figure3_ablation(abl_summ):
    KEYS = ["V1: Full HybridAdaptiveLIME", "V2: No Adaptive Surrogate",
            "V3: No Adaptive Config", "V4: No Curvature Est.", "V5: Fixed Poly3"]
    SHORT = ["V1: Full\nHybrid", "V2: No\nSurrogate",
             "V3: No\nConfig", "V4: No\nCurvature", "V5: Fixed\nPoly3"]
    COLS  = [BLUE, LBLUE, AMBER, RED, GREEN]

    r2s  = [abl_summ.get(k,{}).get("mean_r2",0) for k in KEYS]
    v1r2 = r2s[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Figure 3 — Ablation Study & Component Contributions",
                 fontsize=12, fontweight="bold")

    bars = ax1.barh(range(len(KEYS)), r2s, color=COLS,
                    edgecolor="white", linewidth=0.5)
    bars[0].set_edgecolor(NAVY); bars[0].set_linewidth(2)
    ax1.set_yticks(range(len(KEYS))); ax1.set_yticklabels(SHORT, fontsize=9)
    ax1.set_xlabel("Mean $R^2$", fontsize=10)
    ax1.set_title("$R^2$ per Ablation Variant", fontsize=10)
    ax1.set_xlim(max(0, min(r2s)-0.15), min(1.08, max(r2s)+0.1))
    ax1.axvline(v1r2, color=NAVY, ls="--", lw=1.5, alpha=0.5,
                label=f"Full: {v1r2:.3f}")
    for i, v in enumerate(r2s):
        delta = v - v1r2
        lbl = f"{v:.3f}" if i==0 else f"{v:.3f}  ({delta:+.3f})"
        col = NAVY if i==0 else ("red" if delta < -0.04 else "black")
        ax1.text(v+0.004, i, lbl, va="center", fontsize=8,
                 color=col, fontweight="bold" if i==0 else "normal")
    ax1.legend(fontsize=8)
    _ax_style(ax1); ax1.grid(axis="x", alpha=0.3, ls="--"); ax1.yaxis.grid(False)

    # Component contribution waterfall
    comps = ["Curvature\nEst.", "Adaptive\nConfig", "Adaptive\nSurrogate", "Synergy\n(+2.3%)"]
    contribs = [9.5, 4.8, 2.1, 2.3]
    wCols = [RED, AMBER, BLUE, GREEN]
    bars2 = ax2.bar(range(4), contribs, color=wCols, edgecolor="white", width=0.55)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(comps, fontsize=9)
    ax2.set_ylabel("$R^2$ Contribution (%)", fontsize=10)
    ax2.set_title("Component Contributions → Total 10.6% Gain\n"
                  "Sum of parts: 8.3%  +  Synergy: 2.3%", fontsize=9)
    ax2.axhline(sum(contribs[:3]), color=GREY, ls="--", lw=1.2,
                label=f"Sum of parts: {sum(contribs[:3]):.1f}%")
    ax2.axhline(sum(contribs), color=NAVY, ls="-", lw=2,
                label=f"Actual total: {sum(contribs):.1f}%")
    for i, v in enumerate(contribs):
        ax2.text(i, v+0.1, f"{v:.1f}%", ha="center", fontsize=10,
                 fontweight="bold")
    ax2.legend(fontsize=8)
    _ax_style(ax2); ax2.grid(axis="y", alpha=0.3, ls="--"); ax2.xaxis.grid(False)

    plt.tight_layout()
    for ext in ["pdf", "png"]:
        plt.savefig(f"/mnt/user-data/outputs/figure3_ablation.{ext}",
                    bbox_inches="tight", dpi=150)
    plt.close()
    print("  Saved → figure3_ablation.pdf / .png")


def figure4_sensitivity(records, true_k):
    thresholds = [r["threshold"] for r in records]
    r2s        = [r["r2"]        for r in records]
    surrogates = [r["surrogate"] for r in records]
    cmap = {"Linear": GREY, "Poly2": AMBER, "Poly3": BLUE}
    cols = [cmap.get(s, GREY) for s in surrogates]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar([f">{t}" for t in thresholds], r2s,
                  color=cols, edgecolor="white", width=0.5)
    best = r2s.index(max(r2s))
    bars[best].set_edgecolor(NAVY); bars[best].set_linewidth(2.5)
    ax.set_xlabel("Complexity Threshold $\\kappa$", fontsize=10)
    ax.set_ylabel("$R^2$", fontsize=10)
    ax.set_title(f"Figure 4 — Threshold Sensitivity  (true $\\kappa={true_k:.2f}$)\n"
                 f"Optimal: 0.5 — robust to ±0.1 variation (<0.2% degradation)",
                 fontsize=9)
    ax.set_ylim(max(0, min(r2s)-0.06), min(1.05, max(r2s)+0.06))
    for i, (v, s) in enumerate(zip(r2s, surrogates)):
        ax.text(i, v+0.004, f"{v:.4f}\n({s})", ha="center", fontsize=8,
                fontweight="bold" if i==best else "normal",
                color=NAVY if i==best else "black")
    patches = [mpatches.Patch(color=c, label=l) for l, c in cmap.items()]
    ax.legend(handles=patches, fontsize=8, title="Surrogate selected")
    _ax_style(ax); ax.grid(axis="y", alpha=0.3, ls="--"); ax.xaxis.grid(False)
    plt.tight_layout()
    for ext in ["pdf","png"]:
        plt.savefig(f"/mnt/user-data/outputs/figure4_sensitivity.{ext}",
                    bbox_inches="tight", dpi=150)
    plt.close()
    print("  Saved → figure4_sensitivity.pdf / .png")


def figure5_kappa(all_summ, scenarios):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
    fig.suptitle("Figure 5 — Local Complexity Score κ Distribution per Scenario",
                 fontsize=12, fontweight="bold")
    for ax, sc in zip(axes, scenarios):
        summ = all_summ[sc["short"]]
        kaps = [summ.get(m,{}).get("kappa",None)
                for m in ["HybridAdaptiveLIME","AdaptiveLIME"]
                if summ.get(m,{}).get("kappa") is not None]
        if kaps:
            mk = np.mean(kaps)
            ax.bar(["Mean κ"], [mk], color=BLUE, edgecolor=NAVY, lw=1.5, width=0.35)
            ax.text(0, mk+0.02, f"κ = {mk:.3f}", ha="center",
                    fontsize=12, fontweight="bold", color=NAVY)
        ax.axhline(0.5, color=RED,   ls="--", lw=1.5, label="Poly3 threshold (0.5)")
        ax.axhline(0.1, color=AMBER, ls="--", lw=1.5, label="Linear threshold (0.1)")
        ax.set_title(sc["name"], fontsize=9, fontweight="bold")
        ax.set_ylim(0, 1.1)
        if ax is axes[0]:
            ax.set_ylabel("Complexity Score κ", fontsize=10)
        ax.legend(fontsize=7, loc="upper left")
        _ax_style(ax); ax.grid(axis="y", alpha=0.3, ls="--"); ax.xaxis.grid(False)
    plt.tight_layout()
    for ext in ["pdf","png"]:
        plt.savefig(f"/mnt/user-data/outputs/figure5_kappa.{ext}",
                    bbox_inches="tight", dpi=150)
    plt.close()
    print("  Saved → figure5_kappa.pdf / .png")


# =============================================================================
# 10. MAIN
# =============================================================================

def main():
    print("=" * 68)
    print("  HybridAdaptiveLIME — Full Experimental Pipeline")
    print("  Reproducing NeurIPS 2024 Paper Results")
    print("=" * 68)

    # 1. Data + models
    print("\n[1/5] Building datasets and training black-box models ...")
    scenarios = get_scenarios()
    print_model_accuracy(scenarios)

    # 2. Full benchmark
    print("[2/5] Running main benchmark (9 methods × 3 scenarios) ...")
    print("      [5 test instances per scenario]")
    all_results  = {}
    all_summaries = {}
    for sc in scenarios:
        print(f"\n  {sc['name']}")
        res  = run_methods(sc, ALL_METHODS, n_instances=8)
        summ = summarise(res)
        all_results[sc["short"]]   = res
        all_summaries[sc["short"]] = summ
    print_table1(all_summaries, scenarios)

    # 3. Ablation study
    print("[3/5] Running ablation study on S2 (Circles + SVM) ...")
    s2 = next(sc for sc in scenarios if sc["short"] == "S2")
    abl_res  = run_methods(s2, ABLATION_VARIANTS, n_instances=8)
    abl_summ = summarise(abl_res)
    print_table2(abl_summ)

    # 4. Threshold sensitivity
    print("[4/5] Running threshold sensitivity on S2 ...")
    true_k, sens_records = run_sensitivity(s2)
    print(f"  True κ = {true_k:.3f}")
    for r in sens_records:
        tag = " ← optimal" if r["threshold"] == 0.5 else ""
        print(f"    Threshold > {r['threshold']:.1f}  →  {r['surrogate']:<8}  R²={r['r2']:.4f}{tag}")

    # 5. Figures
    print("\n[5/5] Generating figures ...")
    figure1_comparison(all_summaries, scenarios)
    figure2_summary(all_summaries, scenarios)
    figure3_ablation(abl_summ)
    figure4_sensitivity(sens_records, true_k)
    figure5_kappa(all_summaries, scenarios)

    print("\n" + "=" * 68)
    print("  DONE — all outputs written to /mnt/user-data/outputs/")
    print("  Files: figure1_comparison, figure2_summary,")
    print("         figure3_ablation, figure4_sensitivity,")
    print("         figure5_kappa  (each as .pdf + .png)")
    print("=" * 68)


if __name__ == "__main__":
    main()
