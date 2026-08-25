#!/usr/bin/env python3
"""
=============================================================================
Applicability Domain (AD) Analysis & CQR — Original Baseline Model
=============================================================================

This script performs Applicability Domain (AD) analysis and Conformalized 
Quantile Regression (CQR) prediction intervals using the baseline model workflow 
(feature selection performed on the full dataset before splitting).

Methodology Notes:
  - Feature selection is performed on the FULL dataset to reproduce the 
    baseline model configuration as published.
  - Feature counts:
      - MACCS fingerprints: |r| > 0.0 on full data → 153 features
      - Descriptors: |r| > 0.1 on full data → 101 features

Model Hyperparameters:
  - Bandgap: lr=0.3, max_depth=6, n_estimators=50
  - Epsilon: lr=0.1, max_depth=5, n_estimators=50

AD Methods:
  - Epsilon (descriptors): Leverage (Williams Plot) + 5-NN Euclidean distance
  - Bandgap (MACCS): Tanimoto similarity + Leverage
  - Both: Conformalized Quantile Regression (CQR) with 90% prediction intervals

Requirements:
  pip install pandas numpy scikit-learn rdkit xgboost matplotlib openpyxl
=============================================================================
"""

import pandas as pd
import numpy as np
import json
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import MACCSkeys, Descriptors
from rdkit.ML.Descriptors import MoleculeDescriptors
from rdkit.DataStructs import TanimotoSimilarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# =============================================================================
# Configuration — Baseline Model Parameters
# =============================================================================
RANDOM_STATE_SPLIT = 2
RANDOM_STATE_MODEL = 42
TEST_SIZE = 0.2

# Feature selection thresholds (applied on FULL data)
MACCS_PEARSON_THRESHOLD = 0.0    # |r| > 0 for MACCS bits
DESC_PEARSON_THRESHOLD = 0.1     # |r| > 0.1 for molecular descriptors

# Model hyperparameters
BANDGAP_PARAMS = dict(n_estimators=50, max_depth=6, learning_rate=0.3,
                      random_state=RANDOM_STATE_MODEL)
EPSILON_PARAMS = dict(n_estimators=50, max_depth=5, learning_rate=0.1,
                      random_state=RANDOM_STATE_MODEL)

# CQR parameters
CQR_QUANTILES = [0.05, 0.5, 0.95]
CQR_ALPHA = 0.1
CQR_CALIBRATION_FRACTION = 0.1

# Input data files
BANDGAP_DATA_FILE = 'bandgap_raw_data.csv'
EPSILON_DATA_FILE = 'epsilon_raw_data.xlsx'

# Reference Candidates for Validation
REFERENCE_CANDIDATES = [
    {"label": "P-1",  "SMILES": "*NNC(=O)c1cc(Br)c(OC(*)=O)cc1Br"},
    {"label": "P-4",  "SMILES": "*CCCCCCCCCC(F)(F)C(*)(F)F"},
    {"label": "P-5",  "SMILES": "*OC(*)CCCCCCCCCCCCCC(F)(F)F"},
    {"label": "P-9",  "SMILES": "*NC(=O)c1ccc(C(=O)NNC(*)=O)c(Cl)c1Cl"},
    {"label": "P-10", "SMILES": "*OC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(*)(F)F"},
    {"label": "P-11", "SMILES": "*NC(=O)c1ccc(C(=O)NC(*)=O)c(Cl)c1Cl"},
    {"label": "P-12", "SMILES": "*NNC(=O)c1ccc(C(=O)NC(*)=O)c(Cl)c1Br"},
    {"label": "P-13", "SMILES": "*OC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(*)(F)F"},
    {"label": "P-17", "SMILES": "*NNC(=O)c1c(Cl)cc(Br)cc1C(*)=O"},
    {"label": "P-18", "SMILES": "*OC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(*)(F)F"},
    {"label": "P-19", "SMILES": "*OC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(*)(F)F"},
    {"label": "P-20", "SMILES": "*CCCCCCCCCCCCCCCCCCCC(F)(F)C(F)(F)C(F)(F)C(*)(F)F"},
    {"label": "F1-1", "SMILES": "*COC(=O)OCCOCCOC(=O)O*"},
    {"label": "F1-2", "SMILES": "*OC(=O)OCCOC(=O)OCCOC(*)=O"},
    {"label": "F1-3", "SMILES": "*CC(=O)COC(=O)CCCS(*)(=O)=O"},
    {"label": "F2-1", "SMILES": "*OCCOC(=O)NCCSCCSCCNC(=O)O*"},
    {"label": "F2-2", "SMILES": "*OC(=O)NCCSCCSCCOCCNC(*)=O"},
    {"label": "F2-3", "SMILES": "*OC(=O)CCNC(=O)CSCC(*)=O"},
    {"label": "F2-4", "SMILES": "*Oc1ccc(OC(=O)Oc2ccc(OC(*)=O)cc2Br)c(Cl)c1"},
    {"label": "F2-5", "SMILES": "*OC(=O)Oc1cc(Cl)c(OC(=O)c2ccccc2)c(OC(*)=O)c1Cl"},
]

# =============================================================================
# Helper Functions
# =============================================================================

def generate_maccs_fingerprints(smiles_list):
    """Generate MACCS fingerprints (166 bits) and RDKit fingerprint objects."""
    maccs_list = []
    fps_list = []
    failed = 0
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            maccs_list.append([0] * 166)
            fps_list.append(None)
            failed += 1
            continue
        fp = MACCSkeys.GenMACCSKeys(mol)
        fps_list.append(fp)
        maccs_list.append([int(fp.GetBit(j)) for j in range(1, 167)])
    X = pd.DataFrame(maccs_list, columns=[str(i) for i in range(1, 167)])
    return X, fps_list, failed

def generate_molecular_descriptors(smiles_list):
    """Generate all RDKit molecular descriptors from SMILES."""
    desc_names = [name for name, _ in Descriptors._descList]
    calc = MoleculeDescriptors.MolecularDescriptorCalculator(desc_names)
    desc_list = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            desc_list.append([np.nan] * len(desc_names))
            continue
        desc_list.append(list(calc.CalcDescriptors(mol)))
    X = pd.DataFrame(desc_list, columns=desc_names)
    return X, desc_names, calc

def clean_descriptors(X, y):
    """Remove NaN columns, constant columns, and rows with invalid values."""
    nan_cols = X.columns[X.isna().any()].tolist()
    X = X.drop(columns=nan_cols)
    const_cols = X.columns[X.std() == 0].tolist()
    X = X.drop(columns=const_cols)
    X = X.replace([np.inf, -np.inf], np.nan)
    valid_mask = ~X.isna().any(axis=1)
    X = X[valid_mask].reset_index(drop=True)
    y = y[valid_mask]
    return X, y

def pearson_feature_selection(X, y, threshold):
    """Select features with |Pearson correlation| > threshold on the given data."""
    df = X.copy()
    df['target'] = y
    pearson_corr = df.corr()['target'].drop('target')
    selected = pearson_corr[pearson_corr.abs() > threshold].index.tolist()
    return selected

def compute_leverage(X_train, X_test):
    """Compute leverage (hat matrix diagonal) for training and test sets."""
    n_train, p = X_train.shape
    X_int = np.column_stack([np.ones(n_train), X_train])
    X_test_int = np.column_stack([np.ones(X_test.shape[0]), X_test])
    try:
        XtX_inv = np.linalg.pinv(X_int.T @ X_int)
        h_train = np.diag(X_int @ XtX_inv @ X_int.T)
        h_test = np.diag(X_test_int @ XtX_inv @ X_test_int.T)
        h_star = 3 * (p + 1) / n_train
        return h_train, h_test, h_star, True
    except Exception as e:
        print(f"  Leverage calculation failed: {e}")
        return None, None, None, False

def compute_knn_distances(X_train, X_test, k=5):
    """Compute k-NN average distance from test to training set."""
    nn = NearestNeighbors(n_neighbors=k + 1, metric='euclidean')
    nn.fit(X_train)
    dist_train, _ = nn.kneighbors(X_train)
    dist_test, _ = nn.kneighbors(X_test)
    avg_dist_train = dist_train[:, 1:].mean(axis=1)
    avg_dist_test = dist_test[:, :].mean(axis=1)
    p95_threshold = np.percentile(avg_dist_train, 95)
    return avg_dist_train, avg_dist_test, p95_threshold

def compute_tanimoto_similarity(test_fps, train_fps, train_indices):
    """Compute max Tanimoto similarity from each test molecule to training set."""
    max_tanimoto = []
    mean_tanimoto = []
    for fp_test in test_fps:
        if fp_test is None:
            max_tanimoto.append(0)
            mean_tanimoto.append(0)
            continue
        sims = [TanimotoSimilarity(fp_test, train_fps[i])
                for i in train_indices if train_fps[i] is not None]
        max_tanimoto.append(max(sims) if sims else 0)
        mean_tanimoto.append(np.mean(sims) if sims else 0)
    return np.array(max_tanimoto), np.array(mean_tanimoto)

def compute_loo_tanimoto(fps_list, indices):
    """Leave-one-out max Tanimoto for training molecules."""
    max_tani = []
    for i, idx in enumerate(indices):
        fp = fps_list[idx]
        if fp is None:
            max_tani.append(0)
            continue
        sims = [TanimotoSimilarity(fp, fps_list[j])
                for j, idx2 in enumerate(indices)
                if j != i and fps_list[idx2] is not None]
        max_tani.append(max(sims) if sims else 0)
    return np.array(max_tani)

def cqr_prediction_intervals(X_train, y_train, X_test, y_test, X_new=None,
                              quantiles=None, alpha=0.1, params_base=None, label=""):
    """Conformalized Quantile Regression (CQR) with 90% prediction intervals."""
    if quantiles is None:
        quantiles = [0.05, 0.5, 0.95]
    if params_base is None:
        params_base = {}

    print(f"\n--- CQR for {label} ---")

    X_fit, X_cal, y_fit, y_cal = train_test_split(
        X_train, y_train, test_size=CQR_CALIBRATION_FRACTION,
        random_state=RANDOM_STATE_MODEL
    )

    quantile_preds_test = {}
    quantile_preds_new = {}
    for q in quantiles:
        params = {**params_base, 'objective': 'reg:quantileerror', 'quantile_alpha': q}
        model_q = xgb.XGBRegressor(**params)
        model_q.fit(X_fit, y_fit)
        quantile_preds_test[q] = model_q.predict(X_test)
        if X_new is not None:
            quantile_preds_new[q] = model_q.predict(X_new)

    q_low_cal = xgb.XGBRegressor(**{**params_base, 'objective': 'reg:quantileerror',
                                      'quantile_alpha': quantiles[0]})
    q_low_cal.fit(X_fit, y_fit)
    q_high_cal = xgb.XGBRegressor(**{**params_base, 'objective': 'reg:quantileerror',
                                       'quantile_alpha': quantiles[-1]})
    q_high_cal.fit(X_fit, y_fit)

    pred_low_cal = q_low_cal.predict(X_cal)
    pred_high_cal = q_high_cal.predict(X_cal)

    scores = np.maximum(pred_low_cal - y_cal, y_cal - pred_high_cal)
    d_hat = np.quantile(scores, 1 - alpha)

    print(f"  Calibration set size: {len(X_cal)}")
    print(f"  Conformal correction d̂ = {d_hat:.4f}")

    pi_low_test = quantile_preds_test[quantiles[0]] - d_hat
    pi_high_test = quantile_preds_test[quantiles[-1]] + d_hat

    covered = ((y_test >= pi_low_test) & (y_test <= pi_high_test)).sum()
    coverage = covered / len(y_test)
    avg_width = np.mean(pi_high_test - pi_low_test)

    print(f"  Test coverage (target {1-alpha:.0%}): {coverage:.1%}")
    print(f"  Average PI width: {avg_width:.4f}")

    if X_new is not None:
        pi_low_new = quantile_preds_new[quantiles[0]] - d_hat
        pi_high_new = quantile_preds_new[quantiles[-1]] + d_hat
    else:
        pi_low_new = pi_high_new = None

    return {
        'pi_low_test': pi_low_test, 'pi_high_test': pi_high_test,
        'pi_low_new': pi_low_new, 'pi_high_new': pi_high_new,
        'd_hat': d_hat, 'coverage': coverage, 'avg_width': avg_width,
        'median_pred_test': quantile_preds_test[0.5],
    }

# =============================================================================
# PART 1: EPSILON MODEL — Leverage + kNN AD Analysis
# =============================================================================

print("=" * 70)
print("PART 1: EPSILON MODEL — AD Analysis (Baseline Model, 101 Features)")
print("=" * 70)

# Load data
print("\n[Step 1] Loading epsilon dataset...")
df_ep = pd.read_excel(EPSILON_DATA_FILE)
df_ep = df_ep[['smiles', 'eps']].dropna(subset=['smiles', 'eps']).reset_index(drop=True)
print(f"  Raw data: {df_ep.shape[0]} samples")

# Generate descriptors
print("\n[Step 2] Generating molecular descriptors...")
X_ep, desc_names, calc = generate_molecular_descriptors(df_ep['smiles'])
y_ep = df_ep['eps'].values
X_ep, y_ep = clean_descriptors(X_ep, y_ep)
print(f"  After cleaning: {X_ep.shape}")

# Feature selection on FULL data
print(f"\n[Step 3] Feature selection on FULL dataset (|Pearson r| > {DESC_PEARSON_THRESHOLD})...")
feat_ep = pearson_feature_selection(X_ep, y_ep, DESC_PEARSON_THRESHOLD)
print(f"  Selected features: {len(feat_ep)}")

# Train/test split
print("\n[Step 4] Train/test split...")
X_train_ep, X_test_ep, y_train_ep, y_test_ep = train_test_split(
    X_ep[feat_ep], y_ep, test_size=TEST_SIZE, random_state=RANDOM_STATE_SPLIT
)
print(f"  Train: {X_train_ep.shape[0]}, Test: {X_test_ep.shape[0]}")

# Train baseline model
print("\n[Step 5] Training baseline epsilon model (lr=0.1, depth=5, n_est=50)...")
model_ep = xgb.XGBRegressor(**EPSILON_PARAMS)
model_ep.fit(X_train_ep, y_train_ep)

pred_tr_ep = model_ep.predict(X_train_ep)
pred_te_ep = model_ep.predict(X_test_ep)
residual_te_ep = np.abs(y_test_ep - pred_te_ep)
std_residual_te_ep = (y_test_ep - pred_te_ep) / np.std(y_train_ep - pred_tr_ep)

r2_tr_ep = r2_score(y_train_ep, pred_tr_ep)
r2_te_ep = r2_score(y_test_ep, pred_te_ep)
rmse_tr_ep = np.sqrt(mean_squared_error(y_train_ep, pred_tr_ep))
rmse_te_ep = np.sqrt(mean_squared_error(y_test_ep, pred_te_ep))
print(f"  Train R²: {r2_tr_ep:.4f}, RMSE: {rmse_tr_ep:.4f}")
print(f"  Test  R²: {r2_te_ep:.4f}, RMSE: {rmse_te_ep:.4f}")

# --- 1a. Leverage (Williams Plot) ---
print("\n--- 1a. Leverage Analysis (Williams Plot) ---")
scaler_ep = StandardScaler()
X_train_ep_scaled = scaler_ep.fit_transform(X_train_ep.values)
X_test_ep_scaled = scaler_ep.transform(X_test_ep.values)

h_train_ep, h_test_ep, h_star_ep, leverage_ep_ok = compute_leverage(
    X_train_ep_scaled, X_test_ep_scaled
)
if leverage_ep_ok:
    n_train_ep, p_ep = X_train_ep_scaled.shape
    n_outside_ep_lev = (h_test_ep > h_star_ep).sum()
    print(f"  Warning leverage (h*) = 3(p+1)/n = 3*{p_ep+1}/{n_train_ep} = {h_star_ep:.4f}")
    print(f"  Test leverage: min={h_test_ep.min():.4f}, max={h_test_ep.max():.4f}, mean={h_test_ep.mean():.4f}")
    print(f"  Test molecules with h > h*: {n_outside_ep_lev}/{len(h_test_ep)} ({100*n_outside_ep_lev/len(h_test_ep):.1f}%)")

# --- 1b. 5-NN Euclidean Distance ---
print("\n--- 1b. 5-NN Euclidean Distance ---")
avg_dist_train_ep, avg_dist_test_ep, p95_ep = compute_knn_distances(
    X_train_ep_scaled, X_test_ep_scaled, k=5
)
n_outside_ep_knn = (avg_dist_test_ep > p95_ep).sum()
print(f"  Train 5-NN avg distance: mean={avg_dist_train_ep.mean():.2f}, p95={p95_ep:.2f}")
print(f"  Test 5-NN avg distance:  mean={avg_dist_test_ep.mean():.2f}")
print(f"  Test molecules beyond p95: {n_outside_ep_knn}/{len(avg_dist_test_ep)} ({100*n_outside_ep_knn/len(avg_dist_test_ep):.1f}%)")

# --- 1c. Error vs Distance Assessment ---
print("\n--- 1c. Error-vs-Distance Assessment ---")
corr_lev_ep = np.corrcoef(h_test_ep, residual_te_ep)[0, 1] if leverage_ep_ok else None
corr_knn_ep = np.corrcoef(avg_dist_test_ep, residual_te_ep)[0, 1]
if leverage_ep_ok:
    print(f"  |residual| vs leverage: r = {corr_lev_ep:.4f}")
print(f"  |residual| vs 5-NN distance: r = {corr_knn_ep:.4f}")

# --- 1d. Williams Plot Generation ---
if leverage_ep_ok:
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    std_res_tr_ep = (y_train_ep - pred_tr_ep) / np.std(y_train_ep - pred_tr_ep)
    ax.scatter(h_train_ep, std_res_tr_ep, c='blue', alpha=0.4, s=20,
               label=f'Train (n={len(h_train_ep)})')
    ax.scatter(h_test_ep, std_residual_te_ep, c='red', alpha=0.7, s=30,
               label=f'Test (n={len(h_test_ep)})')
    ax.axhline(y=3, color='orange', linestyle='--', linewidth=1, label='±3σ (Y-outlier)')
    ax.axhline(y=-3, color='orange', linestyle='--', linewidth=1)
    ax.axvline(x=h_star_ep, color='green', linestyle='--', linewidth=1.5,
               label=f'h* = {h_star_ep:.3f}')
    ax.set_xlabel('Leverage (h)', fontsize=12)
    ax.set_ylabel('Standardized Residual', fontsize=12)
    ax.set_title('Williams Plot — Epsilon Model (Baseline, 101 Features)', fontsize=13)
    ax.legend(fontsize=9)
    ax.set_ylim(-5, 5)
    plt.tight_layout()
    plt.savefig('ad_original_epsilon_williams_plot.png', dpi=150)
    plt.close()
    print("  Saved: ad_original_epsilon_williams_plot.png")

# --- 1e. Error vs Distance Scatter Plot ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
if leverage_ep_ok:
    axes[0].scatter(h_test_ep, residual_te_ep, c='red', alpha=0.7, s=30)
    axes[0].axvline(x=h_star_ep, color='green', linestyle='--', label=f'h* = {h_star_ep:.3f}')
    axes[0].set_xlabel('Leverage (h)', fontsize=11)
    axes[0].set_ylabel('|Residual|', fontsize=11)
    axes[0].set_title(f'Error vs Leverage (r={corr_lev_ep:.3f})', fontsize=12)
    axes[0].legend()
axes[1].scatter(avg_dist_test_ep, residual_te_ep, c='red', alpha=0.7, s=30)
axes[1].axvline(x=p95_ep, color='green', linestyle='--', label=f'p95 = {p95_ep:.2f}')
axes[1].set_xlabel('5-NN Average Distance', fontsize=11)
axes[1].set_ylabel('|Residual|', fontsize=11)
axes[1].set_title(f'Error vs kNN Distance (r={corr_knn_ep:.3f})', fontsize=12)
axes[1].legend()
plt.tight_layout()
plt.savefig('ad_original_epsilon_error_vs_distance.png', dpi=150)
plt.close()
print("  Saved: ad_original_epsilon_error_vs_distance.png")

# Export AD results
ad_ep_results = pd.DataFrame({
    'smiles': df_ep.loc[X_test_ep.index, 'smiles'].values,
    'y_true': y_test_ep,
    'y_pred': pred_te_ep,
    'residual': y_test_ep - pred_te_ep,
    'abs_residual': residual_te_ep,
    'std_residual': std_residual_te_ep,
})
if leverage_ep_ok:
    ad_ep_results['leverage'] = h_test_ep
    ad_ep_results['leverage_outside'] = h_test_ep > h_star_ep
ad_ep_results['knn5_dist'] = avg_dist_test_ep
ad_ep_results['knn5_outside'] = avg_dist_test_ep > p95_ep
ad_ep_results.to_csv('ad_original_epsilon_test_results.csv', index=False)
print("  Saved: ad_original_epsilon_test_results.csv")

# =============================================================================
# PART 2: BANDGAP MODEL — Tanimoto Similarity AD Analysis
# =============================================================================

print("\n" + "=" * 70)
print("PART 2: BANDGAP MODEL — AD Analysis (Baseline Model, 153 Features)")
print("=" * 70)

# Load data
print("\n[Step 1] Loading bandgap dataset...")
df_bg = pd.read_csv(BANDGAP_DATA_FILE)
print(f"  Raw data: {df_bg.shape[0]} samples")

# Generate MACCS fingerprints
print("\n[Step 2] Generating MACCS fingerprints...")
X_bg, fps_list_bg, n_failed_bg = generate_maccs_fingerprints(df_bg['smiles'])
y_bg = df_bg['bandgap'].values
print(f"  Generated: {X_bg.shape[0]} molecules ({n_failed_bg} failed)")

# Feature selection on FULL data
print(f"\n[Step 3] Feature selection on FULL dataset (|Pearson r| > {MACCS_PEARSON_THRESHOLD})...")
feat_bg = pearson_feature_selection(X_bg, y_bg, MACCS_PEARSON_THRESHOLD)
print(f"  Selected MACCS features: {len(feat_bg)}")

# Train/test split
print("\n[Step 4] Train/test split...")
X_train_bg, X_test_bg, y_train_bg, y_test_bg = train_test_split(
    X_bg[feat_bg], y_bg, test_size=TEST_SIZE, random_state=RANDOM_STATE_SPLIT
)
print(f"  Train: {X_train_bg.shape[0]}, Test: {X_test_bg.shape[0]}")

# Train baseline model
print("\n[Step 5] Training baseline bandgap model (lr=0.3, depth=6, n_est=50)...")
model_bg = xgb.XGBRegressor(**BANDGAP_PARAMS)
model_bg.fit(X_train_bg, y_train_bg)

pred_tr_bg = model_bg.predict(X_train_bg)
pred_te_bg = model_bg.predict(X_test_bg)
residual_te_bg = np.abs(y_test_bg - pred_te_bg)
std_res_te_bg = (y_test_bg - pred_te_bg) / np.std(y_train_bg - pred_tr_bg)

r2_tr_bg = r2_score(y_train_bg, pred_tr_bg)
r2_te_bg = r2_score(y_test_bg, pred_te_bg)
print(f"  Train R²: {r2_tr_bg:.4f}")
print(f"  Test  R²: {r2_te_bg:.4f}")

# --- 2a. Tanimoto similarity ---
print("\n--- 2a. Tanimoto Similarity Analysis ---")
train_indices_bg = X_train_bg.index.tolist()
test_indices_bg = X_test_bg.index.tolist()

max_tanimoto_test, mean_tanimoto_test = compute_tanimoto_similarity(
    [fps_list_bg[i] for i in test_indices_bg], fps_list_bg, train_indices_bg
)
max_tanimoto_train = compute_loo_tanimoto(fps_list_bg, train_indices_bg)

print(f"  Test max Tanimoto: mean={max_tanimoto_test.mean():.4f}, "
      f"min={max_tanimoto_test.min():.4f}, max={max_tanimoto_test.max():.4f}")
print(f"  Train max Tanimoto (LOO): mean={max_tanimoto_train.mean():.4f}, "
      f"min={max_tanimoto_train.min():.4f}")

corr_tani = np.corrcoef(1 - max_tanimoto_test, residual_te_bg)[0, 1]
print(f"  |residual| vs (1-Tanimoto): r = {corr_tani:.4f}")

tani_threshold = np.percentile(max_tanimoto_train, 5)
print(f"  AD threshold (5th percentile of train LOO Tanimoto): {tani_threshold:.4f}")
n_outside_tani = (max_tanimoto_test < tani_threshold).sum()
print(f"  Test molecules below threshold: {n_outside_tani}/{len(max_tanimoto_test)} "
      f"({100*n_outside_tani/len(max_tanimoto_test):.1f}%)")

# --- 2b. Leverage ---
print("\n--- 2b. Leverage Analysis (MACCS selected bits) ---")
X_train_bg_arr = X_train_bg.values.astype(float)
X_test_bg_arr = X_test_bg.values.astype(float)
n_train_bg, p_bg = X_train_bg_arr.shape

h_train_bg, h_test_bg, h_star_bg, leverage_bg_ok = compute_leverage(
    X_train_bg_arr, X_test_bg_arr
)
if leverage_bg_ok:
    n_h_outside_bg = (h_test_bg > h_star_bg).sum()
    print(f"  Warning threshold (h*) = {h_star_bg:.4f}")
    print(f"  Test leverage: mean={h_test_bg.mean():.4f}, max={h_test_bg.max():.4f}")
    print(f"  Test molecules with h > h*: {n_h_outside_bg}/{len(h_test_bg)} "
          f"({100*n_h_outside_bg/len(h_test_bg):.1f}%)")

# --- 2c. Plots ---
if leverage_bg_ok:
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    std_res_tr_bg = (y_train_bg - pred_tr_bg) / np.std(y_train_bg - pred_tr_bg)
    ax.scatter(h_train_bg, std_res_tr_bg, c='blue', alpha=0.2, s=15,
               label=f'Train (n={n_train_bg})')
    ax.scatter(h_test_bg, std_res_te_bg, c='red', alpha=0.7, s=30,
               label=f'Test (n={len(h_test_bg)})')
    ax.axhline(y=3, color='orange', linestyle='--', linewidth=1, label='±3σ')
    ax.axhline(y=-3, color='orange', linestyle='--', linewidth=1)
    ax.axvline(x=h_star_bg, color='green', linestyle='--', linewidth=1.5,
               label=f'h* = {h_star_bg:.4f}')
    ax.set_xlabel('Leverage (h)', fontsize=12)
    ax.set_ylabel('Standardized Residual', fontsize=12)
    ax.set_title('Williams Plot — Bandgap Model (Baseline, 153 Features)', fontsize=13)
    ax.legend(fontsize=9)
    ax.set_ylim(-5, 5)
    plt.tight_layout()
    plt.savefig('ad_original_bandgap_williams_plot.png', dpi=150)
    plt.close()
    print("  Saved: ad_original_bandgap_williams_plot.png")

# Tanimoto analysis plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(max_tanimoto_test, residual_te_bg, c='red', alpha=0.7, s=20)
axes[0].axvline(x=tani_threshold, color='green', linestyle='--',
                label=f'Threshold = {tani_threshold:.3f}')
axes[0].set_xlabel('Max Tanimoto Similarity to Training Set', fontsize=11)
axes[0].set_ylabel('|Residual| (eV)', fontsize=11)
axes[0].set_title(f'Error vs Tanimoto (r={corr_tani:.3f})', fontsize=12)
axes[0].legend()
axes[1].hist(max_tanimoto_train, bins=50, alpha=0.5, color='blue', label='Train (LOO)')
axes[1].hist(max_tanimoto_test, bins=30, alpha=0.7, color='red', label='Test')
axes[1].axvline(x=tani_threshold, color='green', linestyle='--', linewidth=2,
                label=f'AD threshold = {tani_threshold:.3f}')
axes[1].set_xlabel('Max Tanimoto Similarity', fontsize=11)
axes[1].set_ylabel('Count', fontsize=11)
axes[1].set_title('Distribution of Max Tanimoto Similarity', fontsize=12)
axes[1].legend()
plt.tight_layout()
plt.savefig('ad_original_bandgap_tanimoto_analysis.png', dpi=150)
plt.close()
print("  Saved: ad_original_bandgap_tanimoto_analysis.png")

# Export bandgap AD results
ad_bg_results = pd.DataFrame({
    'smiles': df_bg.loc[test_indices_bg, 'smiles'].values,
    'y_true': y_test_bg,
    'y_pred': pred_te_bg,
    'residual': y_test_bg - pred_te_bg,
    'abs_residual': residual_te_bg,
    'std_residual': std_res_te_bg,
    'max_tanimoto': max_tanimoto_test,
    'mean_tanimoto': mean_tanimoto_test,
    'tanimoto_outside': max_tanimoto_test < tani_threshold,
})
if leverage_bg_ok:
    ad_bg_results['leverage'] = h_test_bg
    ad_bg_results['leverage_outside'] = h_test_bg > h_star_bg
ad_bg_results.to_csv('ad_original_bandgap_test_results.csv', index=False)
print("  Saved: ad_original_bandgap_test_results.csv")

# =============================================================================
# PART 3: CQR Prediction Intervals
# =============================================================================

print("\n" + "=" * 70)
print("PART 3: CQR Prediction Intervals (Baseline Model)")
print("=" * 70)

# --- CQR for Epsilon ---
print("\n--- Training CQR for Epsilon Model ---")
cqr_ep = cqr_prediction_intervals(
    X_train_ep.values, y_train_ep,
    X_test_ep.values, y_test_ep,
    None,
    quantiles=CQR_QUANTILES, alpha=CQR_ALPHA,
    params_base=dict(n_estimators=100, max_depth=5, learning_rate=0.1,
                     random_state=RANDOM_STATE_MODEL),
    label="Epsilon (Baseline)"
)

# --- CQR for Bandgap ---
print("\n--- Training CQR for Bandgap Model ---")
cqr_bg = cqr_prediction_intervals(
    X_train_bg.values, y_train_bg,
    X_test_bg.values, y_test_bg,
    None,
    quantiles=CQR_QUANTILES, alpha=CQR_ALPHA,
    params_base=dict(n_estimators=50, max_depth=6, learning_rate=0.3,
                     random_state=RANDOM_STATE_MODEL),
    label="Bandgap (Baseline)"
)

# --- CQR Visualization ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ax = axes[0]
idx_sorted_ep = np.argsort(y_test_ep)
ax.scatter(range(len(y_test_ep)), y_test_ep[idx_sorted_ep], c='black', s=10, alpha=0.5, label='True')
ax.scatter(range(len(y_test_ep)), cqr_ep['median_pred_test'][idx_sorted_ep], c='blue', s=10, alpha=0.5, label='Median pred')
ax.fill_between(range(len(y_test_ep)), cqr_ep['pi_low_test'][idx_sorted_ep], cqr_ep['pi_high_test'][idx_sorted_ep],
                alpha=0.2, color='blue', label=f'90% PI (cov={cqr_ep["coverage"]:.1%})')
ax.set_xlabel('Sample (sorted by true value)', fontsize=11)
ax.set_ylabel('εr', fontsize=11)
ax.set_title('CQR Prediction Intervals — Epsilon Model (Baseline)', fontsize=13)
ax.legend(fontsize=9)

ax = axes[1]
idx_sorted_bg = np.argsort(y_test_bg)
ax.scatter(range(len(y_test_bg)), y_test_bg[idx_sorted_bg], c='black', s=5, alpha=0.3, label='True')
ax.scatter(range(len(y_test_bg)), cqr_bg['median_pred_test'][idx_sorted_bg], c='blue', s=5, alpha=0.3, label='Median pred')
ax.fill_between(range(len(y_test_bg)), cqr_bg['pi_low_test'][idx_sorted_bg], cqr_bg['pi_high_test'][idx_sorted_bg],
                alpha=0.2, color='blue', label=f'90% PI (cov={cqr_bg["coverage"]:.1%})')
ax.set_xlabel('Sample (sorted by true value)', fontsize=11)
ax.set_ylabel('Eg (eV)', fontsize=11)
ax.set_title('CQR Prediction Intervals — Bandgap Model (Baseline)', fontsize=13)
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig('cqr_original_prediction_intervals.png', dpi=150)
plt.close()
print("\n  Saved: cqr_original_prediction_intervals.png")

# Export CQR summary
cqr_summary = pd.DataFrame([
    {'model': 'epsilon', 'method': 'CQR', 'target_coverage': '90%',
     'actual_coverage': cqr_ep['coverage'], 'avg_pi_width': cqr_ep['avg_width'],
     'conformal_correction': cqr_ep['d_hat']},
    {'model': 'bandgap', 'method': 'CQR', 'target_coverage': '90%',
     'actual_coverage': cqr_bg['coverage'], 'avg_pi_width': cqr_bg['avg_width'],
     'conformal_correction': cqr_bg['d_hat']},
])
cqr_summary.to_csv('cqr_original_summary.csv', index=False)
print("  Saved: cqr_original_summary.csv")

# =============================================================================
# PART 4: AD Analysis for Reference Candidates
# =============================================================================

print("\n" + "=" * 70)
print("PART 4: AD Analysis for Reference Candidates (Baseline Model)")
print("=" * 70)

candidate_ad_results = []

for cand in REFERENCE_CANDIDATES:
    label = cand['label']
    smi = cand['SMILES']
    mol = Chem.MolFromSmiles(smi)
    ad_info = {'label': label, 'SMILES': smi}

    if mol is None:
        ad_info['eg_pred'] = np.nan
        ad_info['eps_pred'] = np.nan
        ad_info['in_ad_bandgap_tanimoto'] = False
        ad_info['in_ad_epsilon_leverage'] = False
        candidate_ad_results.append(ad_info)
        continue

    # --- Eg prediction + Tanimoto AD ---
    fp = MACCSkeys.GenMACCSKeys(mol)
    fp_arr = np.array(fp)
    X_cand_bg = fp_arr[[int(b) for b in feat_bg]].reshape(1, -1).astype(float)
    eg_pred = model_bg.predict(X_cand_bg)[0]
    ad_info['eg_pred'] = eg_pred

    # Max Tanimoto to training set
    sims = [TanimotoSimilarity(fp, fps_list_bg[i])
            for i in train_indices_bg if fps_list_bg[i] is not None]
    max_tani = max(sims) if sims else 0
    ad_info['max_tanimoto_to_train'] = max_tani
    ad_info['in_ad_bandgap_tanimoto'] = max_tani >= tani_threshold

    # Leverage for bandgap
    if leverage_bg_ok:
        X_cand_bg_int = np.column_stack([np.ones(1), X_cand_bg])
        try:
            XtX_inv_bg = np.linalg.pinv(np.column_stack([np.ones(n_train_bg), X_train_bg_arr]).T @
                                         np.column_stack([np.ones(n_train_bg), X_train_bg_arr]))
            h_cand_bg = float(np.diag(X_cand_bg_int @ XtX_inv_bg @ X_cand_bg_int.T)[0])
            ad_info['leverage_bg'] = h_cand_bg
            ad_info['in_ad_bandgap_leverage'] = h_cand_bg <= h_star_bg
        except:
            ad_info['in_ad_bandgap_leverage'] = None

    # --- εr prediction + Leverage AD ---
    vals = calc.CalcDescriptors(mol)
    desc_dict = dict(zip(desc_names, vals))
    X_cand_ep = np.array([desc_dict.get(f, 0) for f in feat_ep]).reshape(1, -1)
    
    # Handle inf/nan
    X_cand_ep = np.nan_to_num(X_cand_ep, nan=0.0, posinf=0.0, neginf=0.0)
    eps_pred = model_ep.predict(X_cand_ep)[0]
    ad_info['eps_pred'] = eps_pred

    # Leverage for epsilon
    if leverage_ep_ok:
        X_cand_ep_scaled = scaler_ep.transform(X_cand_ep)
        X_cand_ep_int = np.column_stack([np.ones(1), X_cand_ep_scaled])
        try:
            XtX_inv_ep = np.linalg.pinv(np.column_stack([np.ones(n_train_ep), X_train_ep_scaled]).T @
                                          np.column_stack([np.ones(n_train_ep), X_train_ep_scaled]))
            h_cand_ep = float(np.diag(X_cand_ep_int @ XtX_inv_ep @ X_cand_ep_int.T)[0])
            ad_info['leverage_eps'] = h_cand_ep
            ad_info['in_ad_epsilon_leverage'] = h_cand_ep <= h_star_ep
        except:
            ad_info['in_ad_epsilon_leverage'] = None

    candidate_ad_results.append(ad_info)

# --- CQR for candidates (using quantile models) ---
print("\n--- Computing CQR prediction intervals for candidates ---")

# Bandgap CQR quantile models
X_fit_bg, X_cal_bg, y_fit_bg, y_cal_bg = train_test_split(
    X_train_bg.values, y_train_bg, test_size=CQR_CALIBRATION_FRACTION,
    random_state=RANDOM_STATE_MODEL
)
bg_q_models = {}
for q in CQR_QUANTILES:
    m = xgb.XGBRegressor(**{**dict(n_estimators=50, max_depth=6, learning_rate=0.3,
                                    random_state=RANDOM_STATE_MODEL),
                             'objective': 'reg:quantileerror', 'quantile_alpha': q})
    m.fit(X_fit_bg, y_fit_bg)
    bg_q_models[q] = m

# Bandgap conformal calibration
q_low_cal_bg = bg_q_models[CQR_QUANTILES[0]].predict(X_cal_bg)
q_high_cal_bg = bg_q_models[CQR_QUANTILES[-1]].predict(X_cal_bg)
scores_bg = np.maximum(q_low_cal_bg - y_cal_bg, y_cal_bg - q_high_cal_bg)
d_hat_bg = np.quantile(scores_bg, 1 - CQR_ALPHA)

# Epsilon CQR quantile models
X_fit_ep_cqr, X_cal_ep_cqr, y_fit_ep_cqr, y_cal_ep_cqr = train_test_split(
    X_train_ep.values, y_train_ep, test_size=CQR_CALIBRATION_FRACTION,
    random_state=RANDOM_STATE_MODEL
)
ep_q_models = {}
for q in CQR_QUANTILES:
    m = xgb.XGBRegressor(**{**dict(n_estimators=100, max_depth=5, learning_rate=0.1,
                                    random_state=RANDOM_STATE_MODEL),
                             'objective': 'reg:quantileerror', 'quantile_alpha': q})
    m.fit(X_fit_ep_cqr, y_fit_ep_cqr)
    ep_q_models[q] = m

# Epsilon conformal calibration
q_low_cal_ep = ep_q_models[CQR_QUANTILES[0]].predict(X_cal_ep_cqr)
q_high_cal_ep = ep_q_models[CQR_QUANTILES[-1]].predict(X_cal_ep_cqr)
scores_ep = np.maximum(q_low_cal_ep - y_cal_ep_cqr, y_cal_ep_cqr - q_high_cal_ep)
d_hat_ep = np.quantile(scores_ep, 1 - CQR_ALPHA)

# Compute CQR for each candidate
for ad_info in candidate_ad_results:
    smi = ad_info['SMILES']
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        ad_info['eg_PI_low'] = ad_info['eg_PI_high'] = ad_info['eg_PI_width'] = np.nan
        ad_info['eps_PI_low'] = ad_info['eps_PI_high'] = ad_info['eps_PI_width'] = np.nan
        continue

    # Bandgap CQR
    fp = MACCSkeys.GenMACCSKeys(mol)
    fp_arr = np.array(fp)
    X_cand_bg = fp_arr[[int(b) for b in feat_bg]].reshape(1, -1).astype(float)
    q_low_bg = bg_q_models[CQR_QUANTILES[0]].predict(X_cand_bg)[0]
    q_high_bg = bg_q_models[CQR_QUANTILES[-1]].predict(X_cand_bg)[0]
    ad_info['eg_PI_low'] = q_low_bg - d_hat_bg
    ad_info['eg_PI_high'] = q_high_bg + d_hat_bg
    ad_info['eg_PI_width'] = ad_info['eg_PI_high'] - ad_info['eg_PI_low']

    # Epsilon CQR
    vals = calc.CalcDescriptors(mol)
    desc_dict = dict(zip(desc_names, vals))
    X_cand_ep = np.array([desc_dict.get(f, 0) for f in feat_ep]).reshape(1, -1)
    X_cand_ep = np.nan_to_num(X_cand_ep, nan=0.0, posinf=0.0, neginf=0.0)
    q_low_ep = ep_q_models[CQR_QUANTILES[0]].predict(X_cand_ep)[0]
    q_high_ep = ep_q_models[CQR_QUANTILES[-1]].predict(X_cand_ep)[0]
    ad_info['eps_PI_low'] = q_low_ep - d_hat_ep
    ad_info['eps_PI_high'] = q_high_ep + d_hat_ep
    ad_info['eps_PI_width'] = ad_info['eps_PI_high'] - ad_info['eps_PI_low']

# Export candidate AD results
cand_df = pd.DataFrame(candidate_ad_results)
cand_df.to_csv('ad_original_candidates_results.csv', index=False)
print("\n  Saved: ad_original_candidates_results.csv")

# Print candidate summary
print("\n--- Candidate AD Summary ---")
print(f"{'Label':<6} {'Eg_pred':>8} {'Eps_pred':>8} {'Tanimoto':>9} {'AD_Eg':>6} {'h_eps':>8} {'AD_εr':>6} {'Eg_PI_w':>8} {'Eps_PI_w':>8}")
print("-" * 75)
for _, row in cand_df.iterrows():
    tani = row.get('max_tanimoto_to_train', np.nan)
    ad_eg = row.get('in_ad_bandgap_tanimoto', '?')
    h_eps = row.get('leverage_eps', np.nan)
    ad_eps = row.get('in_ad_epsilon_leverage', '?')
    eg_pi_w = row.get('eg_PI_width', np.nan)
    eps_pi_w = row.get('eps_PI_width', np.nan)
    print(f"{row['label']:<6} {row['eg_pred']:>8.2f} {row['eps_pred']:>8.2f} "
          f"{tani:>9.4f} {str(ad_eg):>6} {h_eps:>8.4f} {str(ad_eps):>6} "
          f"{eg_pi_w:>8.2f} {eps_pi_w:>8.2f}")

# =============================================================================
# PART 5: Summary
# =============================================================================

print("\n" + "=" * 70)
print("SUMMARY: AD Analysis + CQR (Baseline Model)")
print("=" * 70)

print(f"""
┌─────────────────────────────────────────────────────────────────┐
│  APPLICABILITY DOMAIN ANALYSIS RESULTS                          │
│  (Baseline Model: Full-dataset feature selection)               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  EPSILON MODEL (Molecular Descriptors, n_train={n_train_ep}, p={p_ep})""")

if leverage_ep_ok:
    print(f"""│  ─────────────────────────────────────────────────────────────  │
│  Leverage (Williams Plot):
│    Warning threshold (h*) = {h_star_ep:.4f}
│    Test molecules outside AD (h > h*): {n_outside_ep_lev}/{len(h_test_ep)} ({100*n_outside_ep_lev/len(h_test_ep):.1f}%)
│    Error-leverage correlation: r = {corr_lev_ep:.4f}""")

print(f"""│  5-NN Distance:
│    95th percentile threshold: {p95_ep:.2f}
│    Test molecules outside AD: {n_outside_ep_knn}/{len(avg_dist_test_ep)} ({100*n_outside_ep_knn/len(avg_dist_test_ep):.1f}%)
│    Error-distance correlation: r = {corr_knn_ep:.4f}
│                                                                 │
│  BANDGAP MODEL (MACCS Fingerprints, n_train={n_train_bg}, p={p_bg})""")

if leverage_bg_ok:
    print(f"""│  ─────────────────────────────────────────────────────────────  │
│  Leverage:
│    Warning threshold (h*) = {h_star_bg:.4f}
│    Test molecules outside AD: {n_h_outside_bg}/{len(h_test_bg)} ({100*n_h_outside_bg/len(h_test_bg):.1f}%)""")

print(f"""│  Tanimoto Similarity:
│    AD threshold (5th percentile): {tani_threshold:.4f}
│    Test molecules outside AD: {n_outside_tani}/{len(max_tanimoto_test)} ({100*n_outside_tani/len(max_tanimoto_test):.1f}%)
│    Error-similarity correlation: r = {corr_tani:.4f}
│                                                                 │
│  PREDICTION INTERVALS (CQR, 90% target)                         │
│  ─────────────────────────────────────────────────────────────  │
│  Epsilon:  coverage = {cqr_ep['coverage']:.1%}, avg width = {cqr_ep['avg_width']:.4f}
│  Bandgap:  coverage = {cqr_bg['coverage']:.1%}, avg width = {cqr_bg['avg_width']:.4f}
│                                                                 │
│  CANDIDATE AD STATUS                                            │
│  ─────────────────────────────────────────────────────────────  │""")

# Count candidates in AD
n_in_ad_bg = cand_df['in_ad_bandgap_tanimoto'].sum() if 'in_ad_bandgap_tanimoto' in cand_df.columns else 0
n_in_ad_ep = cand_df['in_ad_epsilon_leverage'].sum() if 'in_ad_epsilon_leverage' in cand_df.columns else 0
print(f"""│  In AD (Bandgap/Tanimoto): {n_in_ad_bg}/{len(cand_df)}
│  In AD (Epsilon/Leverage): {n_in_ad_ep}/{len(cand_df)}
│                                                                 │
│  OUTPUT FILES                                                   │
│  ─────────────────────────────────────────────────────────────  │
│  ad_original_epsilon_williams_plot.png                           │
│  ad_original_epsilon_error_vs_distance.png                       │
│  ad_original_bandgap_williams_plot.png                           │
│  ad_original_bandgap_tanimoto_analysis.png                       │
│  cqr_original_prediction_intervals.png                           │
│  ad_original_epsilon_test_results.csv                            │
│  ad_original_bandgap_test_results.csv                            │
│  cqr_original_summary.csv                                        │
│  ad_original_candidates_results.csv                              │
└─────────────────────────────────────────────────────────────────┘
""")

print("✅ AD analysis completed successfully.")