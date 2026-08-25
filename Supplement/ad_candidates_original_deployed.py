#!/usr/bin/env python3

import pandas as pd
import numpy as np
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import MACCSkeys, Descriptors, DataStructs
from rdkit.ML.Descriptors import MoleculeDescriptors
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore')

RS_MODEL = 42

# Experimental / Literature values for validation
reference_values = {
    'P-1':  (4.97, 6.63), 'P-4':  (7.99, 3.53), 'P-5':  (8.12, 3.37),
    'P-9':  (4.49, 6.94), 'P-10': (8.59, 2.85), 'P-11': (4.29, 7.23),
    'P-12': (4.75, 6.98), 'P-13': (8.59, 3.05), 'P-17': (4.75, 7.22),
    'P-18': (8.59, 3.29), 'P-19': (8.59, 3.49), 'P-20': (7.99, 3.30),
    'F1-1': (6.57, 4.52), 'F1-2': (6.76, 4.55), 'F1-3': (6.62, 4.52),
    'F2-1': (5.21, 5.53), 'F2-2': (5.17, 5.54), 'F2-3': (5.04, 5.68),
    'F2-4': (5.12, 5.74), 'F2-5': (5.11, 5.83),
}

candidates = [
    ('P-1',  '*NNC(=O)c1cc(Br)c(OC(*)=O)cc1Br'),
    ('P-4',  '*CCCCCCCCCC(F)(F)C(*)(F)F'),
    ('P-5',  '*OC(*)CCCCCCCCCCCCCC(F)(F)F'),
    ('P-9',  '*NC(=O)c1ccc(C(=O)NNC(*)=O)c(Cl)c1Cl'),
    ('P-10', '*OC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(*)(F)F'),
    ('P-11', '*NC(=O)c1ccc(C(=O)NC(*)=O)c(Cl)c1Cl'),
    ('P-12', '*NNC(=O)c1ccc(C(=O)NC(*)=O)c(Cl)c1Br'),
    ('P-13', '*OC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(*)(F)F'),
    ('P-17', '*NNC(=O)c1c(Cl)cc(Br)cc1C(*)=O'),
    ('P-18', '*OC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(*)(F)F'),
    ('P-19', '*OC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(*)(F)F'),
    ('P-20', '*CCCCCCCCCCCCCCCCCCCC(F)(F)C(F)(F)C(F)(F)C(*)(F)F'),
    ('F1-1', '*COC(=O)OCCOCCOC(=O)O*'),
    ('F1-2', '*OC(=O)OCCOC(=O)OCCOC(*)=O'),
    ('F1-3', '*CC(=O)COC(=O)CCCS(*)(=O)=O'),
    ('F2-1', '*OCCOC(=O)NCCSCCSCCNC(=O)O*'),
    ('F2-2', '*OC(=O)NCCSCCSCCOCCNC(*)=O'),
    ('F2-3', '*OC(=O)CCNC(=O)CSCC(*)=O'),
    ('F2-4', '*Oc1ccc(OC(=O)Oc2ccc(OC(*)=O)cc2Br)c(Cl)c1'),
    ('F2-5', '*OC(=O)Oc1cc(Cl)c(OC(=O)c2ccccc2)c(OC(*)=O)c1Cl'),
]

# ============================================================
# 1. Bandgap: Feature Selection & Model Training
# ============================================================
print("=" * 70)
print("STEP 1: Bandgap Model (Full Dataset Training)")
print("=" * 70)

df_bg = pd.read_csv('bandgap_raw_data.csv')
fps_all, maccs_all = [], []

for smi in df_bg['smiles']:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        fps_all.append(None)
        maccs_all.append([0]*166)
        continue
    fp = MACCSkeys.GenMACCSKeys(mol)
    fps_all.append(fp)
    maccs_all.append([int(fp.GetBit(j)) for j in range(1, 167)])
    
X_bg = pd.DataFrame(maccs_all, columns=[str(i) for i in range(1, 167)])
y_bg = df_bg['bandgap'].values

# Feature Selection
fdf = X_bg.copy()
fdf['t'] = y_bg
pc = fdf.corr()['t'].drop('t')
feat_bg = pc[pc.abs() > 0].index.tolist()
print(f"  Feature selection: {len(feat_bg)} MACCS bits (n={len(X_bg)})")

# Model Training
model_bg = xgb.XGBRegressor(n_estimators=50, max_depth=6, learning_rate=0.3, random_state=RS_MODEL)
model_bg.fit(X_bg[feat_bg].values, y_bg)
print("  Model training completed.")

# --- Candidate Predictions & Validation ---
cand_mols = {lab: Chem.MolFromSmiles(smi) for lab, smi in candidates}
X_cand_bg = np.array([np.array(MACCSkeys.GenMACCSKeys(cand_mols[lab]))[[int(b) for b in feat_bg]]
                      for lab, _ in candidates], dtype=float)
eg_pred = model_bg.predict(X_cand_bg)

print(f"\n  Validation vs. Reference Values (Eg):")
print(f"  {'Label':<6}{'Ref.':>7}{'Model':>9}{'Diff':>7}")
for i, (lab, _) in enumerate(candidates):
    p = reference_values[lab][0]
    print(f"  {lab:<6}{p:>7.2f}{eg_pred[i]:>9.2f}{eg_pred[i]-p:>+7.2f}")

# --- Tanimoto Applicability Domain (AD) ---
print(f"\n  Tanimoto AD Analysis...")
valid_idx = [i for i, f in enumerate(fps_all) if f is not None]
max_tani_train_loo = []
for i in valid_idx:
    sims = DataStructs.BulkTanimotoSimilarity(fps_all[i], [fps_all[j] for j in valid_idx])
    sims[i] = 0.0  # Leave-one-out
    max_tani_train_loo.append(max(sims))
    
max_tani_train_loo = np.array(max_tani_train_loo)
tani_threshold = np.percentile(max_tani_train_loo, 5)
print(f"  LOO Threshold (5th percentile) = {tani_threshold:.4f}")

cand_tani = []
for lab, _ in candidates:
    fp = MACCSkeys.GenMACCSKeys(cand_mols[lab])
    sims = [DataStructs.TanimotoSimilarity(fp, fps_all[j]) for j in valid_idx]
    cand_tani.append(max(sims))
cand_tani = np.array(cand_tani)

# ============================================================
# 2. Epsilon: Feature Selection & Model Training
# ============================================================
print("\n" + "=" * 70)
print("STEP 2: Epsilon Model (Full Dataset Training)")
print("=" * 70)

df_ep = pd.read_excel('epsilon_raw_data.xlsx')
df_ep = df_ep[['smiles', 'eps']].dropna(subset=['smiles', 'eps']).reset_index(drop=True)
desc_names = [n for n, _ in Descriptors._descList]
calc = MoleculeDescriptors.MolecularDescriptorCalculator(desc_names)

dl = []
for smi in df_ep['smiles']:
    mol = Chem.MolFromSmiles(smi)
    dl.append([np.nan]*len(desc_names) if mol is None else list(calc.CalcDescriptors(mol)))
    
X_ep = pd.DataFrame(dl, columns=desc_names)
y_ep = df_ep['eps'].values

# Data Cleaning
X_ep = X_ep.drop(columns=X_ep.columns[X_ep.isna().any()])
X_ep = X_ep.drop(columns=X_ep.columns[X_ep.std() == 0])
X_ep = X_ep.replace([np.inf, -np.inf], np.nan)
vm = ~X_ep.isna().any(axis=1)
X_ep = X_ep[vm].reset_index(drop=True)
y_ep = y_ep[vm]

# Feature Selection
fdf = X_ep.copy()
fdf['t'] = y_ep
pc = fdf.corr()['t'].drop('t')
feat_ep = pc[pc.abs() > 0.1].index.tolist()
n_full_ep = len(X_ep)
print(f"  Feature selection: {len(feat_ep)} descriptors (n={n_full_ep})")

# Model Training
model_ep = xgb.XGBRegressor(n_estimators=50, max_depth=5, learning_rate=0.1, random_state=RS_MODEL)
model_ep.fit(X_ep[feat_ep].values, y_ep)
print("  Model training completed.")

# --- Candidate Predictions & Validation ---
X_cand_ep = []
for lab, _ in candidates:
    vals = calc.CalcDescriptors(cand_mols[lab])
    dd = dict(zip(desc_names, vals))
    X_cand_ep.append([dd.get(f, 0) for f in feat_ep])
    
X_cand_ep = np.nan_to_num(np.array(X_cand_ep), nan=0.0, posinf=0.0, neginf=0.0)
eps_pred = model_ep.predict(X_cand_ep)

print(f"\n  Validation vs. Reference Values (εr):")
print(f"  {'Label':<6}{'Ref.':>7}{'Model':>9}{'Diff':>7}")
for i, (lab, _) in enumerate(candidates):
    p = reference_values[lab][1]
    print(f"  {lab:<6}{p:>7.2f}{eps_pred[i]:>9.2f}{eps_pred[i]-p:>+7.2f}")

# --- Leverage Applicability Domain (AD) ---
print(f"\n  Leverage AD Analysis...")
scaler = StandardScaler()
X_full_scaled = scaler.fit_transform(X_ep[feat_ep].values)
X_cand_scaled = scaler.transform(X_cand_ep)

n_tr, p = X_full_scaled.shape
X_int = np.column_stack([np.ones(n_tr), X_full_scaled])
XtX_inv = np.linalg.pinv(X_int.T @ X_int)
h_star = 3 * (p + 1) / n_tr

Xc_int = np.column_stack([np.ones(len(X_cand_scaled)), X_cand_scaled])
h_cand = np.diag(Xc_int @ XtX_inv @ Xc_int.T)
print(f"  Warning threshold (h*) = 3({p}+1)/{n_tr} = {h_star:.4f}")

# --- kNN Applicability Domain (AD) ---
print(f"\n  5-NN AD Analysis...")
nn5 = NearestNeighbors(n_neighbors=5, metric='euclidean')
nn5.fit(X_full_scaled)
d_tr, _ = nn5.kneighbors(X_full_scaled)
avg_d_tr = d_tr[:, 1:].mean(axis=1)
p95 = np.percentile(avg_d_tr, 95)

d_cand, _ = nn5.kneighbors(X_cand_scaled)
avg_d_cand = d_cand.mean(axis=1)
print(f"  95th percentile threshold = {p95:.2f}")

# ============================================================
# 3. Conformal Quantile Regression (CQR)
# ============================================================
print("\n" + "=" * 70)
print("STEP 3: Conformal Quantile Regression (90% PI)")
print("=" * 70)

Q = [0.05, 0.5, 0.95]
ALPHA = 0.1

def cqr_for_candidates(X_full, y_full, X_cand, base_params, label):
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_full, y_full, test_size=0.1, random_state=RS_MODEL)
    qm = {}
    for q in Q:
        m = xgb.XGBRegressor(**{**base_params, 'objective': 'reg:quantileerror', 'quantile_alpha': q})
        m.fit(X_fit, y_fit)
        qm[q] = m
        
    lo = qm[Q[0]].predict(X_cal)
    hi = qm[Q[-1]].predict(X_cal)
    scores = np.maximum(lo - y_cal, y_cal - hi)
    d_hat = np.quantile(scores, 1 - ALPHA)
    
    lo_c = qm[Q[0]].predict(X_cand)
    hi_c = qm[Q[-1]].predict(X_cand)
    
    print(f"  {label}: d̂ = {d_hat:.4f}")
    return lo_c - d_hat, hi_c + d_hat

eg_pi_low, eg_pi_high = cqr_for_candidates(
    X_bg[feat_bg].values, y_bg, X_cand_bg,
    dict(n_estimators=50, max_depth=6, learning_rate=0.3, random_state=RS_MODEL), "Bandgap")

eps_pi_low, eps_pi_high = cqr_for_candidates(
    X_full_scaled, y_ep, X_cand_scaled,
    dict(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=RS_MODEL), "Epsilon")

# ============================================================
# 4. Results Aggregation & Export
# ============================================================
print("\n" + "=" * 70)
print("STEP 4: Summary & Export")
print("=" * 70)

rows = []
for i, (lab, smi) in enumerate(candidates):
    rows.append({
        'label': lab, 'SMILES': smi,
        'eg_pred': eg_pred[i], 'eps_pred': eps_pred[i],
        'eg_paper': reference_values[lab][0], 'eps_paper': reference_values[lab][1],
        'max_tanimoto': cand_tani[i], 'in_ad_bandgap_tanimoto': cand_tani[i] >= tani_threshold,
        'leverage_eps': h_cand[i], 'in_ad_epsilon_leverage': h_cand[i] <= h_star,
        'knn5_dist': avg_d_cand[i], 'in_ad_epsilon_knn5': avg_d_cand[i] <= p95,
        'eg_PI_low': eg_pi_low[i], 'eg_PI_high': eg_pi_high[i], 'eg_PI_width': eg_pi_high[i] - eg_pi_low[i],
        'eps_PI_low': eps_pi_low[i], 'eps_PI_high': eps_pi_high[i], 'eps_PI_width': eps_pi_high[i] - eps_pi_low[i],
    })
    
cdf = pd.DataFrame(rows)
cdf.to_csv('ad_original_candidates_results.csv', index=False)

print(f"\n{'Label':<6}{'Eg':>6}{'εr':>6} | {'Tani':>6}{'AD_Eg':>6} | {'h_eps':>8}{'AD_lev':>7} | {'kNN':>6}{'AD_knn':>7} | {'EgPIw':>6}{'EpsPIw':>7}")
print("-" * 88)
for _, r in cdf.iterrows():
    print(f"{r['label']:<6}{r['eg_pred']:>6.2f}{r['eps_pred']:>6.2f} | "
          f"{r['max_tanimoto']:>6.3f}{str(r['in_ad_bandgap_tanimoto']):>6} | "
          f"{r['leverage_eps']:>8.3f}{str(r['in_ad_epsilon_leverage']):>7} | "
          f"{r['knn5_dist']:>6.2f}{str(r['in_ad_epsilon_knn5']):>7} | "
          f"{r['eg_PI_width']:>6.2f}{r['eps_PI_width']:>7.2f}")

print(f"\nSummary:")
print(f"  Eg Model AD (Tanimoto >= {tani_threshold:.4f}): {cdf['in_ad_bandgap_tanimoto'].sum()}/20")
print(f"  εr Model AD (Leverage <= {h_star:.4f}): {cdf['in_ad_epsilon_leverage'].sum()}/20")
print(f"  εr Model AD (5-NN <= {p95:.2f}): {cdf['in_ad_epsilon_knn5'].sum()}/20")
print(f"  Average Eg PI width:  {cdf['eg_PI_width'].mean():.2f} eV")
print(f"  Average εr PI width: {cdf['eps_PI_width'].mean():.2f}")
print(f"\n  Saved results to: ad_original_candidates_results.csv")
print("  Execution completed successfully.")