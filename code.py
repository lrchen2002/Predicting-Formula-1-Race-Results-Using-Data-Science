import warnings
warnings.filterwarnings("ignore")

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
import sklearn.metrics as skm
from scipy.stats import spearmanr

from mord import LogisticAT

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

SEED = 42
FIG_DIR = Path("./figs")
FIG_DIR.mkdir(exist_ok=True)
OUT_DIR = Path(".")
np.random.seed(SEED)

# 0. PATHS (this is the path on my PC)
RESULTS_CSV = "C:\\Users\\lrche\\Desktop\\Masters\\DS5110\\Project\\archive\\results.csv"
RACES_CSV = "C:\\Users\\lrche\\Desktop\\Masters\\DS5110\\Project\\archive\\races.csv"
CONSTRUCTORS_CSV = "C:\\Users\\lrche\\Desktop\\Masters\\DS5110\\Project\\archive\\constructors.csv"
DRIVERS_CSV = "C:\\Users\\lrche\\Desktop\\Masters\\DS5110\\Project\\archive\\drivers.csv"
QUALIFYING_CSV = "C:\\Users\\lrche\\Desktop\\Masters\\DS5110\\Project\\archive\\qualifying.csv"
PIT_STOPS_CSV = "C:\\Users\\lrche\\Desktop\\Masters\\DS5110\\Project\\archive\\pit_stops.csv"
CONSTRUCTOR_STANDINGS_CSV = "C:\\Users\\lrche\\Desktop\\Masters\\DS5110\\Project\\archive\\constructor_standings.csv"
STATUS_CSV = None  # if you have a status.csv path, set it here, else we will rely on statusId in results

# 1. LOAD CSVs (safe)
def read_safe(path):
    print(f"Loading: {path}")
    return pd.read_csv(path)

results = read_safe(RESULTS_CSV)
races = read_safe(RACES_CSV)
constructors = read_safe(CONSTRUCTORS_CSV)
drivers = read_safe(DRIVERS_CSV)
qualifying = read_safe(QUALIFYING_CSV)
pit_stops = read_safe(PIT_STOPS_CSV)
constructor_standings = read_safe(CONSTRUCTOR_STANDINGS_CSV)

if STATUS_CSV:
    status_tbl = read_safe(STATUS_CSV)
else:
    status_tbl = None

# 2. FILTER MODERN ERA WITH THE LATEST POINT SYSTEM(2010+)
if "year" not in races.columns:
    if "date" in races.columns:
        races["year"] = pd.to_datetime(races["date"], errors="coerce").dt.year
    else:
        raise RuntimeError("races.csv missing 'year' column and no 'date' to parse.")

races = races[races["year"].notna()]
races["year"] = races["year"].astype(int)
races_mod = races[races["year"] >= 2010][["raceId", "year", "circuitId", "name"]].copy()
results = results.merge(races_mod, on="raceId", how="inner")
print(f"After filtering, results has {len(results)} rows (2010+).")

# 3. MERGE QUALIFYING GRID (take best position if multiple)
if "position" in qualifying.columns:
    q_pos = qualifying.groupby(["raceId", "driverId"], as_index=False)["position"].min()
    q_pos.rename(columns={"position": "qualifying_position"}, inplace=True)
    results = results.merge(q_pos, on=["raceId", "driverId"], how="left")
else:
    results["qualifying_position"] = np.nan

# 4. PIT STOPS: aggregate metrics (avg and total ms)
if "milliseconds" in pit_stops.columns:
    pit_agg = pit_stops.groupby(["raceId", "driverId"], as_index=False)["milliseconds"].agg(
        ["mean", "sum"]).reset_index()
    pit_agg.rename(columns={"mean": "avg_pit_stop", "sum": "pit_total_ms"}, inplace=True)
    results = results.merge(pit_agg[["raceId", "driverId", "avg_pit_stop", "pit_total_ms"]],
                            on=["raceId", "driverId"], how="left")
else:
    results["avg_pit_stop"] = np.nan
    results["pit_total_ms"] = np.nan

# 5. CONSTRUCTOR_POINTS (from constructor_standings)
if "points" in constructor_standings.columns:
    cons_pts = constructor_standings[["raceId", "constructorId", "points"]].copy()
    cons_pts.rename(columns={"points": "constructor_points"}, inplace=True)
    results = results.merge(cons_pts, on=["raceId", "constructorId"], how="left")
else:
    results["constructor_points"] = np.nan

# 6. MERGE OPTIONAL NAMES (for nicer figures)
if "name" in constructors.columns:
    results = results.merge(constructors[["constructorId", "name"]].rename(columns={"name": "constructor_name"}),
                            on="constructorId", how="left")
else:
    results["constructor_name"] = results["constructorId"].astype(str)

if "surname" in drivers.columns or "driverRef" in drivers.columns:
    if "surname" in drivers.columns:
        drivers["driver_label"] = drivers["surname"]
    elif "driverRef" in drivers.columns:
        drivers["driver_label"] = drivers["driverRef"]
    results = results.merge(drivers[["driverId", "driver_label"]], on="driverId", how="left")
else:
    results["driver_label"] = results["driverId"].astype(str)

# 7. DNF creation: prefer statusId (statusId==1 => finished), else try status table
if "statusId" in results.columns:
    results["DNF"] = (results["statusId"] != 1).astype(int)
else:
    if status_tbl is not None and "statusId" in results.columns and "statusId" in status_tbl.columns:
        st = status_tbl[["statusId", "status"]]
        results = results.merge(st, on="statusId", how="left")
        results["DNF"] = results["status"].apply(lambda s: 0 if isinstance(s, str) and s.lower().startswith("finished") else 1)
    else:
        results["DNF"] = results["positionOrder"].isna().astype(int)

# 8. SELECT & CLEAN CORE COLUMNS
core_cols = [
    "raceId", "year", "driverId", "constructorId", "grid", "qualifying_position",
    "position", "positionOrder", "points", "laps", "time", "milliseconds",
    "avg_pit_stop", "pit_total_ms", "constructor_points", "circuitId",
    "DNF", "constructor_name", "driver_label"
]
for c in core_cols:
    if c not in results.columns:
        results[c] = np.nan

for col in ["grid", "qualifying_position", "positionOrder", "laps", "avg_pit_stop", "pit_total_ms", "constructor_points"]:
    if col in results.columns:
        results[col] = pd.to_numeric(results[col], errors="coerce")

if results["grid"].isnull().any():
    max_grid = int(results["grid"].max(skipna=True) if not results["grid"].isna().all() else 20)
    results["grid"].fillna(max_grid + 5, inplace=True)

if "laps" in results.columns:
    results["laps"].fillna(0, inplace=True)

# 9. BASIC EDA PLOTS (saved to figs)
try:
    finished = results[results["DNF"] == 0].copy()
    plt.figure(figsize=(6,4))
    sns.scatterplot(data=finished, x="grid", y="positionOrder", alpha=0.4)
    plt.gca().invert_yaxis()
    plt.title("Grid vs Finishing Position (2010+)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "grid_vs_finish.png", dpi=150)
    plt.close()

    top_cons = finished["constructor_name"].value_counts().nlargest(8).index.tolist()
    plt.figure(figsize=(9,5))
    sns.boxplot(data=finished[finished["constructor_name"].isin(top_cons)],
                x="constructor_name", y="positionOrder")
    plt.xticks(rotation=45)
    plt.title("Finishing distribution: top constructors")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "constructor_finish_box.png", dpi=150)
    plt.close()
except Exception as e:
    print("EDA plotting warning:", e)

# 10. BUILD FEATURES FOR MODELS
features = [
    "grid",
    "qualifying_position",
    "constructor_points",
    "avg_pit_stop",
    "laps",
    "circuitId"
]

for f in features:
    if f not in results.columns:
        results[f] = np.nan

for cat in ["constructorId", "driverId", "circuitId"]:
    if cat in results.columns:
        results[cat] = results[cat].fillna(-1).astype(int)

# 11. DNF MODEL
dnf_X = results[["grid", "qualifying_position", "constructor_points", "avg_pit_stop", "laps", "circuitId"]].copy()
num_cols = [c for c in dnf_X.columns if dnf_X[c].dtype.kind in "fi"]
for c in num_cols:
    median = dnf_X[c].median()
    dnf_X[c].fillna(median, inplace=True)

if "circuitId" in dnf_X.columns:
    if dnf_X["circuitId"].dtype.kind not in "fi":
        dnf_X["circuitId"].fillna(dnf_X["circuitId"].mode()[0], inplace=True)
    else:
        dnf_X["circuitId"].fillna(int(dnf_X["circuitId"].median()), inplace=True)

y_dnf = results["DNF"].astype(int)

X_train_dnf, X_test_dnf, y_train_dnf, y_test_dnf = train_test_split(
    dnf_X, y_dnf, test_size=0.2, random_state=SEED, stratify=results["year"]
)

scaler = StandardScaler()
cont_cols = ["grid", "qualifying_position", "constructor_points", "avg_pit_stop", "laps"]
X_train_dnf[cont_cols] = scaler.fit_transform(X_train_dnf[cont_cols])
X_test_dnf[cont_cols] = scaler.transform(X_test_dnf[cont_cols])

dnf_clf = LogisticRegression(max_iter=500)
dnf_clf.fit(X_train_dnf, y_train_dnf)
proba = dnf_clf.predict_proba(X_test_dnf)[:,1]
try:
    auc = skm.roc_auc_score(y_test_dnf, proba)
except Exception:
    auc = float("nan")
print(f"DNF Logistic AUC: {auc:.3f}")

# 12. PREPARE FINISHERS DATA (for finishing-position model)
finishers = results[results["DNF"] == 0].copy()
finishers = finishers[finishers["positionOrder"].notna()].copy()
finishers["positionOrder"] = finishers["positionOrder"].astype(int)

X_fin = finishers[["grid", "qualifying_position", "constructor_points", "avg_pit_stop", "laps", "circuitId"]].copy()
y_fin = finishers["positionOrder"].copy()

for col in X_fin.columns:
    if X_fin[col].dtype.kind in "fi":
        X_fin[col].fillna(X_fin[col].median(), inplace=True)
    else:
        X_fin[col].fillna(X_fin[col].mode()[0], inplace=True)

if X_fin["circuitId"].dtype.kind not in "fi":
    X_fin["circuitId"] = X_fin["circuitId"].astype(int)

X_train_fin, X_test_fin, y_train_fin, y_test_fin = train_test_split(
    X_fin, y_fin, test_size=0.2, random_state=SEED, stratify=finishers["year"]
)

X_train_fin = X_train_fin.fillna(X_train_fin.median())
X_test_fin = X_test_fin.fillna(X_train_fin.median())

# 13. ORDINAL REGRESSION (LogisticAT from mord)
try:
    ord_model = LogisticAT(alpha=1.0)
    ord_model.fit(X_train_fin.values, y_train_fin.values)
    pred_ord = ord_model.predict(X_test_fin.values)
    rmse_ord = np.sqrt(skm.mean_squared_error(y_test_fin, pred_ord))
    spear_ord = spearmanr(y_test_fin, pred_ord).correlation
    print(f"Ordinal Logistic — RMSE: {rmse_ord:.3f}, Spearman: {spear_ord:.3f}")
except Exception as e:
    print("Ordinal regression failed:", e)
    ord_model = None
    pred_ord = np.full(len(y_test_fin), np.nan)
    rmse_ord = float("nan")
    spear_ord = float("nan")

# 14. RANDOM FOREST BASELINE
rf = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)
rf.fit(X_train_fin.values, y_train_fin.values)
pred_rf = rf.predict(X_test_fin.values)
rmse_rf = np.sqrt(skm.mean_squared_error(y_test_fin.values, pred_rf))
spear_rf = spearmanr(y_test_fin.values, pred_rf).correlation
print(f"Random Forest — RMSE: {rmse_rf:.3f}, Spearman: {spear_rf:.3f}")

try:
    feat_imp = pd.Series(rf.feature_importances_, index=X_train_fin.columns).sort_values(ascending=False)
    plt.figure(figsize=(6,4))
    feat_imp.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title("RF feature importance")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "rf_feature_importance.png", dpi=150)
    plt.close()
except Exception as e:
    print("Feature importance plot failed:", e)

# 15. 5-FOLD CROSS-VALIDATION (quick for ordinal & RF)
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
ord_rmse_list, rf_rmse_list = [], []
ord_spear_list, rf_spear_list = [], []

X_arr = X_fin.values
y_arr = y_fin.values

for train_idx, val_idx in kf.split(X_arr, y_arr):
    Xtr, Xval = X_arr[train_idx], X_arr[val_idx]
    ytr, yval = y_arr[train_idx], y_arr[val_idx]

    # ordinal
    try:
        m = LogisticAT(alpha=1.0)
        m.fit(Xtr, ytr)
        p = m.predict(Xval)
        ord_rmse_list.append(np.sqrt(skm.mean_squared_error(yval, p)))
        ord_spear_list.append(spearmanr(yval, p).correlation)
    except Exception:
        ord_rmse_list.append(np.nan)
        ord_spear_list.append(np.nan)

    # rf
    rf_cv = RandomForestRegressor(n_estimators=200, random_state=SEED)
    rf_cv.fit(Xtr, ytr)
    pr = rf_cv.predict(Xval)
    rf_rmse_list.append(np.sqrt(skm.mean_squared_error(yval, pr)))
    rf_spear_list.append(spearmanr(yval, pr).correlation)

print("CV Ordinal RMSE (mean):", np.nanmean(ord_rmse_list))
print("CV RF RMSE (mean):", np.nanmean(rf_rmse_list))

# 16. MODEL DIAGNOSTICS
try:
    num_features = ["grid", "laps", "pit_total_ms", "avg_pit_stop", "constructor_points"]
    design = results[num_features].fillna(0).copy()
    design = sm.add_constant(design)  # 加截距项

    vif_df = pd.DataFrame({
        "feature": design.columns,
        "VIF": [variance_inflation_factor(design.values, i) for i in range(design.shape[1])]
    }).sort_values("VIF", ascending=False)

    print("Top VIFs (numerical features):\n", vif_df)
except Exception as e:
    print("VIF calculation failed:", e)

try:
    y_cat = y_fin.values
    unique_cats = np.unique(y_cat)
    if len(unique_cats) > 2 and len(unique_cats) <= 50:
        coef_list = []
        for thr in unique_cats[:-1]:
            y_bin = (y_cat <= thr).astype(int)
            clf = LogisticRegression(max_iter=300)
            clf.fit(X_fin.values, y_bin)
            coef_list.append(clf.coef_.ravel())
        coef_mat = np.vstack(coef_list)
        coef_range = np.nanmax(coef_mat, axis=0) - np.nanmin(coef_mat, axis=0)
        coef_range_series = pd.Series(coef_range, index=X_fin.columns).sort_values(ascending=False)
        print("Top coefficient ranges (PO check):\n", coef_range_series.head(10))
    else:
        print("Skipping PO proxy test: too many or too few categories.")
except Exception as e:
    print("PO proxy test failed:", e)

# 17. SAVE OUTPUTS (summary + cleaned datasets)
summary = {
    "dnf_auc": float(auc) if not np.isnan(auc) else None,
    "ordinal_rmse": float(rmse_ord) if not np.isnan(rmse_ord) else None,
    "ordinal_spearman": float(spear_ord) if not np.isnan(spear_ord) else None,
    "rf_rmse": float(rmse_rf),
    "rf_spearman": float(spear_rf),
    "cv_ord_rmse_mean": float(np.nanmean(ord_rmse_list)),
    "cv_rf_rmse_mean": float(np.nanmean(rf_rmse_list))
}

pd.DataFrame([summary]).to_csv(OUT_DIR / "model_summary.csv", index=False)
results.to_csv(OUT_DIR / "f1_cleaned_full.csv", index=False)
finishers.to_csv(OUT_DIR / "f1_cleaned_finishers.csv", index=False)

print("Saved model_summary.csv, f1_cleaned_full.csv, f1_cleaned_finishers.csv")
print("Figures (if generated) saved to ./figs")
print("Pipeline complete.")
