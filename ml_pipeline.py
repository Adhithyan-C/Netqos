# -*- coding: utf-8 -*-
from __future__ import annotations
"""
NetQoS - ML Training Pipeline
==============================
Trains, evaluates, and exports the traffic classification model.
Run once to produce all artifacts needed by the Flask app.

Output files
------------
  traffic_classifier.pkl   - trained RandomForest model
  scaler.pkl               - fitted StandardScaler
  model_config.json        - thresholds, params, class list
  classifier.py            - drop-in inference module for Flask
  confusion_matrix.png     - per-class confusion matrix plot
  feature_importance.png   - ranked feature importance plot

Requirements: numpy, pandas, scikit-learn, matplotlib, seaborn, joblib
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import json
import time
import warnings
import joblib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")
np.random.seed(42)

TRAFFIC_CLASSES   = ["Gaming", "Video", "Streaming", "Download", "Browsing"]
RAW_FEATURES      = ["protocol", "avg_packet_size", "packets_per_sec",
                     "flow_duration", "byte_rate"]
ENG_FEATURES      = ["pps_size_ratio", "throughput_score",
                     "size_byte_ratio", "burst_index"]
ALL_FEATURES      = RAW_FEATURES + ENG_FEATURES
CONFIDENCE_THRESHOLD = 0.62


# ==========================================================
# 1 - DATA GENERATION
#     Realistic per-class distributions with controlled
#     overlap so the model faces a genuine challenge.
# ==========================================================

def generate_data(samples: int = 5000) -> pd.DataFrame:
    """
    Synthesise labelled network flow records for 5 traffic classes.

    Feature distributions are calibrated so that:
    - Each class has a distinct statistical signature
    - Overlap exists (real-world noise)
    - Heuristic rules can catch ~30-40 % of each class at high confidence

    Parameters
    ----------
    samples : int
        Total number of flow records to generate.

    Returns
    -------
    pd.DataFrame with columns: protocol, avg_packet_size, packets_per_sec,
                               flow_duration, byte_rate, label
    """
    records = []
    for _ in range(samples):
        ttype = np.random.choice(TRAFFIC_CLASSES)

        # -- Base noise floor shared by all classes --
        protocol  = np.random.choice([0, 1])          # 0=TCP  1=UDP
        pkt_size  = np.random.normal(600, 180)
        pps       = np.random.normal(500, 180)
        duration  = np.random.normal(120,  45)
        byte_rate = np.random.normal(350_000, 90_000)

        # -- Per-class bias --
        if ttype == "Gaming":
            # UDP, frequent small bursts, high PPS, shorter flows
            protocol  = 1
            pps      += np.random.normal(500, 60)   # mean ≈ 1000
            pkt_size -= np.random.normal(250, 40)   # mean ≈  350
            duration -= np.random.normal( 30, 10)
            byte_rate = np.random.normal(280_000, 60_000)

        elif ttype == "Video":
            # UDP-biased, moderate PPS, medium-large packets
            protocol  = np.random.choice([0, 1], p=[0.25, 0.75])
            pps      += np.random.normal(200, 50)   # mean ≈  700
            pkt_size += np.random.normal( 50, 30)   # mean ≈  650
            duration += np.random.normal( 40, 15)
            byte_rate = np.random.normal(450_000, 80_000)

        elif ttype == "Streaming":
            # TCP-biased, very long flows, moderate PPS, high byte rate
            protocol  = np.random.choice([0, 1], p=[0.75, 0.25])
            pps      -= np.random.normal(100, 40)   # mean ≈  400
            duration += np.random.normal(250, 60)   # mean ≈  370
            byte_rate = np.random.normal(520_000, 100_000)
            pkt_size += np.random.normal(100, 40)

        elif ttype == "Download":
            # TCP only, largest packets, longest flows, highest byte rate
            protocol  = 0
            pkt_size += np.random.normal(500, 60)   # mean ≈ 1100
            duration += np.random.normal(200, 60)   # mean ≈  320
            byte_rate = np.random.normal(650_000, 120_000)
            pps      -= np.random.normal( 50, 30)

        elif ttype == "Browsing":
            # Mixed protocol, short bursts, low everything
            protocol  = np.random.choice([0, 1], p=[0.55, 0.45])
            pkt_size -= np.random.normal(150, 50)   # mean ≈  450
            pps      -= np.random.normal(150, 50)   # mean ≈  350
            duration -= np.random.normal( 40, 15)   # mean ≈   80
            byte_rate = np.random.normal(180_000, 60_000)

        records.append({
            "protocol":        int(protocol),
            "avg_packet_size": abs(pkt_size),
            "packets_per_sec": abs(pps),
            "flow_duration":   abs(duration),
            "byte_rate":       abs(byte_rate),
            "label":           ttype,
        })

    return pd.DataFrame(records)


# ==========================================================
# 2 - FEATURE ENGINEERING
#     4 derived features that amplify class separability
# ==========================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append 4 engineered features to a flow DataFrame.

    pps_size_ratio   - packets_per_sec / avg_packet_size
                       High for Gaming (many tiny packets), low for Downloads.

    throughput_score - byte_rate * flow_duration
                       Large for sustained bulk transfers (Download, Streaming).

    size_byte_ratio  - avg_packet_size / byte_rate
                       High when packets are large relative to rate (Download).

    burst_index      - packets_per_sec / flow_duration
                       High for short-lived bursty flows (Gaming, Browsing).
    """
    df = df.copy()
    eps = 1e-6
    df["pps_size_ratio"]   = df["packets_per_sec"]  / (df["avg_packet_size"] + eps)
    df["throughput_score"] = df["byte_rate"]         *  df["flow_duration"]
    df["size_byte_ratio"]  = df["avg_packet_size"]   / (df["byte_rate"]      + eps)
    df["burst_index"]      = df["packets_per_sec"]   / (df["flow_duration"]  + eps)
    return df


# ==========================================================
# 3 - HEURISTIC CLASSIFIER
#     Thresholds are calibrated to the actual distribution
#     means so each rule catches ~30-40 % of its class.
# ==========================================================

HEURISTIC_THRESHOLDS = {
    "Gaming":    {"protocol": 1,  "pps_min": 900,  "size_max": 500},
    "Download":  {"protocol": 0,  "size_min": 900, "dur_min":  250},
    "Streaming": {"dur_min":  350, "pps_min": 250,  "pps_max":  600},
    "Video":     {"protocol": 1,  "pps_min": 600,  "pps_max":  950,
                  "size_min": 450, "size_max": 850},
    "Browsing":  {"size_max": 500, "pps_max": 450,  "dur_max":  130},
}

def heuristic_classify(raw: dict) -> str | None:
    """
    Rule-based pre-filter operating on raw (unscaled) features.

    Returns the predicted class name when a high-confidence rule fires,
    or None when no rule is confident enough to decide.
    """
    p    = raw["protocol"]
    size = raw["avg_packet_size"]
    pps  = raw["packets_per_sec"]
    dur  = raw["flow_duration"]

    if p == 1 and pps > 900 and size < 500:
        return "Gaming"

    if p == 0 and size > 900 and dur > 250:
        return "Download"

    if dur > 350 and 250 < pps < 600:
        return "Streaming"

    if p == 1 and 600 < pps < 950 and 450 < size < 850:
        return "Video"

    if size < 500 and pps < 450 and dur < 130:
        return "Browsing"

    return None


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():
    sep = "=" * 58
    print(sep)
    print("  NetQoS  ML Training Pipeline")
    print(sep)

    # -- STEP 1: Generate data ----------------------------
    print("\n[1/7] Generating dataset...")
    df = generate_data(samples=5000)
    df = engineer_features(df)

    X = df[ALL_FEATURES]
    y = df["label"]

    print(f"      {df.shape[0]} samples · {len(ALL_FEATURES)} features · {y.nunique()} classes")
    print("      Class distribution:")
    for cls, cnt in y.value_counts().items():
        print(f"        {cls:<12} {cnt:>5} ({cnt/len(y)*100:.1f}%)")

    # -- STEP 2: Split + scale ----------------------------
    print("\n[2/7] Splitting and scaling...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler     = StandardScaler()
    X_train_s  = scaler.fit_transform(X_train)
    X_test_s   = scaler.transform(X_test)
    print(f"      Train {len(X_train)} | Test {len(X_test)} (stratified)")

    # -- STEP 3: Model comparison -------------------------
    print("\n[3/7] Model comparison - 5-fold CV on training set...")
    print(f"      {'Model':<24} {'CV acc':>9}  {'+-':>7}  {'Time':>8}")
    print(f"      {'-'*24} {'-'*9}  {'-'*7}  {'-'*8}")

    candidates = {
        "Random Forest":     RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
        "SVM (RBF)":         SVC(kernel="rbf", probability=True, random_state=42),
        "KNN (k=7)":         KNeighborsClassifier(n_neighbors=7),
    }
    cv_results = {}
    for name, clf in candidates.items():
        t0     = time.perf_counter()
        scores = cross_val_score(clf, X_train_s, y_train, cv=5,
                                 scoring="accuracy")
        elapsed = time.perf_counter() - t0
        cv_results[name] = {"mean": scores.mean(), "std": scores.std()}
        print(f"      {name:<24} {scores.mean():.4f}    +-{scores.std():.4f}   {elapsed:>6.1f}s")

    best_name = max(cv_results, key=lambda k: cv_results[k]["mean"])
    print(f"\n      >> Selected: {best_name}")

    # -- STEP 4: Hyperparameter tuning --------------------
    print("\n[4/7] GridSearchCV tuning (this may take 2-4 min)...")
    param_grid = {
        "n_estimators":      [100, 200],
        "max_depth":         [12, 18, None],
        "min_samples_split": [2, 5],
    }
    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid, cv=3, scoring="accuracy", verbose=0
    )
    grid.fit(X_train_s, y_train)
    model       = grid.best_estimator_
    best_params = grid.best_params_
    print(f"      Best params:   {best_params}")
    print(f"      Best CV score: {grid.best_score_:.4f}")

    # -- STEP 5: Test-set evaluation ----------------------
    print("\n[5/7] Held-out test evaluation...")
    y_pred   = model.predict(X_test_s)
    test_acc = accuracy_score(y_test, y_pred)
    print(f"\n      Test accuracy: {test_acc:.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=TRAFFIC_CLASSES))

    importances = pd.Series(model.feature_importances_, index=ALL_FEATURES)
    print("      Feature importances:")
    for feat, imp in importances.sort_values(ascending=False).items():
        bar = "#" * int(imp * 60)
        print(f"        {feat:<22} {imp:.4f}  {bar}")

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred, labels=TRAFFIC_CLASSES)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=TRAFFIC_CLASSES, yticklabels=TRAFFIC_CLASSES, ax=ax)
    ax.set_title("Confusion matrix - held-out test set")
    ax.set_ylabel("True label"); ax.set_xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=130)
    plt.close()

    # Feature importance plot
    fig, ax = plt.subplots(figsize=(7, 4))
    importances.sort_values().plot.barh(ax=ax, color="#378ADD")
    ax.set_title("Feature importance (Random Forest)")
    ax.set_xlabel("Gini importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=130)
    plt.close()

    # -- STEP 6: Benchmark ML vs Hybrid -------------------
    print("\n[6/7] Benchmarking ML-only vs Hybrid...")
    ml_preds, ml_times = [], []
    hy_preds, hy_times = [], []
    heuristic_count    = 0

    for i, idx in enumerate(X_test.index):
        raw_dict = {f: float(X_test.loc[idx, f]) for f in RAW_FEATURES}
        row_s    = X_test_s[i]

        # ML-only path
        t0   = time.perf_counter()
        prbs = model.predict_proba(row_s.reshape(1, -1))[0]
        ml_time = (time.perf_counter() - t0) * 1000
        ml_preds.append(model.classes_[prbs.argmax()])
        ml_times.append(ml_time)

        # Hybrid path
        t0 = time.perf_counter()
        h  = heuristic_classify(raw_dict)
        if h is not None:
            hy_preds.append(h)
            hy_times.append((time.perf_counter() - t0) * 1000)
            heuristic_count += 1
        else:
            row_df = pd.DataFrame([raw_dict], columns=RAW_FEATURES)
            row_df = engineer_features(row_df)
            row_sc = scaler.transform(row_df[ALL_FEATURES])
            prbs2  = model.predict_proba(row_sc)[0]
            conf2  = prbs2.max()
            label2 = model.classes_[prbs2.argmax()] if conf2 >= CONFIDENCE_THRESHOLD else \
                     model.classes_[prbs2.argmax()]   # graceful fallback
            hy_preds.append(label2)
            hy_times.append((time.perf_counter() - t0) * 1000)

    ml_acc    = accuracy_score(y_test, ml_preds)
    hy_acc    = accuracy_score(y_test, hy_preds)
    heur_pct  = heuristic_count / len(X_test) * 100
    speedup   = (np.mean(ml_times) - np.mean(hy_times)) / np.mean(ml_times) * 100

    print(f"\n      {'Metric':<30} {'ML Only':>10}  {'Hybrid':>10}")
    print(f"      {'-'*30} {'-'*10}  {'-'*10}")
    print(f"      {'Accuracy':<30} {ml_acc:>10.4f}  {hy_acc:>10.4f}")
    print(f"      {'Avg inference time (ms)':<30} {np.mean(ml_times):>10.4f}  {np.mean(hy_times):>10.4f}")
    print(f"      {'Max inference time (ms)':<30} {np.max(ml_times):>10.4f}  {np.max(hy_times):>10.4f}")
    print(f"      {'Heuristic coverage':<30} {'N/A':>10}  {heur_pct:>9.1f}%")
    print(f"      {'Avg speed gain':<30} {'--':>10}  {speedup:>9.1f}%")

    # -- STEP 7: Save artifacts ---------------------------
    print("\n[7/7] Saving artifacts...")

    joblib.dump(model,  "traffic_classifier.pkl")
    joblib.dump(scaler, "scaler.pkl")

    config = {
        "model_type":            "RandomForestClassifier",
        "best_params":           best_params,
        "classes":               TRAFFIC_CLASSES,
        "raw_features":          RAW_FEATURES,
        "engineered_features":   ENG_FEATURES,
        "all_features":          ALL_FEATURES,
        "confidence_threshold":  CONFIDENCE_THRESHOLD,
        "test_accuracy":         round(test_acc, 4),
        "heuristic_coverage_pct":round(heur_pct, 2),
        "heuristic_thresholds":  HEURISTIC_THRESHOLDS,
    }
    with open("model_config.json", "w") as f:
        json.dump(config, f, indent=2)

    _write_classifier_module()

    print("      traffic_classifier.pkl   [OK]")
    print("      scaler.pkl               [OK]")
    print("      model_config.json        [OK]")
    print("      classifier.py            [OK]")
    print("      confusion_matrix.png     [OK]")
    print("      feature_importance.png   [OK]")
    print()
    print(sep)
    print(f"  Done - test accuracy {test_acc:.4f} | "
          f"heuristic covers {heur_pct:.1f}% of flows")
    print(sep)


# ==========================================================
# FLASK INFERENCE MODULE (written to classifier.py)
#   Drop this file into your Flask project root.
#   Import it in app.py and call load_models() once
#   at startup, then classify_flow() per request.
# ==========================================================

def _write_classifier_module():
    code = '''\
"""
classifier.py - NetQoS inference module
========================================
Drop into your Flask project. Call load_models() once at app startup,
then classify_flow() for every incoming flow event.

Example
-------
    from classifier import load_models, classify_flow
    load_models()
    result = classify_flow(
        {"protocol": 1, "avg_packet_size": 320,
         "packets_per_sec": 1050, "flow_duration": 85,
         "byte_rate": 280_000},
        mode="hybrid"   # "ml" | "hybrid"
    )
    # result = {
    #   "label": "Gaming",
    #   "confidence": 1.0,
    #   "method": "Heuristic",
    #   "time_ms": 0.04,
    #   "probs": {...}      # only present when method == "ML"
    # }
"""

import json
import time
import joblib
import numpy as np
import pandas as pd

# -- Module-level state (loaded once at startup) ----------
_model  = None
_scaler = None
_cfg    = None

RAW_FEATURES = ["protocol", "avg_packet_size", "packets_per_sec",
                "flow_duration", "byte_rate"]
ENG_FEATURES = ["pps_size_ratio", "throughput_score",
                "size_byte_ratio", "burst_index"]
ALL_FEATURES = RAW_FEATURES + ENG_FEATURES


def load_models(model_dir: str = ".") -> None:
    """Load model, scaler, and config from *model_dir*. Call once at startup."""
    global _model, _scaler, _cfg
    _model  = joblib.load(f"{model_dir}/traffic_classifier.pkl")
    _scaler = joblib.load(f"{model_dir}/scaler.pkl")
    with open(f"{model_dir}/model_config.json") as fh:
        _cfg = json.load(fh)


def _engineer(raw: dict) -> pd.DataFrame:
    df  = pd.DataFrame([raw], columns=RAW_FEATURES)
    eps = 1e-6
    df["pps_size_ratio"]   = df["packets_per_sec"]  / (df["avg_packet_size"] + eps)
    df["throughput_score"] = df["byte_rate"]         *  df["flow_duration"]
    df["size_byte_ratio"]  = df["avg_packet_size"]   / (df["byte_rate"]      + eps)
    df["burst_index"]      = df["packets_per_sec"]   / (df["flow_duration"]  + eps)
    return df


def _heuristic(raw: dict):
    p, size, pps, dur = (raw["protocol"], raw["avg_packet_size"],
                         raw["packets_per_sec"], raw["flow_duration"])
    if p == 1 and pps > 900 and size < 500:             return "Gaming"
    if p == 0 and size > 900 and dur > 250:             return "Download"
    if dur > 350 and 250 < pps < 600:                   return "Streaming"
    if p == 1 and 600 < pps < 950 and 450 < size < 850: return "Video"
    if size < 500 and pps < 450 and dur < 130:          return "Browsing"
    return None


def classify_flow(raw: dict, mode: str = "hybrid") -> dict:
    """
    Classify a single network flow.

    Parameters
    ----------
    raw  : dict  - keys matching RAW_FEATURES (unscaled values)
    mode : str   - "hybrid" (heuristic + ML) or "ml" (ML only)

    Returns
    -------
    dict with keys: label, confidence, method, time_ms
                    (+ probs dict when method == "ML")
    """
    assert _model is not None, "Call load_models() before classify_flow()"
    threshold = _cfg.get("confidence_threshold", 0.62)
    t0        = time.perf_counter()

    # -- Heuristic path (hybrid mode only) ----------------
    if mode == "hybrid":
        h = _heuristic(raw)
        if h is not None:
            return {
                "label":      h,
                "confidence": 1.0,
                "method":     "Heuristic",
                "time_ms":    round((time.perf_counter() - t0) * 1000, 4),
            }

    # -- ML path ------------------------------------------
    df     = _engineer(raw)
    xs     = _scaler.transform(df[ALL_FEATURES])
    probs  = _model.predict_proba(xs)[0]
    idx    = probs.argmax()
    conf   = float(probs[idx])
    label  = _model.classes_[idx]
    method = "ML" if conf >= threshold else "ML-LowConf"
    if method == "ML-LowConf":
        label = "Unknown"

    return {
        "label":      label,
        "confidence": round(conf, 4),
        "method":     method,
        "time_ms":    round((time.perf_counter() - t0) * 1000, 4),
        "probs":      {cls: round(float(p), 4)
                       for cls, p in zip(_model.classes_, probs)},
    }
'''
    with open("classifier.py", "w", encoding="utf-8") as fh:
        fh.write(code)


if __name__ == "__main__":
    main()
