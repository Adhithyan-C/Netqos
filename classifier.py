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
