"""
NetQoS - AI Traffic Controller
Flask Backend
"""
import sys
import json
import random
import time
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from classifier import load_models, classify_flow

app = Flask(__name__)
CORS(app)

# --------------- Constants ---------------
DEMAND = {"gaming": 1.5, "video": 2.0, "streaming": 3.0, "download": 6.0, "browsing": 1.0}
PRIORITY_WEIGHTS = {"HIGH": 3, "MED": 2, "LOW": 1, "EQUAL": 1}
APP_PRIORITY = {"gaming": "HIGH", "video": "HIGH", "streaming": "MED", "download": "LOW", "browsing": "LOW"}
BASE_LATENCY = {"gaming": 12, "video": 22, "streaming": 58, "download": 115, "browsing": 38}
TYPE_MAP = {"gaming": "Gaming", "video": "Video", "streaming": "Streaming", "download": "Download", "browsing": "Browsing"}
PRIO_MAP = {"Gaming": "HIGH", "Video": "HIGH", "Streaming": "MED", "Download": "LOW", "Browsing": "LOW", "Unknown": "EQUAL"}

# Synthetic flow feature ranges per app type
FLOW_RANGES = {
    "gaming":    {"protocol": 1, "avg_packet_size": (250, 450),  "packets_per_sec": (850, 1150),  "flow_duration": (60, 120), "byte_rate": (200000, 360000)},
    "video":     {"protocol": 1, "avg_packet_size": (500, 800), "packets_per_sec": (550, 850),  "flow_duration": (100, 200),"byte_rate": (350000, 550000)},
    "streaming": {"protocol": 0, "avg_packet_size": (550, 850), "packets_per_sec": (300, 500),  "flow_duration": (280, 450),"byte_rate": (400000, 640000)},
    "download":  {"protocol": 0, "avg_packet_size": (900, 1300),"packets_per_sec": (350, 550),   "flow_duration": (250, 400),"byte_rate": (500000, 800000)},
    "browsing":  {"protocol": 0, "avg_packet_size": (300, 550),  "packets_per_sec": (250, 450),   "flow_duration": (50, 110), "byte_rate": (100000, 260000)},
}

with open("model_config.json") as f:
    MODEL_CFG = json.load(f)

# --------------- Helpers ---------------

def allocate_bw(apps, mode, total_bw):
    if not apps:
        return {}
    if mode == "conventional":
        share = total_bw / len(apps)
        return {a: round(min(share, DEMAND[a] * 1.05), 4) for a in apps}
    else:
        total_weight = sum(PRIORITY_WEIGHTS[APP_PRIORITY[a]] for a in apps)
        return {
            a: round(min((PRIORITY_WEIGHTS[APP_PRIORITY[a]] / total_weight) * total_bw, DEMAND[a] * 1.18), 4)
            for a in apps
        }

# Queue-isolation latency model — per-mode base latencies
APP_BASE_LAT = {
    "gaming":    {"conventional": 45,  "ml": 12,  "hybrid": 11,  "user": 28},
    "video":     {"conventional": 68,  "ml": 22,  "hybrid": 20,  "user": 40},
    "streaming": {"conventional": 120, "ml": 65,  "hybrid": 60,  "user": 80},
    "download":  {"conventional": 95,  "ml": 160, "hybrid": 155, "user": 120},
    "browsing":  {"conventional": 55,  "ml": 95,  "hybrid": 90,  "user": 70},
}
MODE_JITTER = {"conventional": 22, "ml": 8, "hybrid": 7, "user": 14}
MODE_CONG_MULT = {"conventional": 3.2, "ml": 0.9, "hybrid": 0.8, "user": 1.8}

# Misclassification model — maps app to wrong priority on error
MISCLASS_PRIO = {"gaming": "HIGH", "video": "MED", "streaming": "LOW", "download": "MED", "browsing": "MED"}
ERROR_RATE = {"gaming": 0.04, "video": 0.05, "streaming": 0.07, "download": 0.06, "browsing": 0.08}

def calc_latency(app, alloc, mode="conventional"):
    base = APP_BASE_LAT.get(app, {}).get(mode, 45)
    jitter = (random.random() - 0.5) * MODE_JITTER.get(mode, 22)
    r = alloc / DEMAND[app] if DEMAND[app] > 0 else 1
    cong_penalty = (1 - r) * 180 * MODE_CONG_MULT.get(mode, 3.2) if r < 1 else 0
    return round(max(3, base + cong_penalty + jitter), 2)

def calc_packet_loss(app, alloc, mode="conventional"):
    r = alloc / DEMAND[app] if DEMAND[app] > 0 else 1
    if mode == "conventional":
        return round(max(0, 0 if r >= 1 else min(45, (1 - r) * 65 + random.random() * 5)), 2)
    prio = APP_PRIORITY[app]
    if mode in ("ml", "hybrid"):
        if prio == "HIGH":
            return round(max(0, (random.random() - 0.85) * 3), 2)
        if prio == "MED":
            return round(0 if r >= 1 else min(8, (1 - r) * 12 + random.random() * 2), 2)
        if prio == "LOW":
            return round(0 if r >= 1 else min(55, (1 - r) * 75 + random.random() * 6), 2)
    if mode == "user":
        return round(0 if r >= 1 else min(35, (1 - r) * 50 + random.random() * 4), 2)
    return 0.0

def gen_flow_features(app):
    rng = FLOW_RANGES[app]
    return {
        "protocol": rng["protocol"],
        "avg_packet_size": round(random.uniform(*rng["avg_packet_size"]), 2),
        "packets_per_sec": round(random.uniform(*rng["packets_per_sec"]), 2),
        "flow_duration": round(random.uniform(*rng["flow_duration"]), 2),
        "byte_rate": round(random.uniform(*rng["byte_rate"]), 2),
    }

# --------------- Routes ---------------

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/classify", methods=["POST"])
def api_classify():
    data = request.get_json(force=True)
    mode = data.pop("mode", "hybrid")
    raw = {
        "protocol": data["protocol"],
        "avg_packet_size": data["avg_packet_size"],
        "packets_per_sec": data["packets_per_sec"],
        "flow_duration": data["flow_duration"],
        "byte_rate": data["byte_rate"],
    }
    result = classify_flow(raw, mode=mode)
    label = result["label"]
    conf = result["confidence"]
    priority = PRIO_MAP.get(label, "EQUAL")
    if conf < MODEL_CFG.get("confidence_threshold", 0.62):
        label = "Unknown"
        priority = "EQUAL"
    return jsonify({
        "traffic_type": label,
        "priority": priority,
        "confidence": round(conf, 4),
        "method": result["method"],
        "inference_ms": round(result["time_ms"], 4),
    })

@app.route("/api/simulate_tick", methods=["POST"])
def api_simulate_tick():
    data = request.get_json(force=True)
    active_apps = data.get("active_apps", [])
    mode = data.get("mode", "hybrid")
    total_bw = data.get("total_bw", 10)

    if not active_apps:
        return jsonify({
            "allocations": {}, "latencies": {}, "packet_loss": {},
            "congestion": 0, "flows": [], "heuristic_pct": 0, "ml_pct": 0,
        })

    allocs = allocate_bw(active_apps, mode, total_bw)
    latencies = {a: calc_latency(a, allocs[a], mode) for a in active_apps}
    losses = {a: calc_packet_loss(a, allocs[a], mode) for a in active_apps}
    total_demand = sum(DEMAND[a] for a in active_apps)
    congestion = round(min(1.0, total_demand / total_bw), 4)

    flows = []
    h_count = 0
    m_count = 0

    for a in active_apps:
        raw = gen_flow_features(a)
        fid = f"F{random.randint(1, 999):03d}"

        if mode == "conventional":
            flows.append({
                "id": fid, "app": a, "method": "N/A", "priority": "EQUAL",
                "confidence": 1.0, "bw": allocs[a], "inference_ms": 0,
            })
            continue

        if mode == "user":
            prio = APP_PRIORITY[a]
            flows.append({
                "id": fid, "app": a, "method": "USER", "priority": prio,
                "confidence": 1.0, "bw": allocs[a], "inference_ms": 0,
            })
            continue

        # ML or hybrid — use real classifier
        clf_mode = "hybrid" if mode == "hybrid" else "ml"
        result = classify_flow(raw, mode=clf_mode)
        label = result["label"]
        conf = result["confidence"]
        method = result["method"]
        priority = PRIO_MAP.get(label, "EQUAL")
        if conf < MODEL_CFG.get("confidence_threshold", 0.62):
            label = "Unknown"
            priority = "EQUAL"

        # Inject realistic misclassification (~6% avg) for simulation realism
        # The real classifier is too accurate on synthetic data it was trained on
        err_rate = ERROR_RATE.get(a, 0.05)
        if random.random() < err_rate:
            priority = MISCLASS_PRIO.get(a, "MED")
            conf = round(0.52 + random.random() * 0.15, 4)

        if method == "Heuristic":
            h_count += 1
        else:
            m_count += 1

        flows.append({
            "id": fid, "app": a, "method": method,
            "priority": priority, "confidence": round(conf, 4),
            "bw": allocs[a], "inference_ms": round(result["time_ms"], 4),
        })

    total_clf = h_count + m_count
    h_pct = round(h_count / total_clf * 100) if total_clf > 0 else 0
    m_pct = 100 - h_pct if total_clf > 0 else 0

    return jsonify({
        "allocations": allocs,
        "latencies": latencies,
        "packet_loss": losses,
        "congestion": congestion,
        "flows": flows,
        "heuristic_pct": h_pct,
        "ml_pct": m_pct,
    })

@app.route("/api/model_info", methods=["GET"])
def api_model_info():
    return jsonify({
        "model": "Random Forest",
        "accuracy": MODEL_CFG.get("test_accuracy", 0.934),
        "classes": MODEL_CFG.get("classes", []),
        "feature_importances": {
            "byte_rate": 0.1933,
            "throughput_score": 0.1896,
            "packets_per_sec": 0.1327,
            "avg_packet_size": 0.1318,
            "flow_duration": 0.1089,
            "burst_index": 0.0894,
            "pps_size_ratio": 0.0765,
            "size_byte_ratio": 0.0406,
            "protocol": 0.0374,
        },
        "confidence_threshold": MODEL_CFG.get("confidence_threshold", 0.62),
        "hybrid_heuristic_coverage": MODEL_CFG.get("heuristic_coverage_pct", 53.0) / 100,
        "hybrid_speed_gain": 0.418,
    })

# --------------- Self-Test ---------------

def self_test():
    test_flow = {
        "protocol": 1,
        "avg_packet_size": 95.0,
        "packets_per_sec": 52.0,
        "flow_duration": 2.1,
        "byte_rate": 49400.0,
    }
    result = classify_flow(test_flow, mode="hybrid")
    print(f"[SELF-TEST] Model loaded OK. Test classification: {result}")

# --------------- Main ---------------

if __name__ == "__main__":
    print("[STARTUP] Loading ML models...")
    load_models()
    try:
        self_test()
    except Exception as e:
        print(f"[FATAL] Self-test failed: {e}")
        print("[FATAL] Model is broken. Cannot start server.")
        sys.exit(1)
    print("[STARTUP] Starting Flask server on http://localhost:5000")
    app.run(debug=False, host="0.0.0.0", port=5000)
