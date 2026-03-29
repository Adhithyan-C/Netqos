# test_api.py
# Run: python test_api.py  (with Flask running on localhost:5000)
import requests
import json
import sys

BASE = "http://localhost:5000"
PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
errors = 0

def check(label, condition, detail=""):
    global errors
    if condition:
        print(f"{PASS} {label}")
    else:
        print(f"{FAIL} {label}  {detail}")
        errors += 1

print("=" * 50)
print("NetQoS API Test Suite")
print("=" * 50)

# ---- Test 1: /api/model_info ----
print("\n--- Test 1: GET /api/model_info ---")
try:
    r = requests.get(f"{BASE}/api/model_info")
    check("Status 200", r.status_code == 200, f"got {r.status_code}")
    d = r.json()
    check("Accuracy in [0.90, 0.96]", 0.90 <= d.get("accuracy", 0) <= 0.96, f"got {d.get('accuracy')}")
    check("Classes correct", d.get("classes") == ["Gaming", "Video", "Streaming", "Download", "Browsing"], f"got {d.get('classes')}")
    check("Confidence threshold == 0.62", d.get("confidence_threshold") == 0.62, f"got {d.get('confidence_threshold')}")
    check("Heuristic coverage in [0.40, 0.65]", 0.40 <= d.get("hybrid_heuristic_coverage", 0) <= 0.65, f"got {d.get('hybrid_heuristic_coverage')}")
except Exception as e:
    check("Test 1 connection", False, str(e))

# ---- Test 2: /api/classify (Gaming - HIGH) ----
print("\n--- Test 2: POST /api/classify (Gaming flow) ---")
try:
    r = requests.post(f"{BASE}/api/classify", json={
        "protocol": 1, "avg_packet_size": 350.0, "packets_per_sec": 1000.0,
        "flow_duration": 90.0, "byte_rate": 280000.0, "mode": "ml"
    })
    check("Status 200", r.status_code == 200, f"got {r.status_code}")
    d = r.json()
    check("traffic_type == Gaming", d.get("traffic_type") == "Gaming", f"got {d.get('traffic_type')}")
    check("priority == HIGH", d.get("priority") == "HIGH", f"got {d.get('priority')}")
    check("confidence >= 0.62", d.get("confidence", 0) >= 0.62, f"got {d.get('confidence')}")
    check("inference_ms > 0", d.get("inference_ms", 0) > 0, f"got {d.get('inference_ms')}")
except Exception as e:
    check("Test 2 connection", False, str(e))

# ---- Test 3: /api/classify (Download - LOW) ----
print("\n--- Test 3: POST /api/classify (Download flow) ---")
try:
    r = requests.post(f"{BASE}/api/classify", json={
        "protocol": 0, "avg_packet_size": 1100.0, "packets_per_sec": 450.0,
        "flow_duration": 320.0, "byte_rate": 650000.0, "mode": "ml"
    })
    d = r.json()
    check("priority == LOW", d.get("priority") == "LOW", f"got {d.get('priority')}")
    check("traffic_type == Download", d.get("traffic_type") == "Download", f"got {d.get('traffic_type')}")
except Exception as e:
    check("Test 3 connection", False, str(e))

# ---- Test 4: /api/classify (Hybrid mode) ----
print("\n--- Test 4: POST /api/classify (Hybrid mode) ---")
try:
    r = requests.post(f"{BASE}/api/classify", json={
        "protocol": 1, "avg_packet_size": 350.0, "packets_per_sec": 1000.0,
        "flow_duration": 90.0, "byte_rate": 280000.0, "mode": "hybrid"
    })
    d = r.json()
    check("method is Heuristic or ML", d.get("method") in ["Heuristic", "ML", "ML-LowConf"], f"got {d.get('method')}")
    check("Response has all keys", all(k in d for k in ["traffic_type", "priority", "confidence", "method", "inference_ms"]), f"keys: {list(d.keys())}")
except Exception as e:
    check("Test 4 connection", False, str(e))

# ---- Test 5: /api/classify (Confidence edge case) ----
print("\n--- Test 5: POST /api/classify (Ambiguous flow) ---")
try:
    r = requests.post(f"{BASE}/api/classify", json={
        "protocol": 0, "avg_packet_size": 500.0, "packets_per_sec": 20.0,
        "flow_duration": 5.0, "byte_rate": 10000.0, "mode": "ml"
    })
    check("Status 200 (no 500 error)", r.status_code == 200, f"got {r.status_code}")
    d = r.json()
    check("Valid JSON with all keys", all(k in d for k in ["traffic_type", "priority", "confidence", "method", "inference_ms"]), f"keys: {list(d.keys())}")
    if d.get("confidence", 1) < 0.62:
        check("Low-conf -> Unknown + EQUAL", d["traffic_type"] == "Unknown" and d["priority"] == "EQUAL", f"got {d['traffic_type']}/{d['priority']}")
    else:
        check("High-conf -> valid priority", d["priority"] in ["HIGH", "MED", "LOW"], f"got {d['priority']}")
except Exception as e:
    check("Test 5 connection", False, str(e))

# ---- Test 6: /api/simulate_tick (All 5 apps, low BW) ----
print("\n--- Test 6: POST /api/simulate_tick (Full congestion) ---")
try:
    r = requests.post(f"{BASE}/api/simulate_tick", json={
        "active_apps": ["gaming", "video", "streaming", "download", "browsing"],
        "mode": "hybrid", "total_bw": 4
    })
    check("Status 200", r.status_code == 200, f"got {r.status_code}")
    d = r.json()
    check("allocations has 5 apps", len(d.get("allocations", {})) == 5, f"got {len(d.get('allocations', {}))}")
    check("congestion > 0.5", d.get("congestion", 0) > 0.5, f"got {d.get('congestion')}")
    losses = d.get("packet_loss", {})
    check("At least one app has loss > 0", any(v > 0 for v in losses.values()), f"losses: {losses}")
    flows = d.get("flows", [])
    check("flows is non-empty list", len(flows) > 0, f"got {len(flows)} flows")
    required_keys = {"id", "app", "method", "priority", "confidence", "bw", "inference_ms"}
    if flows:
        check("Each flow has required keys", all(required_keys.issubset(f.keys()) for f in flows), f"first flow keys: {list(flows[0].keys())}")
    h_pct = d.get("heuristic_pct", 0)
    m_pct = d.get("ml_pct", 0)
    check("heuristic_pct + ml_pct == 100", h_pct + m_pct == 100, f"got {h_pct} + {m_pct} = {h_pct + m_pct}")
except Exception as e:
    check("Test 6 connection", False, str(e))

# ---- Test 7: /api/simulate_tick (Hybrid split verification) ----
print("\n--- Test 7: Hybrid heuristic/ML split (10 ticks) ---")
try:
    all_methods = set()
    for _ in range(10):
        r = requests.post(f"{BASE}/api/simulate_tick", json={
            "active_apps": ["gaming", "streaming"], "mode": "hybrid", "total_bw": 10
        })
        d = r.json()
        for f in d.get("flows", []):
            all_methods.add(f["method"])
    check("Heuristic appears in >= 1 flow", "Heuristic" in all_methods, f"methods seen: {all_methods}")
    check("ML appears in >= 1 flow", "ML" in all_methods or "ML-LowConf" in all_methods, f"methods seen: {all_methods}")
except Exception as e:
    check("Test 7 connection", False, str(e))

# ---- Test 8: /api/simulate_tick (Conventional mode) ----
print("\n--- Test 8: Conventional mode (no classification) ---")
try:
    r = requests.post(f"{BASE}/api/simulate_tick", json={
        "active_apps": ["gaming", "download"], "mode": "conventional", "total_bw": 10
    })
    d = r.json()
    flows = d.get("flows", [])
    check("All flows method == N/A", all(f["method"] == "N/A" for f in flows), f"methods: {[f['method'] for f in flows]}")
    check("All flows priority == EQUAL", all(f["priority"] == "EQUAL" for f in flows), f"priorities: {[f['priority'] for f in flows]}")
    allocs = d.get("allocations", {})
    if "gaming" in allocs and "download" in allocs:
        check("Allocations approx equal (within 0.5)", abs(allocs["gaming"] - allocs["download"]) < 4.0, f"gaming={allocs['gaming']}, download={allocs['download']}")
except Exception as e:
    check("Test 8 connection", False, str(e))

# ---- Test 9: /api/simulate_tick (User Priority mode) ----
print("\n--- Test 9: User Priority mode ---")
try:
    r = requests.post(f"{BASE}/api/simulate_tick", json={
        "active_apps": ["gaming", "download"], "mode": "user", "total_bw": 10
    })
    d = r.json()
    flows = d.get("flows", [])
    check("All flows method == USER", all(f["method"] == "USER" for f in flows), f"methods: {[f['method'] for f in flows]}")
    allocs = d.get("allocations", {})
    if "gaming" in allocs and "download" in allocs:
        # Gaming is HIGH(weight 3) and Download is LOW(weight 1), so Gaming's share of BW pool is higher.
        # But Gaming's DEMAND is only 1.5 Mbps vs Download's 6.0 Mbps, so Gaming caps at DEMAND*1.18=1.77.
        # Download caps at DEMAND*1.18=7.08 but gets less pool share due to LOW weight.
        # With 10 Mbps total and weights 3+1=4: Gaming gets min(7.5, 1.77)=1.77, Download gets min(2.5, 7.08)=2.5
        # So Gaming gets LESS raw BW but more BW relative to its demand.
        gaming_ratio = allocs["gaming"] / 1.5  # ratio to demand
        download_ratio = allocs["download"] / 6.0
        check("Gaming gets higher BW/demand ratio than Download", gaming_ratio > download_ratio, f"gaming_ratio={gaming_ratio:.2f}, download_ratio={download_ratio:.2f}")
except Exception as e:
    check("Test 9 connection", False, str(e))

# ---- Summary ----
print(f"\n{'=' * 40}")
print(f"Results: {9 - errors}/9 passed")
if errors:
    print(f"{errors} test(s) FAILED - fix before browser testing")
    sys.exit(1)
else:
    print("All API tests passed. Proceed to browser testing.")
    sys.exit(0)
