🚦 NetQoS — AI-Based Traffic Classification & QoS Management System

A real-time intelligent network traffic management system that uses Machine Learning + Hybrid decision logic to classify traffic and allocate bandwidth efficiently under congestion.

📌 Overview

Modern networks handle multiple types of traffic simultaneously:

🎮 Gaming
📞 Video Calls
📺 Streaming
⬇️ Downloads
🌐 Browsing

Traditional networks treat all traffic equally, leading to:

High latency for gaming/video calls
Packet loss during congestion
Poor overall user experience

NetQoS solves this by:

Classifying traffic using ML
Assigning priority levels
Allocating bandwidth intelligently
Simulating real-time network behavior
⚙️ How the System Works

The system follows this pipeline:

User Input → Traffic Generation → Feature Extraction → Classification →
Priority Assignment → Bandwidth Allocation → Metrics Calculation →
Dashboard Visualization
🧠 Traffic Classification (ML)

The system uses a Random Forest classifier trained on flow-based features:

Raw Features:
Protocol (TCP/UDP)
Average Packet Size
Packets per Second
Flow Duration
Byte Rate
Engineered Features:
PPS / Packet Size Ratio
Throughput Score (byte_rate × duration)
Size-Byte Ratio
Burst Index

👉 These features help the model identify traffic behavior patterns.

Output:

Each flow is classified into:

Gaming
Video Call
Streaming
Download
Browsing
⚡ Hybrid Classification System

To improve performance, a Hybrid approach is used:

Step 1 — Heuristic Rules
Simple rules classify obvious flows instantly
Runs in <0.1 ms
Step 2 — ML Model
Used only for ambiguous flows
Runs in 0.4–1 ms
Result:
Faster decisions (~40% improvement)
Maintains high accuracy (~95%)
🎯 QoS Priority Assignment

Each traffic type is mapped to a priority:

Traffic Type	Priority
Gaming	HIGH
Video Call	HIGH
Streaming	MEDIUM
Download	LOW
Browsing	LOW
📊 Bandwidth Allocation

Uses Weighted Fair Allocation:

HIGH → Weight 3
MED → Weight 2
LOW → Weight 1

Bandwidth is distributed proportionally based on priority.

🌐 Network Simulation Engine

The system simulates real network conditions:

Congestion Handling:
Total demand vs available bandwidth
Queue-based packet scheduling
Latency Calculation:
Based on queue delay (M/M/1 model)
High priority → low delay
Low priority → high delay
Packet Loss:
Low priority packets dropped first
High priority protected
📈 Dashboard Features

Real-time web dashboard built with:

Frontend: HTML, CSS, JavaScript
Backend: Flask
Displays:
Network topology visualization
Flow classification table
Priority queues
Bandwidth graph
Latency graph
Packet loss graph
Decision time graph
Controller logs

Updates every 600 ms

🔄 Modes of Operation
1. Conventional Mode
No classification
Equal bandwidth allocation
High latency & packet loss
2. ML QoS Mode
ML-based classification
Priority-based allocation
Reduced latency
3. Hybrid QoS Mode
Heuristic + ML classification
Same performance as ML
Faster decision time
📊 Key Results
🎯 ML Accuracy: ~94%
⚡ Hybrid Accuracy: ~95%
⏱ Decision Time Reduced: ~40%
🎮 Gaming Latency Reduced: ~80%
📉 Packet Loss (Gaming): ~0%
🚀 How to Run the Project
1. Install Dependencies
pip install scikit-learn pandas numpy matplotlib seaborn flask joblib
2. Activate Virtual Environment (Windows)
.\venv\Scripts\Activate.ps1
3. Run ML Pipeline (if needed)
python ml_pipeline.py
4. Run the Web App
python app.py
5. Open Browser
http://127.0.0.1:5000
🧪 Demo Scenario
Enable:
Gaming
Streaming
Download
Set bandwidth to low (e.g., 6 Mbps)
Switch modes:
Conventional → ML → Hybrid
Observe:
Latency changes
Packet loss shift
Bandwidth allocation
Decision time
💡 Key Concepts Demonstrated
Flow-based traffic classification
Machine Learning in networking
QoS (Quality of Service)
Priority queuing
Congestion control
Hybrid decision systems
Real-time system simulation
🌍 Real-World Applications
Internet Service Providers (ISPs)
Corporate Networks
Cloud/Data Centers
5G Networks
Smart Cities / IoT Systems
⭐ Unique Features
ML + Hybrid classification
Real-time dashboard
Network congestion simulation
Latency & packet loss modeling
Decision time comparison
Multi-mode comparison (Conventional vs ML vs Hybrid)
Full-stack implementation
📌 Conclusion

NetQoS demonstrates how Machine Learning and Hybrid decision systems can improve network performance by:

Reducing latency for real-time applications
Minimizing packet loss
Allocating bandwidth intelligently
Handling congestion efficiently
