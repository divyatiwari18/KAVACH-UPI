# 🛡️ KavachUPI — Real-Time AI & Rule-Engine Fraud Shield

**Sub-50ms Anomaly Detection, Mule Ring Graph Analytics & Explainable Risk Scoring for UPI Micro-Transactions.**

## 🚀 Live Demo
🔗 **[Click Here to Launch Live Dashboard](https://your-app-link.streamlit.app)** *(Update this link after deploying)*

## 🎯 Key Features
- **Hybrid Two-Stage Detection:** Combines deterministic rules (`<2ms`) with a regularized Gradient Descent ML model (`<15ms`).
- **Zero-Friction Tri-State Routing:** Routes transactions into `ALLOW` (<0.30), `STEP-UP OTP` (0.30–0.70), or `BLOCK & FREEZE` (>0.70) to prevent false-positive customer friction.
- **Explainable AI (XAI):** Real-time local feature attribution showing exact risk drivers per transaction.
- **Mule Ring Graph Analytics:** Uses `NetworkX` to detect fan-in smurfing patterns across accounts.
- **Cryptographic Audit Ledger:** Generates chained SHA-256 hashes per decision for RBI/NPCI auditability.

## 🛠️ Tech Stack & AI Tools Used
- **Core Stack:** Python 3.11, Streamlit, NumPy, Pandas, NetworkX, Matplotlib
- **Development & Ideation:** VS Code, Google AI Studio, ChatGPT, Lovable, Ollama

## 💻 Run Locally
```bash
git clone [https://github.com/](https://github.com/)<your-username>/KavachUPI.git
cd KavachUPI
pip install -r requirements.txt
python -m streamlit run kavach_enterprise.py