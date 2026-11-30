import time
import uuid
import hashlib
from collections import deque
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import streamlit as st

# ---------------------------------------------------------
# 1. PAGE CONFIG & CUSTOM FINTECH SOC STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="KavachUPI | Enterprise Fraud SOC",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    /* Main Dark Background */
    .stApp {
        background: radial-gradient(circle at top right, #0f172a 0%, #070b14 100%);
        color: #f8fafc;
    }
    /* Top Header Banner */
    .hero-banner {
        background: linear-gradient(90deg, rgba(15,23,42,0.95) 0%, rgba(30,41,59,0.85) 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-left: 5px solid #38bdf8;
        padding: 18px 24px;
        border-radius: 12px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-sub {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-top: 4px;
    }
    .live-pill {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.4);
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    /* Custom Metric Cards */
    .kpi-card {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.25);
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #f8fafc;
    }
    /* Decision Status Badges */
    .badge-allow { color: #34d399; }
    .badge-otp   { color: #fbbf24; }
    .badge-block { color: #f87171; }

    /* XAI Alert Box */
    .xai-box {
        background: rgba(30, 41, 59, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 10px;
        padding: 14px 18px;
        margin: 14px 0;
        font-size: 0.9rem;
    }
    /* Panel Container */
    .panel-header {
        font-size: 1.05rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 12px;
        padding-bottom: 6px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.15);
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. PURE-NUMPY ENTERPRISE ML ENGINE
# ---------------------------------------------------------
class PureNumpyFraudModel:
    def __init__(self, lr=0.15, epochs=600, l2=0.01):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.weights = None
        self.bias = 0.0
        self.mean = None
        self.std = None

    def _expand_features(self, X):
        amt_ratio = X[:, 0]
        is_odd_hr = np.isin(X[:, 1].astype(int), [0, 1, 2, 3, 4, 23]).astype(float)
        new_dev = X[:, 2]
        vel = X[:, 3]
        geo = X[:, 4] / 100.0
        interaction = new_dev * np.log1p(amt_ratio)
        return np.column_stack([np.log1p(amt_ratio), is_odd_hr, new_dev, vel, geo, interaction])

    def fit(self, X, y):
        Phi = self._expand_features(X)
        self.mean = Phi.mean(axis=0)
        self.std = Phi.std(axis=0) + 1e-8
        Phi_norm = (Phi - self.mean) / self.std

        n, d = Phi_norm.shape
        self.weights = np.zeros(d)
        self.bias = -2.5

        pos_weight = (n - y.sum()) / max(y.sum(), 1)
        sample_weights = np.where(y == 1, pos_weight * 0.6, 1.0)

        for _ in range(self.epochs):
            z = np.clip(Phi_norm @ self.weights + self.bias, -20, 20)
            preds = 1.0 / (1.0 + np.exp(-z))
            error = (preds - y) * sample_weights
            dw = (Phi_norm.T @ error) / n + self.l2 * self.weights
            db = error.mean()
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict_proba(self, X):
        Phi = self._expand_features(X)
        Phi_norm = (Phi - self.mean) / self.std
        z = np.clip(Phi_norm @ self.weights + self.bias, -20, 20)
        return 1.0 / (1.0 + np.exp(-z))


def compute_roc_auc(y_true, y_scores):
    desc_idx = np.argsort(y_scores)[::-1]
    y_true = y_true[desc_idx]
    tps = np.cumsum(y_true)
    fps = np.cumsum(1 - y_true)
    tpr = tps / max(tps[-1], 1)
    fpr = fps / max(fps[-1], 1)
    return float(np.trapezoid(tpr, fpr))


@st.cache_resource
def build_enterprise_model():
    rng = np.random.default_rng(42)
    n_samples = 10000
    rows = []

    for _ in range(n_samples):
        is_fraud = 1 if rng.random() < 0.04 else 0
        if is_fraud == 0:
            amt_ratio = float(rng.lognormal(mean=0.0, sigma=0.4))
            hour = int(rng.choice(range(7, 23)))
            is_new_device = 1 if rng.random() < 0.03 else 0
            tx_vel_5m = int(rng.choice([1, 2, 3], p=[0.8, 0.15, 0.05]))
            geo_kmph = float(rng.uniform(0, 60))
        else:
            amt_ratio = float(rng.uniform(3.5, 15.0))
            hour = int(rng.choice([0, 1, 2, 3, 4, 23]))
            is_new_device = 1 if rng.random() < 0.78 else 0
            tx_vel_5m = int(rng.integers(4, 12))
            geo_kmph = float(rng.choice([15, 650, 900]))
        rows.append([amt_ratio, hour, is_new_device, tx_vel_5m, geo_kmph, is_fraud])

    data = np.array(rows, dtype=float)
    X, y = data[:, :5], data[:, 5]

    split = int(0.8 * n_samples)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    clf = PureNumpyFraudModel()
    clf.fit(X_train, y_train)

    probs = clf.predict_proba(X_test)
    preds = (probs >= 0.70).astype(int)

    tp = int(np.sum((preds == 1) & (y_test == 1)))
    fp = int(np.sum((preds == 1) & (y_test == 0)))
    fn = int(np.sum((preds == 0) & (y_test == 1)))

    metrics = {
        "roc_auc": round(compute_roc_auc(y_test, probs), 4),
        "precision": round(tp / max(tp + fp, 1), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "baseline": np.median(X_train, axis=0)
    }
    return clf, metrics


model, model_metrics = build_enterprise_model()

# ---------------------------------------------------------
# 3. STATE MANAGEMENT
# ---------------------------------------------------------
if "ledger" not in st.session_state:
    st.session_state.ledger = []
if "velocity_store" not in st.session_state:
    st.session_state.velocity_store = {}
if "user_avg_spend" not in st.session_state:
    st.session_state.user_avg_spend = {"debu@okicici": 450.0, "victim@oksbi": 1200.0}
if "mule_graph" not in st.session_state:
    st.session_state.mule_graph = nx.DiGraph()
if "last_hash" not in st.session_state:
    st.session_state.last_hash = "0" * 64
if "latest_attributions" not in st.session_state:
    st.session_state.latest_attributions = []

BLACKLISTED_VPAS = {"scammer@upi", "dark_mule@okaxis"}

# ---------------------------------------------------------
# 4. EXPLAINABILITY & PIPELINE ENGINE
# ---------------------------------------------------------
def compute_feature_attributions(x_arr, base_prob):
    baseline = model_metrics["baseline"]
    labels = [
        (0, "Spend Spike vs Avg"),
        (1, "Odd-Hour Window"),
        (2, "Unrecognized Device"),
        (3, "5-Min Burst Velocity"),
        (4, "Impossible Travel")
    ]
    contributions = []
    for idx, label in labels:
        perturbed = x_arr.copy()
        perturbed[0, idx] = baseline[idx]
        new_prob = float(model.predict_proba(perturbed)[0])
        delta = round((base_prob - new_prob) * 100, 1)
        if delta > 1.5:
            contributions.append((label, delta))
    contributions.sort(key=lambda x: x[1], reverse=True)
    return contributions[:4]


def process_upi_transaction(sender, receiver, amount, hour, is_new_device, geo_kmph):
    t0 = time.perf_counter()
    tx_id = f"UPI{uuid.uuid4().hex[:10].upper()}"

    now = time.time()
    q = st.session_state.velocity_store.setdefault(sender, deque())
    while q and now - q[0] > 300:
        q.popleft()
    q.append(now)
    tx_vel_5m = len(q)

    avg_spend = st.session_state.user_avg_spend.get(sender, 800.0)
    amt_ratio = round(amount / max(avg_spend, 1.0), 2)

    rule_triggered = None
    if receiver in BLACKLISTED_VPAS:
        rule_triggered = "RULE-01: NPCI Blacklisted VPA"
    elif geo_kmph > 500:
        rule_triggered = f"RULE-02: Impossible Travel ({int(geo_kmph)} km/h)"

    x_arr = np.array([[amt_ratio, hour, is_new_device, tx_vel_5m, geo_kmph]], dtype=float)
    ml_prob = float(model.predict_proba(x_arr)[0])

    st.session_state.mule_graph.add_edge(sender, receiver, amount=amount)
    in_deg = st.session_state.mule_graph.in_degree(receiver)
    mule_flag = in_deg >= 4

    final_score = ml_prob
    attributions = compute_feature_attributions(x_arr, ml_prob)
    reason_tags = [f"+{d}% {lbl}" for lbl, d in attributions]

    if rule_triggered:
        final_score = 0.99
        reason_tags.insert(0, rule_triggered)
        attributions.insert(0, (rule_triggered, 99.0))
    if mule_flag:
        final_score = max(final_score, 0.91)
        reason_tags.insert(0, f"GRAPH-01: Mule Fan-In ({in_deg} senders)")
        attributions.insert(0, (f"Mule Ring Fan-In ({in_deg} accounts)", 91.0))

    if final_score < 0.30:
        decision = "ALLOW"
        if not reason_tags:
            reason_tags = ["Baseline Behavioral Match"]
    elif final_score < 0.70:
        decision = "STEP-UP OTP"
    else:
        decision = "BLOCK & FREEZE"

    payload_str = f"{st.session_state.last_hash}|{tx_id}|{sender}|{receiver}|{amount}|{decision}"
    audit_hash = hashlib.sha256(payload_str.encode()).hexdigest()
    st.session_state.last_hash = audit_hash

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    record = {
        "Tx ID": tx_id,
        "Sender": sender,
        "Receiver": receiver,
        "Amount": f"₹{amount:,.0f}",
        "Risk Score": round(final_score, 3),
        "Decision": decision,
        "Latency": f"{latency_ms} ms",
        "XAI Reason Codes": " | ".join(reason_tags),
        "Audit SHA-256": audit_hash[:16] + "..."
    }
    st.session_state.ledger.insert(0, record)
    st.session_state.latest_attributions = attributions
    return record

# ---------------------------------------------------------
# 5. HEADER BANNER & TABS
# ---------------------------------------------------------
st.markdown("""
<div class="hero-banner">
    <div>
        <div class="hero-title">🛡️ KavachUPI — Real-Time Fraud & Mule Intelligence</div>
        <div class="hero-sub">Sub-50ms Hybrid Rule + Gradient Descent ML Engine • Explainable AI (XAI) • SHA-256 Audit Ledger</div>
    </div>
    <div class="live-pill">● ENGINE ACTIVE | SLA &lt; 50ms</div>
</div>
""", unsafe_allow_html=True)

tab_soc, tab_graph, tab_bench = st.tabs([
    "🚨 Live SOC Command Center",
    "🕸️ Mule Ring Network Graph",
    "📈 Model Governance & TPS Benchmark"
])

# ---------------------------------------------------------
# TAB 1: LIVE SOC COMMAND CENTER
# ---------------------------------------------------------
with tab_soc:
    left, right = st.columns([1.05, 2.35], gap="large")

    with left:
        st.markdown('<div class="panel-header">⚡ Traffic & Attack Simulator</div>', unsafe_allow_html=True)
        
        if st.button("✅ Routine Merchant Payment (₹150)", use_container_width=True):
            process_upi_transaction("debu@okicici", "campus_cafe@okaxis", 150, 13, 0, 5)

        if st.button("⚠️ High-Value Travel Spend (₹4,200)", use_container_width=True):
            process_upi_transaction("debu@okicici", "airlines@okicici", 4200, 16, 1, 40)

        if st.button("🚨 3 AM Account Takeover + Geo Jump", use_container_width=True):
            process_upi_transaction("victim@oksbi", "cashout99@upi", 19500, 3, 1, 780)

        if st.button("🕸️ Execute 5-Node Mule Smurfing Ring", use_container_width=True):
            for idx in range(1, 6):
                process_upi_transaction(f"compromised_{idx}@upi", "kingpin_mule@okaxis", 4950, 2, 0, 10)

        if st.session_state.ledger:
            if st.button("🗑️ Reset Simulation Feed", use_container_width=True):
                st.session_state.ledger = []
                st.session_state.velocity_store = {}
                st.session_state.mule_graph = nx.DiGraph()
                st.session_state.latest_attributions = []
                st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="panel-header">🎛️ Custom Payload Injector</div>', unsafe_allow_html=True)
        with st.form("manual_tx"):
            s_in = st.text_input("Sender VPA", "debu@okicici")
            r_in = st.text_input("Receiver VPA", "merchant@upi")
            c_a, c_b = st.columns(2)
            amt_in = c_a.number_input("Amount (₹)", 1, 100000, 600)
            hr_in = c_b.slider("Hour (0-23)", 0, 23, 14)
            geo_in = st.slider("Travel Speed Since Last Tx (km/h)", 0, 1000, 15)
            dev_in = st.checkbox("Unrecognized Device Fingerprint")
            if st.form_submit_button("🚀 Inject Live Transaction", use_container_width=True):
                process_upi_transaction(s_in, r_in, amt_in, hr_in, int(dev_in), geo_in)

    with right:
        st.markdown('<div class="panel-header">📡 Real-Time Decision Telemetry</div>', unsafe_allow_html=True)

        if st.session_state.ledger:
            top = st.session_state.ledger[0]
            dec = top["Decision"]
            badge_cls = "badge-allow" if dec == "ALLOW" else ("badge-otp" if dec == "STEP-UP OTP" else "badge-block")

            # Custom Styled KPI Cards
            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(f'<div class="kpi-card"><div class="kpi-label">Latest Decision</div><div class="kpi-value {badge_cls}">{dec}</div></div>', unsafe_allow_html=True)
            k2.markdown(f'<div class="kpi-card"><div class="kpi-label">Risk Probability</div><div class="kpi-value">{top["Risk Score"]:.2f} <span style="font-size:0.9rem;color:#64748b">/ 1.00</span></div></div>', unsafe_allow_html=True)
            k3.markdown(f'<div class="kpi-card"><div class="kpi-label">Pipeline Latency</div><div class="kpi-value" style="color:#38bdf8">{top["Latency"]}</div></div>', unsafe_allow_html=True)
            k4.markdown(f'<div class="kpi-card"><div class="kpi-label">Audited Tx Count</div><div class="kpi-value">{len(st.session_state.ledger)}</div></div>', unsafe_allow_html=True)

            # XAI Explanation Banner
            st.markdown(f"""
            <div class="xai-box">
                <span style="color:#38bdf8;font-weight:700;">🔍 XAI Attribution ({top['Tx ID']}):</span>
                <span style="color:#f1f5f9;">{top['XAI Reason Codes']}</span><br>
                <span style="color:#94a3b8;font-size:0.8rem;">🔐 Immutable SHA-256 Chain Hash: <code>{top['Audit SHA-256']}</code></span>
            </div>
            """, unsafe_allow_html=True)

            # Visual Risk Factor Breakdown Bars (if risky)
            if st.session_state.latest_attributions:
                with st.expander("📊 View Feature Risk Attribution Breakdown", expanded=True):
                    for feat_name, pct in st.session_state.latest_attributions:
                        st.caption(f"{feat_name} (+{pct}%)")
                        st.progress(min(int(pct), 100))

            # Color-Styled Ledger Table
            df_ledger = pd.DataFrame(st.session_state.ledger)

            def highlight_decision(val):
                if val == "ALLOW":
                    return "background-color: rgba(16, 185, 129, 0.2); color: #34d399; font-weight: bold;"
                elif val == "STEP-UP OTP":
                    return "background-color: rgba(245, 158, 11, 0.2); color: #fbbf24; font-weight: bold;"
                elif val == "BLOCK & FREEZE":
                    return "background-color: rgba(239, 68, 68, 0.25); color: #f87171; font-weight: bold;"
                return ""

            styled_df = df_ledger.style.map(highlight_decision, subset=["Decision"])
            st.dataframe(styled_df, use_container_width=True, height=340, hide_index=True)

        else:
            st.markdown("""
            <div class="xai-box" style="text-align:center; padding: 45px 20px;">
                <h4 style="color:#e2e8f0; margin-bottom:8px;">Awaiting Live UPI Traffic</h4>
                <p style="color:#94a3b8; margin:0;">Click any scenario button on the left panel to test real-time sub-50ms fraud scoring, OTP step-up routing, and mule ring detection.</p>
            </div>
            """, unsafe_allow_html=True)

# ---------------------------------------------------------
# TAB 2: DARK-THEMED MULE RING GRAPH
# ---------------------------------------------------------
with tab_graph:
    st.markdown('<div class="panel-header">🕸️ Live Beneficiary Fan-In Graph (Mule Ring Isolation)</div>', unsafe_allow_html=True)
    G = st.session_state.mule_graph
    if G.number_of_nodes() > 0:
        fig, ax = plt.subplots(figsize=(10, 4.8))
        fig.patch.set_facecolor("#0b1120")
        ax.set_facecolor("#0b1120")

        pos = nx.spring_layout(G, seed=42, k=0.9)
        node_colors = ["#ef4444" if G.in_degree(n) >= 4 else "#38bdf8" for n in G.nodes()]
        node_sizes = [2200 if G.in_degree(n) >= 4 else 1400 for n in G.nodes()]

        nx.draw_networkx_edges(G, pos, edge_color="#64748b", arrows=True, arrowsize=18, width=1.8, ax=ax)
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, edgecolors="#f8fafc", linewidths=1.5, ax=ax)
        nx.draw_networkx_labels(G, pos, font_color="#f8fafc", font_size=8.5, font_weight="bold", ax=ax)

        edge_labels = {(u, v): f"₹{d['amount']:,.0f}" for u, v, d in G.edges(data=True)}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color="#fbbf24", font_size=7.5, bbox=dict(facecolor="#0f172a", edgecolor="none", alpha=0.8), ax=ax)

        ax.axis("off")
        st.pyplot(fig)
        st.caption("🔴 Red Node = Flagged Mule Aggregator (In-Degree ≥ 4)  |  🔵 Blue Node = Standard VPA  |  🟡 Edge Label = Transfer Amount")
    else:
        st.info("No network edges recorded yet. Go to Tab 1 and click **'Execute 5-Node Mule Smurfing Ring'** to visualize a mule network.")

# ---------------------------------------------------------
# TAB 3: MODEL GOVERNANCE & STRESS TEST
# ---------------------------------------------------------
with tab_bench:
    st.markdown('<div class="panel-header">📈 RBI/NPCI Model Governance & High-Throughput SLA Benchmark</div>', unsafe_allow_html=True)
    
    b1, b2, b3 = st.columns(3)
    b1.markdown(f'<div class="kpi-card"><div class="kpi-label">Validation ROC-AUC</div><div class="kpi-value" style="color:#34d399">{model_metrics["roc_auc"]}</div></div>', unsafe_allow_html=True)
    b2.markdown(f'<div class="kpi-card"><div class="kpi-label">Fraud Precision</div><div class="kpi-value" style="color:#38bdf8">{model_metrics["precision"]}</div></div>', unsafe_allow_html=True)
    b3.markdown(f'<div class="kpi-card"><div class="kpi-label">Fraud Recall (Catch Rate)</div><div class="kpi-value" style="color:#fbbf24">{model_metrics["recall"]}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🚀 Run 500-Transaction Concurrent Latency Stress Test", use_container_width=True):
        latencies = []
        sample_x = np.array([[1.2, 14, 0, 1, 10]], dtype=float)
        progress_bar = st.progress(0)
        for i in range(500):
            ts = time.perf_counter()
            _ = model.predict_proba(sample_x)
            latencies.append((time.perf_counter() - ts) * 1000)
            if (i + 1) % 50 == 0:
                progress_bar.progress((i + 1) / 500)

        p50 = round(float(np.percentile(latencies, 50)), 3)
        p99 = round(float(np.percentile(latencies, 99)), 3)
        st.success(f"✅ Completed 500 real-time inferences — **Median Latency (P50): {p50} ms** | **Tail Latency (P99): {p99} ms** (NPCI SLA Target: < 100 ms)")
        
        lat_df = pd.DataFrame({"Inference Latency (ms)": latencies[:100]})
        st.line_chart(lat_df, height=220)