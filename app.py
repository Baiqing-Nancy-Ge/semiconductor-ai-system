"""Wafer Intelligence | Streamlit presentation layer."""
import json
import os
import re
import time
from pathlib import Path

import faiss
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Streamlit can retain an old imported module even after its resource cache expires.
import rag_system
if getattr(rag_system, "BACKEND_VERSION", None) != Path(rag_system.__file__).stat().st_mtime_ns:
    import importlib
    importlib.reload(rag_system)

from rag_system import dataset_answer, query_scope, DefectAlertAgent, GEMINI_MODEL, WaferRAG, file_sha256, row_to_text

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "semiconductor_wafer_defect_dataset.csv"
MODEL = ROOT / "best_model.pkl"
INDEX = ROOT / "rag_index"
FILES = [INDEX / "wafer.faiss", INDEX / "metadata.json"]
REPORT = ROOT / "benchmark.json"
BLUE, TEAL, RED = "#2369dc", "#00877c", "#d84252"
COLORS = [BLUE, TEAL, "#8155bf", "#d88612", "#477493"]
FIELDS = {
    "temperature_c": ("Temperature (°C)", "Process temperature"),
    "pressure_torr": ("Pressure (Torr)", "Chamber pressure"),
    "gas_flow_sccm": ("Gas Flow (sccm)", "Standard cubic centimeters per minute"),
    "etch_rate_nm_min": ("Etch Rate (nm/min)", "Material removed per minute"),
    "voltage_v": ("Voltage (V)", "Applied voltage"),
    "current_ma": ("Current (mA)", "Measured electrical current"),
}
NAMES = {k: v[0] for k, v in FIELDS.items()}
NAMES.update(wafer_id="Wafer ID", process_step="Process Step", defect_label="Defect Label")
PAGES = ["RAG Intelligent Q&A", "Process Monitoring", "ML Defect Prediction"]
st.set_page_config(page_title="Wafer Intelligence — Semiconductor AI Analytics Platform",
                   page_icon=":material/memory:", layout="wide")
st.html("""<style>
.stMainBlockContainer{max-width:1190px;padding:3.8rem 3% 2rem}
h1{font-size:1.48rem!important;letter-spacing:-.04em;padding:0!important}
h2,h3{font-size:1.07rem!important;padding:.2rem 0!important}
.stTabs [role=tablist]{gap:1.6rem}
.stTabs [role=tab] p{font-weight:600}
.stTabs [role=tabpanel]{padding-top:1rem}
.stMain [data-testid=stVerticalBlock]{gap:.75rem}
</style>""")


@st.cache_data
def dataset(version):
    return pd.read_csv(CSV), file_sha256(CSV)


@st.cache_resource
def pipeline(version):
    return joblib.load(MODEL)


@st.cache_resource
def retrieval(versions, digest):
    """Load the index once per version of the QA backend and dataset."""
    rag = WaferRAG(CSV, INDEX)
    if json.loads(FILES[1].read_text(encoding="utf8")).get("csv_sha256") != digest:
        raise ValueError("Index metadata does not match the original CSV.")
    rag.load()
    return rag


def original_index():
    # Invalidate old cached client methods when the backend changes during a hot reload.
    versions = tuple(p.stat().st_mtime_ns for p in [*FILES, ROOT / "rag_system.py"])
    return retrieval(versions, digest)


def chart(fig, height=260):
    fig.update_layout(template="plotly_white", colorway=COLORS, height=height,
                      font=dict(family="Arial", size=12, color="#45607c"),
                      margin=dict(l=12, r=24, b=12, t=24), hovermode="closest",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.04, yanchor="bottom"))
    fig.update_yaxes(gridcolor="#e8eef5", automargin=True)
    fig.update_xaxes(automargin=True)
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False})


def horizontal(values, height):
    fig = go.Figure(go.Bar(x=list(values.values()), y=list(values), orientation="h",
                           marker_color=[TEAL]+[BLUE]*(len(values)-1),
                           texttemplate="%{x:.5f}", textposition="outside", cliponaxis=False))
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(range=[min(0, min(values.values())), max(.01, max(values.values()))*1.3])
    chart(fig, height)


def report():
    try:
        result = json.loads(REPORT.read_text(encoding="utf8"))
        if result["sha256"] == digest and all(result.get(k) for k in
                ["models", "scan", "selected", "tree", "importance"]):
            return result
    except (OSError, ValueError, KeyError, TypeError):
        pass
    st.info("No matching evaluation snapshot. Run python benchmark.py to regenerate the report.")


def comparison(result, anomaly=None):
    metrics = pd.DataFrame(result["models"]).T
    if anomaly:
        metrics.loc["Isolation Forest"] = [anomaly[k] for k in metrics.columns]
    metrics.columns = ["Accuracy", "Precision", "Recall", "F1 Score"]
    st.dataframe(metrics.style.format("{:.2%}"), width="stretch")
    if not anomaly:
        fig = go.Figure()
        for name, row in metrics.iterrows():
            fig.add_bar(name=name, x=metrics.columns, y=row.tolist(),
                        texttemplate="%{y:.1%}", textposition="outside", cliponaxis=False)
        fig.update_yaxes(tickformat=".0%", range=[0, 1.2])
        chart(fig, 300)
        winner = metrics["F1 Score"].idxmax()
        st.info(f"Selected by F1 score · {winner}. Ties go to the first model in training order.")
    matrix = result["scan"][0]["confusion_matrix"]
    st.caption(f"Stratified 20% test split · {sum(map(sum, matrix)):,} wafers · "
               f"{sum(matrix[1])} labeled defective. Recall is highly sensitive to this small sample.")


def experiments():
    st.header("Anomaly Detection Performance")
    result = report()
    if not result:
        return
    scan = pd.DataFrame(result["scan"]).sort_values("false_positives")
    choice = result["selected"]
    st.caption(f"Offline Isolation Forest · Normal-only training · Recommended contamination {choice:.3f}. "
               "Minimize false positives within 5 percentage points of peak recall, breaking ties by precision.")
    value = st.select_slider("Inspect contamination", sorted(scan.contamination.tolist()), value=choice)
    row = next(r for r in result["scan"] if r["contamination"] == value)
    st.write(f"Precision **{row['precision']:.2%}** · Recall **{row['recall']:.2%}** · "
             f"F1 **{row['f1']:.4f}** · False positives **{row['false_positives']}** · "
             f"False negatives **{row['false_negatives']}**")
    a, b = st.columns(2)
    with a.container():
        st.subheader("Confusion Matrix")
        fig = go.Figure(go.Heatmap(z=row["confusion_matrix"], texttemplate="%{z}",
                                  textfont_size=19, colorscale="Blues", showscale=False,
                                  x=["Predicted normal", "Predicted defect"],
                                  y=["Actual normal", "Actual defect"], xgap=4, ygap=4))
        fig.update_yaxes(autorange="reversed")
        chart(fig)
    with b.container():
        st.subheader("Recall vs. False Positives")
        groups = scan.groupby(["false_positives","recall"]).contamination.apply(
            lambda s: " / ".join(map(str,s))).reset_index()
        fig = go.Figure(go.Scatter(x=groups.false_positives, y=groups.recall,
            mode="lines+markers+text", text=groups.contamination, textposition="top center",
            marker=dict(size=11, color=BLUE)))
        fig.update_xaxes(title="False positives", range=[0, scan.false_positives.max()*1.18])
        fig.update_yaxes(tickformat=".0%", range=[-.1,1.2])
        chart(fig)
    table = scan.drop(columns="confusion_matrix").copy()
    table.columns = [c.replace("_"," ").title() for c in table]
    st.dataframe(table, hide_index=True, width="stretch")
    st.subheader(f"Detection comparison · contamination {value:g}")
    comparison(result, row)


def evidence(records):
    if not records:
        st.info("No matching records in the retrieved set.")
        return
    table = pd.DataFrame([r["row"] for r in records]).rename(columns=NAMES)
    table.insert(1, "Similarity Score", [r["score"] for r in records])
    st.dataframe(table, hide_index=True, width="stretch")
    with st.expander("Record text · English details and original source"):
        for r in records:
            st.write(row_to_text(pd.Series(r["row"])))
            st.text(r["text"])


def choose(question):
    st.session_state.question = question


def diagnose(stage, start, error=None):
    """Log only timing and allowlisted diagnostics, never payloads or exception text."""
    info = f"[RAG pid={os.getpid()}] {stage} elapsed={time.perf_counter()-start:.2f}s"
    if error is not None:
        code = getattr(error, "code", None)
        status = int(code) if isinstance(code, int) and 100 <= code <= 599 else None
        reason = {
            400: "invalid request", 401: "authentication", 403: "access denied",
            404: "model or endpoint not found", 429: "quota or rate limit",
            503: "service unavailable", 504: "deadline exceeded",
        }.get(status, "request failed")
        if isinstance(error, TimeoutError) or "timeout" in type(error).__name__.lower():
            reason = "client timeout"
        info += f" error={type(error).__name__} http={status or 'n/a'} reason={reason}"
        details = str(error).lower()
        flags = ("quota", "rate_limit_exceeded", "requestsperday", "requestsperminute",
                 "tokensperminute", "api_key_invalid", "invalid api key", "leaked",
                 "expired", "blocked", "not supported", "resource_exhausted",
                 "permission_denied", "unavailable", "overloaded", "high demand",
                 "empty gemini response", "ssl", "certificate", "proxy", "dns", "event loop")
        info += " flags=" + ",".join(flag for flag in flags if flag in details)
    print(info, flush=True)


def gemini_key():
    """Resolve server credentials without putting them into client or session state."""
    try:
        secret = st.secrets["GEMINI_API_KEY"]
    except (OSError, KeyError):
        secret = None
    if isinstance(secret, str) and secret.strip():
        return secret.strip(), "Streamlit Secrets"
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return key, "environment" if key else "missing"


def session_answer(rag, question, records, k, api_key, summary):
    """Reuse successful answers only in this browser session, never cache credentials."""
    cache = st.session_state.setdefault("qa_answers", {})
    key = (GEMINI_MODEL, (ROOT / "rag_system.py").stat().st_mtime_ns, digest,
           question, k, tuple(summary), tuple(json.dumps(item["row"], sort_keys=True) for item in records))
    saved = cache.get(key)
    if saved and time.monotonic() - saved[0] < 900:
        return saved[1], True
    raw = rag.generate(question, records, "gemini", api_key=api_key, summary=summary)
    answer = json.loads(raw)
    # Discard malformed responses before caching. Measurements belong to Pandas.
    for field, limit, words in (("insight", 2, 45), ("next_step", 1, 25)):
        value = answer.get(field) if isinstance(answer, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Incomplete Gemini response")
        value = " ".join(value.split())
        if (re.search(r"\d", value) or len(value.split()) > words
                or len(re.split(r"(?<=[.!?])\s+", value)) > limit):
            raise ValueError("Invalid Gemini commentary")
        answer[field] = value
    cache[key] = (time.monotonic(), answer)
    if len(cache) > 8:
        del cache[min(cache, key=lambda item: cache[item][0])]
    return answer, False


def retrieved_summary(question, records):
    """Describe only the rows shown in Retrieved Evidence, without another query."""
    sample = pd.DataFrame([item["row"] for item in records])
    labels = pd.to_numeric(sample["defect_label"], errors="coerce")
    steps = sample["process_step"].value_counts()
    processes = ", ".join(f"{step} ({n})" for step, n in steps.items())
    lines = [
        f"**{len(sample)} {'wafer' if len(sample) == 1 else 'wafers'} retrieved** · "
        f"Normal **{labels.eq(0).sum()}** · Defective **{labels.eq(1).sum()}**",
        f"**Process steps** · {processes}",
    ]

    patterns = {
        "temperature_c": r"temperatures?|temp|thermal|°c",
        "pressure_torr": r"pressures?|torr",
        "gas_flow_sccm": r"gas|flow|sccm",
        "etch_rate_nm_min": r"etch(?:ing)? rates?|nm/min",
        "voltage_v": r"voltages?|volts?",
        "current_ma": r"currents?|ma",
    }
    text = re.sub(r"[-_]+", " ", question.casefold())
    fields = [field for field, pattern in patterns.items() if re.search(rf"\b(?:{pattern})\b", text)]
    if re.search(r"\b(?:which wafers|wafer ids?|list (?:the )?(?:defective |normal )?wafers)\b", text):
        lines.append("**Wafer IDs** · " + ", ".join(sample["wafer_id"].astype(str)))
    elif not fields and not re.search(r"\b(?:which steps|which process|list process steps)\b", text):
        fields = ["temperature_c", "pressure_torr"]
    for field in fields:
        if field not in sample:
            continue
        values = pd.to_numeric(sample[field], errors="coerce").dropna()
        if values.empty:
            continue
        stats = f"{values.iloc[0]:.2f}" if len(values) == 1 else (
            f"Mean **{values.mean():.2f}** · Range {values.min():.2f}–{values.max():.2f}"
        )
        lines.append(f"**{NAMES[field]}** · {stats}")
    return lines


def investigation():
    api_key, key_source = gemini_key()
    if st.session_state.get("qa_key_source") != key_source:
        print(f"[RAG pid={os.getpid()}] Gemini credential source={key_source}", flush=True)
        # Drop a previously displayed failure when credentials become available.
        if st.session_state.get("last_run", {}).get("error"):
            st.session_state.pop("last_run", None)
        st.session_state.qa_key_source = key_source
    unavailable = "AI answers are temporarily unavailable. Record search and statistics still work."
    st.subheader("Investigate wafer history")
    with st.form("ask_form",border=False):
        left,right = st.columns([6,1])
        question = left.text_input("Question", key="question", label_visibility="collapsed",
                                   placeholder="Ask about a process step, sensor reading or defect…").strip()
        ask = right.form_submit_button("Ask", type="primary", width="stretch", icon=":material/search:")
    st.caption("Suggested Questions")
    suggestions = [
        ("Defect conditions","What process conditions do the retrieved defective wafers share?"),
        ("Pressure patterns","How does pressure vary among retrieved defective wafers?"),
        ("Etching records","Which etching records are relevant and what are their conditions?"),
        ("Next checks","Which manufacturing conditions should engineers investigate further?")]
    with st.container(horizontal=True, gap="small"):
        for title,q in suggestions:
            st.button(title, help=q, on_click=choose, args=(q,))
    output = st.container()
    with st.expander("Advanced Settings"):
        control,technical = st.columns([1,2])
        k = control.slider("Top-K", 1, 20, 5)
        try:
            rag = original_index()
            technical.caption(f"Embedding Model · {rag.model_name.split('/')[-1]} · {rag.index.d} dimensions  "
                              f"\nRetrieval · FAISS {type(rag.index).__name__} · Generation · {GEMINI_MODEL.split('/')[-1]}")
        except (ValueError, OSError, RuntimeError):
            rag = None
            technical.warning("Index unavailable. CSV statistics still work.")
    message = output.empty()
    if ask and not question:
        output.warning("Enter a question first.")
    if ask and question:
        start = time.perf_counter()
        labels, steps = query_scope(question, df.process_step.unique())
        exact = dataset_answer(question, df, labels, steps, NAMES)
        run = dict(query=question, digest=digest, k=k, records=[], answer=exact, exact=exact is not None)
        if not run["exact"]:
            stage, stage_start = "retrieval", start
            try:
                if rag is None:
                    raise ValueError("Missing index")
                message.caption("Searching wafer history…")
                run["records"], run["total"] = rag.retrieve_qa(question,k,labels,steps)
                run["comparison"] = len(labels) == 2
                diagnose(f"retrieval records={len(run['records'])}", start)
                if run["records"]:
                    run["summary"] = retrieved_summary(question, run["records"])
                if api_key and run["records"]:
                    stage, stage_start = f"Gemini model={GEMINI_MODEL} source={key_source}", time.perf_counter()
                    message.caption("Preparing answer…")
                    run["answer"], cached = session_answer(rag, question, run["records"], k, api_key, run["summary"])
                    diagnose("answer cache hit" if cached else stage + " success", stage_start)
                elif not api_key:
                    diagnose("Gemini skipped (no server key)", start)
            except Exception as exc:
                diagnose(stage, stage_start, exc)
                run["error"] = (unavailable if run["records"] else
                                "Retrieval failed. Check MiniLM availability and index files.")
        run["time"] = time.perf_counter()-start
        st.session_state.last_run = run
    run = st.session_state.get("last_run")
    if not run or run["query"] != question or run.get("digest") != digest:
        if not api_key:
            message.caption(unavailable)
        return
    records = run["records"]
    if run["exact"]:
        message.caption(f"Calculated from the original CSV · {run['time']:.2f} s")
        output.subheader("Answer")
        output.markdown(run["answer"])
        return
    message.caption(f"{len(records)} of {run.get('total', 0):,} matching records · Top-{run['k']} · {run['time']:.2f} s")
    with output:
        if run.get("error") and not records:
            st.warning(run["error"])
        if run.get("comparison") and records:
            if len({r["row"]["defect_label"] for r in records}) < 2:
                st.warning("Only one class is available in this result. A comparison requires both classes and Top-K ≥ 2.")
            else:
                st.caption("Comparison includes at least one record from each class.")
        if records:
            answer = run["answer"] if isinstance(run["answer"], dict) else None
            st.subheader("AI Answer" if answer else "Data Summary")
            st.caption("Statistics cover only the retrieved sample." if answer else
                       "AI answers are temporarily unavailable. Statistics cover only the retrieved sample.")
            for line in run.get("summary") or retrieved_summary(run["query"], records):
                st.markdown(line)
            if answer:
                st.markdown(f"**AI Insight** · {answer['insight']}")
                st.markdown(f"**Recommended Next Step** · {answer['next_step']}")
        elif not run.get("error"):
            st.info("No matching records. Try a different question.")
        if records:
            with st.expander(f"Retrieved Evidence · {len(records)}"):
                evidence(records)


@st.cache_resource
def demo_index():
    # Synthetic history only. Never call build() or load() on this instance.
    demo = WaferRAG("synthetic.csv", "synthetic-memory")
    rows = [dict(wafer_id=f"DEMO-{i}", process_step="Etching", temperature_c=440+i,
                 pressure_torr=760+i, gas_flow_sccm=100+i, etch_rate_nm_min=95+i,
                 defect_label=1) for i in range(1,7)]
    demo.records = [dict(row=r, text=row_to_text(pd.Series(r))) for r in rows]
    vectors = demo._get_model().encode([r["text"] for r in demo.records],
                                       normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    demo.index = faiss.IndexFlatIP(vectors.shape[1])
    demo.index.add(vectors)
    return demo


def warning_records(data, step, size, source):
    # Assign batches before filtering defects. A partial final batch counts as latest.
    rows = data.loc[data.process_step.astype(str) == step]
    batch = (rows.reset_index(drop=True).index // size) + 1
    latest = batch[-1]
    last = rows.iloc[(latest - 1) * size:]
    count = int(last.defect_label.sum())
    st.markdown(f"**{step}** · {source} · Batch {latest}　 |　 "
                f"Latest Defect Rate **:red[{count / len(last):.2%}]**　 |　 "
                f"Defective Wafers **{count} / {len(last)}**")

    with st.expander(f"View Defective Wafer Records · {step}", expanded=False):
        mask = (batch >= latest - 2) & rows.defect_label.eq(1).to_numpy()
        records = rows.loc[mask].reindex(columns=["wafer_id", *FIELDS]).rename(columns=NAMES)
        records.insert(1, "Batch", batch[mask])
        st.caption(f"{source} · Batches {latest - 2}–{latest} · {len(records)} defective wafers")
        st.dataframe(records, hide_index=True, width="stretch",
                     column_config={NAMES[c]: st.column_config.NumberColumn(format="%.2f")
                                    for c in FIELDS if c in rows and pd.api.types.is_numeric_dtype(rows[c])})


def monitoring():
    source = st.radio("Data source", ["Original Dataset","Synthetic Demo Data","Upload CSV"], horizontal=True)
    a,b,action = st.columns([2,2,1.25],vertical_alignment="center")
    size = a.slider("Batch Size", 2,100,10)
    threshold = b.slider("Defect Rate Threshold", 0,50,5, format="%d%%")/100
    identity = digest
    data = df
    if source == "Synthetic Demo Data":
        st.warning("Synthetic Demo Data · Generated batches and separate synthetic history. Excluded from all evaluations.")
        import numpy as np
        data = pd.DataFrame([(step,int(step=="Etching" and i < int(size*rate)+1))
                             for step in df.process_step.unique() for rate in (.55,.68,.8)
                             for i in range(size)], columns=["process_step","defect_label"])
        # Reproducible simulated readings, independent of the saved index and model.
        rng = np.random.default_rng(42)
        data["wafer_id"] = [f"SIM-{i:04d}" for i in range(1, len(data) + 1)]
        for field in FIELDS:
            if field in df:
                data[field] = rng.normal(df[field].mean(), df[field].std(), len(data))
    elif source == "Upload CSV":
        upload = st.file_uploader("CSV with process_step and defect_label", type="csv")
        if not upload:
            return
        identity = upload.file_id
        data = pd.read_csv(upload, dtype={"wafer_id": "string"})
        if data.empty or not {"process_step","defect_label"} <= set(data) or data.process_step.isna().any():
            st.error("Provide nonempty records with process_step and defect_label.")
            return
        data.defect_label = data.defect_label.astype(str).str.strip().str.lower().map(
            {"1":1,"0":0,"1.0":1,"0.0":0,"yes":1,"no":0,"true":1,"false":0})
        if data.defect_label.isna().any():
            st.error("Use binary defect labels (0/1, yes/no or true/false).")
            return
    st.caption("A step triggers a warning when all three latest batches exceed the threshold. "
               "Records follow file order, including any partial final batch.")
    signature = (source,identity,size,threshold)
    agent = DefectAlertAgent(CSV, WaferRAG(CSV,INDEX),size,threshold)
    if action.button("Run Warning Scan",type="primary",width="stretch"):
        st.session_state.history = {}
        st.session_state.scan = (signature, agent._recent_batch_rates(data))
    previous,rates = st.session_state.get("scan",(None,None))
    if previous != signature:
        if previous:
            st.caption("Settings changed. Run a new scan to update the results.")
        return
    alerts = [s for s,r in rates.items() if len(r)==3 and min(r)>threshold]
    if alerts:
        st.error("Warning · " + ", ".join(alerts) + f" exceeded {threshold:.0%} in three consecutive batches.")
        for step in alerts:
            warning_records(data, step, size, source)
    if not alerts:
        if any(len(r)<3 for r in rates.values()):
            st.info("No warnings. Some steps have fewer than three batches.")
        else:
            st.success("Normal · No process step triggered the three-batch rule.")
    batches = ["Batch 1","Batch 2","Latest"]
    fig = go.Figure()
    rows = []
    for step,r in rates.items():
        values = [None]*(3-len(r))+r
        fig.add_scatter(x=batches,y=values,name=step,mode="lines+markers",marker_size=9,
                        hovertemplate="%{y:.2%}<extra>%{fullData.name}</extra>")
        status = "Warning" if step in alerts else "Normal" if len(r)==3 else "Insufficient data"
        rows.append([step,status]+["—" if v is None else f"{v:.2%}" for v in values])
    fig.add_hline(y=threshold,line_dash="dash",line_color=RED,annotation_text=f"Threshold {threshold:.0%}")
    fig.update_yaxes(tickformat=".1%",range=[-.025, max(threshold,max(map(max,rates.values())))+.09])
    fig.update_layout(hovermode="x unified")
    plot,table = st.columns([1,1.1])
    with plot:
        st.subheader("Recent Batch Defect Rates")
        chart(fig,255)
        st.caption("Hover to compare overlapping rates.")
    table.subheader("Process Health Table")
    health = pd.DataFrame(rows,columns=["Process Step","Status",*batches])
    styles = {"Normal":"background-color:#d6f6ec;color:#086950","Warning":"background-color:#ffe1e4;color:#b82439"}
    table.dataframe(health.style.apply(lambda s:s.map(styles).fillna(""),subset=["Status"]),
                 hide_index=True,width="stretch")
    for step in alerts:
        st.markdown(f"**{step}** · " + " → ".join(f"{v:.2%}" for v in rates[step]))
        st.write("Check inspection labels, chamber logs and recipe changes across the affected batches.")
        with st.expander(f"Related history · {step} · {source}"):
            if source == "Upload CSV":
                matching = data[(data.process_step.astype(str)==step) & (data.defect_label==1)]
                st.caption("Latest labeled defects in this upload only.")
                st.dataframe(matching.tail(5), hide_index=True)
            else:
                try:
                    history = st.session_state.history
                    if step not in history:
                        with st.spinner("Finding related history…"):
                            agent.rag = demo_index() if source=="Synthetic Demo Data" else original_index()
                            history[step] = agent._supplementary_records(step)
                    evidence(history[step])
                except Exception:
                    st.warning("Matching history unavailable. Check the embedding model and index.")


def prediction():
    bundle = pipeline(MODEL.stat().st_mtime_ns)
    model = bundle["pipeline"]
    features = model.named_steps["preprocessor"].transformers_[0][2]
    a,b = st.columns([1.1,1])
    with a.container():
        st.subheader("Manufacturing Parameters")
        presets = st.columns(2)
        for label,name in enumerate(["Normal sample","Defective sample"]):
            if presets[label].button(name,width="stretch"):
                sample = df[df.defect_label==label].iloc[0]
                for key in features:
                    st.session_state[key] = float(sample[key])
                st.session_state.process_step = sample.process_step
                st.session_state.origin = f"{name} · Wafer {sample.wafer_id}"
        st.caption("Starting values · "+st.session_state.get("origin","Dataset medians"))
        with st.form("model_inputs",border=False):
            values = {}
            for i,key in enumerate(features):
                if i%2==0:
                    cols = st.columns(2)
                values[key] = cols[i%2].number_input(NAMES[key], value=None if key in st.session_state else float(df[key].median()),
                                                    step=.1,format="%.4f",key=key,help=FIELDS[key][1])
            values["process_step"] = st.selectbox("Process Step",sorted(df.process_step.unique()),
                                                  key="process_step",help="Manufacturing operation encoded by the saved pipeline.")
            st.form_submit_button("Predict",type="primary",width="stretch",icon=":material/analytics:")
        st.caption("Select a preset for an instant score. After editing, press Predict to update the result.")
    with b.container():
        st.subheader("Prediction")
        st.caption("Saved model · "+bundle["model_name"])
        if None in values.values():
            st.info("Complete all fields to score this wafer.")
        else:
            x = pd.DataFrame([values])
            label = int(model.predict(x)[0])
            score = float(model.predict_proba(x)[0,1])
            fig = go.Figure(go.Indicator(mode="gauge+number",value=score,number={"valueformat":".4f"},
                title={"text":"Model Defect Score","font":{"size":16}},
                gauge={"axis":{"range":[0,1],"dtick":.25},"borderwidth":0,"bgcolor":"#e4ecf7",
                       "bar":{"color":RED if label else TEAL},"threshold":{"value":.5,"line":{"color":"#14335a","width":3}}}))
            chart(fig,210)
            if label:
                st.error("Predicted Class · Defective")
                st.write("Recommended Action · Request inspection and review the process log.")
            else:
                st.success("Predicted Class · Normal")
                st.write("Recommended Action · Continue scheduled quality checks.")
            st.caption("Training used SMOTE. This uncalibrated score is not a production defect probability.")
    result = report()
    if result:
        with st.container():
            st.subheader("Global Feature Importance · "+result["tree"])
            st.caption("Offline tree model · Global ranking only. It does not explain this wafer’s prediction or establish causation.")
            ranked = sorted(result["importance"].items(),key=lambda pair:-pair[1])
            horizontal({NAMES.get(k.removeprefix("numeric__"),k.replace("categorical__process_step_","Step · ")):v
                        for k,v in ranked},330)
        with st.expander("Model Details"):
            st.subheader("Model Performance Comparison")
            comparison(result)
            experiments()


try:
    df,digest = dataset(CSV.stat().st_mtime_ns)
except (OSError, ValueError):
    st.error("Unable to read the wafer dataset. Check the project CSV.")
    st.stop()
brand,summary = st.columns([1.7,3.2],vertical_alignment="center")
brand.title("Wafer Intelligence")
summary.caption(f"Wafer Records **{len(df):,}** · Defective Wafers **{df.defect_label.sum():,}** · "
                f"Defect Rate **{df.defect_label.mean():.2%}**")
for tab,view in zip(st.tabs(PAGES),[investigation,monitoring,prediction]):
    with tab:
        try:
            view()
        except FileNotFoundError as exc:
            st.error(f"Required file missing · {Path(exc.filename).name if exc.filename else 'Check project assets'}")
        except Exception as exc:
            st.error(f"Unable to load this view ({type(exc).__name__}). Check the data and saved artifacts.")
            import traceback
            traceback.print_exc()
