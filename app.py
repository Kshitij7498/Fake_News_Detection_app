import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from src.data_loader import load_dataset, load_demo_dataset, prepare_dataset
from src.modeling import train_and_compare, predict_text
from src.database import init_db, save_prediction, get_history
from src.preprocessing import clean_text

st.set_page_config(page_title="VeriNews | Fake News Intelligence", page_icon="📰", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#172033; --muted:#68758b; --blue:#4263eb; --line:#e7ebf3; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:linear-gradient(135deg,#f7f9ff 0%,#f4f7fb 55%,#f8faff 100%); color:var(--ink); }
.block-container { padding-top:1.6rem; max-width:1440px; }
[data-testid="stSidebar"] { background:#101a31; }
[data-testid="stSidebar"] * { color:#edf2ff !important; }
.hero { padding:30px 34px; border-radius:22px; color:white; background:linear-gradient(120deg,#152342,#274b87 65%,#4263eb); box-shadow:0 14px 40px #263e751f; margin-bottom:22px; }
.hero h1 { font-family:Manrope,sans-serif; font-size:2.25rem; font-weight:800; margin:0 0 8px 0; color:white; }
.hero p { color:#dbe6ff; margin:0; font-size:1.02rem; }
.eyebrow { text-transform:uppercase; letter-spacing:2px; font-size:.72rem; font-weight:700; color:#a9c3ff; margin-bottom:10px; }
.panel { background:white; border:1px solid var(--line); border-radius:18px; padding:20px 22px; box-shadow:0 7px 24px #1b31500a; }
.metric-label { color:#748097; font-size:.82rem; font-weight:600; }
.metric-value { color:#172033; font-family:Manrope,sans-serif; font-size:1.7rem; font-weight:800; margin-top:4px; }
.section-title { font-family:Manrope,sans-serif; font-size:1.25rem; font-weight:800; margin:16px 0 12px; color:#172033; }
.small-muted { color:#77839a; font-size:.86rem; }
.result-real { background:#e9f8ef; border:1px solid #b8e7c8; border-radius:16px; padding:18px 20px; }
.result-fake { background:#fff0ef; border:1px solid #ffc8c3; border-radius:16px; padding:18px 20px; }
.result-title { font-family:Manrope,sans-serif; font-size:1.7rem; font-weight:800; }
.stButton>button { border-radius:10px; border:0; background:#4263eb; color:white; font-weight:700; padding:.65rem 1.15rem; }
.stButton>button:hover { background:#304fc9; color:white; }
div[data-testid="stMetric"] { background:white; border:1px solid var(--line); padding:15px 17px; border-radius:15px; }
hr { border-color:#e8edf5; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

init_db()
if "trained" not in st.session_state:
    st.session_state.trained = None
if "dataset_info" not in st.session_state:
    st.session_state.dataset_info = None

with st.sidebar:
    st.markdown("## 📰 VeriNews")
    st.caption("AI-powered news screening")
    page = st.radio("NAVIGATION", ["Overview", "Detect News", "Model Lab", "Prediction History", "About"])
    st.divider()
    st.markdown("### Dataset")
    uploaded = st.file_uploader("Upload a labeled CSV", type=["csv"], help="Combined CSV needs text/content and label columns. Or upload ISOT True.csv / Fake.csv separately in one ZIP is not supported.")
    use_demo = st.toggle("Use built-in demo dataset", value=True)
    if st.button("Train / Load Models", use_container_width=True):
        try:
            if uploaded is not None:
                raw = pd.read_csv(uploaded)
                data, info = prepare_dataset(raw)
            elif use_demo:
                data = load_demo_dataset()
                info = {"source":"Built-in illustrative demo corpus"}
            else:
                st.error("Upload a labeled dataset or enable the demo dataset.")
                data, info = None, None
            if data is not None:
                with st.spinner("Preprocessing text and comparing models..."):
                    st.session_state.trained = train_and_compare(data)
                    st.session_state.dataset_info = info
                st.success("Models trained successfully.")
        except Exception as e:
            st.error(f"Training failed: {e}")

if st.session_state.trained is None:
    try:
        demo = load_demo_dataset()
        with st.spinner("Preparing demonstration models..."):
            st.session_state.trained = train_and_compare(demo)
            st.session_state.dataset_info = {"source":"Built-in illustrative demo corpus"}
    except Exception as e:
        st.error(f"Could not initialize demo models: {e}")
        st.stop()

bundle = st.session_state.trained
metrics = bundle["metrics"]
best_name = bundle["best_model_name"]
best_score = metrics.loc[metrics["Model"] == best_name, "Accuracy"].iloc[0]

st.markdown("""
<div class="hero">
  <div class="eyebrow">NLP • MACHINE LEARNING • RESPONSIBLE AI</div>
  <h1>VeriNews Intelligence</h1>
  <p>Screen news articles for linguistic patterns associated with misinformation.</p>
</div>
""", unsafe_allow_html=True)

if st.session_state.dataset_info and "demo" in st.session_state.dataset_info.get("source","").lower():
    st.warning("Demo mode: the built-in illustrative dataset is only for demonstrating the application workflow. Its scores are not evidence of real-world fake-news detection accuracy. Train with a properly sourced, representative dataset before presenting results as project findings.")

if page == "Overview":
    st.markdown("### Project overview")
    st.write("An end-to-end text classification workflow: data preparation, NLP feature extraction, model comparison, prediction and evaluation.")
    c1,c2,c3,c4 = st.columns(4)
    for col, label, value in [
        (c1,"Models compared",str(len(metrics))),
        (c2,"Selected model",best_name),
        (c3,"Test accuracy",f"{best_score:.1%}"),
        (c4,"Dataset records",f"{bundle['dataset_size']:,}")
    ]:
        with col:
            st.markdown(f'<div class="panel"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Model performance snapshot</div>', unsafe_allow_html=True)
    chart = px.bar(metrics.sort_values("F1-score", ascending=True), x="F1-score", y="Model", orientation="h", color="F1-score", range_x=[0,1], color_continuous_scale="Blues", text_auto=".2f")
    chart.update_layout(height=340, margin=dict(l=10,r=10,t=10,b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False)
    st.plotly_chart(chart, use_container_width=True)
    st.info("A model confidence score is an estimate produced by the classifier. It does not establish that a claim is factually true or false.")

elif page == "Detect News":
    st.markdown("### Analyze a news article")
    st.markdown('<div class="small-muted">Paste an English-language headline or article. Longer context generally provides more useful text features.</div>', unsafe_allow_html=True)
    with st.form("prediction_form"):
        headline = st.text_input("Headline (optional)", placeholder="Enter the news headline")
        article = st.text_area("News content", height=240, placeholder="Paste the full article text here...")
        selected_model = st.selectbox("Classification model", options=bundle["models"].keys(), index=list(bundle["models"].keys()).index(best_name))
        submitted = st.form_submit_button("Analyze article", use_container_width=True)
    if submitted:
        text_input = (headline + " " + article).strip()
        if len(text_input.split()) < 5:
            st.error("Please enter at least five words so the model has text to analyze.")
        else:
            result = predict_text(text_input, bundle["models"][selected_model])
            label = result["label"]
            conf = result["confidence"]
            klass = "result-fake" if label == "FAKE" else "result-real"
            st.markdown(f'<div class="{klass}"><div class="small-muted">MODEL CLASSIFICATION · {selected_model}</div><div class="result-title">{label}</div><div>Estimated model confidence: <b>{conf:.1%}</b></div></div>', unsafe_allow_html=True)
            st.progress(float(conf))
            st.caption("This confidence is not a probability that the article is objectively fake or real. Always verify important claims with reliable primary sources and independent fact-checkers.")
            save_prediction(headline, article, selected_model, label, conf)
            with st.expander("View text preprocessing"):
                st.write(clean_text(text_input))
            if result.get("probabilities"):
                st.write("Class score breakdown")
                st.dataframe(pd.DataFrame([{"Class":k,"Estimated score":v} for k,v in result["probabilities"].items()]), use_container_width=True, hide_index=True)

elif page == "Model Lab":
    st.markdown("### Model comparison laboratory")
    st.write("Evaluation uses a stratified 80/20 train/test split in this starter implementation. The supplied synopsis proposes a 70/15/15 train/validation/test split; that should be implemented for the final experimental study.")
    st.dataframe(metrics.style.format({c:"{:.3f}" for c in ["Accuracy","Precision","Recall","F1-score"]}), use_container_width=True, hide_index=True)
    col1,col2 = st.columns(2)
    with col1:
        fig = px.bar(metrics, x="Model", y=["Precision","Recall","F1-score"], barmode="group", title="Precision, recall and F1")
        fig.update_layout(height=390, margin=dict(l=10,r=10,t=50,b=10))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        best = bundle["confusion_matrix"]
        fig2 = px.imshow(best, text_auto=True, x=["Predicted FAKE","Predicted REAL"], y=["Actual FAKE","Actual REAL"], color_continuous_scale="Blues", title=f"Confusion matrix — {best_name}")
        fig2.update_layout(height=390, margin=dict(l=10,r=10,t=50,b=10))
        st.plotly_chart(fig2, use_container_width=True)
    st.caption("Metrics are dataset-dependent. Avoid comparing results across different datasets or splits as if they were directly equivalent.")

elif page == "Prediction History":
    st.markdown("### Recent prediction history")
    history = get_history()
    if history.empty:
        st.info("No predictions have been saved yet.")
    else:
        st.dataframe(history, use_container_width=True, hide_index=True)
        st.download_button("Download history CSV", history.to_csv(index=False).encode("utf-8"), "prediction_history.csv", "text/csv")

else:
    st.markdown("### About this project")
    st.write("VeriNews is an academic screening and decision-support prototype based on the supplied project synopsis.")
    st.markdown("""
    **Pipeline**
    1. Collect labeled news text.
    2. Clean and normalize text.
    3. Convert text into TF-IDF features with unigrams and bigrams.
    4. Train and compare classical machine-learning classifiers.
    5. Evaluate using accuracy, precision, recall, F1-score and confusion matrix.
    6. Classify user-submitted news and display estimated confidence.

    **Limitations**
    - The current implementation analyzes English text only.
    - It does not independently retrieve or verify news sources.
    - Satire, opinion, breaking news and unfamiliar topics can be misclassified.
    - Dataset bias and leakage can inflate evaluation scores.
    - Transformer-based BERT and multimodal analysis are future extensions.
    """)
    st.markdown("**Project stack:** Python, Streamlit, CSS, Pandas, NumPy, NLTK, Scikit-learn, Plotly, SQLite.")
st.divider()
st.caption("VeriNews · Academic prototype · Not a substitute for professional fact-checking")
