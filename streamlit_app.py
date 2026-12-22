"""Streamlit demo for the Intelligent Customer Support Ticket System.

Run from the project root: streamlit run app/streamlit_app.py
Place the saved models from notebooks 04, 05, 07 and 08 in models/.
This is a human-review prototype, not an automated customer service tool.
"""
from __future__ import annotations

import html
import json
import pickle
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
INTENT_FILE = "intent_tfidf_logistic_regression_v3.joblib"
PRIORITY_FILE = "priority_tfidf_logistic_regression_v1.joblib"
TIME_FILE = "response_time_gradient_boosting_company_v1.joblib"
SEQ_FILE = "seq2seq_lstm_best.keras"
ENC_FILE = "seq2seq_encoder_tokenizer.pkl"
DEC_FILE = "seq2seq_decoder_tokenizer.pkl"
CONFIG_FILE = "seq2seq_config.json"

st.set_page_config(page_title="Intelligent Ticket System", page_icon="🎫", layout="wide")


def clean_classification_text(value: str) -> str:
    """Match the notebook 02 text-cleaning logic for the saved TF-IDF models."""
    text = html.unescape(str(value))
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_generation_text(value: str) -> str:
    """Match the notebook 08 preprocessing, preserving natural punctuation."""
    text = html.unescape(str(value))
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource(show_spinner="Loading classification and regression models...")
def load_tabular_models():
    """Load only trusted model files produced by the project notebooks."""
    return (
        joblib.load(MODELS / INTENT_FILE),
        joblib.load(MODELS / PRIORITY_FILE),
        joblib.load(MODELS / TIME_FILE),
    )


@st.cache_resource(show_spinner="Loading Seq2Seq model and tokenizers...")
def load_generator():
    """Load trained Seq2Seq layers and build one-token-at-a-time inference graphs."""
    import tensorflow as tf
    from tensorflow.keras.layers import Input
    from tensorflow.keras.models import Model

    model = tf.keras.models.load_model(MODELS / SEQ_FILE, compile=False)
    with (MODELS / ENC_FILE).open("rb") as f:
        enc_tokenizer = pickle.load(f)
    with (MODELS / DEC_FILE).open("rb") as f:
        dec_tokenizer = pickle.load(f)
    config = json.loads((MODELS / CONFIG_FILE).read_text(encoding="utf-8"))
    assert dec_tokenizer.word_index.get("startseq") == config["start_token_id"]
    assert dec_tokenizer.word_index.get("endseq") == config["end_token_id"]
    assert model.get_layer("encoder_embedding").input_dim == config["encoder_vocab_size"]
    assert model.get_layer("decoder_embedding").input_dim == config["decoder_vocab_size"]

    encoder_layer = model.get_layer("encoder_lstm")
    encoder = Model(model.inputs[0], [encoder_layer.output[1], encoder_layer.output[2]])

    h = Input(shape=(config["lstm_units"],), name="infer_hidden")
    c = Input(shape=(config["lstm_units"],), name="infer_cell")
    token = Input(shape=(1,), name="infer_token")
    embedded = model.get_layer("decoder_embedding")(token)
    decoder_outputs, next_h, next_c = model.get_layer("decoder_lstm")(
        embedded, initial_state=[h, c]
    )
    probabilities = model.get_layer("decoder_output")(decoder_outputs)
    decoder = Model([token, h, c], [probabilities, next_h, next_c])
    return encoder, decoder, enc_tokenizer, dec_tokenizer, config


def generate_reply(message: str) -> str:
    """Greedy-decode a draft response using the exact saved vocabulary."""
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    encoder, decoder, enc_tokenizer, dec_tokenizer, config = load_generator()
    tokens = enc_tokenizer.texts_to_sequences([clean_generation_text(message)])
    padded = pad_sequences(
        tokens, maxlen=config["max_encoder_length"], padding="post", truncating="post"
    )
    states = encoder.predict(padded, verbose=0)
    next_token = np.array([[config["start_token_id"]]], dtype=np.int32)
    words = []
    for _ in range(config["max_decoder_length"] - 2):
        probabilities, h, c = decoder.predict([next_token] + states, verbose=0)
        token_id = int(np.argmax(probabilities[0, -1, :]))
        if token_id in (0, config["end_token_id"]):
            break
        word = dec_tokenizer.index_word.get(token_id, "")
        if word and word not in ("startseq", "endseq", "<OOV>"):
            words.append(word)
        next_token = np.array([[token_id]], dtype=np.int32)
        states = [h, c]
    return " ".join(words).strip()


def urgency_indicator(message: str) -> int:
    """Replicate the urgency indicator used for response-time regression."""
    keywords = (
        "urgent", "urgently", "immediately", "asap", "emergency",
        "critical", "right now", "as soon as possible",
    )
    pattern = r"\b(?:" + "|".join(re.escape(x) for x in keywords) + r")\b"
    return int(bool(re.search(pattern, message, flags=re.IGNORECASE)))


def time_features(message: str, company: str, when_utc: datetime) -> pd.DataFrame:
    """Build the seven exact feature columns expected by notebook 07."""
    return pd.DataFrame([{
        "message_length": len(message),
        "word_count": len(message.split()),
        "customer_hour": when_utc.hour,
        "customer_day_of_week": when_utc.weekday(),
        "is_weekend": int(when_utc.weekday() >= 5),
        "has_urgency_keyword": urgency_indicator(message),
        "company_id": company,
    }])


st.title("🎫 Intelligent Customer Support Ticket System")
st.caption("Capstone demo | Intent • Priority • First-response time • Draft reply")
st.warning(
    "Educational prototype. Priority may underestimate urgency, response-time estimates "
    "cover replies within 24 hours only, and generated replies can be irrelevant. "
    "A human must review all outputs before taking action."
)

required = [INTENT_FILE, PRIORITY_FILE, TIME_FILE]
missing = [name for name in required if not (MODELS / name).is_file()]
if missing:
    st.error("Missing saved model files in the project models/ folder: " + ", ".join(missing))
    st.info("Copy this app into your existing project's app/ folder, beside the models/ directory.")
    st.stop()

with st.form("ticket_form"):
    message = st.text_area(
        "Customer message",
        value="My internet connection keeps disconnecting.",
        height=135,
        max_chars=3000,
        help="Use a fictional or redacted ticket; do not enter passwords or personal details.",
    )
    left, right = st.columns(2)
    with left:
        company = st.selectbox(
            "Support company (must be known for time estimate)",
            ["comcastcares", "AmazonHelp", "AppleSupport", "Uber_Support",
             "sprintcare", "TMobileHelp", "SpotifyCares", "XboxSupport",
             "British_Airways", "Other / custom"],
        )
        if company == "Other / custom":
            company = st.text_input("Exact company_id from training data", value="")
    with right:
        st.caption("Customer arrival time for the regression model is interpreted in UTC.")
        use_now = st.checkbox("Use current UTC time", value=True)
        if not use_now:
            arrival_date = st.date_input("Arrival date (UTC)")
            arrival_time = st.time_input("Arrival time (UTC)")
    include_reply = st.checkbox("Generate LSTM draft response (slower)", value=True)
    submitted = st.form_submit_button("Analyze ticket", type="primary")

if submitted:
    message = message.strip()
    company = company.strip()
    if not message:
        st.error("Enter a customer message before analyzing.")
        st.stop()
    if not company:
        st.error("Select or enter a support company to estimate response time.")
        st.stop()
    arrival = (
        datetime.now(timezone.utc)
        if use_now
        else datetime.combine(arrival_date, arrival_time, tzinfo=timezone.utc)
    )
    try:
        intent_model, priority_model, time_model = load_tabular_models()
        cleaned = clean_classification_text(message)
        if not cleaned:
            st.error("The message contains no usable words after preprocessing.")
            st.stop()
        intent = str(intent_model.predict([cleaned])[0])
        priority = str(priority_model.predict([cleaned])[0])
        minutes = float(time_model.predict(time_features(message, company, arrival))[0])
        if not np.isfinite(minutes):
            raise ValueError("The response-time model returned a non-finite value.")
        # A nonnegative estimate is more meaningful for display; never hide a raw negative prediction.
        displayed_minutes = max(0.0, minutes)
    except Exception as exc:
        st.error(f"Unable to analyze this ticket: {exc}")
        st.stop()

    a, b, c = st.columns(3)
    a.metric("Predicted intent", intent)
    b.metric("Predicted priority", priority)
    c.metric("Estimated first reply", f"{displayed_minutes:.1f} min")
    if minutes < 0:
        st.caption("The regression output was negative and was floored at zero for display.")
    st.caption(
        f"Company: {company} | Arrival: {arrival:%Y-%m-%d %H:%M} UTC | "
        "Estimate is conditional on a reply within 24 hours."
    )
    if priority == "High":
        st.warning("Potentially urgent ticket: escalate to a human agent for review.")
    st.info("Urgency is not a safety guarantee. Review security, fraud, outage, and emergency reports manually regardless of predicted priority.")

    if include_reply:
        st.subheader("Suggested response draft")
        generation_files = [SEQ_FILE, ENC_FILE, DEC_FILE, CONFIG_FILE]
        missing_generation = [f for f in generation_files if not (MODELS / f).is_file()]
        if missing_generation:
            st.warning("Response generation unavailable. Missing: " + ", ".join(missing_generation))
        else:
            try:
                with st.spinner("Generating a draft using the saved LSTM..."):
                    draft = generate_reply(message)
                if draft:
                    st.text_area("Draft for human editing (not sent)", value=draft, height=135)
                    st.warning("Check relevance, factual claims, and any requests for personal details before using this draft.")
                else:
                    st.warning("The model did not generate a usable draft. Write a response manually.")
            except Exception as exc:
                st.error(f"Response generation failed: {exc}")

st.divider()
with st.expander("Model limitations and evaluation context"):
    st.markdown(
        "- Intent: 96.32% validation agreement with Snorkel silver labels; "
        "59.29% on 280 human-reviewed records with some model-assisted revisions.\n"
        "- Priority: 73.35% validation agreement with heuristic labels; "
        "High-priority recall 59.48% against those heuristics.\n"
        "- Response time: Gradient Boosting + company, validation MAE 86.13 minutes, "
        "R² 0.4111, restricted to replies within 24 hours.\n"
        "- Response generation: BLEU 0.0128 and ROUGE-L F1 0.1374 on a 100-example sample; "
        "outputs may be generic or off-topic.\n"
        "- No customer messages are sent or stored by this demo app. "
        "Do not input sensitive information."
    )
