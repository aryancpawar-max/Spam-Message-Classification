import io
import re
import zipfile
from urllib.request import urlopen

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(page_title="SpamGuard | SMS Classifier", page_icon="🛡️", layout="centered")

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #f5f7ff 0%, #eef2ff 100%); }
    .block-container { max-width: 850px; padding-top: 3rem; }
    .hero { padding: 2rem; border-radius: 22px; background: white; border: 1px solid #e5e7eb; box-shadow: 0 12px 35px rgba(31,41,55,.07); }
    .hero h1 { color: #172554; font-size: 2.5rem; margin-bottom: .3rem; }
    .hero p { color: #64748b; font-size: 1.05rem; }
    .stTextArea textarea { background: white; border-radius: 14px; }
    div.stButton > button { width: 100%; border-radius: 12px; height: 3rem; font-weight: 700; }
    .result { padding: 1.2rem; border-radius: 16px; margin-top: 1rem; }
    .safe { background: #dcfce7; border: 1px solid #86efac; color: #14532d; }
    .danger { background: #fee2e2; border: 1px solid #fca5a5; color: #7f1d1d; }
    .muted { color: #64748b; font-size: .9rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_dataset():
    # Download the public SMS Spam Collection dataset.
    url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    with urlopen(url, timeout=30) as response:
        raw_zip = response.read()
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as archive:
        with archive.open("SMSSpamCollection") as file:
            data = pd.read_csv(file, sep="\t", header=None, names=["label", "message"])
    return data.dropna(subset=["label", "message"])

def clean_text(message):
    message = str(message).lower()
    message = re.sub(r"http\S+|www\S+|https\S+", " ", message)
    message = re.sub(r"\S+@\S+", " ", message)
    message = re.sub(r"[^a-z\s]", " ", message)
    words = [word for word in message.split() if word not in ENGLISH_STOP_WORDS and len(word) > 1]
    return " ".join(words) if words else "empty_message"

@st.cache_resource
def train_model():
    data = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        data["message"].astype(str), data["label"], test_size=0.2,
        random_state=42, stratify=data["label"]
    )
    vectorizer = TfidfVectorizer(max_features=3000, min_df=1)
    x_train_vec = vectorizer.fit_transform(x_train.map(clean_text))
    x_test_vec = vectorizer.transform(x_test.map(clean_text))
    model = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
    model.fit(x_train_vec, y_train)
    accuracy = accuracy_score(y_test, model.predict(x_test_vec))
    return vectorizer, model, accuracy, len(data)

st.markdown("""
<div class="hero">
  <h1>🛡️ SpamGuard</h1>
  <p>AI-powered SMS spam detection. Paste a message and let the model check it.</p>
</div>
""", unsafe_allow_html=True)

with st.spinner("Preparing the machine learning model..."):
    try:
        vectorizer, model, accuracy, total_messages = train_model()
    except Exception as error:
        st.error("The model could not be loaded. Please refresh and try again.")
        st.caption(f"Technical detail: {error}")
        st.stop()

left, right = st.columns(2)
left.metric("Training dataset", f"{total_messages:,} messages")
right.metric("Test accuracy", f"{accuracy:.1%}")

st.write("")
st.subheader("Check a message")
message = st.text_area(
    "Your SMS message",
    placeholder="Example: Congratulations! You have won a free prize. Call now...",
    height=150,
    label_visibility="collapsed"
)

if st.button("Check message", type="primary"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        features = vectorizer.transform([clean_text(message)])
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        confidence = float(max(probabilities)) * 100

        if prediction == "spam":
            st.markdown(
                f'<div class="result danger"><h3>🚨 Likely SPAM</h3><p>This message looks suspicious.</p><b>Model confidence: {confidence:.1f}%</b></div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="result safe"><h3>✅ Likely NOT SPAM</h3><p>This message looks like a normal message.</p><b>Model confidence: {confidence:.1f}%</b></div>',
                unsafe_allow_html=True
            )

st.write("")
with st.expander("Try a sample message"):
    st.code("URGENT! You have won a free entry ticket. Call 09012345678 now!")
    st.code("Hey, are we still meeting for lunch today?")

st.markdown('<p class="muted">Built with Python, TF-IDF and Logistic Regression. Predictions are estimates, not a guarantee that a message is safe.</p>', unsafe_allow_html=True)
