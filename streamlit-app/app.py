"""
Fake News Detection - Streamlit Web App
---------------------------------------
AIC354 Machine Learning Fundamentals - Assignment 4 (Semester Project)
Developer: Zain Aftab (FA24-BSE-155)

Loads the TF-IDF vectorizer and the best model (Linear SVM) saved by
Fake_News_Detection.ipynb, cleans the user's news with the SAME clean_text
function used in the notebook, and predicts Fake / Real.
"""

import re
from pathlib import Path

import joblib
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

APP_DIR = Path(__file__).parent

# ---------------------------------------------------------------------------
# Load the vectorizer and best model (same files the notebook produced)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load(APP_DIR / "tfidf_vectorizer.pkl")
    model = joblib.load(APP_DIR / "best_model.pkl")
    return vectorizer, model

vectorizer, model = load_artifacts()

# ---------------------------------------------------------------------------
# Text cleaning - exactly the same as Step 3.5 of the notebook
# ---------------------------------------------------------------------------

stop_words = set(ENGLISH_STOP_WORDS)

def remove_leakage(text):
    text = re.sub(r'^.{0,120}?\(Reuters\)\s*-\s*', '', text)
    text = re.sub(r'reuters', '', text, flags=re.IGNORECASE)
    return text

def remove_urls(text):
    return re.sub(r'http\S+|www\.\S+', ' ', text)

def remove_symbols_and_numbers(text):
    return re.sub(r'[^a-zA-Z\s]', ' ', text)

def convert_to_lowercase(text):
    return text.lower()

def remove_stopwords(text):
    return ' '.join(word for word in text.split() if word not in stop_words)

def clean_text(text):
    text = remove_leakage(text)
    text = remove_urls(text)
    text = remove_symbols_and_numbers(text)
    text = convert_to_lowercase(text)
    text = remove_stopwords(text)
    return text

# ---------------------------------------------------------------------------
# Page content
# ---------------------------------------------------------------------------

EXAMPLES = {
    "— choose an example —": "",
    "Real-style: Federal Reserve": (
        "The Federal Reserve raised interest rates by a quarter of a percentage point on Wednesday, "
        "citing a strengthening labor market, and said it expected further gradual increases this year, "
        "officials said."
    ),
    "Real-style: Brexit talks": (
        "The European Union and Britain agreed on Friday to move Brexit talks to the second phase, "
        "focusing on trade, after a deal on the Irish border, officials said."
    ),
    "Fake-style: Clickbait headline": (
        "BREAKING: Obama Caught On Tape Admitting He Hates America! Liberals Are FURIOUS This Video Got Out!!"
    ),
    "Fake-style: Outrage story": (
        "WOW! You Won't Believe What Hillary Just Said About Christians – This Is DISGUSTING. "
        "Watch the video and share before it gets deleted!"
    ),
}

st.title("📰 Fake News Detector")
st.markdown(
    """
    Paste an English news **headline or article** and the machine learning model will predict
    whether it is **Fake** or **Real**.

    *Model: **Linear SVM** + TF-IDF (5000 words), trained on the full ISOT Fake News Dataset
    (39,100 unique articles). Testing accuracy: **98.35%**, F1-Score (Fake): **98.19%**.*
    """
)

st.divider()

choice = st.selectbox("Try an example (optional)", list(EXAMPLES))
news = st.text_area(
    "News text",
    value=EXAMPLES[choice],
    height=200,
    placeholder="Paste a news headline or full article here...",
)

if st.button("Check News", type="primary", use_container_width=True):
    if not news.strip():
        st.warning("Please enter some news text first.")
    else:
        cleaned = clean_text(news)
        if not cleaned.strip():
            st.warning("The text has no meaningful English words after cleaning. Please enter a longer news text.")
        else:
            vector = vectorizer.transform([cleaned])
            prediction = model.predict(vector)[0]
            score = float(model.decision_function(vector)[0])   # > 0 means 'Real', < 0 means 'Fake'

            st.divider()
            if prediction == "Fake":
                st.error("### ❌ FAKE NEWS")
            else:
                st.success("### ✅ REAL NEWS")

            st.caption(
                f"Decision score = {score:+.3f} (negative → Fake, positive → Real; "
                "the further from 0, the more confident the model is)."
            )
            if len(cleaned.split()) < 15:
                st.info("Tip: short headlines give the model few words. Full articles are predicted more reliably.")

            with st.expander("See the cleaned text sent to the model"):
                st.write(cleaned)

st.divider()
st.caption(
    "AIC354 Machine Learning Fundamentals – Assignment 4 | Developed by Zain Aftab (FA24-BSE-155), "
    "COMSATS University Islamabad, Lahore Campus. The model learned the writing style of Reuters news vs "
    "unreliable websites (2016–2017); it does not fact-check claims."
)
