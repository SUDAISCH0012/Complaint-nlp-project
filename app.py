import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spacy
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from spacy import displacy

from nlp_utils import pipeline_steps, preprocess

st.set_page_config(page_title="Complaint NLP Pipeline", page_icon="📝", layout="wide")

SAMPLE = ("I applied for a mortgage with Wells Fargo in March 2015 in California. "
          "They charged me $450 twice and nobody has returned my calls!")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


@st.cache_resource
def load_spacy():
    return spacy.load("en_core_web_sm")


try:
    bundle = load_model()
except FileNotFoundError:
    st.error("model.joblib not found. Run `python train.py` first.")
    st.stop()
model = bundle["model"]


def predict(texts):
    """Predicted labels plus a 0-1 relative score for every class."""
    clean = [preprocess(t) for t in texts]
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(clean)
    else:  # Linear SVM gives margins: softmax turns them into comparable scores
        margins = model.decision_function(clean)
        exp = np.exp(margins - margins.max(axis=1, keepdims=True))
        scores = exp / exp.sum(axis=1, keepdims=True)
    return model.classes_[scores.argmax(axis=1)], scores, clean


st.title("Consumer Complaint NLP Pipeline")
st.caption("Multiclass classification of consumer complaints into financial product categories")

text = st.text_area("Input text (used by tasks 1 to 3)", SAMPLE, height=110)
tabs = st.tabs(["1. Preprocessing", "2. BoW and TF-IDF", "3. POS and NER",
                "4 & 6. Classify", "5. Evaluation"])

with tabs[0]:
    method = st.radio("Normalisation", ["lemmatization", "stemming"], horizontal=True)
    for name, result in pipeline_steps(text, method).items():
        st.markdown(f"**{name}**")
        st.code(" | ".join(result) if isinstance(result, list) else result,
                language=None, wrap_lines=True)

with tabs[1]:
    st.write("Each sentence of the input text is treated as one document.")
    docs = [preprocess(s) for s in re.split(r"(?<=[.!?])\s+|\n+", text)]
    docs = [d for d in docs if d]
    if docs:
        for title, vec in (("Bag of Words (word counts)", CountVectorizer()),
                           ("TF-IDF (weighted)", TfidfVectorizer())):
            matrix = vec.fit_transform(docs)
            st.subheader(title)
            st.write(f"Shape: {matrix.shape[0]} documents × {matrix.shape[1]} terms")
            st.dataframe(pd.DataFrame(matrix.toarray().round(3), columns=vec.get_feature_names_out(),
                                      index=[f"Doc {i + 1}" for i in range(len(docs))]))
    else:
        st.info("Enter some text with meaningful words.")

with tabs[2]:
    # Runs on the original text: capitals and punctuation help tagging and NER
    doc = load_spacy()(text)
    st.subheader("Part-of-Speech tags")
    st.dataframe(pd.DataFrame([(t.text, t.pos_, t.tag_, spacy.explain(t.tag_)) for t in doc if not t.is_space],
                              columns=["Token", "POS", "Tag", "Meaning"]), hide_index=True)
    st.subheader("Named entities")
    if doc.ents:
        st.html(displacy.render(doc, style="ent"))
        st.dataframe(pd.DataFrame([(e.text, e.label_, spacy.explain(e.label_)) for e in doc.ents],
                                  columns=["Entity", "Label", "Meaning"]), hide_index=True)
    else:
        st.info("No named entities found.")

with tabs[3]:
    st.write(f"Model in use: **TF-IDF + {bundle['best_name']}**")
    samples = bundle["samples"]
    choice = st.selectbox("Load a test-set complaint, or write your own", ["Write my own"] +
                          [f"{i + 1}. {p}" for i, p in enumerate(samples["product"])])
    row = None if choice == "Write my own" else samples.iloc[int(choice.split(".")[0]) - 1]
    new_text = st.text_area("New complaint", "" if row is None else row["consumer_complaint_narrative"],
                            height=150, key=f"new_{choice}")
    if st.button("Predict category", type="primary"):
        if not preprocess(new_text):
            st.warning("Please enter a complaint in English.")
        else:
            labels, scores, _ = predict([new_text])
            st.success(f"Predicted category: **{labels[0]}**")
            if row is not None:
                st.write(f"Actual category: **{row['product']}**")
            top = pd.Series(scores[0], index=model.classes_).nlargest(3)
            st.write("Top 3 relative scores (not calibrated probabilities)")
            for label, score in top.items():
                st.progress(float(score), text=f"{label}: {score:.1%}")

    st.divider()
    st.subheader("Batch prediction")
    upload = st.file_uploader("CSV with one column of complaint text", type="csv")
    if upload:
        data = pd.read_csv(upload)
        column = st.selectbox("Text column", data.columns)
        data = data.dropna(subset=[column])
        if len(data):
            data["predicted_category"] = predict(data[column].astype(str).tolist())[0]
            st.dataframe(data[[column, "predicted_category"]], hide_index=True)
            st.download_button("Download predictions", data.to_csv(index=False), "predictions.csv")

with tabs[4]:
    report, labels = bundle["report"], bundle["labels"]
    sizes = bundle["sizes"]
    st.write(f"Train {sizes['train']:,} · Validation {sizes['validation']:,} · Test {sizes['test']:,}")
    cols = st.columns(4)
    cols[0].metric("Test accuracy", f"{report['accuracy']:.1%}")
    cols[1].metric("Macro precision", f"{report['macro avg']['precision']:.1%}")
    cols[2].metric("Macro recall", f"{report['macro avg']['recall']:.1%}")
    cols[3].metric("Macro F1", f"{report['macro avg']['f1-score']:.1%}")

    st.subheader("Model comparison (validation set)")
    st.dataframe(bundle["comparison"].round(3), hide_index=True)
    st.subheader("Per-class results (test set)")
    st.dataframe(pd.DataFrame({k: report[k] for k in labels}).T.round(3))
    st.subheader("Class distribution")
    st.bar_chart(bundle["class_counts"], horizontal=True)

    st.subheader("Confusion matrix (share of each actual class)")
    cm = bundle["confusion"]
    share = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.colorbar(ax.imshow(share, cmap="Blues", vmin=0, vmax=1))
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(len(labels)):
        for j in range(len(labels)):
            if share[i, j] >= 0.05:
                ax.text(j, i, f"{share[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.5 else "black")
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("Interpretation")
    st.markdown("""
- **Accuracy (86%)** is the share of test complaints placed in the correct category. Always guessing
  the largest class would score only about 26%.
- **Macro F1 (74%)** weighs all 11 classes equally. It is lower than accuracy because small classes are harder.
- **Mortgage** is the easiest class (F1 0.95), with distinctive words and many examples.
- **Other financial service** is the weakest (F1 0.09): only 17 test examples and a vague definition.
- **Payday loan** (F1 0.61) is also weak. See the confusion matrix for the classes it is mixed up with.
- **Limitations:** English only, US complaints only, and every input is forced into one of the 11 classes.
""")
