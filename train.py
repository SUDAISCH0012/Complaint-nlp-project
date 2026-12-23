"""Train and evaluate the complaint classifier.  Run: python train.py"""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from nlp_utils import preprocess

TEXT, LABEL = "consumer_complaint_narrative", "product"

df = pd.read_csv("consumer_complaints.csv", usecols=[TEXT, LABEL], low_memory=False)
df = df.dropna().drop_duplicates(subset=TEXT)
print("Complaints with text:", len(df))
df["clean"] = df[TEXT].map(preprocess)
df = df[df["clean"].str.len() > 0]

# 70% train, 15% validation (to choose the model), 15% test (final score only)
train, rest = train_test_split(df, test_size=0.30, stratify=df[LABEL], random_state=42)
val, test = train_test_split(rest, test_size=0.50, stratify=rest[LABEL], random_state=42)

def make(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)),
        ("clf", clf),
    ])

candidates = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(max_iter=1000, C=2, class_weight="balanced"),
    "Linear SVM": LinearSVC(C=0.3, class_weight="balanced"),
}

rows, fitted = [], {}
for name, clf in candidates.items():
    model = make(clf).fit(train["clean"], train[LABEL])
    pred = model.predict(val["clean"])
    rows.append({"Model": name,
                 "Accuracy": accuracy_score(val[LABEL], pred),
                 "Macro F1": f1_score(val[LABEL], pred, average="macro", zero_division=0),
                 "Weighted F1": f1_score(val[LABEL], pred, average="weighted")})
    fitted[name] = model
    print(rows[-1])

comparison = pd.DataFrame(rows)
best_name = comparison.loc[comparison["Macro F1"].idxmax(), "Model"]
best = fitted[best_name]
pred = best.predict(test["clean"])
labels = list(best.classes_)
report = classification_report(test[LABEL], pred, output_dict=True, zero_division=0)
print("\nBest:", best_name)
print(classification_report(test[LABEL], pred, zero_division=0))

joblib.dump({
    "model": best,
    "best_name": best_name,
    "comparison": comparison,
    "report": report,
    "confusion": confusion_matrix(test[LABEL], pred, labels=labels),
    "labels": labels,
    "class_counts": df[LABEL].value_counts(),
    "sizes": {"train": len(train), "validation": len(val), "test": len(test)},
    "samples": test.groupby(LABEL).head(2)[[TEXT, LABEL]].reset_index(drop=True),
}, "model.joblib", compress=3)
print("Saved model.joblib")
