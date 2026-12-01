import os
import re
import urllib.request
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestClassifier
from req_tfidf import ReqTFIDFVectorizer

def load_promise_nfr():
    local_path = r"C:\Users\umert\.gemini\antigravity\scratch\software_requirement_datasets\02_PROMISE_NFR_Dataset\PROMISE_exp.arff"
    raw_content = None
    if os.path.exists(local_path):
        with open(local_path, "r", encoding="latin1") as f:
            raw_content = f.read()
    else:
        url = "https://raw.githubusercontent.com/AleksandarMitrevski/se-requirements-classification/master/0-datasets/PROMISE_exp/PROMISE_exp.arff"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_content = resp.read().decode("latin1")
    data_section = re.split(r'@data', raw_content, flags=re.IGNORECASE)[1].strip()
    records = []
    for line in data_section.split("\n"):
        line = line.strip()
        if not line or line.startswith("%"): continue
        parts = line.rsplit(",", 1)
        if len(parts) == 2 and len(parts[0].strip().strip("'\"")) > 8:
            records.append({"RequirementText": parts[0].strip().strip("'\""), "Class": parts[1].strip().strip("'\"")})
    df = pd.DataFrame(records)
    valid_classes = df["Class"].value_counts()[df["Class"].value_counts() >= 15].index.tolist()
    df = df[df["Class"].isin(valid_classes)].copy().reset_index(drop=True)
    labels = sorted(df["Class"].unique())
    df["target"] = df["Class"].map({c: i for i, c in enumerate(labels)})
    return df, labels

def evaluate_vectorizer(vectorizer_factory, df):
    y = df["target"].values
    rskf = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)
    models = {
        "Cost-Sensitive Linear SVM": lambda: SVC(kernel="linear", class_weight="balanced", random_state=42),
        "Cost-Sensitive Logistic Reg": lambda: LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "Complement Naive Bayes": lambda: ComplementNB(norm=True),
        "Balanced Random Forest": lambda: RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
    }
    metrics = {m: {"acc": [], "f1": []} for m in models}
    for tr, te in rskf.split(df, y):
        X_tr_raw = df.iloc[tr]["RequirementText"].tolist()
        X_te_raw = df.iloc[te]["RequirementText"].tolist()
        vec = vectorizer_factory()
        X_tr = vec.fit_transform(X_tr_raw, y[tr])
        X_te = vec.transform(X_te_raw)
        for name, fn in models.items():
            clf = fn()
            clf.fit(X_tr, y[tr])
            preds = clf.predict(X_te)
            metrics[name]["acc"].append(accuracy_score(y[te], preds) * 100)
            metrics[name]["f1"].append(f1_score(y[te], preds, average="macro", zero_division=0) * 100)
    summary = []
    for name in models:
        summary.append({
            "Classifier": name,
            "Accuracy (%)": f"{np.mean(metrics[name]['acc']):.2f} +/- {np.std(metrics[name]['acc']):.2f}",
            "Macro F1 (%)": f"{np.mean(metrics[name]['f1']):.2f} +/- {np.std(metrics[name]['f1']):.2f}"
        })
    return pd.DataFrame(summary)

if __name__ == "__main__":
    print("Loading benchmark...")
    df, labels = load_promise_nfr()
    print("Evaluating Standard TF-IDF across 30 splits...")
    df_std = evaluate_vectorizer(lambda: TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True), df)
    print("Evaluating ReqTF-IDF across 30 splits...")
    df_req = evaluate_vectorizer(lambda: ReqTFIDFVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True), df)
    df_res = pd.merge(df_std, df_req, on="Classifier", suffixes=(" [Standard]", " [ReqTF-IDF]"))
    out_csv = os.path.join(os.path.dirname(__file__), "..", "results", "benchmark_30splits_comparison.csv")
    df_res.to_csv(out_csv, index=False)
    print("\nBenchmark Summary:")
    print(df_res.to_string(index=False))
