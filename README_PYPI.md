# Req-TF-IDF (V1: ISO/IEC 25010:2023 & ISO/IEC/IEEE 29148:2018)
### Calibrated Domain-Adapted Term Weighting for Software Requirements Engineering

[![PyPI Version](https://img.shields.io/pypi/v/req-tfidf.svg?color=blue&logo=pypi&logoColor=white)](https://pypi.org/project/req-tfidf/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/umertanveer25/Req-TF-IDF/blob/main/LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)

**Req-TF-IDF V1 (`v1.1.0`)** is the first dedicated open-source Python vectorizer for **Software Requirements Engineering (RE)** embedding calibrated **ISO/IEC 25010:2023** product quality priors *(Security, Performance Efficiency, Reliability, Safety, Interaction Capability, Flexibility, Maintainability — supplemented by Volere regulatory compliance)* alongside **ISO/IEC/IEEE 29148:2018** modal dampening and structural quantitative gating.

Operating with **zero learnable neural weights**, Req-TF-IDF serves as a drop-in replacement for scikit-learn's `TfidfVectorizer`, running in **< 0.3 milliseconds on CPU** with an ultra-compact **180 KB memory footprint**.

---

## Architecture & Versioning Roadmap

Req-TF-IDF is architected as an evolving multi-standard framework. Each version introduces targeted international engineering standards while preserving backwards compatibility:

* **V1 (Current Release - v1.1.0):** **ISO/IEC 25010:2023 Product Quality + ISO/IEC/IEEE 29148:2018 Syntax**
  * Defaults to **150 deterministic Pure-RE priors** (`PURE_RE_150_PRIORS`: 45 curated ISO/IEC 25010:2023 + Volere seeds and Top 105 cross-domain RE quality terms, zero regression across all classifiers), with an optional extended **600-term dictionary** (`PURE_RE_600_PRIORS`), **ISO 29148 Modal Dampening & Quantitative Constraint Gating**, and opt-in **Balanced Entropy-Dispersion** (`entropy_dispersion=True`).
  * Introduces the mathematical solution to the *IDF Paradox* and *L2 Norm Dilution Trap*.
* **V2 (Roadmap):** **ISO/IEC 27001 Cybersecurity & Zero-Trust Extension**
  * Expanded ontological vocabulary for cryptography, threat boundaries, and zero-trust verification protocols.
* **V3 (Roadmap):** **Multi-Domain Safety Fusion (ISO/IEC 25010:2023 + ISO 26262 + IEC 62304)**
  * Deepens domain-specific functional safety priors for automotive, avionics, and medical cyber-physical systems.

---

## The Problem: The "IDF Paradox" & "L2 Norm Dilution"

In technical specifications and software requirements, standard TF-IDF fails due to two fundamental mathematical bottlenecks:
1. **The IDF Paradox:** Words that define Non-Functional Requirements (NFR)—such as *"latency"*, *"failover"*, *"encryption"*, and *"throughput"*—appear across almost every module. Standard TF-IDF penalizes and suppresses these critical semantic anchors as common noise.
2. **The L2 Norm Dilution Trap:** In contractual specifications, ISO/IEC/IEEE 29148 & RFC 2119 modal verbs (*"shall"*, *"must"*) appear in nearly 100% of sentences. Under Euclidean ($L_2$) vector normalization, over-weighting them causes their squared magnitude to swallow the vector norm, diluting rare quality signals.

**Req-TF-IDF (`v1.1.0`)** resolves this by:
- Modulating inverse document frequencies with calibrated **ISO/IEC 25010:2023 product quality priors** ($\Psi(t) \in [1.30, 1.45]$ across curated seeds; $[1.24, 1.30]$ across 105/555 Pure-RE learned terms).
- Applying **explicit modal-verb dampening** (`dampen_modals=True`, scaling *"shall"*, *"must"* to $0.85\times$, and *"will"*, *"should"*, *"system"* to $0.90\times$) alongside quantitative bound gating (`< 200 ms`, `99.99%`).
- Applying **sublinear term frequency scaling** ($\text{TF}(t, d) = 1 + \log(f_{t,d})$).

### Mathematical Verification: Standard TF-IDF vs. Req-TF-IDF Weights

The side-by-side comparison below demonstrates the exact mathematical impact of **Standard TF-IDF vs. Req-TF-IDF (`v1.1.0`)** on PROMISE NFR (`min_df=1`) across individual terms and real requirement statements:

#### Part A: Global Feature Weighting Comparison (Standard vs. Req-TF-IDF)

| Term | Standard Mapping (ISO/IEC 25010:2023 / 29148) | Standard TF-IDF Weight | **Req-TF-IDF Weight** | Delta ($\Delta$) | Gain (%) | Prior Factor | Vectorizer Action |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`uptime`** | Reliability (Availability) / Safety | 6.7662 | **9.8110** | **+3.0448** | **+45.0%** | `1.45x` | **Amplified (Safety-Critical)** |
| **`mtbf`** | Reliability (Fault Tolerance) | 7.1717 | **10.3990** | **+3.2273** | **+45.0%** | `1.45x` | **Amplified (Safety-Critical)** |
| **`scalability`** | Flexibility (Scalability) | 7.1717 | **10.3990** | **+3.2273** | **+45.0%** | `1.45x` | **Amplified (Architecture)** |
| **`redundant`** | Reliability (Fault Tolerance) | 7.1717 | **10.0404** | **+2.8687** | **+40.0%** | `1.40x` | **Amplified (Reliability)** |
| **`authorize`** | Security | 7.1717 | **10.0404** | **+2.8687** | **+40.0%** | `1.40x` | **Amplified (Zero-Trust)** |
| **`encryption`** | Security | 6.7662 | **9.4727** | **+2.7065** | **+40.0%** | `1.40x` | **Amplified (Cryptography)** |
| **`confidentiality`**| Security | 6.7662 | **9.4727** | **+2.7065** | **+40.0%** | `1.40x` | **Amplified (Privacy)** |
| **`latency`** | Performance Efficiency | 6.7662 | **9.4727** | **+2.7065** | **+40.0%** | `1.40x` | **Amplified (SLA Constraint)** |
| **`gui`** | Interaction Capability (Volere UI) | 6.7662 | **9.4727** | **+2.7065** | **+40.0%** | `1.40x` | **Amplified (Human Interface)** |
| **`authenticate`** | Security | 6.4786 | **9.0700** | **+2.5914** | **+40.0%** | `1.40x` | **Amplified (Access Control)** |
| **`authentication`**| Security | 6.4786 | **9.0700** | **+2.5914** | **+40.0%** | `1.40x` | **Amplified (Access Control)** |
| **`unauthorized`** | Security | 6.4786 | **9.0700** | **+2.5914** | **+40.0%** | `1.40x` | **Amplified (Threat Defense)** |
| **`compliance`** | Regulatory Compliance (Volere) | 6.4786 | **9.0700** | **+2.5914** | **+40.0%** | `1.40x` | **Amplified (Regulatory)** |
| **`ssl`** | Security | 6.2554 | **8.7576** | **+2.5022** | **+40.0%** | `1.40x` | **Amplified (Transport Security)** |
| **`concurrent`** | Performance Efficiency | 6.0731 | **8.5023** | **+2.4292** | **+40.0%** | `1.40x` | **Amplified (Throughput Capacity)** |
| **`response time`**| Performance Efficiency | 5.5623 | **7.7872** | **+2.2249** | **+40.0%** | `1.40x` | **Amplified (Multi-term N-gram)** |
| **`intuitive`** | Interaction Capability | 5.5623 | **7.7872** | **+2.2249** | **+40.0%** | `1.40x` | **Amplified (Learnability)** |
| **`screen`** | Interaction Capability (Volere UI) | 5.2999 | **6.8899** | **+1.5900** | **+30.0%** | `1.30x` | **Amplified (UI Layout)** |
| **`interface`** | Interaction Capability | 4.0362 | **5.2471** | **+1.2109** | **+30.0%** | `1.30x` | **Amplified (Integration Boundary)**|
| **`credential`** | Security | 7.1717 | **9.6818** | **+2.5101** | **+35.0%** | `1.35x` | **Amplified (Identity Token)** |
| **`password`** | Security | 4.9745 | **6.7155** | **+1.7411** | **+35.0%** | `1.35x` | **Amplified (Authentication Factor)**|
| `shall` | Contractual Modal (ISO 29148) | 1.3925 | **1.1836** | `-0.2089` | **-15.0%** | `0.85x` | **Dampened (Prevents L2 Dilution)** |
| `must` | Contractual Modal (ISO 29148) | 3.0446 | **2.5879** | `-0.4567` | **-15.0%** | `0.85x` | **Dampened (Prevents L2 Dilution)** |
| `will` | Contractual Modal (ISO 29148) | 2.9232 | **2.6309** | `-0.2923` | **-10.0%** | `0.90x` | **Dampened (Prevents L2 Dilution)** |
| `should` | Recommendation Modal (ISO 29148) | 3.6752 | **3.3077** | `-0.3675` | **-10.0%** | `0.90x` | **Dampened (Prevents L2 Dilution)** |
| `system` | Generic Baseline Entity | 1.8463 | **1.6616** | `-0.1846` | **-10.0%** | `0.90x` | **Dampened (Generic Entity)** |
| `database` | Generic Baseline Entity | 4.2273 | **4.2273** | `0.0000` | **0.0%** | `1.00x` | **Unweighted Baseline** |
| `subsystem` | Generic Baseline Entity | 6.0731 | **6.0731** | `0.0000` | **0.0%** | `1.00x` | **Unweighted Baseline** |

---

#### Part B: Real-World Requirement Sentences ($L_2$ Vector Norm Shift)

When document feature vectors are projected onto the Euclidean unit hypersphere ($\|\mathbf{x}\|_2 = 1$), Req-TF-IDF exhibits a dual-action mechanism: **amplifying discriminative ISO/IEC 25010:2023 quality anchors while explicitly dampening ISO 29148 syntactic boilerplate**:

```
[Requirement 1: Security Specification]
"The system shall authenticate users with password credentials and enforce ssl encryption."
=============================================================================================
Word             Normal TF Vector     Req-TF-IDF Vector     L2 Shift     Downstream Impact
---------------------------------------------------------------------------------------------
shall                 0.0671               0.0434           -35.23%      DAMPENED (Modal noise suppressed)
system                0.0889               0.0610           -31.42%      DAMPENED (Entity noise suppressed)
authenticate          0.3121               0.3329            +6.68%      BOOSTED (Dominates vector)
password              0.2396               0.2465            +2.87%      BOOSTED (Anchors security class)
ssl                   0.3013               0.3215            +6.68%      BOOSTED (Discriminative signal)
encryption            0.3259               0.3477            +6.68%      BOOSTED (Highest weight in vector)
=============================================================================================

[Requirement 2: Performance Efficiency & Reliability Specification]
"The subsystem shall guarantee 99.9% uptime with redundant failover and sub-second latency."
=============================================================================================
Word             Normal TF Vector     Req-TF-IDF Vector     L2 Shift     Downstream Impact
---------------------------------------------------------------------------------------------
shall                 0.0797               0.0559           -29.87%      DAMPENED (Modal noise suppressed)
subsystem             0.3475               0.2867           -17.49%      DILUTED (L2 norm shift)
uptime                0.3871               0.4631           +19.64%      SURGE (+19.6% vector gain)
redundant             0.4103               0.4740           +15.51%      SURGE (+15.5% vector gain)
latency               0.3871               0.4472           +15.51%      SURGE (+15.5% vector gain)
=============================================================================================
```

---

## Empirical Validation & Performance (`v1.1.0`)

Req-TF-IDF is a **general-purpose vectorizer** designed to process software specifications, Jira issues, GitHub pull requests, or agile user stories.

Across 30 repeated stratified cross-validation splits on the 11-class PROMISE NFR benchmark:
- **Zero-Regression Clean Sweep vs. Standard TF-IDF:** Outperforms standard `TfidfVectorizer` across **all 4 classifiers** (**80.85% Acc / 67.57% F1** on Linear SVM, **78.62% / 66.58%** on Logistic Reg, **78.79% / 64.23%** on Complement NB, and **72.17% / 58.41%** on Balanced Random Forest) at **<180 KB memory** and **<0.3 ms CPU speed**.
- **Competitive with Fine-Tuned Transformers:** Achieves **67.57% Macro F1** (comparable to domain-adapted 125M `ReqBERT` at 67.27%) while preventing the minority-class collapse observed on unweighted general transformers (`BERT-base` 25.00% F1, `RoBERTa` 41.10% F1) under severe class imbalance.

---

## Installation

```bash
pip install req-tfidf
```

---

## Quickstart & Usage

### 1. Basic Vectorization (Series 1: Software Requirements)
```python
from req_tfidf import SoftwareReqVectorizer  # or ReqTFIDFVectorizer

vectorizer = SoftwareReqVectorizer(ngram_range=(1, 2), min_df=1)

requirements = [
    "The system shall authenticate the user credentials within 200 milliseconds.",
    "The database must encrypt all stored medical records using AES-256.",
    "The web service should failover to redundant standby within 5 seconds of failure.",
    "The graphical user interface must be intuitive and comply with WCAG 2.1 accessibility standards."
]

X = vectorizer.fit_transform(requirements)
print("Extracted feature matrix shape:", X.shape)
print("Vocabulary dimension:", len(vectorizer.get_feature_names_out()))
```

### 2. Using with Scikit-Learn Pipelines & Classifiers
```python
from req_tfidf import SoftwareReqVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ('tfidf', SoftwareReqVectorizer()),
    ('clf', LinearSVC(class_weight='balanced'))
])

train_texts = [
    "The system shall authenticate the user credentials within 200 milliseconds.",
    "The database must encrypt all stored medical records using AES-256."
]
train_labels = ["PE", "SE"]

pipeline.fit(train_texts, train_labels)

test_pred = pipeline.predict(["The API must encrypt user tokens with TLS 1.3."])
print("Predicted Quality Attribute:", test_pred)  # ['SE']
```

---

## License

MIT Open Source License. Maintained by Umer Tanveer.
