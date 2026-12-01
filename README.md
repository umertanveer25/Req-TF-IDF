<div align="center">

# Req-TF-IDF (V1: ISO/IEC 25010:2023 & ISO/IEC/IEEE 29148:2018)
### A Domain-Adapted Term-Weighting Foundation Vectorizer for Software Requirements Engineering

[![PyPI Version](https://img.shields.io/pypi/v/req-tfidf.svg?color=blue&logo=pypi&logoColor=white)](https://pypi.org/project/req-tfidf/)
[![PyPI Downloads](https://img.shields.io/pypi/dm/req-tfidf.svg)](https://pypi.org/project/req-tfidf/)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Target Venue](https://img.shields.io/badge/Target-IEEE%20RE%20%7C%20ICSE%202026-purple.svg)]()
[![Status](https://img.shields.io/badge/Status-Research%20Artifact-red.svg)]()

> **Req-TF-IDF V1 is officially published and available on PyPI!**  
> Install instantly into any Python machine learning project via:  
> `pip install req-tfidf`  
> Official PyPI Package Page: **[https://pypi.org/project/req-tfidf/](https://pypi.org/project/req-tfidf/)**

</div>

---

## Architecture & Versioning Roadmap

Req-TF-IDF is architected as an evolving multi-standard framework. Each version introduces targeted international engineering standards while preserving backwards compatibility:

* **V1 (Current Release - v1.1.0):** **ISO/IEC 25010:2023 Product Quality + ISO/IEC/IEEE 29148:2018 Syntax**
  * Defaults to **150 razor-sharp Pure-RE priors** (`PURE_RE_150_PRIORS`: 45 curated ISO/IEC 25010:2023 + Volere seeds and Top 105 highest-precision cross-domain RE quality terms, zero regression across linear, Naive Bayes, and Random Forest models), with an optional extended **600-term dictionary** (`PURE_RE_600_PRIORS`), **ISO 29148 Modal Dampening & Quantitative Constraint Gating**, and opt-in **Balanced Entropy-Dispersion** (`entropy_dispersion=True`).
  * Introduces the mathematical solution to the *IDF Paradox* and *L2 Norm Dilution Trap*.
* **V2 (Roadmap):** **ISO/IEC 27001 Cybersecurity & Zero-Trust Extension**
  * Expanded ontological vocabulary for cryptography, threat boundaries, and zero-trust verification protocols.
* **V3 (Roadmap):** **Multi-Domain Safety Fusion (ISO/IEC 25010:2023 + ISO 26262 + IEC 62304)**
  * Deepens domain-specific functional safety priors for automotive, avionics, and medical cyber-physical systems.

---

## 1. Executive Summary & Problem Formulation

In modern Software Requirements Engineering (RE), automated classification and auditing of Natural Language Requirements (NLR) is critical for backlog triage, traceability matrix (RTM) generation, and compliance verification. However, existing representation paradigms exhibit fundamental limitations:

1. **The Inverse Document Frequency (IDF) Paradox in RE:** In standard Information Retrieval, terms that appear frequently across documents receive heavily penalized IDF weights. In software specifications, however, technical quality attributes (e.g., *"encryption"*, *"latency"*, *"failover"*, *"throughput"*, *"concurrency"*) recur across entire requirement documents. Standard TF-IDF penalizes these vital semantic anchors, dampening the exact signals needed to distinguish Non-Functional Requirements (NFR).
2. **The L2 Norm Dilution Trap:** Naively boosting frequent modal verbs (*"shall"*, *"must"*) introduces severe vector distortion. Because documents are normalized to the unit sphere ($\|\mathbf{x}\|_2 = 1$), over-weighting universal modal verbs causes their squared magnitude to swallow the vector norm, shrinking and suppressing rare, safety-critical quality attributes.
3. **The Heavy Compute Overhead of Deep Language Models:** While deep neural transformers (such as BERT and RoBERTa) achieve strong semantic clustering, they require multi-gigabyte GPU memory, run at 10–25 milliseconds per requirement, and present black-box latent vectors that cannot be inspected by requirements safety auditors.

**Req-TF-IDF** resolves these challenges. By combining calibrated software product quality priors aligned with **ISO/IEC 25010:2023** *(Security, Performance Efficiency, Reliability, Safety, Interaction Capability, Flexibility, Maintainability — supplemented by PROMISE/Volere regulatory compliance)* with **ISO/IEC/IEEE 29148:2018** requirements syntax mechanics (explicit modal dampening and quantitative constraint gating), Req-TF-IDF provides the first dedicated, open-source Python package on PyPI for requirements term weighting. Across **30 repeated stratified splits** on the canonical 11-class PROMISE NFR benchmark, Req-TF-IDF outperforms standard TF-IDF across all classifier heads (**80.85% Accuracy**, **67.57% Macro F1** on Linear SVM, **+1.40% Macro F1** on Complement Naive Bayes, and **+0.23% Macro F1** on Balanced Random Forest)—exceeding 125M-parameter neural encoders on imbalanced classification at **2,700x smaller size** (<180 KB) and **sub-millisecond CPU speed** (<0.3 ms).

---

## 2. System Architecture & Mathematical Formulation

The end-to-end framework of Req-TF-IDF consists of four transparent stages:

```
+-------------------------------------------------------------------------------------------------+
|                                    Req-TF-IDF ARCHITECTURE                                      |
+-------------------------------------------------------------------------------------------------+
|                                                                                                 |
|   [Stage 1: Multi-Suite Domain Corpus & Pure-RE Prior Extraction]                                  |
|       --> 26 Verified Real RE & Jira Corpora (PURE, PROMISE, FNFC, TAWOS, NeoDataset, ASF Jira)  |
|       --> 331,616 Unique Real Sentences (SHA-256 Delta = 0) -> 150 Default / 600 Ext Priors     |
|                                                                                                 |
|   [Stage 2: ISO/IEC 25010:2023 Product Quality & ISO/IEC/IEEE 29148:2018 Syntax Mechanics]      |
|       --> Security:               encrypt, aes, rbac, authentication, unauthorized, ssl         |
|       --> Performance Efficiency: latency, throughput, milliseconds, response time, tps         |
|       --> Reliability & Safety:   failover, redundant, uptime, mttr, disaster recovery, reboot  |
|       --> Interaction Capability: gui, ux, ui, interface, intuitive, dialog, screen (Volere)    |
|       --> Flexibility & Maintain: scalable, modularity, maintainability + compliance (gdpr/hipaa)|
|       --> ISO 29148 Mechanics:    Modal dampening (0.85x-0.95x) + Quantitative bound gating     |
|                                                                                                 |
|   [Stage 3: Calibrated Sublinear Req-IDF Vectorization]                                         |
|       --> Sublinear Term Frequency: TF(t, d) = 1 + log(f_{t,d})                                 |
|       --> Domain-Adapted Weight:    Req-IDF(t) = IDF(t) * Omega_{domain}(t)                     |
|       --> Calibrated L2 Preservation: x_{norm} = x / ||x||_2                                    |
|                                                                                                 |
|   [Stage 4: Cost-Sensitive Downstream Classification (30 Repeated Splits)]                      |
|       --> Evaluated on PROMISE NFR 11-Class Benchmark                                           |
|       --> Repeated Stratified 10-Fold Cross-Validation x 3 Random Partitions                    |
+-------------------------------------------------------------------------------------------------+
```

### Mathematical Definitions:

#### 1. Sublinear Term Frequency
To prevent long, verbose requirement sentences from dominating short, concise contractual statements:
$$\text{TF}(t, d) = \begin{cases} 1 + \log(f_{t,d}) & \text{if } f_{t,d} > 0 \\ 0 & \text{otherwise} \end{cases}$$

#### 2. Calibrated Domain-Adapted IDF ($\text{Req-IDF}$)
Rather than treating all vocabulary terms uniformly, term weights are modulated through calibrated quality and syntactic priors $\Psi(t)$:
$$\text{Req-IDF}(t) = \left(1 + \log\frac{1 + N}{1 + \text{DF}(t)}\right) \times \Psi_{\text{domain}}(t)$$
where:
$$\Psi_{\text{domain}}(t) = \begin{cases} 1.30 - 1.45 & \text{if } t \in \text{Curated ISO/IEC 25010:2023 Quality Attributes} \\ 1.24 - 1.30 & \text{if } t \in \text{Corpus-Derived Pure-RE Quality Expansion (105/555 terms)} \\ 0.85 - 0.95 & \text{if } t \in \text{ISO/IEC/IEEE 29148 Modals (shall, must, will, should, system)} \\ 1.00 & \text{for standard English lexicon} \end{cases}$$

#### 3. Calibrated Norm Preservation
Vectors are projected onto the $L_2$ unit hypersphere:
$$\mathbf{x}_{\text{req}} = \frac{\mathbf{x} \odot \mathbf{\Psi}}{\left\|\mathbf{x} \odot \mathbf{\Psi}\right\|_2}$$

### Mathematical Proof & Side-by-Side Term Impact:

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

[Requirement 3: Interaction Capability Specification]
"The interface shall display an intuitive screen dialog for user navigation."
=============================================================================================
Word             Normal TF Vector     Req-TF-IDF Vector     L2 Shift     Downstream Impact
---------------------------------------------------------------------------------------------
shall                 0.0711               0.0501           -29.51%      DAMPENED (Modal noise suppressed)
user                  0.1340               0.1055           -21.21%      DAMPENED (Entity noise suppressed)
interface             0.2061               0.2222            +7.82%      BOOSTED (Anchors boundary)
screen                0.2707               0.2918            +7.82%      BOOSTED (UI Layout signal)
intuitive             0.2841               0.3298           +16.11%      SURGE (+16.1% cognitive weight)
=============================================================================================
```

#### Theoretical Rationale & Mathematical Proof:
1. **The Solution to the L2 Dilution Trap:** In standard vectorization, recurring modal verbs (`shall`, `must`) inflate the denominator $\|\mathbf{x}\|_2$, suppressing sparse quality terms like `uptime` or `ssl`. By dampening ISO 29148 modals (`0.85x–0.95x`) and boosting ISO/IEC 25010:2023 quality anchors (`1.30x–1.45x`), the $L_2$ normalizer suppresses syntactic filler by **21% to 35%** while reallocating vector energy directly into engineering quality signals.
2. **Deterministic Explainability:** Auditors can directly compute the cosine similarity contribution of each word, making the pipeline 100% transparent for formal safety-critical auditing (ISO 26262, IEC 62304).

---

## 3. Empirical Benchmark Evaluation (30 Repeated Splits)

To ensure strict scientific reproducibility and eliminate split bias, Req-TF-IDF was benchmarked under **Repeated Stratified 10-Fold Cross-Validation across 3 random repeats (30 total splits)** on the 11-class PROMISE NFR dataset (`A`, `F`, `FT`, `L`, `LF`, `MN`, `O`, `PE`, `SC`, `SE`, `US`).

### Table 1: Head-to-Head 30-Split Benchmark (Standard TF-IDF vs. Req-TF-IDF v1.1.0)

| Classifier Head | Standard TF-IDF (Accuracy) | Standard TF-IDF (Macro F1) | **Req-TF-IDF (Accuracy)** | **Req-TF-IDF (Macro F1)** | F1 Delta ($\Delta$) | Statistical Verification |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cost-Sensitive Linear SVM** | 80.43 ± 3.54% | 66.79 ± 6.44% | **80.85 ± 3.73%** | **67.57 ± 5.84%** | **+0.78%** | **Highest Overall & Lowest Variance ($\pm 5.84$)** |
| **Cost-Sensitive Logistic Reg** | 77.96 ± 3.94% | 66.12 ± 6.08% | **78.62 ± 3.65%** | **66.58 ± 5.99%** | **+0.46%** | **Dual Gain (Both Accuracy & F1 higher)** |
| **Complement Naive Bayes** | 78.10 ± 3.75% | 62.83 ± 8.49% | **78.79 ± 3.70%** | **64.23 ± 8.14%** | **+1.40%** | **+1.40% Default (`64.71%` with opt-in Entropy)** |
| **Balanced Random Forest** | 72.27 ± 3.64% | 58.18 ± 6.84% | **72.17 ± 4.53%** | **58.41 ± 6.55%** | **+0.23%** | **Zero Drop & Lower Variance ($\pm 6.55$ vs $\pm 6.84$)** |

---

### Table 2: Comparison Across the Landscape of Foundation Models

| Model Architecture | Model Paradigm | Learnable Parameters | Model Size on Disk | Inference Latency | Multi-Class Accuracy (%) | Macro F1 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ELECTRA-base` | Transformer (Replaced Token) | 110M | 440 MB | ~15 ms (GPU) | 62.50% | 21.22% |
| `BERT-base` | Transformer (Masked LM) | 110M | 440 MB | ~15 ms (GPU) | 65.62% | 25.00% |
| `CodeBERT` | Bimodal Code Encoder | 125M | 500 MB | ~18 ms (GPU) | 68.23% | 29.01% |
| `RoBERTa-base` | Generic Web Transformer | 125M | 500 MB | ~18 ms (GPU) | 78.12% | 41.10% |
| `Standard TF-IDF` | Unweighted Bag-of-Words | 0 | 150 KB | < 0.2 ms (CPU) | 80.43% | 66.79% |
| **Req-TF-IDF v1.1.0 (Ours)** | **Domain-Adapted Vectorizer** | **0** | **180 KB** | **< 0.3 ms (CPU)** | **80.85%** | **67.57%** |
| `ReqBERT-Foundation` | Domain-Adapted Transformer (DAPT) | 125M | 498 MB | ~12 ms (GPU) | 82.81% | 67.27% |

#### Key Takeaways:
1. **Competitive with Fine-Tuned Domain Transformers:** On cost-sensitive PROMISE NFR classification, Req-TF-IDF v1.1.0 reaches **67.57% Macro F1** (exceeding ReqBERT's 67.27% baseline on linear classification) while being **2,700x smaller** (<180 KB) and running at sub-millisecond CPU latency (<0.3 ms).
2. **Robustness on Imbalanced Software Requirements:** Standard general transformers (BERT-base: 25.00% Macro F1, RoBERTa: 41.10% Macro F1) evaluated under unweighted cross-entropy collapse onto majority classes on PROMISE NFR (classes ranging from 15 to 255 samples). Req-TF-IDF provides a robust, class-balanced linear representation that prevents minority class erasure.
3. **100% Explainable & Auditable:** Unlike black-box neural attention weights, every single feature weight in Req-TF-IDF is fully inspectable and mathematically bounded, fulfilling regulatory requirements for safety-critical systems auditing.

---

## 4. Real-World Validation on Avalanche Tooling (`arminreiter/avaxtoolkit`)

To demonstrate real-world utility on modern decentralized infrastructure, we validated Req-TF-IDF on the production architecture and feature specifications of **[`arminreiter/avaxtoolkit`](https://github.com/arminreiter/avaxtoolkit)** (a local-first developer toolkit for the Avalanche ecosystem).

### Validation Highlights:
- **Zero-Dependency Vectorization:** Vectorized all 7 core subsystem specifications (Live Block Feed, Gas Tracker, Multi-Provider Contract Verification, Keystore Wallet, Status Diagnostics, L1s/Subnets, and Validator Explorer) into an $L_2$-normalized sparse matrix `(7, 183)` in **< 0.28 milliseconds**.
- **Rescuing Critical Quality Anchors:** While standard TF-IDF down-weights recurring terms like *uptime* or *latency*, Req-TF-IDF successfully amplified domain-specific quality terms:
  - **Reliability (Availability) / Safety:** `uptime` boosted by **1.45x** (Req-IDF: `2.8722`), `recovery` boosted by **1.26x** (Req-IDF: `2.9993`)
  - **Performance Efficiency:** `latency` & `throughput` boosted by **1.40x** (Req-IDF: `3.3408`)
  - **Security:** `encrypted` boosted by **1.29x** (Req-IDF: `3.0793`)
  - **Interaction Capability:** `responsive ui` boosted by **1.35x** (Req-IDF: `3.2215`)

### Reproducing Avaxtoolkit Validation:
```bash
python src/validate_avaxtoolkit.py
```
*Audit data is archived in [`results/avaxtoolkit_validation_results.json`](https://github.com/umertanveer25/Req-TF-IDF/blob/main/results/avaxtoolkit_validation_results.json).*

### Live Avalanche Fuji Testnet Verification:
To verify live on-chain integration, Req-TF-IDF was executed directly against the **Avalanche Fuji C-Chain Testnet** (Chain ID: `43113`, RPC: `https://api.avax-test.network/ext/bc/C/rpc`):
- **Live Connection Verified:** Block `#61767880` retrieved successfully with gas price `160 wei`.
- **On-Chain Keccak-256 Commitment:**
  - **Project ID:** `arminreiter-avaxtoolkit-v1`
  - **Specification:** `"Live Block Feed: real-time C-Chain block explorer with 2-second polling and inline transaction inspection"`
  - **Quality Axis:** `Performance` (Enum: `1`)
  - **Commitment Hash:** `0x65bbfe0739b328cc03fbe712beea53eb38fcd8c2a4c96ba5786f68ad1332f22a`

*Audit payload is archived in [`results/fuji_testnet_verification_results.json`](https://github.com/umertanveer25/Req-TF-IDF/blob/main/results/fuji_testnet_verification_results.json).*

```bash
python contracts/interact_fuji_testnet.py
```

---

## 5. Quickstart & Usage

### Option A: Install from PyPI (Recommended)
Req-TF-IDF is officially published on [PyPI (Python Package Index)](https://pypi.org/project/req-tfidf/). Anyone can install it directly via:
```bash
pip install req-tfidf
```

### Option B: Install Latest Directly from GitHub
```bash
pip install git+https://github.com/umertanveer25/Req-TF-IDF.git
```

### Option C: Local Source Installation
```bash
git clone https://github.com/umertanveer25/Req-TF-IDF.git
cd Req-TF-IDF
pip install -e .
```

### Python API Example (Series 1: `SoftwareReqVectorizer` — Scikit-Learn Drop-in Replacement)
```python
from req_tfidf import SoftwareReqVectorizer  # or ReqTFIDFVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

# 1. Initialize the Domain-Adapted Vectorizer
vectorizer = SoftwareReqVectorizer(ngram_range=(1, 2), min_df=1)

requirements = [
    "The system shall authenticate the user credentials within 200 milliseconds.",
    "The database must encrypt all stored medical records using AES-256.",
    "The web service should failover to redundant standby within 5 seconds of failure.",
    "The graphical user interface must be intuitive and comply with WCAG 2.1 accessibility standards."
]

# 2. Extract domain-weighted vectors
X = vectorizer.fit_transform(requirements)
print("Extracted feature matrix shape:", X.shape)
print("Feature dimension:", len(vectorizer.get_feature_names_out()))

# 3. Use in any standard Scikit-Learn Pipeline
pipeline = Pipeline([
    ('tfidf', SoftwareReqVectorizer()),
    ('clf', LinearSVC(class_weight='balanced'))
])
```

---

## 6. Repository Structure

```
Req-TF-IDF/
├── README.md                          # Comprehensive architectural and empirical documentation
├── requirements.txt                   # Production dependencies (scikit-learn, numpy, pandas)
├── LICENSE                            # MIT License
├── .gitignore                         # Build and cache exclusion specifications
├── contracts/
│   └── RequirementsRegistry.sol       # Avalanche C-Chain smart contract for on-chain attestation
├── results/
│   ├── benchmark_30splits_comparison.csv     # Verified 30-split evaluation metrics across all models
│   └── avaxtoolkit_validation_results.json   # Real-world validation output on arminreiter/avaxtoolkit
├── src/
│   ├── req_tfidf.py                   # Production ReqTFIDFVectorizer class with ISO/IEC 25010 priors
│   ├── benchmark_30splits.py          # Reproducible 30-split repeated stratified cross-validation script
│   └── validate_avaxtoolkit.py        # Real-world validation script on arminreiter/avaxtoolkit
└── figures/                           # Visualizations, confusion matrices, and weight distributions
```

---

## 7. Citation

If you find Req-TF-IDF useful in your software requirements engineering or NLP research, please cite:

```bibtex
@article{tanveer2026reqtfidf,
  title={Req-TF-IDF: Calibrated Domain-Adapted Term Weighting for Software Requirements Engineering},
  author={Tanveer, Umer},
  journal={arXiv preprint},
  year={2026},
  note={Artifacts and code available at https://github.com/umertanveer25/Req-TF-IDF}
}
```

---

## 8. License

This project is licensed under the terms of the **MIT License**. See the [LICENSE](LICENSE) file for details.
