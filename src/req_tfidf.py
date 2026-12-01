import os
import re
import json
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

# Core 45 Domain Priors grounded in ISO/IEC 25010:2023 Product Quality Characteristics
# and subcharacteristics, supplemented with PROMISE/Volere regulatory compliance terms.
ISO_IEC_25010_PRIORS = {
    # Security (ISO/IEC 25010:2023 Top-Level Characteristic)
    "encrypt": 1.40, "encryption": 1.40, "aes": 1.45, "ssl": 1.40, "tls": 1.40,
    "authenticate": 1.40, "authentication": 1.40, "authorize": 1.40, "authorization": 1.40,
    "rbac": 1.45, "password": 1.35, "credential": 1.35, "unauthorized": 1.40, "confidentiality": 1.40,
    
    # Performance Efficiency (ISO/IEC 25010:2023 Top-Level Characteristic)
    "latency": 1.40, "throughput": 1.40, "bandwidth": 1.35, "millisecond": 1.45, "milliseconds": 1.45,
    "concurrent": 1.40, "tps": 1.45, "response time": 1.40,
    
    # Reliability [Fault Tolerance, Availability] & Safety [Fail-Safe] (ISO/IEC 25010:2023)
    "failover": 1.45, "redundant": 1.40, "redundancy": 1.40, "uptime": 1.45, "mttr": 1.45, 
    "mtbf": 1.45, "disaster recovery": 1.45, "reboot": 1.40,
    
    # Interaction Capability (ISO/IEC 25010:2023; replaces 2011 Usability) & UI Layout (Volere)
    "gui": 1.40, "ux": 1.40, "ui": 1.35, "screen": 1.30, "interface": 1.30, "dialog": 1.35, "intuitive": 1.40,
    
    # Flexibility [Scalability] & Maintainability [Modularity] (ISO/IEC 25010:2023) + Regulatory Compliance (Volere)
    "scalable": 1.45, "scalability": 1.45, "compliance": 1.40, "gdpr": 1.45, "hipaa": 1.45,
    "modular": 1.35, "modularity": 1.40, "maintainability": 1.40
}

def _load_priors_json(filename):
    """Loads deterministic Pure-RE prior dictionary built from 26 real RE datasets."""
    candidates = [
        os.path.join(os.path.dirname(__file__), "data", filename),
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "req_tfidf", "data", filename),
    ]
    for data_path in candidates:
        if os.path.exists(data_path):
            with open(data_path, "r", encoding="utf-8") as f:
                return json.load(f)
    return dict(ISO_IEC_25010_PRIORS)

PURE_RE_150_PRIORS = _load_priors_json("pure_re_150_priors.json")
PURE_RE_600_PRIORS = _load_priors_json("pure_re_600_priors.json")

# Universal Requirement Modals & Boilerplate Tokens for Dampening
DEFAULT_MODAL_PRIORS = {
    "shall": 0.85,
    "must": 0.85,
    "will": 0.90,
    "should": 0.90,
    "system": 0.90,
    "user": 0.95
}

_QUANT_PATTERN = re.compile(
    r"(\b\d+(?:\.\d+)?\s*(?:%|ms|msec|millisecond|milliseconds|sec|second|seconds|min|minute|minutes|hour|hours|"
    r"tps|rps|kbps|mbps|gbps|mb|gb|kb|hz|mhz)\b|"
    r"\b(?:aes|rsa|sha|tls|ssl|iso|wcag|hipaa|gdpr|ieee)[-\s]?\d+\b|"
    r"(?:<=|>=|<|>|\bwithin\s+\d+|\bat\s+least\s+\d+|\bat\s+most\s+\d+|\bno\s+more\s+than\s+\d+))",
    flags=re.IGNORECASE,
)

_CRUD_MODAL_PATTERN = re.compile(
    r"\b(?:shall|must|will|should)\s+(?:be\s+able\s+to\s+|allow\s+(?:the\s+)?user\s+to\s+)?"
    r"(?:create|add|edit|modify|update|delete|remove|view|display|list|select|enter|click|navigate|print|export)\b",
    flags=re.IGNORECASE,
)


def augment_re_structural_tokens(text: str) -> str:
    """
    Extracts symbolic syntactic RE cues without heavy NLP parsing:
    - __re_quant_bound__: quantitative bounds & engineering units (NFR indicator)
    - __re_crud_action__: RFC 2119 modal + CRUD action frame (Functional indicator)
    """
    markers = []
    q_matches = _QUANT_PATTERN.findall(text)
    if q_matches:
        markers.append(" __re_quant_bound__ " * min(2, len(q_matches)))
    if _CRUD_MODAL_PATTERN.search(text):
        markers.append(" __re_crud_action__ ")
    if not markers:
        return text
    return text + " " + " ".join(markers)


class ReqTFIDFVectorizer(BaseEstimator, TransformerMixin):
    """
    ReqTF-IDF (v1.1.0): Domain-Adapted Term-Weighting Vectorizer for Software Requirements Engineering.

    Combines:
    1. Deterministic 150-term default Pure-RE priors (PURE_RE_150_PRIORS: 45 core ISO/IEC 25010:2023 + Volere
       seeds and 105 high-precision cross-domain RE quality terms) with optional 600-term PURE_RE_600_PRIORS.
    2. Explicit ISO/IEC/IEEE 29148:2018 & RFC 2119 modal-verb dampening (dampen_modals=True, 0.85x-0.95x).
    3. RE Structural Constraint & CRUD Gating (structural_gating=True).
    4. Opt-in Balanced Class-Skew Entropy-Dispersion tuning when fit(X, y) receives labels (entropy_dispersion=True).
    5. Unit L2 hypersphere normalization preserving cosine geometry and non-negativity.
    """
    def __init__(
        self,
        domain_priors=None,
        modal_priors=None,
        dampen_modals=True,
        structural_gating=True,
        entropy_dispersion=False,
        alpha_entropy=0.15,
        beta_dampen=0.15,
        shrinkage_tau=4.0,
        min_df=2,
        max_features=35000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    ):
        self.domain_priors = domain_priors if domain_priors is not None else PURE_RE_150_PRIORS
        self.modal_priors = modal_priors if modal_priors is not None else DEFAULT_MODAL_PRIORS
        self.dampen_modals = dampen_modals
        self.structural_gating = structural_gating
        self.entropy_dispersion = entropy_dispersion
        self.alpha_entropy = alpha_entropy
        self.beta_dampen = beta_dampen
        self.shrinkage_tau = shrinkage_tau
        self.min_df = min_df
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self.vectorizer = TfidfVectorizer(
            min_df=self.min_df,
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            sublinear_tf=self.sublinear_tf,
            norm="l2",
        )
        self.vocabulary_ = {}
        self.req_idf_diag_ = None
        self.psi_ = None

    def _sanitize(self, raw_documents):
        """Sanitizes document inputs against None and non-string types, applying RE gating if enabled."""
        if raw_documents is None:
            raise ValueError("raw_documents cannot be None.")
        clean = []
        for doc in raw_documents:
            s = doc if isinstance(doc, str) else ""
            if self.structural_gating and s:
                s = augment_re_structural_tokens(s)
            clean.append(s)
        return clean

    def fit(self, raw_documents, y=None):
        sanitized = self._sanitize(raw_documents)
        self.vectorizer.fit(sanitized)
        self.vocabulary_ = self.vectorizer.vocabulary_
        std_idf = self.vectorizer.idf_
        V = len(std_idf)

        psi = np.ones(V, dtype=np.float64)
        for term, idx in self.vocabulary_.items():
            boost = 1.0
            if term in self.domain_priors:
                boost = self.domain_priors[term]
            elif self.dampen_modals and term in self.modal_priors:
                boost = self.modal_priors[term]
            elif self.structural_gating and term == "__re_quant_bound__":
                boost = 1.45
            elif self.structural_gating and term == "__re_crud_action__":
                boost = 1.25
            else:
                tokens = term.split()
                domain_boosts = [self.domain_priors[t] for t in tokens if t in self.domain_priors]
                if domain_boosts:
                    boost = max(domain_boosts)
                elif self.dampen_modals:
                    modal_boosts = [self.modal_priors[t] for t in tokens if t in self.modal_priors]
                    if modal_boosts and len(modal_boosts) == len(tokens):
                        boost = min(modal_boosts)
            psi[idx] = boost

        if self.entropy_dispersion and y is not None:
            y_arr = np.asarray(y)
            classes, counts = np.unique(y_arr, return_counts=True)
            if len(classes) > 1:
                X_bin = self.vectorizer.transform(sanitized)
                X_bin.data = np.ones_like(X_bin.data)
                C = len(classes)
                bal_df = np.zeros((C, V), dtype=np.float64)
                for ci, (cv, cc) in enumerate(zip(classes, counts)):
                    df_c = np.asarray(X_bin[y_arr == cv].sum(axis=0)).ravel()
                    bal_df[ci, :] = (df_c + 0.5) / (cc + 1.0)
                total_df = np.asarray(X_bin.sum(axis=0)).ravel()
                probs = bal_df / (bal_df.sum(axis=0) + 1e-12)
                ent = -np.sum(probs * np.log(probs + 1e-12), axis=0)
                spec = np.clip(1.0 - (ent / np.log(C)), 0.0, 1.0)
                rel = 1.0 - np.exp(-total_df / self.shrinkage_tau)
                centered = (spec * rel) - 0.15
                ef = np.where(
                    centered >= 0,
                    1.0 + self.alpha_entropy * (centered / 0.85),
                    1.0 - self.beta_dampen * np.clip(-centered / 0.15, 0.0, 1.0) * rel,
                )
                psi = psi * ef

        self.psi_ = psi.reshape(1, -1)
        self.req_idf_diag_ = std_idf * psi
        return self

    def transform(self, raw_documents):
        sanitized = self._sanitize(raw_documents)
        X_base = self.vectorizer.transform(sanitized)
        return normalize(X_base.multiply(self.psi_), norm="l2")

    def fit_transform(self, raw_documents, y=None):
        return self.fit(raw_documents, y).transform(raw_documents)

    def get_feature_names_out(self):
        return self.vectorizer.get_feature_names_out()


class SoftwareReqVectorizer(ReqTFIDFVectorizer):
    """
    Series 1 — Software Requirements Engineering Vectorizer
    (ISO/IEC 25010:2023 Product Quality + ISO/IEC/IEEE 29148:2018 Syntax).

    Domain-named primary entry point in the Req-TF-IDF series:
        from req_tfidf import SoftwareReqVectorizer
    """
    pass
