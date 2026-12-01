import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

# Domain priors grounded in ISO/IEC 25010 Product Quality Model
# supplemented with canonical requirements engineering taxonomies (e.g. Volere).
ISO_IEC_25010_PRIORS = {
    # Security (ISO 25010 Top-Level Characteristic)
    "encrypt": 1.40, "encryption": 1.40, "aes": 1.45, "ssl": 1.40, "tls": 1.40,
    "authenticate": 1.40, "authentication": 1.40, "authorize": 1.40, "authorization": 1.40,
    "rbac": 1.45, "password": 1.35, "credential": 1.35, "unauthorized": 1.40, "confidentiality": 1.40,
    
    # Performance Efficiency (ISO 25010 Top-Level Characteristic)
    "latency": 1.40, "throughput": 1.40, "bandwidth": 1.35, "millisecond": 1.45, "milliseconds": 1.45,
    "concurrent": 1.40, "tps": 1.45, "response time": 1.40,
    
    # Reliability Subcharacteristics (Fault Tolerance & Availability)
    "failover": 1.45, "redundant": 1.40, "redundancy": 1.40, "uptime": 1.45, "mttr": 1.45, 
    "mtbf": 1.45, "disaster recovery": 1.45, "reboot": 1.40,
    
    # Usability / Interaction Capability (ISO 25010) & UI Layout (Volere)
    "gui": 1.40, "ux": 1.40, "ui": 1.35, "screen": 1.30, "interface": 1.30, "dialog": 1.35, "intuitive": 1.40,
    
    # Flexibility Subcharacteristics (Scalability) & Compliance / Maintainability
    "scalable": 1.45, "scalability": 1.45, "compliance": 1.40, "gdpr": 1.45, "hipaa": 1.45,
    "modular": 1.35, "modularity": 1.40, "maintainability": 1.40
}

# Universal Requirement Modals & Boilerplate Tokens for Dampening
DEFAULT_MODAL_PRIORS = {
    "shall": 0.85,
    "must": 0.85,
    "will": 0.90,
    "should": 0.90,
    "system": 0.90,
    "user": 0.95
}

class ReqTFIDFVectorizer(BaseEstimator, TransformerMixin):
    """
    ReqTF-IDF: Domain-Adapted Term-Weighting Vectorizer for Software Requirements Engineering.
    
    Modulates standard inverse document frequency (IDF) with ISO/IEC 25010 quality priors 
    and optional modal-verb dampening while preserving L2 unit hypersphere normalization.
    """
    def __init__(self, domain_priors=None, modal_priors=None, dampen_modals=True,
                 min_df=2, max_features=35000, ngram_range=(1, 2), sublinear_tf=True):
        self.domain_priors = domain_priors if domain_priors is not None else ISO_IEC_25010_PRIORS
        self.modal_priors = modal_priors if modal_priors is not None else DEFAULT_MODAL_PRIORS
        self.dampen_modals = dampen_modals
        self.min_df = min_df
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self.vectorizer = TfidfVectorizer(
            min_df=self.min_df,
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            sublinear_tf=self.sublinear_tf,
            norm="l2"
        )
        self.vocabulary_ = {}
        self.req_idf_diag_ = None

    def _sanitize(self, raw_documents):
        """Sanitizes document inputs against None and non-string types."""
        if raw_documents is None:
            raise ValueError("raw_documents cannot be None.")
        clean = []
        for doc in raw_documents:
            if doc is None or not isinstance(doc, str):
                clean.append("")
            else:
                clean.append(doc)
        return clean

    def fit(self, raw_documents, y=None):
        sanitized = self._sanitize(raw_documents)
        self.vectorizer.fit(sanitized)
        self.vocabulary_ = self.vectorizer.vocabulary_
        std_idf = self.vectorizer.idf_
        
        req_weights = np.zeros_like(std_idf)
        for term, idx in self.vocabulary_.items():
            boost = 1.0
            if term in self.domain_priors:
                boost = self.domain_priors[term]
            elif self.dampen_modals and term in self.modal_priors:
                boost = self.modal_priors[term]
            else:
                tokens = term.split()
                domain_boosts = [self.domain_priors[t] for t in tokens if t in self.domain_priors]
                if domain_boosts:
                    boost = max(domain_boosts)
                elif self.dampen_modals:
                    modal_boosts = [self.modal_priors[t] for t in tokens if t in self.modal_priors]
                    if modal_boosts and len(modal_boosts) == len(tokens):
                        boost = min(modal_boosts)
            req_weights[idx] = std_idf[idx] * boost
            
        self.req_idf_diag_ = req_weights
        return self

    def transform(self, raw_documents):
        sanitized = self._sanitize(raw_documents)
        X_base = self.vectorizer.transform(sanitized)
        ratio = (self.req_idf_diag_ / self.vectorizer.idf_).reshape(1, -1)
        return normalize(X_base.multiply(ratio), norm="l2")

    def fit_transform(self, raw_documents, y=None):
        return self.fit(raw_documents, y).transform(raw_documents)

    def get_feature_names_out(self):
        return self.vectorizer.get_feature_names_out()
