import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

# Domain priors grounded in ISO/IEC 25010 Quality Model
ISO_IEC_25010_PRIORS = {
    # Security (SE)
    "encrypt": 1.40, "encryption": 1.40, "aes": 1.45, "ssl": 1.40, "tls": 1.40,
    "authenticate": 1.40, "authentication": 1.40, "authorize": 1.40, "authorization": 1.40,
    "rbac": 1.45, "password": 1.35, "credential": 1.35, "unauthorized": 1.40, "confidentiality": 1.40,
    
    # Performance Efficiency (PE)
    "latency": 1.40, "throughput": 1.40, "bandwidth": 1.35, "millisecond": 1.45, "milliseconds": 1.45,
    "concurrent": 1.40, "tps": 1.45, "response time": 1.40,
    
    # Fault-Tolerance (FT) & Availability (A)
    "failover": 1.45, "redundant": 1.40, "redundancy": 1.40, "uptime": 1.45, "mttr": 1.45, 
    "mtbf": 1.45, "disaster recovery": 1.45, "reboot": 1.40,
    
    # Usability (US) & Look and Feel (LF)
    "gui": 1.40, "ux": 1.40, "ui": 1.35, "screen": 1.30, "interface": 1.30, "dialog": 1.35, "intuitive": 1.40,
    
    # Scalability (SC) & Legal (L) & Maintainability (MN)
    "scalable": 1.45, "scalability": 1.45, "compliance": 1.40, "gdpr": 1.45, "hipaa": 1.45,
    "modular": 1.35, "modularity": 1.40, "maintainability": 1.40
}

class ReqTFIDFVectorizer(BaseEstimator, TransformerMixin):
    """
    ReqTF-IDF: Domain-Adapted Term-Weighting Vectorizer for Software Requirements Engineering.
    Modulates standard inverse document frequency with ISO/IEC 25010 quality priors while preserving L2 norm.
    """
    def __init__(self, domain_priors=None, min_df=2, max_features=35000, 
                 ngram_range=(1, 2), sublinear_tf=True):
        self.domain_priors = domain_priors if domain_priors is not None else ISO_IEC_25010_PRIORS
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

    def fit(self, raw_documents, y=None):
        self.vectorizer.fit(raw_documents)
        self.vocabulary_ = self.vectorizer.vocabulary_
        std_idf = self.vectorizer.idf_
        
        req_weights = np.zeros_like(std_idf)
        for term, idx in self.vocabulary_.items():
            boost = 1.0
            if term in self.domain_priors:
                boost = self.domain_priors[term]
            else:
                for token in term.split():
                    if token in self.domain_priors:
                        boost = max(boost, self.domain_priors[token])
            req_weights[idx] = std_idf[idx] * boost
            
        self.req_idf_diag_ = req_weights
        return self

    def transform(self, raw_documents):
        X_base = self.vectorizer.transform(raw_documents)
        ratio = (self.req_idf_diag_ / self.vectorizer.idf_).reshape(1, -1)
        return normalize(X_base.multiply(ratio), norm="l2")

    def fit_transform(self, raw_documents, y=None):
        return self.fit(raw_documents, y).transform(raw_documents)

    def get_feature_names_out(self):
        return self.vectorizer.get_feature_names_out()
