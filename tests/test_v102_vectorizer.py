"""
Automated Verification Suite for Req-TF-IDF v1.0.2:
1. Exact 150-term default Pure-RE prior dictionary + 600-term extended dictionary + SHA-256 seals.
2. Structural Quantitative Constraint & RFC 2119 Modal/CRUD Gating.
3. Optional Balanced Entropy-Dispersion + Unsupervised mode.
4. Input sanitization (None, empty strings, unseen vocabulary).
5. Scikit-Learn Pipeline compatibility & joblib serialization parity.
"""

import io
import json
import hashlib
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from req_tfidf import (
    __version__,
    SoftwareReqVectorizer,
    ReqTFIDFVectorizer,
    PURE_RE_150_PRIORS,
    PURE_RE_600_PRIORS,
    ISO_IEC_25010_PRIORS,
    DEFAULT_MODAL_PRIORS,
    augment_re_structural_tokens,
)


def test_version_and_dictionaries():
    assert __version__ == "1.1.0", f"Expected 1.1.0, got {__version__}"
    assert issubclass(SoftwareReqVectorizer, ReqTFIDFVectorizer)
    import req_tfidf
    assert hasattr(req_tfidf, "RobustCorpusHarvester")
    assert hasattr(req_tfidf, "RequirementsHarvester")
    assert len(ISO_IEC_25010_PRIORS) == 45
    assert len(PURE_RE_150_PRIORS) == 150, f"Expected 150 default Pure-RE priors, got {len(PURE_RE_150_PRIORS)}"
    assert len(PURE_RE_600_PRIORS) == 600, f"Expected 600 extended Pure-RE priors, got {len(PURE_RE_600_PRIORS)}"

    sha150 = hashlib.sha256(json.dumps(PURE_RE_150_PRIORS, sort_keys=True).encode("utf-8")).hexdigest()
    sha600 = hashlib.sha256(json.dumps(PURE_RE_600_PRIORS, sort_keys=True).encode("utf-8")).hexdigest()
    assert sha150.startswith("9d19bb9b51a33dc3"), f"Unexpected 150-dict SHA-256: {sha150}"
    assert sha600.startswith("2711536171220531"), f"Unexpected 600-dict SHA-256: {sha600}"

    for k in ISO_IEC_25010_PRIORS:
        assert k in PURE_RE_150_PRIORS and k in PURE_RE_600_PRIORS
    print(f"✔ Version {__version__} | 150 Default ({sha150[:12]}) & 600 Extended ({sha600[:12]}) verified.")


def test_structural_gating_and_sanitization():
    q_aug = augment_re_structural_tokens("The system shall achieve 99.99% uptime and < 200 ms latency.")
    assert "__re_quant_bound__" in q_aug

    c_aug = augment_re_structural_tokens("The user shall view and edit their profile settings.")
    assert "__re_crud_action__" in c_aug

    vec = ReqTFIDFVectorizer(min_df=1, entropy_dispersion=True)
    docs = [
        "The system shall achieve 99.99% uptime and encrypt AES-256 credentials.",
        "The user shall create and delete dashboard reports.",
        None,
        "",
        "Unauthorized access shall be logged within 5 ms.",
    ]
    y = [1, 0, 0, 0, 1]
    X = vec.fit_transform(docs, y)
    assert X.shape[0] == 5
    assert X[2].nnz == 0 and X[3].nnz == 0

    X_unseen = vec.transform(["completely_unknown_token_xyz"])
    assert X_unseen.shape == (1, X.shape[1]) and X_unseen.nnz == 0
    print("✔ Structural gating, None/empty sanitization, and unseen-vocab checks passed.")


def test_sklearn_pipeline_and_pickling():
    docs = [
        "All passwords must be encrypted using AES-256 cryptography.",
        "System throughput shall exceed 500 tps with latency < 100 ms.",
        "Failover recovery shall restore uptime within 30 seconds.",
        "The user shall view, sort, and export the invoice list.",
        "The admin shall create and update account permissions.",
        "The form shall allow the user to edit contact details.",
    ]
    y = [1, 1, 1, 0, 0, 0]

    pipe = Pipeline([
        ("tfidf", ReqTFIDFVectorizer(min_df=1)),
        ("clf", SVC(kernel="linear", class_weight="balanced", random_state=42)),
    ])
    pipe.fit(docs, y)
    preds1 = pipe.predict(docs)

    buf = io.BytesIO()
    joblib.dump(pipe, buf)
    buf.seek(0)
    pipe2 = joblib.load(buf)
    preds2 = pipe2.predict(docs)
    assert np.array_equal(preds1, preds2)

    vec_unsup = ReqTFIDFVectorizer(min_df=1).fit(docs)
    X_unsup = vec_unsup.transform(docs)
    assert np.allclose(np.linalg.norm(X_unsup.toarray(), axis=1), 1.0)

    sw_vec = clone(SoftwareReqVectorizer(min_df=1))
    assert isinstance(sw_vec, SoftwareReqVectorizer)
    X_sw = sw_vec.fit_transform(docs)
    assert np.allclose(X_sw.toarray(), X_unsup.toarray())
    print("✔ Scikit-Learn Pipeline, clone, joblib serialization, SoftwareReqVectorizer, and L2 norm checks passed.")


if __name__ == "__main__":
    test_version_and_dictionaries()
    test_structural_gating_and_sanitization()
    test_sklearn_pipeline_and_pickling()
    print("\nALL V1.1.0 VERIFICATION TESTS PASSED!")
