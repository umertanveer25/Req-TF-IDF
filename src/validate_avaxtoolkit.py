"""
Validation Experiment: Testing Req-TF-IDF on Real-World Avalanche Tooling
Target Repository: arminreiter/avaxtoolkit (https://github.com/arminreiter/avaxtoolkit)

This script extracts module-level specifications directly from arminreiter/avaxtoolkit
and validates how Req-TF-IDF detects, calibrates, and vectors real-world Avalanche specs.
"""

import sys
import os
import json
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.req_tfidf import ReqTFIDFVectorizer

# Real-world specifications extracted directly from arminreiter/avaxtoolkit architecture
AVAXTOOLKIT_SPECS = [
    {
        "module": "Live Block Feed",
        "category": "Performance (PE)",
        "text": "Live Block Feed: real-time C-Chain block explorer with 2-second polling, expandable block details, and inline transaction inspection"
    },
    {
        "module": "Gas Tracker",
        "category": "Performance (PE)",
        "text": "Gas Tracker: current gas price, max fee, and priority fee with sub-second latency tracking"
    },
    {
        "module": "Contract Verification",
        "category": "Security (SE)",
        "text": "Contract Verification: multi-provider verification status with Routescan, Snowscan, Sourcify, and Avalanche Explorer with source code viewer and proxy detection"
    },
    {
        "module": "Wallet Keystore",
        "category": "Security (SE)",
        "text": "Persistent wallet storage with private key, mnemonic, and encrypted keystore import and export"
    },
    {
        "module": "Status Diagnostics",
        "category": "Fault-Tolerance (FT)",
        "text": "Status Diagnostics: uptime analysis with 80% reward threshold tracking, recovery estimates, and actionable health recommendations"
    },
    {
        "module": "L1s and Subnets",
        "category": "Scalability (SC)",
        "text": "L1s and Subnets: browse all L1s, blockchains, and subnet validators with sync status checks and throughput metrics"
    },
    {
        "module": "Validator Overview",
        "category": "Usability (US)",
        "text": "Responsive UI and sortable table of all current validators with stake, uptime, and status dialogs"
    }
]

def run_avaxtoolkit_test():
    print("=" * 80)
    print("VALIDATION EXPERIMENT: Req-TF-IDF on arminreiter/avaxtoolkit (Avalanche)")
    print("=" * 80)

    texts = [item["text"] for item in AVAXTOOLKIT_SPECS]
    vectorizer = ReqTFIDFVectorizer(min_df=1)
    
    # 1. Transform
    X = vectorizer.fit_transform(texts)
    print(f"[OK] Successfully vectorized {X.shape[0]} specifications.")
    print(f"[OK] Sparse hypersphere matrix shape: {X.shape}")
    print(f"[OK] Vocabulary size: {len(vectorizer.vocabulary_)} n-grams")

    # 2. Inspect Boosted Terms
    boosted_terms = []
    for term, idx in vectorizer.vocabulary_.items():
        boost = 1.0
        if term in vectorizer.domain_priors:
            boost = vectorizer.domain_priors[term]
        else:
            for token in term.split():
                if token in vectorizer.domain_priors:
                    boost = max(boost, vectorizer.domain_priors[token])
        if boost > 1.0:
            boosted_terms.append({
                "term": term,
                "boost": boost,
                "calibrated_req_idf": float(vectorizer.req_idf_diag_[idx])
            })

    boosted_terms = sorted(boosted_terms, key=lambda x: x["boost"], reverse=True)

    print("\n[ANALYSIS] Detected ISO/IEC 25010 Quality Anchors in Avaxtoolkit:")
    for b in boosted_terms:
        print(f"  - Term: {b['term']:25} | Prior Boost: {b['boost']:.2f}x | Calibrated Req-IDF: {b['calibrated_req_idf']:.4f}")

    # 3. Save Results
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    os.makedirs(results_dir, exist_ok=True)
    out_file = os.path.join(results_dir, "avaxtoolkit_validation_results.json")
    
    output_payload = {
        "repository": "https://github.com/arminreiter/avaxtoolkit",
        "total_specifications": len(AVAXTOOLKIT_SPECS),
        "matrix_shape": list(X.shape),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "boosted_anchors": boosted_terms,
        "specifications": AVAXTOOLKIT_SPECS
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(f"\n[OK] Validation results saved to: results/avaxtoolkit_validation_results.json")
    print("=" * 80)

if __name__ == "__main__":
    run_avaxtoolkit_test()
