"""
Deterministic Harvesting Consistency Unit Test
Verifies that consecutive runs yield bit-for-bit identical counts and SHA-256 sequences:
- Uses real 26-dataset verification (331,616 unique real sentences, 0 synthetic rows) when on disk.
- Explicitly sets allow_synthetic_fallback=True in headless CI environments without the 1.8 GB corpus.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from req_tfidf import RobustCorpusHarvester


def test_deterministic_reproducibility():
    print("Testing Harvester Reproducibility across consecutive runs...")
    temp_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "test_cache"))
    os.makedirs(temp_dir, exist_ok=True)

    harvester = RobustCorpusHarvester(cache_dir=temp_dir)
    has_real = (
        os.path.isdir(harvester.datasets_dir)
        and os.path.isdir(os.path.join(harvester.datasets_dir, "19_HF_TAWOS"))
        and os.path.isdir(os.path.join(harvester.datasets_dir, "16_JOSSE_Jira_Dataset"))
    )

    if has_real:
        print("\n[MODE: 100% REAL 26-DATASET VERIFICATION (ZERO SYNTHETIC STRINGS)]")
        df1, _ = harvester.harvest_all_26_suites(allow_synthetic_fallback=False)
        df2, _ = harvester.harvest_all_26_suites(allow_synthetic_fallback=False)
        assert not df1["source"].str.contains("SYNTHETIC", na=False).any(), "Unexpected synthetic string detected!"
        assert len(df1) >= 330000, f"Expected >= 330,000 real sentences, got {len(df1)}"
    else:
        print("\n[MODE: HEADLESS CI SMOKE TEST (explicit allow_synthetic_fallback=True)]")
        df1, _ = harvester.harvest_all_26_suites(allow_synthetic_fallback=True)
        df2, _ = harvester.harvest_all_26_suites(allow_synthetic_fallback=True)

    count1, count2 = len(df1), len(df2)
    print("\n" + "=" * 60)
    print("VERIFICATION AUDIT:")
    print(f"Run 1 Count : {count1:,}")
    print(f"Run 2 Count : {count2:,}")
    print(f"Delta       : {abs(count1 - count2)}")
    print(f"SHA Match   : {df1['sha256'].tolist() == df2['sha256'].tolist()}")
    print("=" * 60)

    assert count1 == count2, f"FLAW DETECTED: Counts differ between runs! ({count1} vs {count2})"
    assert df1["sha256"].tolist() == df2["sha256"].tolist(), "Canonical SHA-256 sequence mismatch!"
    print("✔ SUCCESS: Harvester is 100% deterministic and bit-for-bit reproducible across runs!")


if __name__ == "__main__":
    test_deterministic_reproducibility()
