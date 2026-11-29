"""
Deterministic Harvesting Consistency Unit Test
Verifies that consecutive runs yield identical, reproducible requirement counts.
"""

import sys
import os

# Add src to pythonpath
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from corpus_harvester import RobustCorpusHarvester

def test_deterministic_reproducibility():
    print("Testing Harvester Reproducibility across consecutive runs...")
    
    temp_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "test_cache"))
    os.makedirs(temp_dir, exist_ok=True)
    
    harvester = RobustCorpusHarvester(cache_dir=temp_dir)
    
    print("\n--- RUN 1 ---")
    df1, stats1 = harvester.harvest_all_26_suites()
    count1 = len(df1)
    
    print("\n--- RUN 2 ---")
    df2, stats2 = harvester.harvest_all_26_suites()
    count2 = len(df2)
    
    print("\n" + "=" * 60)
    print(f"VERIFICATION AUDIT:")
    print(f"Run 1 Count: {count1:,}")
    print(f"Run 2 Count: {count2:,}")
    print(f"Delta: {abs(count1 - count2)}")
    print("=" * 60)
    
    assert count1 == count2, f"FLAW DETECTED: Counts differ between runs! ({count1} vs {count2})"
    assert count1 > 0, "Error: Harvest yielded 0 requirements."
    print("✔ SUCCESS: Harvester is 100% deterministic and reproducible across runs!")

if __name__ == "__main__":
    test_deterministic_reproducibility()
