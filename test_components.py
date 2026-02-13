"""
Verification script for Burnout Agent components.
Tests memory, signal extraction (regex fallback), and burnout detector.
"""

import os
import shutil
import unittest
from datetime import datetime

# Import components
from memory_store import StructuredMemory, SemanticMemory
from signal_extractor import SignalExtractor
from burnout_detector import BurnoutDetector

class TestBurnoutAgent(unittest.TestCase):
    
    def setUp(self):
        # Use a temporary test database
        self.test_db_path = "test_data/test_memory.db"
        self.test_faiss_path = "test_data/test_faiss"
        os.makedirs("test_data", exist_ok=True)
        
        self.structured_mem = StructuredMemory(db_path=self.test_db_path)
        # Note: SemanticMemory might require models to download, so we skip deep testing of it if slow, 
        # but we'll try initializing it to ensure imports work.
        self.semantic_mem = None 

    def tearDown(self):
        # Clean up
        try:
            if os.path.exists("test_data"):
                shutil.rmtree("test_data")
        except Exception:
            pass

    def test_structured_memory(self):
        print("\nTesting StructuredMemory...")
        entry = self.structured_mem.log_entry(
            sleep_hours=6.5,
            workload_level=8,
            fatigue_level=7,
            mood="stressed",
            raw_text="Test entry"
        )
        self.assertIsNotNone(entry)
        self.assertEqual(entry["sleep_hours"], 6.5)
        
        recent = self.structured_mem.get_recent(n=1)
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0]["mood"], "stressed")
        print("✅ StructuredMemory working.")

    def test_signal_extractor_regex(self):
        print("\nTesting SignalExtractor (Regex Fallback)...")
        extractor = SignalExtractor()
        # Test 1: Sleep
        res1 = extractor._regex_extract("I only got 4 hours of sleep")
        self.assertEqual(res1["sleep_hours"], 4.0)
        
        # Test 2: Workload
        res2 = extractor._regex_extract("My workload is insane right now")
        self.assertEqual(res2["workload_level"], 9) # 'insane' mapped to 9
        
        # Test 3: Fatigue
        res3 = extractor._regex_extract("I feel completely drained")
        self.assertEqual(res3["fatigue_level"], 9) # 'drained' mapped to 9
        
        print("✅ SignalExtractor (regex) working.")

    def test_burnout_detector(self):
        print("\nTesting BurnoutDetector...")
        # Populate memory with high-risk data
        # 3 days of low sleep + high work
        for i in range(3):
            self.structured_mem.log_entry(sleep_hours=5.0, workload_level=9, fatigue_level=8)
            
        detector = BurnoutDetector(self.structured_mem)
        assessment = detector.assess(lookback_days=7)
        
        print(f"Risk Level: {assessment.risk_level}")
        print(f"Score: {assessment.risk_score}")
        
        # Should be at least moderate or high
        self.assertTrue(assessment.risk_score > 0.3)
        self.assertTrue(len(assessment.factors) > 0)
        print("✅ BurnoutDetector working.")

if __name__ == "__main__":
    unittest.main()
