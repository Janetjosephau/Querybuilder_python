"""
Deterministic Test Suite (Python)
Adheres to Anti-HalluconationRule - Querybuilder.md (Rules 6-9):
- Positive, Negative, Boundary, Edge & Error test cases
- Zero redundant tests (each validates a unique condition)
"""

import sys
import os
import unittest

# Add backend directory to sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(CURRENT_DIR)
sys.path.insert(0, BACKEND_DIR)

from safety import validate_sql_safety
from masking import apply_data_masking, classify_column
from anti_hallucination import check_information_sufficiency, verify_sql_against_catalog


class TestGuidewireSafetySuite(unittest.TestCase):

    # 1. POSITIVE TESTS
    def test_positive_valid_cte_select(self):
        sql = "WITH active_pol AS (SELECT id, policynumber FROM pc_policy WHERE status = 'In Force') SELECT * FROM active_pol"
        result = validate_sql_safety(sql)
        self.assertTrue(result["isSafe"])
        self.assertIn("LIMIT 200", result["sanitizedSql"])

    def test_positive_data_masking(self):
        rows = [{
            "policynumber": "POL-RES-1001",
            "firstname": "Marcus",
            "ssn": "458-22-9182",
            "email": "mvance@example.com",
            "phone": "512-555-0149"
        }]
        masked_rows, masked_count, masked_fields = apply_data_masking(rows)
        self.assertEqual(masked_rows[0]["ssn"], "***-**-9182")
        self.assertEqual(masked_rows[0]["email"], "m***@example.com")
        self.assertEqual(masked_rows[0]["phone"], "(***) ***-0149")
        self.assertEqual(masked_rows[0]["firstname"], "Marcus")  # Non-NPI preserved
        self.assertEqual(masked_count, 3)
        self.assertIn("ssn", masked_fields)

    # 2. NEGATIVE TESTS
    def test_negative_rejects_drop_table(self):
        sql = "DROP TABLE pc_policy"
        result = validate_sql_safety(sql)
        self.assertFalse(result["isSafe"])
        self.assertIn("Only SELECT or WITH", result["error"])

    def test_negative_rejects_multi_statement(self):
        sql = "SELECT * FROM pc_policy; UPDATE pc_policy SET status = 'Expired'"
        result = validate_sql_safety(sql)
        self.assertFalse(result["isSafe"])
        self.assertIn("Multi-statement", result["error"])

    def test_negative_anti_hallucination_unsupported_concepts(self):
        prompt = "Show me policyholders with a credit score above 750"
        is_sufficient, msg = check_information_sufficiency(prompt, {})
        self.assertFalse(is_sufficient)
        self.assertIn("Insufficient information to determine", msg)

    def test_negative_anti_hallucination_invented_tables(self):
        sql = "SELECT * FROM pc_hallucinated_agents WHERE id = 1"
        schema = {
            "tables": [{"name": "pc_policy"}, {"name": "bc_account"}, {"name": "cc_claim"}]
        }
        is_valid, error_msg, _ = verify_sql_against_catalog(sql, schema)
        self.assertFalse(is_valid)
        self.assertIn("Anti-Hallucination Violation", error_msg)

    # 3. BOUNDARY & EDGE TESTS
    def test_edge_empty_rows_masking(self):
        masked_rows, masked_count, masked_fields = apply_data_masking([])
        self.assertEqual(masked_rows, [])
        self.assertEqual(masked_count, 0)
        self.assertEqual(masked_fields, [])

    def test_boundary_retains_existing_limit(self):
        sql = "SELECT * FROM pc_policy LIMIT 5"
        result = validate_sql_safety(sql)
        self.assertTrue(result["isSafe"])
        self.assertEqual(result["sanitizedSql"], "SELECT * FROM pc_policy LIMIT 5")

    # 4. ERROR CASES
    def test_error_rejects_empty_or_comment_only(self):
        result = validate_sql_safety("   -- comment here   ")
        self.assertFalse(result["isSafe"])
        self.assertIn("comments or whitespace", result["error"])


if __name__ == '__main__':
    unittest.main()
