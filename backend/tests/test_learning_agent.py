"""
Unit Tests for LearningAgent (Semantic Memory, Auto-Learning, and Self-Healing)
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from learning_agent import LearningAgent, normalize_tokens, normalize_prompt_typos, calculate_jaccard_similarity


class TestLearningAgent(unittest.TestCase):

    def setUp(self):
        self.agent = LearningAgent()
        self.agent.learned_memory = []
        self.agent.save_learned_memory = lambda: None
        self.agent.load_learned_memory = lambda: None

    def test_token_normalization(self):
        tokens = normalize_tokens("give me policies which has disbursement")
        self.assertIn("policy", tokens)
        self.assertIn("disbursement", tokens)
        self.assertNotIn("give", tokens)
        self.assertNotIn("has", tokens)

    def test_fuzzy_typo_correction(self):
        # 1-2 character spelling typos should normalize cleanly to Guidewire domain tokens
        fixed = normalize_prompt_typos("can you give me polcy number which will be deliquent tomorow with invocie and disbursment")
        self.assertIn("policy", fixed)
        self.assertIn("delinquent", fixed)
        self.assertIn("tomorrow", fixed)
        self.assertIn("invoice", fixed)
        self.assertIn("disbursement", fixed)
        # Valid non-typo words like 'number' must remain untouched
        self.assertIn("number", fixed)

        tokens = normalize_tokens("show polcies which has disbursment and deliquent invocie")
        self.assertIn("policy", tokens)
        self.assertIn("disbursement", tokens)
        self.assertIn("delinquen", tokens)
        self.assertIn("invoice", tokens)

    def test_jaccard_similarity(self):
        t1 = ["policy", "disbursement"]
        t2 = ["policy", "disbursement", "approved"]
        sim = calculate_jaccard_similarity(t1, t2)
        self.assertGreaterEqual(sim, 0.6)

    def test_auto_learn_and_recall(self):
        prompt = "show me unpaid residential balances"
        sql = "SELECT * FROM bc_invoice WHERE amountdue > 0;"
        explanation = "Finds unpaid balances"

        # 1. Ingest
        learned = self.agent.auto_learn_query(prompt, sql, explanation)
        self.assertTrue(learned)

        # 2. Recall with exact prompt
        match = self.agent.find_learned_match(prompt)
        self.assertIsNotNone(match)
        self.assertEqual(match["sql"], sql)

        # 3. Recall with semantic variation
        variation_match = self.agent.find_learned_match("list unpaid residential balance")
        self.assertIsNotNone(variation_match)
        self.assertEqual(variation_match["sql"], sql)

    def test_limit_preservation(self):
        prompt = "top 5 policies with disbursement"
        sql = "SELECT * FROM bc_disbursement LIMIT 10;"
        self.agent.auto_learn_query("policies with disbursement", sql)

        match = self.agent.find_learned_match(prompt)
        self.assertIsNotNone(match)
        self.assertIn("LIMIT 5", match["sql"])

        match_to = self.agent.find_learned_match("policies with disbursement. limit to 25")
        self.assertIsNotNone(match_to)
        self.assertIn("LIMIT 25", match_to["sql"])

    def test_self_healing_binder_error(self):
        broken_sql = "SELECT l.amount, l.accountnumber FROM bcx_lockboxlineitem_ext l;"
        error_msg = 'Binder Error: Table "l" does not have a column named "amount"\nCandidate bindings: : "amountdue", "amountpaid", "accountnumber"'
        schema = {"tables": [{"name": "bcx_lockboxlineitem_ext", "columns": [{"name": "amountdue"}, {"name": "accountnumber"}]}]}

        healed_sql = self.agent.self_heal_sql(broken_sql, error_msg, schema)
        self.assertIsNotNone(healed_sql)
        self.assertIn("l.amountdue", healed_sql)
        self.assertNotIn("l.amount,", healed_sql)

    def test_self_healing_delinquency_error(self):
        broken_sql = "SELECT pp.policynumber FROM bc_policyperiod pp WHERE TRY_CAST(pp.delinquencyenddate AS TIMESTAMP) > CURRENT_DATE;"
        error_msg = 'Binder Error: Table "pp" does not have a column named "delinquencyenddate"\n\nCandidate bindings: : "bounddate"'
        schema = {"tables": [{"name": "bc_policyperiod", "columns": [{"name": "policynumber"}, {"name": "bounddate"}]}]}

        healed_sql = self.agent.self_heal_sql(broken_sql, error_msg, schema, prompt="show policy which is delinquent and status is open")
        self.assertIsNotNone(healed_sql)
        self.assertNotIn("delinquencyenddate", healed_sql)
        self.assertNotIn("bounddate", healed_sql)
        self.assertIn("bc_policyperiod", healed_sql)
        self.assertIn("bc_invoice", healed_sql)


if __name__ == "__main__":
    unittest.main()
