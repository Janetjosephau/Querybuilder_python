"""
Automated Test Suite for Guidewire bctl Typelist Ingestion & Execution
Tests:
1. Excel parsing and catalog generation from bctl_1to50_data.xlsx
2. DuckDB table initialization and data persistence for bctl_* tables
3. SQL execution against genuine typelist records
4. Deterministic and prompt-grounded typelist query generation
"""

import os
import sys
import unittest

# Ensure backend directory is in path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(CURRENT_DIR)
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from bctl_ingest import ingest_bctl_excel, load_bctl_data, load_bctl_catalog, DEFAULT_EXCEL_PATH
from anti_hallucination import get_relevant_typelist_grounding, BCTL_CATALOG
from db import execute_query, get_schema, init_twia_billing_database
from ollama_service import get_deterministic_guidewire_query


class TestBctlIngestion(unittest.TestCase):

    def test_01_excel_ingestion_summary(self):
        """Verifies all 461 unique tables and 3700+ rows are ingested across all 8 workbooks."""
        data = load_bctl_data()
        catalog = load_bctl_catalog()

        self.assertEqual(len(data), 461, f"Expected 461 tables, got {len(data)}")
        self.assertEqual(len(catalog), 461, f"Expected 461 catalog entries, got {len(catalog)}")

        total_rows = sum(len(rows) for rows in data.values())
        self.assertGreaterEqual(total_rows, 3700, f"Expected at least 3700 rows, got {total_rows}")

    def test_02_key_typelist_contents(self):
        """Verifies specific Guidewire typelist codes exist in catalog across batches 1 through 8."""
        catalog = load_bctl_catalog()

        # bctl_activestatus (Batch 1)
        self.assertIn('bctl_activestatus', catalog)
        active_codes = catalog['bctl_activestatus']['typecodes']
        self.assertIn('Open', active_codes)
        self.assertIn('Closed', active_codes)

        # bctl_accounttype (Batch 1)
        self.assertIn('bctl_accounttype', catalog)
        acc_codes = catalog['bctl_accounttype']['typecodes']
        self.assertIn('insured', acc_codes)
        self.assertIn('payer', acc_codes)

        # bctl_activitystatus (Batch 1)
        self.assertIn('bctl_activitystatus', catalog)
        act_codes = catalog['bctl_activitystatus']['typecodes']
        self.assertIn('open', act_codes)
        self.assertIn('complete', act_codes)

        # bctl_cancellationtype (Batch 2)
        self.assertIn('bctl_cancellationtype', catalog)
        canc_codes = catalog['bctl_cancellationtype']['typecodes']
        self.assertIn('flat', canc_codes)
        self.assertIn('prorata', canc_codes)
        self.assertIn('shortrate', canc_codes)

        # bctl_catastrophestatus_ext (Batch 2)
        self.assertIn('bctl_catastrophestatus_ext', catalog)
        cat_codes = catalog['bctl_catastrophestatus_ext']['typecodes']
        self.assertIn('cancelled', cat_codes)
        self.assertIn('open', cat_codes)
        self.assertIn('processed', cat_codes)

        # bctl_billinginstruction (Batch 2)
        self.assertIn('bctl_billinginstruction', catalog)
        bi_codes = catalog['bctl_billinginstruction']['typecodes']
        self.assertIn('Audit', bi_codes)

        # bctl_checkregisterstatus_ext (Batch 3)
        self.assertIn('bctl_checkregisterstatus_ext', catalog)
        chk_codes = catalog['bctl_checkregisterstatus_ext']['typecodes']
        self.assertIn('approved', chk_codes)
        self.assertIn('sent', chk_codes)

        # bctl_couriercode (Batch 3)
        self.assertIn('bctl_couriercode', catalog)
        courier_codes = catalog['bctl_couriercode']['typecodes']
        self.assertIn('USPS', courier_codes)
        self.assertIn('FEDEXOVN', courier_codes)

        # bctl_creditcardissuer (Batch 3)
        self.assertIn('bctl_creditcardissuer', catalog)
        cc_codes = catalog['bctl_creditcardissuer']['typecodes']
        self.assertIn('visa', cc_codes)
        self.assertIn('mastercard', cc_codes)
        self.assertIn('amex', cc_codes)

        # bctl_company_ext (Batch 3)
        self.assertIn('bctl_company_ext', catalog)
        comp_codes = catalog['bctl_company_ext']['typecodes']
        self.assertIn('TWIA', comp_codes)
        self.assertIn('TFPA', comp_codes)

        # bctl_delinquencystatus (Batch 4)
        self.assertIn('bctl_delinquencystatus', catalog)
        dlnq_codes = catalog['bctl_delinquencystatus']['typecodes']
        self.assertIn('Delinquent', dlnq_codes)
        self.assertIn('InGoodStanding', dlnq_codes)

        # bctl_disbursementstatus (Batch 4)
        self.assertIn('bctl_disbursementstatus', catalog)
        disb_codes = catalog['bctl_disbursementstatus']['typecodes']
        self.assertIn('Approved', disb_codes)
        self.assertIn('AwaitingApproval', disb_codes)
        self.assertIn('Sent', disb_codes)

        # bctl_documenttype (Batch 4)
        self.assertIn('bctl_documenttype', catalog)
        doc_codes = catalog['bctl_documenttype']['typecodes']
        self.assertIn('noc_ext', doc_codes)
        self.assertIn('installmentnotice_ext', doc_codes)

        # bctl_invoicestatus & bctl_invoicepaidstatus (Batch 5)
        self.assertIn('bctl_invoicestatus', catalog)
        inv_codes = catalog['bctl_invoicestatus']['typecodes']
        self.assertIn('billed', inv_codes)
        self.assertIn('due', inv_codes)
        self.assertIn('planned', inv_codes)

        self.assertIn('bctl_invoicepaidstatus', catalog)
        paid_codes = catalog['bctl_invoicepaidstatus']['typecodes']
        self.assertIn('fullypaid', paid_codes)
        self.assertIn('partiallypaid', paid_codes)
        self.assertIn('unpaid', paid_codes)

        # bctl_historyeventtype (Batch 5 - 108 event types)
        self.assertIn('bctl_historyeventtype', catalog)
        hist_codes = catalog['bctl_historyeventtype']['typecodes']
        self.assertIn('accountcreated', hist_codes)
        self.assertIn('paymentmade', hist_codes)

        # bctl_lobcode (Batch 5)
        self.assertIn('bctl_lobcode', catalog)
        lob_codes = catalog['bctl_lobcode']['typecodes']
        self.assertIn('CommercialProperty', lob_codes)
        self.assertIn('WorkersComp', lob_codes)

        # bctl_paymentmethod (Batch 6 - 24 payment methods)
        self.assertIn('bctl_paymentmethod', catalog)
        pm_codes = catalog['bctl_paymentmethod']['typecodes']
        self.assertIn('ach', pm_codes)
        self.assertIn('autodraft_ext', pm_codes)
        self.assertIn('elockbox_ext', pm_codes)

        # bctl_paymentrequeststatus (Batch 6)
        self.assertIn('bctl_paymentrequeststatus', catalog)
        prs_codes = catalog['bctl_paymentrequeststatus']['typecodes']
        self.assertIn('drafted', prs_codes)
        self.assertIn('requested', prs_codes)

        # bctl_lockboxlineitemerror_ext (Batch 6)
        self.assertIn('bctl_lockboxlineitemerror_ext', catalog)
        lbx_codes = catalog['bctl_lockboxlineitemerror_ext']['typecodes']
        self.assertIn('AmountMismatch', lbx_codes)
        self.assertIn('AutodraftMismatch', lbx_codes)

        # bctl_paymentsource_ext (Batch 6)
        self.assertIn('bctl_paymentsource_ext', catalog)
        src_codes = catalog['bctl_paymentsource_ext']['typecodes']
        self.assertIn('ACI', src_codes)
        self.assertIn('BOALockBox', src_codes)

        # bctl_policycancelstatus (Batch 7)
        self.assertIn('bctl_policycancelstatus', catalog)
        pcan_codes = catalog['bctl_policycancelstatus']['typecodes']
        self.assertIn('canceled', pcan_codes)
        self.assertIn('pendingcancellation', pcan_codes)

        # bctl_policyperiodbillingmethod (Batch 7)
        self.assertIn('bctl_policyperiodbillingmethod', catalog)
        bm_codes = catalog['bctl_policyperiodbillingmethod']['typecodes']
        self.assertIn('DirectBill', bm_codes)
        self.assertIn('AgencyBill', bm_codes)
        self.assertIn('ListBill', bm_codes)

        # bctl_suspensepaymentstatus (Batch 7)
        self.assertIn('bctl_suspensepaymentstatus', catalog)
        susp_codes = catalog['bctl_suspensepaymentstatus']['typecodes']
        self.assertIn('applied', susp_codes)
        self.assertIn('disbursed', susp_codes)
        self.assertIn('open', susp_codes)

        # bctl_systempermissiontype (Batch 7 - 499 permissions)
        self.assertIn('bctl_systempermissiontype', catalog)
        self.assertEqual(catalog['bctl_systempermissiontype']['rowCount'], 499)

        # bctl_uwcompany (Batch 8)
        self.assertIn('bctl_uwcompany', catalog)
        uw_names = catalog['bctl_uwcompany']['names']
        self.assertIn('Texas FAIR Plan Association', uw_names)
        self.assertIn('Texas Windstorm Insurance Association', uw_names)

        # bctl_transaction (Batch 8 - 75 transaction types)
        self.assertIn('bctl_transaction', catalog)
        self.assertEqual(catalog['bctl_transaction']['rowCount'], 75)

        # bctl_writeoffreason (Batch 8)
        self.assertIn('bctl_writeoffreason', catalog)
        wo_codes = catalog['bctl_writeoffreason']['typecodes']
        self.assertIn('LowBalanceInvoice', wo_codes)
        self.assertIn('MinorAdjustment', wo_codes)

        # bctl_troubletickettype (Batch 8)
        self.assertIn('bctl_troubletickettype', catalog)
        tt_codes = catalog['bctl_troubletickettype']['typecodes']
        self.assertIn('dispute', tt_codes)
        self.assertIn('processingerror', tt_codes)

    def test_03_duckdb_execution_bctl_tables(self):
        """Verifies DuckDB executes queries against newly ingested bctl tables."""
        # 1. Query bctl_activestatus
        res1 = execute_query("SELECT id, typecode, name FROM bctl_activestatus ORDER BY id ASC;")
        self.assertIn("rows", res1)
        self.assertEqual(res1.get("rowCount"), 2)

        # 2. Query bctl_cancellationtype
        res2 = execute_query("SELECT id, typecode, name FROM bctl_cancellationtype ORDER BY id ASC;")
        self.assertIn("rows", res2)
        self.assertEqual(res2.get("rowCount"), 3)
        row_typecodes = [r["typecode"] for r in res2.get("rows", [])]
        self.assertIn("flat", row_typecodes)
        self.assertIn("prorata", row_typecodes)

        # 3. Query bctl_billinginstruction
        res3 = execute_query("SELECT id, typecode, name FROM bctl_billinginstruction ORDER BY id ASC;")
        self.assertIn("rows", res3)
        self.assertGreaterEqual(res3.get("rowCount"), 20)

        # 4. Query bctl_creditcardissuer (Batch 3)
        res4 = execute_query("SELECT id, typecode, name FROM bctl_creditcardissuer ORDER BY id ASC;")
        self.assertIn("rows", res4)
        self.assertEqual(res4.get("rowCount"), 5)

        # 5. Query bctl_country (Batch 3 - 243 countries)
        res5 = execute_query("SELECT id, typecode, name FROM bctl_country WHERE typecode = 'US';")
        self.assertIn("rows", res5)
        self.assertEqual(res5.get("rowCount"), 1)
        self.assertEqual(res5["rows"][0]["name"], "United States")

        # 6. Query bctl_disbursementstatus (Batch 4)
        res6 = execute_query("SELECT id, typecode, name FROM bctl_disbursementstatus ORDER BY id ASC;")
        self.assertIn("rows", res6)
        self.assertEqual(res6.get("rowCount"), 6)

        # 7. Query bctl_delinquencystatus (Batch 4)
        res7 = execute_query("SELECT id, typecode, name FROM bctl_delinquencystatus ORDER BY id ASC;")
        self.assertIn("rows", res7)
        self.assertEqual(res7.get("rowCount"), 2)

        # 8. Query bctl_invoicestatus (Batch 5)
        res8 = execute_query("SELECT id, typecode, name FROM bctl_invoicestatus ORDER BY id ASC;")
        self.assertIn("rows", res8)
        self.assertEqual(res8.get("rowCount"), 5)

        # 9. Query bctl_historyeventtype (Batch 5 - 108 rows)
        res9 = execute_query("SELECT COUNT(*) AS cnt FROM bctl_historyeventtype;")
        self.assertIn("rows", res9)
        self.assertEqual(int(res9["rows"][0]["cnt"]), 108)

        # 10. Query bctl_paymentmethod (Batch 6 - 24 rows)
        res10 = execute_query("SELECT COUNT(*) AS cnt FROM bctl_paymentmethod;")
        self.assertIn("rows", res10)
        self.assertEqual(int(res10["rows"][0]["cnt"]), 24)

        # 11. Query bctl_lockboxlineitemerror_ext (Batch 6 - 24 rows)
        res11 = execute_query("SELECT COUNT(*) AS cnt FROM bctl_lockboxlineitemerror_ext;")
        self.assertIn("rows", res11)
        self.assertEqual(int(res11["rows"][0]["cnt"]), 24)

        # 12. Query bctl_policycancelstatus (Batch 7 - 5 rows)
        res12 = execute_query("SELECT id, typecode, name FROM bctl_policycancelstatus ORDER BY id ASC;")
        self.assertIn("rows", res12)
        self.assertEqual(res12.get("rowCount"), 5)

        # 13. Query bctl_systempermissiontype (Batch 7 - 499 rows)
        res13 = execute_query("SELECT COUNT(*) AS cnt FROM bctl_systempermissiontype;")
        self.assertIn("rows", res13)
        self.assertEqual(int(res13["rows"][0]["cnt"]), 499)

        # 14. Query bctl_uwcompany (Batch 8 - 14 rows)
        res14 = execute_query("SELECT id, typecode, name FROM bctl_uwcompany ORDER BY id ASC;")
        self.assertIn("rows", res14)
        self.assertEqual(res14.get("rowCount"), 14)

        # 15. Query bctl_transaction (Batch 8 - 75 rows)
        res15 = execute_query("SELECT COUNT(*) AS cnt FROM bctl_transaction;")
        self.assertIn("rows", res15)
        self.assertEqual(int(res15["rows"][0]["cnt"]), 75)

    def test_04_deterministic_typelist_queries(self):
        """Verifies zero-latency deterministic query routing for typelist lookups."""
        schema = get_schema()

        # 1. Direct bctl table name
        q1 = get_deterministic_guidewire_query("show bctl_accounttype", schema, "bc")
        self.assertIsNotNone(q1)
        self.assertIn("bctl_accounttype", q1["sql"].lower())

        # 2. Cancellation types
        q2 = get_deterministic_guidewire_query("show cancellation types", schema, "bc")
        self.assertIsNotNone(q2)
        self.assertIn("bctl_cancellationtype", q2["sql"].lower())

        # 3. Billing instructions
        q3 = get_deterministic_guidewire_query("show billing instructions", schema, "bc")
        self.assertIsNotNone(q3)
        self.assertIn("bctl_billinginstruction", q3["sql"].lower())

        # 4. Credit card issuers (Batch 3)
        q4 = get_deterministic_guidewire_query("show credit card issuers", schema, "bc")
        self.assertIsNotNone(q4)
        self.assertIn("bctl_creditcardissuer", q4["sql"].lower())

        # 5. Courier codes (Batch 3)
        q5 = get_deterministic_guidewire_query("list courier codes", schema, "bc")
        self.assertIsNotNone(q5)
        self.assertIn("bctl_couriercode", q5["sql"].lower())

        # 6. Delinquency reasons (Batch 4)
        q6 = get_deterministic_guidewire_query("show delinquency reasons", schema, "bc")
        self.assertIsNotNone(q6)
        self.assertIn("bctl_delinquencyreason", q6["sql"].lower())

        # 7. Document types (Batch 4)
        q7 = get_deterministic_guidewire_query("list document types", schema, "bc")
        self.assertIsNotNone(q7)
        self.assertIn("bctl_documenttype", q7["sql"].lower())

        # 8. LOB codes (Batch 5)
        q8 = get_deterministic_guidewire_query("show lob codes", schema, "bc")
        self.assertIsNotNone(q8)
        self.assertIn("bctl_lobcode", q8["sql"].lower())

        # 9. Fee override types (Batch 5)
        q9 = get_deterministic_guidewire_query("list fee override types", schema, "bc")
        self.assertIsNotNone(q9)
        self.assertIn("bctl_feeoverridetype", q9["sql"].lower())

        # 10. Payment reversal reasons (Batch 6)
        q10 = get_deterministic_guidewire_query("show payment reversal reasons", schema, "bc")
        self.assertIsNotNone(q10)
        self.assertIn("bctl_paymentreversalreason", q10["sql"].lower())

        # 11. Outgoing payment statuses (Batch 6)
        q11 = get_deterministic_guidewire_query("list outgoing payment statuses", schema, "bc")
        self.assertIsNotNone(q11)
        self.assertIn("bctl_outgoingpaymentstatus", q11["sql"].lower())

        # 12. Suspense payment statuses (Batch 7)
        q12 = get_deterministic_guidewire_query("show suspense payment statuses", schema, "bc")
        self.assertIsNotNone(q12)
        self.assertIn("bctl_suspensepaymentstatus", q12["sql"].lower())

        # 13. Producer tiers (Batch 7)
        q13 = get_deterministic_guidewire_query("list producer tiers", schema, "bc")
        self.assertIsNotNone(q13)
        self.assertIn("bctl_producertier", q13["sql"].lower())

        # 14. Writeoff reasons (Batch 8)
        q14 = get_deterministic_guidewire_query("show writeoff reasons", schema, "bc")
        self.assertIsNotNone(q14)
        self.assertIn("bctl_writeoffreason", q14["sql"].lower())

        # 15. Trouble ticket types (Batch 8)
        q15 = get_deterministic_guidewire_query("list trouble ticket types", schema, "bc")
        self.assertIsNotNone(q15)
        self.assertIn("bctl_troubletickettype", q15["sql"].lower())

        # 16. Open activities join
        q16 = get_deterministic_guidewire_query("show open activities", schema, "bc")
        self.assertIsNotNone(q16)
        self.assertIn("bc_activity", q16["sql"].lower())
        self.assertIn("bctl_activitystatus", q16["sql"].lower())
        self.assertIn("open", q16["sql"].lower())

    def test_05_prompt_typelist_grounding(self):
        """Verifies get_relevant_typelist_grounding generates valid enum mappings."""
        active_tables = [
            {"name": "bctl_cancellationtype", "columns": [{"name": "id"}, {"name": "typecode"}]},
            {"name": "bctl_accounttype", "columns": [{"name": "id"}, {"name": "typecode"}]}
        ]
        grounding = get_relevant_typelist_grounding(active_tables, "policy cancellation type")
        self.assertIn("bctl_cancellationtype", grounding)
        self.assertIn("prorata", grounding.lower())

    def test_06_invoice_status_questionnaire_queries(self):
        """Verifies all 13 questions from Questionaire.ods (Invoice Status tab) generate valid SQL and return rows."""
        import db
        from anti_hallucination import verify_sql_against_catalog
        schema = db.get_schema()
        questions = [
            "Show all invoices for a given account number.",
            "Give  policy number(s) that have invoices with a Planned status with payment plan",
            "Give  policy number(s) that have invoices with a Planned status with payment plan 4 pay",
            "Give policy number(s) that have invoices with Billed status with payment plan",
            "Give policy number(s) that have invoices with due status with payment plan",
            "Give policy number(s) that have invoices with Written off status",
            "Which invoices are past due, and by how many days?",
            "Which invoices are due tomorrow ?",
            "Which invoices are due in the next 7, 14, or 30 days?",
            "Which invoices have a due date on a weekend or holiday?",
            "List invoices past due more than 4 days",
            "Give policy number(s) that have at least one paid due invoice and one unpaid billed invoice.",
            "Give  policy number(s) whose invoices are currently in Planned status and will move to Billed status tomorrow.",
            "Give policy number(s) whose invoices are currently in billed status and will move to due status tomorrow"
        ]
        for q in questions:
            res = get_deterministic_guidewire_query(q, schema, "bc")
            self.assertIsNotNone(res, f"Missing deterministic query for: {q}")
            sql = res["sql"]
            is_valid, err, _ = verify_sql_against_catalog(sql, schema)
            self.assertTrue(is_valid, f"Anti-hallucination failed for '{q}': {err}")
            exec_res = db.execute_query(sql)
            self.assertGreater(exec_res["rowCount"], 0, f"Zero rows returned for '{q}' with SQL:\n{sql}")
            if "4 pay" in q:
                for r in exec_res["rows"]:
                    self.assertTrue(
                        r.get("payment_plan", "").lower() in ("4 pay", "4-pay")
                        or r.get("payment_plan", "").lower().startswith(("4 pay", "4-pay"))
                    )
                    self.assertEqual(r.get("plan_subtype"), "PaymentPlan")

    def test_07_invoice_status_variations(self):
        """Verifies small variations to the 13 Invoice Status questions dynamically compose distinct, accurate SQL."""
        import db
        from learning_agent import agent as learning_agent
        schema = db.get_schema()

        variation_checks = [
            # Variation of Q1: specific account number or short account number
            ("Show all invoices for account BC-ACC-800102", "UPPER(a.accountnumber) = 'BC-ACC-800102'"),
            ("Show all invoices for account 800102", "a.accountnumber LIKE '%800102%'"),
            # Variation of Q2/Q3/Q4: payment plan variations & omitting the word 'invoice'
            ("give me available payment plans", "FROM bc_plan pln"),
            ("give me available  payment plans only", "FROM bc_plan pln"),
            ("give me policy number which has invoice in planned status with payment plan as 2 pay", "pln.name = '2 Pay'"),
            ("give me policy number which has invoice in planned status with payment plan as 10 pay", "pln.name = '10 Pay'"),
            ("give me policy number which has invoice in planned status with payment plan as full pay", "pln.name = 'Full Pay'"),
            ("Give policy numbers that have Planned status with payment plan 4 pay", "pln.name = '4 Pay'"),
            ("Give policy number(s) that have invoices with Billed status with payment plan 2 pay", "pln.name = '2 Pay'"),
            ("Give policy number(s) that have invoices with due status with payment plan full pay", "pln.name = 'Full Pay'"),
            ("Give policy number(s) that have invoices with due status with payment plan 2 pay", "pln.name = '2 Pay'"),
            ("Give policy number(s) that have invoices with Billed status with payment plan four pay", "pln.name = '4 Pay'"),
            # Variation of Q5: Carried Forward or multiple statuses
            ("Give policy number(s) that have invoices with Carried Forward status", "ist.name = 'Carried Forward'"),
            ("Give policy number(s) that have invoices with Written off or Planned status", "ist.name IN ('Planned', 'Written Off')"),
            # Variation of Q6/Q10: past due less than / at least / overdue by N days
            ("List invoices past due less than 10 days", "< 10"),
            ("List invoices past due at least five days", ">= 5"),
            ("List invoices overdue by more than 2 days", "> 2"),
            # Variation of Q7: due today / due yesterday
            ("Which invoices are due today?", "CURRENT_DATE"),
            ("Which invoices were due yesterday?", "INTERVAL '1 day'"),
            # Variation of Q8: due within 15 days / due next week
            ("Which invoices are due in the next 15 days?", "INTERVAL '15 days'"),
            ("Which invoices are due next week?", "INTERVAL '7 days'"),
            # Variation of Q9: weekend ONLY vs holiday ONLY vs Sunday ONLY
            ("Which invoices have a due date on a weekend?", "IN (0, 6)"),
            ("Which invoices have a due date on a holiday?", "h.id IS NOT NULL"),
            ("Which invoices have a due date on Sunday?", "= 0"),
            # Variation of Q11: swapped paid billed and unpaid due, or single paid/unpaid status
            ("Give policy number(s) that have at least one paid billed invoice and one unpaid due invoice.", "ist_paid.name = 'Billed'"),
            ("Give policy number(s) that have unpaid billed invoices", "ist.name = 'Billed'"),
            # Variation of Q12/Q13: different transition verbs ("changing to", "will be")
            ("Give policy numbers whose invoices are in Planned status and changing to Billed tomorrow", "ist.name = 'Planned'"),
            ("Give policy numbers whose invoices are in Billed status and will be Due tomorrow", "ist.name = 'Billed'"),
        ]

        for prompt, expected_sql_fragment in variation_checks:
            res = learning_agent.find_learned_match(prompt, schema, "bc")
            self.assertIsNotNone(res, f"Missing response for variation: {prompt}")
            sql = res["sql"]
            self.assertIn(expected_sql_fragment, sql, f"Expected '{expected_sql_fragment}' in SQL for '{prompt}', got:\n{sql}")
            exec_res = db.execute_query(sql)
            self.assertIn("rows", exec_res, f"Execution error for '{prompt}': {exec_res}")
            self.assertGreater(exec_res["rowCount"], 0, f"Zero rows returned for variation '{prompt}' with SQL:\n{sql}")
            p_low = prompt.lower()
            if "2 pay" in p_low:
                for r in exec_res["rows"]:
                    self.assertTrue(r.get("payment_plan", "").lower().startswith(("2 pay", "2-pay")), f"Non-2-Pay row returned for '{prompt}': {r}")
                    self.assertEqual(r.get("plan_subtype"), "PaymentPlan")
            elif "4 pay" in p_low or "four pay" in p_low:
                for r in exec_res["rows"]:
                    self.assertTrue(r.get("payment_plan", "").lower().startswith(("4 pay", "4-pay")), f"Non-4-Pay row returned for '{prompt}': {r}")
                    self.assertEqual(r.get("plan_subtype"), "PaymentPlan")
            elif "10 pay" in p_low:
                for r in exec_res["rows"]:
                    self.assertTrue(r.get("payment_plan", "").lower().startswith(("10 pay", "10-pay")), f"Non-10-Pay row returned for '{prompt}': {r}")
                    self.assertEqual(r.get("plan_subtype"), "PaymentPlan")
            elif "full pay" in p_low:
                for r in exec_res["rows"]:
                    self.assertTrue(r.get("payment_plan", "").lower().startswith("full pay"), f"Non-Full-Pay row returned for '{prompt}': {r}")
                    self.assertEqual(r.get("plan_subtype"), "PaymentPlan")

    def test_08_payment_questionnaire_queries(self):
        """Verifies all 20 scenarios from Questionaire.ods (Payment tab) generate verified SQL and return authentic rows."""
        import db
        from anti_hallucination import verify_sql_against_catalog
        schema = db.get_schema()

        payment_questions = [
            "Find all payments received in the last 2 days",
            "Show all successful payments for a specific account number.",
            "Find payments greater than $1,000.",
            "List all payments received on a yesterday",
            "Show the 10 most recent payments.",
            "Show all payments made using ACI credit cards.",
            "give policy number where invoice is paid with ACI credit card and payment is made within last 4 days",
            "give policy number where invoice is paid with Aci debit card and payment is made within last 4 days",
            "give policy number where invoice is paid with echeck and payment is made within last 4 days",
            "give policy number where invoice is paid with eft",
            "give policy number where invoice is paid with dbp credit card and payment is made within last 4 days",
            "payments without check/Ref number (also called as confirmation number )",
            "give me payments which does not have check/Ref number",
            "payments with error msg",
            "Show payments that have been reversed in past 6 days",
            "Show payments that have been reversed with reverse reason as returned check",
            "Show payments that have been reversed with reverse reason as returned payment",
            "Show payments that have been reversed with reverse reason as entry error",
            "Show payments that have been reversed with reverse reason as ",
            "Show payments that have been reversed on 11/06/2026",
            "Find payments that are partially allocated.(compare Amount vs Amount distributed)"
        ]

        for q in payment_questions:
            res = get_deterministic_guidewire_query(q, schema, "bc")
            self.assertIsNotNone(res, f"Missing deterministic query for: '{q}'")
            sql = res["sql"]
            is_valid, err, _ = verify_sql_against_catalog(sql, schema)
            self.assertTrue(is_valid, f"Anti-hallucination failed for '{q}': {err}")
            exec_res = db.execute_query(sql)
            self.assertIn("rows", exec_res, f"Execution error for '{q}': {exec_res}")
            self.assertGreater(exec_res.get("rowCount", 0), 0, f"Zero rows returned for '{q}' with SQL:\n{sql}")

    def test_09_payment_request_questionnaire_queries(self):
        """Verifies all 14 scenarios from Questionaire.ods (payment request tab) generate verified SQL and return authentic rows."""
        import db
        from anti_hallucination import verify_sql_against_catalog
        schema = db.get_schema()

        payment_request_questions = [
            'Find all payment requests with Created status created in the last 2 days sorted by creation date in descending order."',
            'Find all payment requests with Requested status.',
            'Find all payment requests with fixed status.',
            'Find all payment requests with Drafted status.',
            'Find all payment requests with canceled status.',
            'Show all payment requests with an amount greater than $15,000.',
            'Show payment requests created on a specific date.',
            'Show payment requests with error message in Integration Message column',
            'Show payment requests with Drafted status without Confirmation number',
            'Retrieve payment requests with their associated payment method',
            'Show payment requests created today.',
            'Show payment requests scheduled to draft tomorrow .',
            'Show payment requests with Requested status for policy with 4 payment plan',
            'Show payment requests with created status for policy with 2 payment plan'
        ]

        for q in payment_request_questions:
            res = get_deterministic_guidewire_query(q, schema, "bc")
            self.assertIsNotNone(res, f"Missing deterministic query for: '{q}'")
            sql = res["sql"]
            is_valid, err, _ = verify_sql_against_catalog(sql, schema)
            self.assertTrue(is_valid, f"Anti-hallucination failed for '{q}': {err}")
            exec_res = db.execute_query(sql)
            self.assertIn("rows", exec_res, f"Execution error for '{q}': {exec_res}")
            self.assertGreater(exec_res.get("rowCount", 0), 0, f"Zero rows returned for '{q}' with SQL:\n{sql}")


if __name__ == "__main__":
    unittest.main()
