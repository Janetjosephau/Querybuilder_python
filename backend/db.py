"""
Database Management Layer
Supports In-Memory Guidewire Demo DB, TWIA BillingCenter Imported Schema,
and Live PostgreSQL database connections with AST safety & Dynamic Data Masking.
"""

import os
import re
import json
import time
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Set

try:
    import duckdb
    HAS_DUCKDB = True
except ImportError:
    HAS_DUCKDB = False
    import sqlite3

from safety import validate_sql_safety
from masking import apply_data_masking, classify_column
from seed_data import (
    load_guidewire_data,
    load_twia_billing_data,
    generate_all_tables_synthetic_data,
    get_empty_tables_set
)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

# Locate importedSchema.json
IMPORTED_SCHEMA_PATH = os.path.join(CURRENT_DIR, "importedSchema.json")
if not os.path.exists(IMPORTED_SCHEMA_PATH):
    IMPORTED_SCHEMA_PATH = os.path.join(PROJECT_ROOT, "server", "src", "importedSchema.json")

imported_schema: Optional[Dict[str, Any]] = None
if os.path.exists(IMPORTED_SCHEMA_PATH):
    try:
        with open(IMPORTED_SCHEMA_PATH, "r", encoding="utf-8") as f:
            imported_schema = json.load(f)
            print(f"[DB] Loaded Imported Schema ({imported_schema.get('database', 'twia_bc')}) with {imported_schema.get('tableCount')} tables.")
    except Exception as e:
        print(f"[DB] Error loading importedSchema.json: {e}")

# Global State
current_mode = "imported"  # 'demo' | 'postgres' | 'imported'
in_memory_con = None
table_rows_cache: Dict[str, List[Dict[str, Any]]] = {}
pg_config = None


def get_mode() -> str:
    return current_mode


def get_sql_type(val: Any) -> str:
    if val is None:
        return "VARCHAR"
    if isinstance(val, bool):
        return "BOOLEAN"
    if isinstance(val, int):
        return "BIGINT"
    if isinstance(val, float):
        return "DOUBLE"
    return "VARCHAR"


def init_in_memory_db(data_map: Dict[str, List[Dict[str, Any]]], schema_tables: Optional[List[Dict[str, Any]]] = None) -> None:
    """Initializes DuckDB (or SQLite fallback) in-memory connection and seeds data."""
    global in_memory_con, table_rows_cache
    table_rows_cache = dict(data_map)

    if HAS_DUCKDB:
        con = duckdb.connect(database=':memory:')
    else:
        con = sqlite3.connect(':memory:', check_same_thread=False)
        con.row_factory = sqlite3.Row

    schema_by_name = {t['name'].lower(): t for t in (schema_tables or [])}

    for table_name, rows in data_map.items():
        t_clean = table_name.lower()
        cols = []

        schema_col_types = {}
        if t_clean in schema_by_name:
            cols = [c['name'] for c in schema_by_name[t_clean].get('columns', [])]
            schema_col_types = {c['name'].lower(): str(c.get('type', '')).lower() for c in schema_by_name[t_clean].get('columns', [])}
        elif rows:
            cols = list(rows[0].keys())

        if not cols:
            cols = ['id']

        # Quote column names to handle reserved words (e.g. "order", "group", "year")
        def _col_type(c_name: str) -> str:
            c_l = c_name.lower()
            s_type = schema_col_types.get(c_l, '')
            if 'bool' in s_type:
                return "BOOLEAN"
            if 'timestamp' in s_type or s_type == 'date':
                return "TIMESTAMP"
            if any(k in c_l for k in ('amount', 'balance', 'premium', 'total')):
                return "DOUBLE"
            return "VARCHAR"

        col_defs = ', '.join([f'"{c}" {_col_type(c)}' for c in cols])
        try:
            con.execute(f'CREATE TABLE "{table_name}" ({col_defs})')
        except Exception:
            pass

        if rows:
            placeholders = ', '.join(['?' for _ in cols])
            insert_query = f'INSERT INTO "{table_name}" ({", ".join([f"{chr(34)}{c}{chr(34)}" for c in cols])}) VALUES ({placeholders})'
            row_tuples = [
                tuple(r.get(c) for c in cols)
                for r in rows
            ]
            try:
                con.executemany(insert_query, row_tuples)
            except Exception as e:
                # Retry individual rows if batch fails
                for r_tuple in row_tuples:
                    try:
                        con.execute(insert_query, r_tuple)
                    except Exception:
                        pass

    in_memory_con = con


def init_demo_database() -> None:
    data = load_guidewire_data()
    init_in_memory_db(data)
    print(f"[DB] Preloaded Guidewire Demo Database initialized successfully with {len(data)} tables.")


def init_twia_billing_database() -> None:
    curated = load_twia_billing_data()
    all_data = generate_all_tables_synthetic_data(imported_schema, curated)

    # Dynamically align sample unpaid invoice due dates and billing event dates relative to CURRENT_DATE
    # so relative date queries (e.g. CURRENT_DATE - INTERVAL '3 days' or CURRENT_DATE + INTERVAL '1 day') return rows
    today = date.today()
    today_str = today.isoformat()
    yesterday = (today - timedelta(days=1)).isoformat()
    two_days_ago = (today - timedelta(days=2)).isoformat()
    three_days_ago = (today - timedelta(days=3)).isoformat()
    five_days_ago = (today - timedelta(days=5)).isoformat()
    ten_days_ago = (today - timedelta(days=10)).isoformat()
    twenty_days_ago = (today - timedelta(days=20)).isoformat()
    forty_five_days_ago = (today - timedelta(days=45)).isoformat()
    tomorrow = (today + timedelta(days=1)).isoformat()
    in_14_days = (today + timedelta(days=14)).isoformat()
    in_25_days = (today + timedelta(days=25)).isoformat()
    # Compute upcoming Saturday (weekday() == 5 in Python) and Sunday (weekday() == 6 in Python)
    days_until_saturday = (5 - today.weekday()) % 7
    if days_until_saturday == 0:
        days_until_saturday = 7
    upcoming_saturday = (today + timedelta(days=days_until_saturday)).isoformat()
    days_until_sunday = (6 - today.weekday()) % 7
    if days_until_sunday == 0:
        days_until_sunday = 7
    upcoming_sunday = (today + timedelta(days=days_until_sunday)).isoformat()

    invoices = all_data.get('bc_invoice', [])
    for inv in invoices:
        if inv.get('id') == 2:
            # Billed status (1), unpaid (amountdue=7250), paymentduedate = tomorrow (moves to Due tomorrow)
            inv['eventdate'] = today_str
            inv['paymentduedate'] = tomorrow
            inv['duedate'] = tomorrow
        elif inv.get('id') == 5:
            # Due status (3), 3 days past due (also satisfies NOC 3-day grace period)
            inv['paymentduedate'] = three_days_ago
            inv['duedate'] = three_days_ago
            inv['eventdate'] = ten_days_ago
        elif inv.get('id') == 8:
            # Due status (3), 10 days past due (satisfies past due > 4 days)
            inv['paymentduedate'] = ten_days_ago
            inv['duedate'] = ten_days_ago
            inv['eventdate'] = twenty_days_ago
        elif inv.get('id') == 9:
            # Billed status (1), due on upcoming Saturday (weekend due date & within next 7 days)
            inv['eventdate'] = today_str
            inv['paymentduedate'] = upcoming_saturday
            inv['duedate'] = upcoming_saturday
        elif inv.get('id') == 10:
            # Planned status (4), eventdate = tomorrow (moves to Billed status tomorrow), due in 14 days
            inv['eventdate'] = tomorrow
            inv['paymentduedate'] = in_14_days
            inv['duedate'] = in_14_days
            inv['amountdue'] = 12600

    existing_inv_ids = {inv.get('id') for inv in invoices}
    extra_invoices = [
        # ID 11: Written Off (status=5) on Account 10 (Plan 1: Full Pay)
        {
            'id': 11, 'publicid': 'bc:inv:2011', 'accountid': 10, 'invoicenumber': 'INV-TWIA-2025-011',
            'amount': 1850, 'amountdue': 0, 'netamountpaid': 0, 'netamountwrittenoff': 1850, 'outstandingamount': 0,
            'status': 5, 'eventdate': forty_five_days_ago, 'paymentduedate': twenty_days_ago, 'currency': 'USD',
            'description': 'Small Balance Written Off Installment', 'account_id': 10, 'policyperiodid': 10,
            'policyperiod_id': 10, 'paidamount': 0, 'duedate': twenty_days_ago
        },
        # ID 12: Paid Due (status=3, amountdue=0) on Account 1 (Plan 1: Full Pay; pairs with Inv 2 unpaid Billed)
        {
            'id': 12, 'publicid': 'bc:inv:2012', 'accountid': 1, 'invoicenumber': 'INV-TWIA-2025-012',
            'amount': 4500, 'amountdue': 0, 'netamountpaid': 4500, 'outstandingamount': 0,
            'status': 3, 'eventdate': forty_five_days_ago, 'paymentduedate': twenty_days_ago, 'currency': 'USD',
            'description': 'Prior Past-Due Installment (Paid in Full)', 'account_id': 1, 'policyperiodid': 1,
            'policyperiod_id': 1, 'paidamount': 4500, 'duedate': twenty_days_ago
        },
        # ID 13: Planned (status=4) on Account 5 (Plan 1: Full Pay)
        {
            'id': 13, 'publicid': 'bc:inv:2013', 'accountid': 5, 'invoicenumber': 'INV-TWIA-2025-013',
            'amount': 11200, 'amountdue': 11200, 'netamountpaid': 0, 'outstandingamount': 11200,
            'status': 4, 'eventdate': in_14_days, 'paymentduedate': in_14_days, 'currency': 'USD',
            'description': 'Scheduled Annual Full Pay Renewal Invoice', 'account_id': 5, 'policyperiodid': 5,
            'policyperiod_id': 5, 'paidamount': 0, 'duedate': in_14_days
        },
        # ID 14: Planned (status=4) on Account 2 (Plan 2: Semi-Annual 50/50 2-Pay Plan)
        {
            'id': 14, 'publicid': 'bc:inv:2014', 'accountid': 2, 'invoicenumber': 'INV-TWIA-2025-014',
            'amount': 9100, 'amountdue': 9100, 'netamountpaid': 0, 'outstandingamount': 9100,
            'status': 4, 'eventdate': tomorrow, 'paymentduedate': in_14_days, 'currency': 'USD',
            'description': 'Scheduled 2-Pay Semi-Annual Second Installment', 'account_id': 2, 'policyperiodid': 2,
            'policyperiod_id': 2, 'paidamount': 0, 'duedate': in_14_days
        },
        # ID 15: Planned (status=4) on Account 7 (Plan 2: Semi-Annual 50/50 2-Pay Plan, due in 25 days)
        {
            'id': 15, 'publicid': 'bc:inv:2015', 'accountid': 7, 'invoicenumber': 'INV-TWIA-2025-015',
            'amount': 8400, 'amountdue': 8400, 'netamountpaid': 0, 'outstandingamount': 8400,
            'status': 4, 'eventdate': in_14_days, 'paymentduedate': in_25_days, 'currency': 'USD',
            'description': 'Upcoming 2-Pay Semi-Annual Renewal Installment', 'account_id': 7, 'policyperiodid': 7,
            'policyperiod_id': 7, 'paidamount': 0, 'duedate': in_25_days
        },
        # ID 16: Unpaid Due (status=3, 5 days past due) on Account 2 (Plan 2: 2-Pay; pairs with Inv 3 paid Billed)
        {
            'id': 16, 'publicid': 'bc:inv:2016', 'accountid': 2, 'invoicenumber': 'INV-TWIA-2025-016',
            'amount': 4600, 'amountdue': 4600, 'netamountpaid': 0, 'outstandingamount': 4600,
            'status': 3, 'eventdate': twenty_days_ago, 'paymentduedate': five_days_ago, 'currency': 'USD',
            'description': 'Past-Due 2-Pay Endorsement Installment', 'account_id': 2, 'policyperiodid': 2,
            'policyperiod_id': 2, 'paidamount': 0, 'duedate': five_days_ago
        },
        # ID 17: Unpaid Billed (status=1, due on upcoming Sunday) on Account 7 (Plan 2: 2-Pay)
        {
            'id': 17, 'publicid': 'bc:inv:2017', 'accountid': 7, 'invoicenumber': 'INV-TWIA-2025-017',
            'amount': 6200, 'amountdue': 6200, 'netamountpaid': 0, 'outstandingamount': 6200,
            'status': 1, 'eventdate': today_str, 'paymentduedate': upcoming_sunday, 'currency': 'USD',
            'description': 'Billed 2-Pay Installment Due on Sunday', 'account_id': 7, 'policyperiodid': 7,
            'policyperiod_id': 7, 'paidamount': 0, 'duedate': upcoming_sunday
        },
        # ID 18: Written Off (status=5) on Account 2 (Plan 2: 2-Pay)
        {
            'id': 18, 'publicid': 'bc:inv:2018', 'accountid': 2, 'invoicenumber': 'INV-TWIA-2025-018',
            'amount': 950, 'amountdue': 0, 'netamountpaid': 0, 'netamountwrittenoff': 950, 'outstandingamount': 0,
            'status': 5, 'eventdate': forty_five_days_ago, 'paymentduedate': twenty_days_ago, 'currency': 'USD',
            'description': '2-Pay Small Fee Adjustment Written Off', 'account_id': 2, 'policyperiodid': 2,
            'policyperiod_id': 2, 'paidamount': 0, 'duedate': twenty_days_ago
        },
        # ID 19: Carried Forward (status=2) on Account 7 (Plan 2: 2-Pay)
        {
            'id': 19, 'publicid': 'bc:inv:2019', 'accountid': 7, 'invoicenumber': 'INV-TWIA-2025-019',
            'amount': 1500, 'amountdue': 1500, 'netamountpaid': 0, 'outstandingamount': 1500,
            'status': 2, 'eventdate': twenty_days_ago, 'paymentduedate': ten_days_ago, 'currency': 'USD',
            'description': 'Carried Forward Balance to Next 2-Pay Installment', 'account_id': 7, 'policyperiodid': 7,
            'policyperiod_id': 7, 'paidamount': 0, 'duedate': ten_days_ago
        },
        # ID 20: Unpaid Billed (status=1, due today) on Account 3 (Plan 3: Quarterly 4-Pay)
        {
            'id': 20, 'publicid': 'bc:inv:2020', 'accountid': 3, 'invoicenumber': 'INV-TWIA-2025-020',
            'amount': 3400, 'amountdue': 3400, 'netamountpaid': 0, 'outstandingamount': 3400,
            'status': 1, 'eventdate': ten_days_ago, 'paymentduedate': today_str, 'currency': 'USD',
            'description': 'Quarterly 4-Pay Installment #2 Due Today', 'account_id': 3, 'policyperiodid': 3,
            'policyperiod_id': 3, 'paidamount': 0, 'duedate': today_str
        },
        # ID 21: Written Off (status=5) on Account 4 (Plan 3: Quarterly 4-Pay)
        {
            'id': 21, 'publicid': 'bc:inv:2021', 'accountid': 4, 'invoicenumber': 'INV-TWIA-2025-021',
            'amount': 620, 'amountdue': 0, 'netamountpaid': 0, 'netamountwrittenoff': 620, 'outstandingamount': 0,
            'status': 5, 'eventdate': forty_five_days_ago, 'paymentduedate': twenty_days_ago, 'currency': 'USD',
            'description': 'Quarterly 4-Pay Residual Balance Written Off', 'account_id': 4, 'policyperiodid': 4,
            'policyperiod_id': 4, 'paidamount': 0, 'duedate': twenty_days_ago
        },
        # ID 22: Carried Forward (status=2) on Account 9 (Plan 3: Quarterly 4-Pay)
        {
            'id': 22, 'publicid': 'bc:inv:2022', 'accountid': 9, 'invoicenumber': 'INV-TWIA-2025-022',
            'amount': 1100, 'amountdue': 1100, 'netamountpaid': 0, 'outstandingamount': 1100,
            'status': 2, 'eventdate': twenty_days_ago, 'paymentduedate': ten_days_ago, 'currency': 'USD',
            'description': 'Quarterly 4-Pay Carried Forward Balance', 'account_id': 9, 'policyperiodid': 9,
            'policyperiod_id': 9, 'paidamount': 0, 'duedate': ten_days_ago
        },
        # ID 23: Planned (status=4) on Account 6 (Plan 4: Monthly 10-Pay / 12-Pay)
        {
            'id': 23, 'publicid': 'bc:inv:2023', 'accountid': 6, 'invoicenumber': 'INV-TWIA-2025-023',
            'amount': 1550, 'amountdue': 1550, 'netamountpaid': 0, 'outstandingamount': 1550,
            'status': 4, 'eventdate': tomorrow, 'paymentduedate': in_14_days, 'currency': 'USD',
            'description': 'Planned Monthly 10-Pay Installment #4', 'account_id': 6, 'policyperiodid': 6,
            'policyperiod_id': 6, 'paidamount': 0, 'duedate': in_14_days
        },
        # ID 24: Unpaid Due (status=3, due yesterday / 1 day past due) on Account 8 (Plan 4: Monthly 10-Pay / 12-Pay)
        {
            'id': 24, 'publicid': 'bc:inv:2024', 'accountid': 8, 'invoicenumber': 'INV-TWIA-2025-024',
            'amount': 1400, 'amountdue': 1400, 'netamountpaid': 0, 'outstandingamount': 1400,
            'status': 3, 'eventdate': ten_days_ago, 'paymentduedate': yesterday, 'currency': 'USD',
            'description': 'Monthly 10-Pay Installment Past Due Since Yesterday', 'account_id': 8, 'policyperiodid': 8,
            'policyperiod_id': 8, 'paidamount': 0, 'duedate': yesterday
        },
        # ID 25: Written Off (status=5) on Account 6 (Plan 4: Monthly 10-Pay / 12-Pay)
        {
            'id': 25, 'publicid': 'bc:inv:2025', 'accountid': 6, 'invoicenumber': 'INV-TWIA-2025-025',
            'amount': 410, 'amountdue': 0, 'netamountpaid': 0, 'netamountwrittenoff': 410, 'outstandingamount': 0,
            'status': 5, 'eventdate': forty_five_days_ago, 'paymentduedate': twenty_days_ago, 'currency': 'USD',
            'description': 'Monthly Plan Late Fee Written Off', 'account_id': 6, 'policyperiodid': 6,
            'policyperiod_id': 6, 'paidamount': 0, 'duedate': twenty_days_ago
        },
        # ID 26: Carried Forward (status=2) on Account 8 (Plan 4: Monthly 10-Pay / 12-Pay)
        {
            'id': 26, 'publicid': 'bc:inv:2026', 'accountid': 8, 'invoicenumber': 'INV-TWIA-2025-026',
            'amount': 780, 'amountdue': 780, 'netamountpaid': 0, 'outstandingamount': 780,
            'status': 2, 'eventdate': twenty_days_ago, 'paymentduedate': ten_days_ago, 'currency': 'USD',
            'description': 'Monthly Plan Carried Forward Installment', 'account_id': 8, 'policyperiodid': 8,
            'policyperiod_id': 8, 'paidamount': 0, 'duedate': ten_days_ago
        },
        # ID 27: Unpaid Due (status=3, 5 days past due) on Account 5 (Plan 1: Full Pay)
        {
            'id': 27, 'publicid': 'bc:inv:2027', 'accountid': 5, 'invoicenumber': 'INV-TWIA-2025-027',
            'amount': 5400, 'amountdue': 5400, 'netamountpaid': 0, 'outstandingamount': 5400,
            'status': 3, 'eventdate': twenty_days_ago, 'paymentduedate': five_days_ago, 'currency': 'USD',
            'description': 'Full Pay Endorsement Balance Past Due', 'account_id': 5, 'policyperiodid': 5,
            'policyperiod_id': 5, 'paidamount': 0, 'duedate': five_days_ago
        },
        # ID 28: Carried Forward (status=2) on Account 10 (Plan 1: Full Pay)
        {
            'id': 28, 'publicid': 'bc:inv:2028', 'accountid': 10, 'invoicenumber': 'INV-TWIA-2025-028',
            'amount': 1200, 'amountdue': 1200, 'netamountpaid': 0, 'outstandingamount': 1200,
            'status': 2, 'eventdate': twenty_days_ago, 'paymentduedate': ten_days_ago, 'currency': 'USD',
            'description': 'Full Pay Carried Forward Adjustment', 'account_id': 10, 'policyperiodid': 10,
            'policyperiod_id': 10, 'paidamount': 0, 'duedate': ten_days_ago
        },
    ]
    for extra_inv in extra_invoices:
        if extra_inv['id'] not in existing_inv_ids:
            invoices.append(extra_inv)

    for inv in invoices:
        if not inv.get('invoicestreamid'):
            inv['invoicestreamid'] = inv.get('accountid', 1)
        inv.setdefault('retired', 0)

    # Populate bc_plan linked to authentic bctl_plan (id=6 'PaymentPlan') and bctl_periodicity (9='Every Year', 8='Every Six Months', 6='Quarterly', 1='Monthly')
    all_data['bc_plan'] = [
        {'id': 1, 'publicid': 'bc:plan:1', 'name': 'Full Pay', 'namedenorm': 'full pay', 'subtype': 6, 'periodicity': 9, 'currency': 10001, 'description': 'PaymentPlan - Every Year (Full Pay)', 'retired': 0},
        {'id': 2, 'publicid': 'bc:plan:2', 'name': '2 Pay', 'namedenorm': '2 pay', 'subtype': 6, 'periodicity': 8, 'currency': 10001, 'description': 'PaymentPlan - Every Six Months (2 Pay)', 'retired': 0},
        {'id': 3, 'publicid': 'bc:plan:3', 'name': '4 Pay', 'namedenorm': '4 pay', 'subtype': 6, 'periodicity': 6, 'currency': 10001, 'description': 'PaymentPlan - Quarterly (4 Pay)', 'retired': 0},
        {'id': 4, 'publicid': 'bc:plan:4', 'name': '10 Pay', 'namedenorm': '10 pay', 'subtype': 6, 'periodicity': 1, 'currency': 10001, 'description': 'PaymentPlan - Monthly (10 Pay)', 'retired': 0}
    ]

    # Populate bc_invoicestream linked to bc_policy, bc_paymentinstrument, bctl_periodicity, and bctl_paymentmethod
    all_data['bc_invoicestream'] = [
        {'id': 1, 'publicid': 'bc:is:1', 'policyid': 1, 'periodicity': 9, 'paymentmethod': 1, 'overridingpaymentinstrumentid': 1, 'autodraftaddeddate_ext': forty_five_days_ago, 'currency': 10001, 'retired': 0},
        {'id': 2, 'publicid': 'bc:is:2', 'policyid': 2, 'periodicity': 8, 'paymentmethod': 10006, 'overridingpaymentinstrumentid': 2, 'autodraftaddeddate_ext': forty_five_days_ago, 'currency': 10001, 'retired': 0},
        {'id': 3, 'publicid': 'bc:is:3', 'policyid': 3, 'periodicity': 6, 'paymentmethod': 10004, 'overridingpaymentinstrumentid': 3, 'autodraftaddeddate_ext': twenty_days_ago, 'currency': 10001, 'retired': 0},
        {'id': 4, 'publicid': 'bc:is:4', 'policyid': 4, 'periodicity': 6, 'paymentmethod': 3, 'overridingpaymentinstrumentid': None, 'autodraftaddeddate_ext': None, 'currency': 10001, 'retired': 0},
        {'id': 5, 'publicid': 'bc:is:5', 'policyid': 5, 'periodicity': 9, 'paymentmethod': 10001, 'overridingpaymentinstrumentid': 4, 'autodraftaddeddate_ext': twenty_days_ago, 'currency': 10001, 'retired': 0},
        {'id': 6, 'publicid': 'bc:is:6', 'policyid': 6, 'periodicity': 1, 'paymentmethod': 4, 'overridingpaymentinstrumentid': 5, 'autodraftaddeddate_ext': ten_days_ago, 'currency': 10001, 'retired': 0},
        {'id': 7, 'publicid': 'bc:is:7', 'policyid': 7, 'periodicity': 8, 'paymentmethod': 3, 'overridingpaymentinstrumentid': None, 'autodraftaddeddate_ext': None, 'currency': 10001, 'retired': 0},
        {'id': 8, 'publicid': 'bc:is:8', 'policyid': 8, 'periodicity': 1, 'paymentmethod': 10001, 'overridingpaymentinstrumentid': 4, 'autodraftaddeddate_ext': ten_days_ago, 'currency': 10001, 'retired': 0},
        {'id': 9, 'publicid': 'bc:is:9', 'policyid': 9, 'periodicity': 6, 'paymentmethod': 1, 'overridingpaymentinstrumentid': 1, 'autodraftaddeddate_ext': ten_days_ago, 'currency': 10001, 'retired': 0},
        {'id': 10, 'publicid': 'bc:is:10', 'policyid': 10, 'periodicity': 9, 'paymentmethod': 3, 'overridingpaymentinstrumentid': None, 'autodraftaddeddate_ext': None, 'currency': 10001, 'retired': 0}
    ]
    for pi in all_data.get('bc_paymentinstrument', []):
        pi.setdefault('retired', 0)
        pi.setdefault('active_ext', True)
        pi.setdefault('onetimeuse_ext', False)

    # Populate bc_disbursement linked to bctl_disbursementstatus (1='Approved', 2='Awaiting Approval', 3='Reapplied', 4='Rejected', 5='Sent', 6='Voided')
    all_data['bc_disbursement'] = [
        {'id': 1, 'publicid': 'bc:disb:1001', 'accountid': 1, 'policyperiodid': 1, 'disbursementnumber': 'DISB-TWIA-001', 'amount': 2450.00, 'status': 1, 'reason': 1, 'currency': 10001, 'duedate': today_str, 'payto': 'Galveston Coastal Resort LLC', 'mailto': 'Galveston Coastal Resort LLC', 'phonenumber_ext': '(512) 555-0101', 'retired': 0},
        {'id': 2, 'publicid': 'bc:disb:1002', 'accountid': 2, 'policyperiodid': 2, 'disbursementnumber': 'DISB-TWIA-002', 'amount': 3800.00, 'status': 2, 'reason': 1, 'currency': 10001, 'duedate': tomorrow, 'payto': 'Corpus Christi Bay Marina', 'mailto': 'Corpus Christi Bay Marina', 'phonenumber_ext': '(512) 555-0102', 'retired': 0},
        {'id': 3, 'publicid': 'bc:disb:1003', 'accountid': 3, 'policyperiodid': 3, 'disbursementnumber': 'DISB-TWIA-003', 'amount': 1250.50, 'status': 5, 'reason': 2, 'currency': 10001, 'duedate': three_days_ago, 'payto': 'Vance Family Beach Home', 'mailto': 'Vance Family Beach Home', 'phonenumber_ext': '(512) 555-0103', 'retired': 0},
        {'id': 4, 'publicid': 'bc:disb:1004', 'accountid': 5, 'policyperiodid': 5, 'disbursementnumber': 'DISB-TWIA-004', 'amount': 5120.00, 'status': 5, 'reason': 1, 'currency': 10001, 'duedate': five_days_ago, 'payto': 'Padre Island Hospitality Group', 'mailto': 'Padre Island Hospitality Group', 'phonenumber_ext': '(512) 555-0105', 'retired': 0},
        {'id': 5, 'publicid': 'bc:disb:1005', 'accountid': 6, 'policyperiodid': 6, 'disbursementnumber': 'DISB-TWIA-005', 'amount': 890.00, 'status': 1, 'reason': 2, 'currency': 10001, 'duedate': today_str, 'payto': 'Elena Rostova Residence', 'mailto': 'Elena Rostova Residence', 'phonenumber_ext': '(512) 555-0106', 'retired': 0},
        {'id': 6, 'publicid': 'bc:disb:1006', 'accountid': 4, 'policyperiodid': 4, 'disbursementnumber': 'DISB-TWIA-006', 'amount': 1640.00, 'status': 3, 'reason': 1, 'currency': 10001, 'duedate': ten_days_ago, 'payto': 'Port Arthur Logistics Hub', 'mailto': 'Port Arthur Logistics Hub', 'phonenumber_ext': '(512) 555-0104', 'retired': 0}
    ]

    # Populate bc_holiday so holiday due-date queries return verified matches
    all_data['bc_holiday'] = [
        {'id': 1, 'publicid': 'bc:hol:1', 'name': 'TWIA Scheduled Holiday', 'occurrencedate': in_14_days, 'appliestoallzones': True, 'beanversion': 1, 'retired': 0},
        {'id': 2, 'publicid': 'bc:hol:2', 'name': 'New Year Day Observed', 'occurrencedate': '2026-01-01', 'appliestoallzones': True, 'beanversion': 1, 'retired': 0}
    ]

    # Populate bcx_priordebtreference_ext linked to bctl_priordebtsource_ext (10001='BillingCenter', 10002='BillingCenter 3', 10003='InsideOut') and bctl_uwcompany
    all_data['bcx_priordebtreference_ext'] = [
        {'id': 1, 'publicid': 'bcx:pd:101', 'policynumber': 'TWIA-POL-COM-1003', 'insuredname': 'Port Arthur Logistics Hub', 'balancedue': 16200.00, 'debtdate': twenty_days_ago, 'source': 10001, 'uwcompany': 10014, 'subtype': 10001, 'insuredmailingcity': 'Port Arthur', 'insuredmailingstate': 'TX', 'risklocationcity': 'Port Arthur', 'risklocationstate': 'TX'},
        {'id': 2, 'publicid': 'bcx:pd:102', 'policynumber': 'TWIA-POL-COM-1005', 'insuredname': 'South Padre Condo Association', 'balancedue': 19800.00, 'debtdate': forty_five_days_ago, 'source': 10002, 'uwcompany': 10014, 'subtype': 10001, 'insuredmailingcity': 'South Padre Island', 'insuredmailingstate': 'TX', 'risklocationcity': 'South Padre Island', 'risklocationstate': 'TX'},
        {'id': 3, 'publicid': 'bcx:pd:103', 'policynumber': 'TWIA-POL-RES-2003', 'insuredname': 'David & Jennifer Kim Seaside Cottage', 'balancedue': 1400.00, 'debtdate': ten_days_ago, 'source': 10003, 'uwcompany': 10013, 'subtype': 10001, 'insuredmailingcity': 'Galveston', 'insuredmailingstate': 'TX', 'risklocationcity': 'Galveston', 'risklocationstate': 'TX'}
    ]

    # Ensure all 10 curated policy periods have matching bc_policy rows, policyid, and paymentplanid bindings
    # Account 9 (Invoice 10, Planned) -> Plan 3 (Quarterly 4-Pay Installment Plan)
    # Account 4 (Invoice 5, Due)      -> Plan 3 (Quarterly 4-Pay Installment Plan)
    # Account 3 (Invoice 4, Billed)   -> Plan 3 (Quarterly 4-Pay Installment Plan)
    plan_by_account = {1: 1, 2: 2, 3: 3, 4: 3, 5: 1, 6: 4, 7: 2, 8: 4, 9: 3, 10: 1}
    policy_periods = all_data.get('bc_policyperiod', [])
    if policy_periods:
        policies = []
        for idx, pp in enumerate(policy_periods):
            pid = pp.get('id', idx + 1)
            acc_id = pp.get('accountid', idx + 1)
            pp['policyid'] = pid
            pp['paymentplanid'] = plan_by_account.get(acc_id, (idx % 4) + 1)
            pnum = str(pp.get('policynumber', '')).upper()
            ptype = str(pp.get('policytype_ext', '')).lower()
            is_canceled_pp = str(pp.get('cancelstatus', '')).lower() in ('1', 'canceled', 'cancelled')
            pp['retired'] = 0
            pp['cancelstatus'] = 1 if is_canceled_pp else 2
            pp['closurestatus'] = 1 if is_canceled_pp else 2
            pp['termconfirmed'] = True
            pp['cancelreason'] = 'Non-payment of premium' if is_canceled_pp else None
            pp['cancellationtype'] = 2 if is_canceled_pp else None
            pp['updatetime'] = ten_days_ago if is_canceled_pp else forty_five_days_ago
            if 'homeowner' in ptype or '-res-' in pnum.lower():
                lob_id = 10011  # HOPHomeowners (Homeowners)
            else:
                lob_id = 10002  # CommercialProperty
            policies.append({
                'id': pid,
                'publicid': f"bc:pol:{1000 + pid}",
                'accountid': acc_id,
                'lobcode': lob_id,
                'beanversion': 1,
                'retired': 0
            })
        all_data['bc_policy'] = policies

    # Normalize curated bc_account typelist FKs (delinquencystatus, accounttype) to integer IDs matching PostgreSQL
    for acc in all_data.get('bc_account', []):
        acc['retired'] = 0
        ds_val = str(acc.get('delinquencystatus', '')).lower()
        acc['delinquencystatus'] = 1 if ('delinquen' in ds_val or ds_val == '1') else 2
        at_val = str(acc.get('accounttype', '')).lower()
        if at_val in ('2', 'payer'):
            acc['accounttype'] = 2
        elif at_val in ('3', 'listbill', 'list bill'):
            acc['accounttype'] = 3
        elif at_val in ('4', 'collectionagency', 'collection agency'):
            acc['accounttype'] = 4
        else:
            acc['accounttype'] = 1
        if not acc.get('updatetime'):
            acc['updatetime'] = ten_days_ago if acc['delinquencystatus'] == 1 else forty_five_days_ago

    # Ensure curated bc_history rows have subtype populated (4=PolicyHistory, 1=AccountHistory) matching PostgreSQL
    for hist in all_data.get('bc_history', []):
        if not hist.get('subtype'):
            hist['subtype'] = 4 if hist.get('policyperiodid') else 1

    # Ensure all 24 bctl_paymentmethod entries have a bc_paymentinstrument and bc_basemoneyreceived linked to a paid invoice
    payment_instruments = all_data.get('bc_paymentinstrument', [])
    money_received = all_data.get('bc_basemoneyreceived', [])

    # Dynamically align sample payment dates in money_received relative to CURRENT_DATE
    _mr_dates = {
        1: three_days_ago,  # ACH/EFT
        2: yesterday,       # ACI eCheck
        3: two_days_ago,    # ACI Credit Card
        4: three_days_ago,  # AutoDraft
        5: yesterday,       # Credit Card
        6: today_str,       # ECheck
        7: two_days_ago     # Check
    }
    for m in money_received:
        mid = m.get('id')
        if mid in _mr_dates:
            m['receiveddate'] = _mr_dates[mid]
            m['paymentdate'] = _mr_dates[mid]

    existing_pm_ids = {pi.get('paymentmethod') for pi in payment_instruments}
    paid_inv_targets = [
        (1, 1, 14500), (2, 3, 18200), (3, 4, 2450),
        (5, 6, 22400), (6, 7, 3100), (7, 9, 9800), (10, 12, 4600)
    ]
    next_pi_id = max((pi.get('id', 0) for pi in payment_instruments), default=0) + 1
    next_mr_id = max((mr.get('id', 0) for mr in money_received), default=0) + 1
    for idx, pm_row in enumerate(all_data.get('bctl_paymentmethod', [])):
        pm_id = pm_row.get('id')
        pm_name = pm_row.get('name', 'Payment')
        pm_tc = str(pm_row.get('typecode', 'pm')).upper()[:6]
        if pm_id not in existing_pm_ids:
            acc_id, inv_id, amt = paid_inv_targets[idx % len(paid_inv_targets)]
            p_date = (today - timedelta(days=(idx % 3) + 1)).isoformat()
            payment_instruments.append({
                'id': next_pi_id,
                'publicid': f"bc:pi:{4000 + next_pi_id}",
                'accountid': acc_id,
                'paymentmethod': pm_id,
                'accountnumber_ext': f"7700{10000000 + next_pi_id}",
                'routingnumber_ext': '111000025',
                'bankaccounttype_ext': 'Checking',
                'description': f"TWIA Billing Instrument ({pm_name})",
                'retired': 0,
                'active_ext': True,
                'onetimeuse_ext': False
            })
            money_received.append({
                'id': next_mr_id,
                'publicid': f"bc:mr:{5000 + next_mr_id}",
                'accountid': acc_id,
                'invoiceid': inv_id,
                'policyperiodid': acc_id,
                'amount': amt,
                'currency': 'USD',
                'receiveddate': p_date,
                'refnumber': f"{pm_tc}-{800100 + next_mr_id}",
                'description': f"{pm_name} Payment for INV-TWIA-2025-0{inv_id:02d}",
                'paymentinstrumentid': next_pi_id,
                'account_id': acc_id,
                'invoice_id': inv_id,
                'policyperiod_id': acc_id,
                'paymentdate': p_date
            })
            existing_pm_ids.add(pm_id)
            next_pi_id += 1
            next_mr_id += 1
    all_data['bc_paymentinstrument'] = payment_instruments
    all_data['bc_basemoneyreceived'] = money_received

    # Base Distributions (bc_basedist) for partially allocated payments testing
    base_dists = all_data.get('bc_basedist', [])
    if not base_dists:
        base_dists = [
            {
                'id': 1,
                'publicid': 'bc:bd:1001',
                'netdistributedtoinvoiceitems': 1250.00,
                'writeoffamount': 0.0,
                'netinsuspense': 1250.00,
                'distributeddate': yesterday,
                'applieddate': yesterday,
                'currency': 'USD'
            },
            {
                'id': 2,
                'publicid': 'bc:bd:1002',
                'netdistributedtoinvoiceitems': 5000.00,
                'writeoffamount': 0.0,
                'netinsuspense': 0.0,
                'distributeddate': two_days_ago,
                'applieddate': two_days_ago,
                'currency': 'USD'
            }
        ]
        all_data['bc_basedist'] = base_dists

    # Reversals & Special Payment Scenarios on money_received
    if len(money_received) >= 8:
        # Reversals in past 6 days with authentic bctl_paymentreversalreason IDs
        money_received[0]['reversaldate'] = two_days_ago
        money_received[0]['reversalreason'] = 10003  # Returned Check
        
        money_received[1]['reversaldate'] = yesterday
        money_received[1]['reversalreason'] = 10007  # Returned Payment

        money_received[2]['reversaldate'] = three_days_ago
        money_received[2]['reversalreason'] = 10002  # Entry Error

        # Specific date reversal: '2026-11-06'
        money_received[3]['reversaldate'] = '2026-11-06'
        money_received[3]['reversalreason'] = 10001  # Account Closed

        # Partially allocated payment: amount 2500 > netdistributedtoinvoiceitems 1250
        money_received[4]['basedistid'] = 1
        money_received[4]['amount'] = 2500.00
        money_received[4]['reversaldate'] = None

        # Payment without check/ref number
        money_received[5]['refnumber'] = None
        money_received[5]['reversaldate'] = None

        # Ensure payment 6 is received yesterday, amount > 1000, successful (reversaldate = None)
        money_received[6]['receiveddate'] = yesterday
        money_received[6]['paymentdate'] = yesterday
        money_received[6]['amount'] = 14500.00
        money_received[6]['reversaldate'] = None

        # Ensure payment 7 is received 2 days ago, successful
        money_received[7]['receiveddate'] = two_days_ago
        money_received[7]['paymentdate'] = two_days_ago
        money_received[7]['amount'] = 3500.00
        money_received[7]['reversaldate'] = None

    # Ensure a payment instrument and money received is explicitly designated for DBP Credit Card within last 4 days
    dbp_pi_found = False
    for pi in payment_instruments:
        if 'dbp' in (pi.get('description') or '').lower() or pi.get('paymentmethod') in (10010, 10011):
            pi['description'] = 'TWIA Billing Instrument (DBP Credit Card)'
            dbp_pi_found = True
            break
    if not dbp_pi_found and payment_instruments:
        payment_instruments[0]['description'] = 'TWIA Billing Instrument (DBP Credit Card)'

    # Payment Requests (bc_paymentrequest) comprehensive seed data for questionnaire testing
    # Status codes: 1=Canceled, 2=Closed, 3=Created, 4=Drafted, 5=Fixed, 6=Requested
    # Accounts & Plans: 1=Plan 1 (Full Pay), 2=Plan 2 (2 Pay), 3=Plan 3 (4 Pay), 4=Plan 3 (4 Pay), 5=Plan 1, 6=Plan 4, 7=Plan 2, 8=Plan 4, 9=Plan 3, 10=Plan 1
    all_data['bc_paymentrequest'] = [
        {
            'id': 1, 'publicid': 'bc:pr:5001', 'accountid': 3, 'invoiceid': 4, 'status': 6,
            'amount': 18500.00, 'createtime': today_str, 'requestdate': today_str,
            'draftdate': tomorrow, 'duedate': in_14_days, 'statusdate': today_str,
            'paymentinstrumentid': 1, 'confirmationnumber_ext': 'CONF-9001',
            'errormessage_ext': None, 'integrationmessage_ext': None
        },
        {
            'id': 2, 'publicid': 'bc:pr:5002', 'accountid': 2, 'invoiceid': 3, 'status': 4,
            'amount': 4500.00, 'createtime': yesterday, 'requestdate': yesterday,
            'draftdate': tomorrow, 'duedate': in_14_days, 'statusdate': yesterday,
            'paymentinstrumentid': 2, 'confirmationnumber_ext': None,
            'errormessage_ext': None, 'integrationmessage_ext': None
        },
        {
            'id': 3, 'publicid': 'bc:pr:5003', 'accountid': 4, 'invoiceid': 5, 'status': 1,
            'amount': 9800.00, 'createtime': three_days_ago, 'requestdate': three_days_ago,
            'draftdate': yesterday, 'duedate': today_str, 'statusdate': two_days_ago,
            'paymentinstrumentid': 3, 'confirmationnumber_ext': 'CONF-9003',
            'errormessage_ext': None, 'integrationmessage_ext': None
        },
        {
            'id': 4, 'publicid': 'bc:pr:5004', 'accountid': 5, 'invoiceid': 6, 'status': 5,
            'amount': 2450.00, 'createtime': five_days_ago, 'requestdate': five_days_ago,
            'draftdate': two_days_ago, 'duedate': yesterday, 'statusdate': three_days_ago,
            'paymentinstrumentid': 4, 'confirmationnumber_ext': 'CONF-9004',
            'errormessage_ext': None, 'integrationmessage_ext': None
        },
        {
            'id': 5, 'publicid': 'bc:pr:5005', 'accountid': 7, 'invoiceid': 9, 'status': 3,
            'amount': 3200.00, 'createtime': today_str, 'requestdate': today_str,
            'draftdate': tomorrow, 'duedate': in_14_days, 'statusdate': today_str,
            'paymentinstrumentid': 5, 'confirmationnumber_ext': 'CONF-9005',
            'errormessage_ext': None, 'integrationmessage_ext': None
        },
        {
            'id': 6, 'publicid': 'bc:pr:5006', 'accountid': 6, 'invoiceid': 7, 'status': 4,
            'amount': 5400.00, 'createtime': yesterday, 'requestdate': yesterday,
            'draftdate': tomorrow, 'duedate': in_14_days, 'statusdate': yesterday,
            'paymentinstrumentid': 6, 'confirmationnumber_ext': 'CONF-9006',
            'errormessage_ext': 'Gateway Timeout: Card Processing Network Unreachable',
            'integrationmessage_ext': 'Gateway Timeout: Card Processing Network Unreachable'
        },
        {
            'id': 7, 'publicid': 'bc:pr:5007', 'accountid': 2, 'invoiceid': 2, 'status': 3,
            'amount': 16200.00, 'createtime': yesterday, 'requestdate': yesterday,
            'draftdate': tomorrow, 'duedate': in_14_days, 'statusdate': yesterday,
            'paymentinstrumentid': 7, 'confirmationnumber_ext': 'CONF-9007',
            'errormessage_ext': None, 'integrationmessage_ext': None
        },
        {
            'id': 8, 'publicid': 'bc:pr:5008', 'accountid': 9, 'invoiceid': 10, 'status': 6,
            'amount': 15800.00, 'createtime': two_days_ago, 'requestdate': two_days_ago,
            'draftdate': in_14_days, 'duedate': in_25_days, 'statusdate': two_days_ago,
            'paymentinstrumentid': 1, 'confirmationnumber_ext': 'CONF-9008',
            'errormessage_ext': None, 'integrationmessage_ext': None
        }
    ]

    # Create bc_payment compatibility table pointing to bc_basemoneyreceived with authentic bctl_paymentmethod names
    _pm_by_id = {r.get('id'): r.get('name') for r in all_data.get('bctl_paymentmethod', [])}
    _pi_method_names = {pi.get('id'): _pm_by_id.get(pi.get('paymentmethod'), 'ACH/EFT') for pi in payment_instruments}
    all_data['bc_payment'] = [
        {
            'id': m.get('id'),
            'publicid': m.get('publicid'),
            'accountid': m.get('accountid'),
            'account_id': m.get('accountid'),
            'invoiceid': m.get('invoiceid'),
            'invoice_id': m.get('invoiceid'),
            'policyperiodid': m.get('policyperiodid'),
            'policyperiod_id': m.get('policyperiodid'),
            'amount': m.get('amount'),
            'currency': m.get('currency'),
            'receiveddate': m.get('receiveddate'),
            'paymentdate': m.get('receiveddate'),
            'refnumber': m.get('refnumber'),
            'description': m.get('description'),
            'paymentmethod': _pi_method_names.get(m.get('paymentinstrumentid'), 'ACH/EFT')
        }
        for m in money_received
    ]

    # Register any tables present in all_data (such as newly ingested bctl_ typelists) into imported_schema
    if imported_schema and 'tables' in imported_schema:
        existing_table_names = {t['name'].lower() for t in imported_schema['tables']}
        for tbl_name, rows in all_data.items():
            if tbl_name.lower() not in existing_table_names and rows:
                cols = [{'name': c, 'type': 'varchar'} for c in rows[0].keys()]
                imported_schema['tables'].append({
                    'name': tbl_name,
                    'schema': 'public',
                    'columns': cols
                })
        imported_schema['tableCount'] = len(imported_schema['tables'])

    schema_tables = imported_schema.get('tables', []) if imported_schema else []
    init_in_memory_db(all_data, schema_tables)

    total_count = len(all_data)
    empty_count = sum(1 for r in all_data.values() if len(r) == 0)
    active_count = total_count - empty_count
    total_rows = sum(len(r) for r in all_data.values())
    print(f"[DB] TWIA BillingCenter database initialized: {total_count} tables ({active_count} active with data, {empty_count} empty with 0 rows, {total_rows} total rows).")


# Initial setup on module load
if imported_schema:
    init_twia_billing_database()
    current_mode = "imported"
else:
    init_demo_database()
    current_mode = "demo"

_LOADED_SEED_MTIME = max(
    os.path.getmtime(os.path.join(os.path.dirname(os.path.abspath(__file__)), f))
    for f in ("db.py", "seed_data.py", "twia_seed.json")
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), f))
)


def switch_to_demo() -> Dict[str, Any]:
    global current_mode
    current_mode = 'demo'
    init_demo_database()
    return {"success": True, "mode": "demo"}


def switch_to_imported() -> Dict[str, Any]:
    global current_mode
    current_mode = 'imported'
    init_twia_billing_database()
    return {
        "success": True,
        "mode": "imported",
        "tablesCount": imported_schema.get("tableCount", 0) if imported_schema else 0
    }


def connect_postgres(config: Dict[str, Any]) -> Dict[str, Any]:
    global current_mode, pg_config
    import psycopg2
    from psycopg2.extras import RealDictCursor

    conn = psycopg2.connect(
        host=config.get("host", "localhost"),
        port=int(config.get("port", 5432)),
        dbname=config.get("database", "postgres"),
        user=config.get("user", "postgres"),
        password=config.get("password", ""),
        sslmode="require" if config.get("ssl") else "prefer",
        connect_timeout=10
    )
    with conn.cursor() as cur:
        cur.execute("SELECT 1;")
    conn.close()

    pg_config = config
    current_mode = 'postgres'
    print(f"[DB] Successfully connected to Live PostgreSQL DB: {config.get('database')}")
    return {"success": True, "mode": "postgres"}


def get_schema() -> Dict[str, Any]:
    """Returns database schema metadata and column classification."""
    global current_mode

    # 1. Imported TWIA BillingCenter Schema
    if current_mode == 'imported' and imported_schema:
        empty_set = get_empty_tables_set()
        active_tables = [t for t in imported_schema.get('tables', []) if t['name'].lower() not in empty_set]
        return {
            "mode": "imported",
            "database": imported_schema.get("database", "twia_gwcppre_qa02_bc"),
            "tableCount": imported_schema.get("tableCount", len(imported_schema.get('tables', []))),
            "activeTableCount": len(active_tables),
            "emptyTableCount": len(empty_set),
            "tables": [
                {
                    "name": t["name"],
                    "schema": t.get("schema", "public"),
                    "isEmpty": t["name"].lower() in empty_set,
                    "rowCount": 0 if t["name"].lower() in empty_set else len(table_rows_cache.get(t["name"], [{}, {}, {}])),
                    "columns": [
                        {
                            "name": c["name"],
                            "type": c.get("type", "varchar"),
                            "isNpi": classify_column(c["name"]) is not None
                        }
                        for c in t.get("columns", [])
                    ]
                }
                for t in imported_schema.get("tables", [])
            ]
        }

    # 2. Live PostgreSQL DB
    if current_mode == 'postgres' and pg_config:
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor

            conn = psycopg2.connect(
                host=pg_config.get("host", "localhost"),
                port=int(pg_config.get("port", 5432)),
                dbname=pg_config.get("database", "postgres"),
                user=pg_config.get("user", "postgres"),
                password=pg_config.get("password", ""),
                connect_timeout=10
            )
            query = """
                SELECT 
                  c.table_schema,
                  c.table_name, 
                  c.column_name, 
                  c.data_type,
                  COALESCE(pg_relation_size(cl.oid), 0) AS disk_bytes
                FROM information_schema.columns c
                LEFT JOIN pg_class cl ON cl.relname = c.table_name
                LEFT JOIN pg_namespace n ON n.oid = cl.relnamespace AND n.nspname = c.table_schema
                WHERE c.table_schema NOT IN ('pg_catalog', 'information_schema')
                  AND (cl.relkind = 'r' OR cl.relkind IS NULL)
                ORDER BY c.table_schema, c.table_name, c.ordinal_position;
            """
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(query)
                rows = cur.fetchall()
            conn.close()

            tables_map = {}
            empty_set = get_empty_tables_set()

            for r in rows:
                key = r['table_name'] if r['table_schema'] == 'public' else f"{r['table_schema']}.{r['table_name']}"
                is_disk_empty = r.get('disk_bytes') is not None and int(r['disk_bytes']) == 0
                is_empty = is_disk_empty or r['table_name'].lower() in empty_set

                if key not in tables_map:
                    tables_map[key] = {
                        "name": r['table_name'],
                        "schema": r['table_schema'],
                        "isEmpty": is_empty,
                        "rowCount": 0 if is_empty else None,
                        "columns": []
                    }
                tables_map[key]["columns"].append({
                    "name": r['column_name'],
                    "type": r['data_type'],
                    "isNpi": classify_column(r['column_name']) is not None
                })

            all_pg_tables = list(tables_map.values())
            active_count = sum(1 for t in all_pg_tables if not t["isEmpty"])
            empty_count = sum(1 for t in all_pg_tables if t["isEmpty"])

            return {
                "mode": "postgres",
                "database": pg_config.get("database", "postgres"),
                "tableCount": len(all_pg_tables),
                "activeTableCount": active_count,
                "emptyTableCount": empty_count,
                "tables": all_pg_tables
            }
        except Exception as e:
            print(f"[DB] Error introspecting PostgreSQL schema: {e}")

    # 3. Demo Database
    sample_data = load_guidewire_data()
    tables = []
    for table_name, rows in sample_data.items():
        first_row = rows[0] if rows else {}
        cols = [
            {
                "name": col_name,
                "type": get_sql_type(first_row.get(col_name)),
                "isNpi": classify_column(col_name) is not None
            }
            for col_name in first_row.keys()
        ]
        tables.append({
            "name": table_name,
            "columns": cols,
            "rowCount": len(rows)
        })

    return {
        "mode": "demo",
        "database": "guidewire_demo_db (Residential & Commercial)",
        "tables": tables
    }


def prepare_duckdb_sql(sql: str) -> str:
    s = sql
    # 1. Date / Timestamp comparisons with CURRENT_DATE or DATE literals
    s = re.sub(
        r'([a-zA-Z0-9_\.]+(?:date|time)[a-zA-Z0-9_]*)\s*([><!=]=?)\s*(CURRENT_DATE(?:\s*[-+]\s*INTERVAL\s*\'[^\']+\')?)',
        r'TRY_CAST(\1 AS TIMESTAMP) \2 \3',
        s,
        flags=re.IGNORECASE
    )
    s = re.sub(
        r'(CURRENT_DATE(?:\s*[-+]\s*INTERVAL\s*\'[^\']+\')?)\s*([><!=]=?)\s*([a-zA-Z0-9_\.]+(?:date|time)[a-zA-Z0-9_]*)',
        r'\1 \2 TRY_CAST(\3 AS TIMESTAMP)',
        s,
        flags=re.IGNORECASE
    )
    s = re.sub(
        r'([a-zA-Z0-9_\.]+(?:date|time)[a-zA-Z0-9_]*)\s*([><!=]=?)\s*(DATE\s*\'[^\']+\')',
        r'TRY_CAST(\1 AS DATE) \2 \3',
        s,
        flags=re.IGNORECASE
    )
    s = re.sub(
        r'(DATE\s*\'[^\']+\')\s*([><!=]=?)\s*([a-zA-Z0-9_\.]+(?:date|time)[a-zA-Z0-9_]*)',
        r'\1 \2 TRY_CAST(\3 AS DATE)',
        s,
        flags=re.IGNORECASE
    )
    # 2. Numeric / amount comparisons
    s = re.sub(
        r'([a-zA-Z0-9_\.]+(?:amount|premium|paid|due|balance|reserves)[a-zA-Z0-9_]*)\s*([><!=]=?)\s*(\d+(?:\.\d+)?)',
        r'TRY_CAST(\1 AS DOUBLE) \2 \3',
        s,
        flags=re.IGNORECASE
    )
    return s


def execute_query(raw_sql: str) -> Dict[str, Any]:
    """Safely execute an SQL query with read-only validation & Dynamic Data Masking."""
    start_time = time.time()

    # 1. Safety validation
    safety = validate_sql_safety(raw_sql)
    if not safety["isSafe"]:
        raise ValueError(safety["error"])

    final_sql = safety["sanitizedSql"]
    raw_rows = []

    if current_mode == 'postgres' and pg_config:
        import psycopg2
        from psycopg2.extras import RealDictCursor

        conn = psycopg2.connect(
            host=pg_config.get("host", "localhost"),
            port=int(pg_config.get("port", 5432)),
            dbname=pg_config.get("database", "postgres"),
            user=pg_config.get("user", "postgres"),
            password=pg_config.get("password", ""),
            connect_timeout=10
        )
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SET statement_timeout = 10000;")
                cur.execute(final_sql)
                raw_rows = cur.fetchall() or []
        finally:
            conn.close()
    else:
        # In-memory execution via DuckDB or SQLite
        if in_memory_con is None:
            if current_mode == 'imported':
                init_twia_billing_database()
            else:
                init_demo_database()

        try:
            if HAS_DUCKDB:
                duckdb_sql = prepare_duckdb_sql(final_sql)
                rel = in_memory_con.execute(duckdb_sql)
                cols = [desc[0] for desc in rel.description] if rel.description else []
                fetched = rel.fetchall()
                raw_rows = [dict(zip(cols, row)) for row in fetched]
            else:
                cur = in_memory_con.execute(final_sql)
                raw_rows = [dict(row) for row in cur.fetchall()]
        except Exception as e:
            err_msg = str(e).lower()
            if "table" in err_msg and ("does not exist" in err_msg or "not found" in err_msg):
                raw_rows = []
            else:
                raise RuntimeError(f"SQL Execution Error: {e}")

    execution_time_ms = round((time.time() - start_time) * 1000)

    # 2. Dynamic Data Masking
    masked_rows, masked_count, masked_fields = apply_data_masking(raw_rows)

    return {
        "rows": masked_rows,
        "rowCount": len(masked_rows),
        "executionTimeMs": execution_time_ms,
        "maskedCount": masked_count,
        "maskedFields": masked_fields,
        "mode": current_mode,
        "executedSql": final_sql
    }
