"""
Synthetic Seed Data Generator for Guidewire Insurance Suite & TWIA BillingCenter
"""

import os
import re
import json
from typing import Any, Dict, List, Set

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

EMPTY_TABLES_PATH = os.path.join(CURRENT_DIR, "emptyTables.json")
if not os.path.exists(EMPTY_TABLES_PATH):
    EMPTY_TABLES_PATH = os.path.join(PROJECT_ROOT, "server", "src", "emptyTables.json")

def get_empty_tables_set() -> Set[str]:
    if os.path.exists(EMPTY_TABLES_PATH):
        try:
            with open(EMPTY_TABLES_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                return {t.lower() for t in data}
        except Exception:
            pass
    return set()


def load_guidewire_data() -> Dict[str, List[Dict[str, Any]]]:
    """Loads Guidewire Demo dataset (Residential & Commercial across PC, BC, CC)."""
    p = os.path.join(CURRENT_DIR, "guidewire_seed.json")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_twia_billing_data() -> Dict[str, List[Dict[str, Any]]]:
    """Loads TWIA BillingCenter curated dataset merged with authentic bctl typelist tables."""
    p = os.path.join(CURRENT_DIR, "twia_seed.json")
    curated: Dict[str, List[Dict[str, Any]]] = {}
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            curated = json.load(f)

    # Excel 31-char sheet name truncation / _ext / _sp aliases in importedSchema.json
    schema_bctl_aliases = {
        "bctl_acipaymentmethod": "bctl_acipaymentmethod_sp",
        "bctl_activityownershiptype": "bctl_activityownershiptype_ext",
        "bctl_additionalinsuredtype": "bctl_additionalinsuredtype_ext",
        "bctl_additionalinteresttype": "bctl_additionalinteresttype_ext",
        "bctl_autodraftdisablecode": "bctl_autodraftdisablecode_ext",
        "bctl_bankaccountcategory": "bctl_bankaccountcategory_ext",
        "bctl_couriercode": "bctl_couriercode_ext",
        "bctl_crossappactivitydest": "bctl_crossappactivitydest_sp",
        "bctl_datamigrationstatus": "bctl_datamigrationstatus_ext",
        "bctl_electronicpaymentaccount_": "bctl_electronicpaymentaccount_ext",
        "bctl_messagedestinationremotest": "bctl_messagedestinationremotestatus",
        "bctl_paymentsourcesystem": "bctl_paymentsourcesystem_ext",
        "bctl_relationshiptype": "bctl_relationshiptype_ext",
        "bctl_s3admindataimporttimetype": "bctl_s3admindataimporttimetype_sp",
    }

    # Ingest / load genuine Guidewire typelist tables
    try:
        from bctl_ingest import load_bctl_data
        bctl_data = load_bctl_data()
        for tbl_name, rows in bctl_data.items():
            curated[tbl_name] = rows
            if tbl_name in schema_bctl_aliases:
                curated[schema_bctl_aliases[tbl_name]] = rows
    except Exception as e:
        print(f"[Seed] Warning: Failed to load bctl typelists: {e}")

    return curated


_BCTL_CATALOG_CACHE: Dict[str, Any] = {}


def _get_bctl_catalog_cache() -> Dict[str, Any]:
    global _BCTL_CATALOG_CACHE
    if not _BCTL_CATALOG_CACHE:
        try:
            from bctl_ingest import load_bctl_catalog
            _BCTL_CATALOG_CACHE = load_bctl_catalog()
        except Exception:
            _BCTL_CATALOG_CACHE = {}
    return _BCTL_CATALOG_CACHE


def _resolve_bctl_items_for_column(t_name: str, c_name: str) -> List[Dict[str, Any]]:
    """Finds the matching ingested bctl_ typelist items for a given table and column."""
    cat = _get_bctl_catalog_cache()
    if not cat:
        return []

    entity = re.sub(r'^(?:bc_|bcst_|bcx_|bctl_)', '', t_name)
    col_clean = re.sub(r'_(?:ext|sp|cur|hoe)$', '', c_name)

    explicit_map = {
        'currency': 'bctl_currency',
        'primarycoveragecurrency': 'bctl_currency',
        'uwcompany': 'bctl_uwcompany',
        'uwcompany_ext': 'bctl_uwcompany',
        'paymentmethod': 'bctl_paymentmethod',
        'acipaymentmethod': 'bctl_acipaymentmethod',
        'sourcesystem': 'bctl_paymentsourcesystem',
        'periodicity': 'bctl_periodicity',
        'servicetier': 'bctl_customerservicetier',
        'segment': 'bctl_accountsegment',
        'accounttype': 'bctl_accounttype',
        'delinquencystatus': 'bctl_delinquencystatus',
        'billinglevel': 'bctl_billinglevel',
        'cancelstatus': 'bctl_policycancelstatus',
        'billingmethod': 'bctl_policyperiodbillingmethod',
        'bankaccounttype': 'bctl_bankaccounttype',
        'bankaccounttype_ext': 'bctl_bankaccounttype',
        'invoicedeliverytype': 'bctl_invoicedeliverymethod',
        'policytype_ext': 'bctl_hopolicytype_hoe',
        'closurestatus': 'bctl_policyclosurestatus',
        'voidreason': 'bctl_voidreason',
        'reversalreason': 'bctl_paymentreversalreason',
        'couriercodetype_ext': 'bctl_couriercode',
        'lineitemtype': 'bctl_lockboxlineitemtype_ext',
        'errorcode': 'bctl_lockboxlineitemerror_ext',
        'eventtype': 'bctl_historyeventtype',
    }
    if c_name in explicit_map and explicit_map[c_name] in cat:
        return cat[explicit_map[c_name]].get('items', [])
    if c_name.endswith('_cur') and 'bctl_currency' in cat:
        return cat['bctl_currency'].get('items', [])

    candidates = []
    if c_name == 'subtype':
        candidates.extend([f"bctl_{entity}", f"bctl_{entity.rstrip('s')}"])
    elif c_name == 'status':
        candidates.extend([f"bctl_{entity}status", f"bctl_{entity}status_ext", f"bctl_{entity}status_sp", "bctl_activestatus"])
    elif c_name == 'reason':
        candidates.extend([f"bctl_{entity}reason", f"bctl_{entity}reason_ext"])
    else:
        candidates.extend([
            f"bctl_{entity}{c_name}",
            f"bctl_{entity}{col_clean}",
            f"bctl_{c_name}",
            f"bctl_{col_clean}",
            f"bctl_{col_clean}type",
        ])

    for cand in candidates:
        if cand in cat and cat[cand].get('items'):
            return cat[cand]['items']
    return []


def generate_row_for_table(table: Dict[str, Any], row_index: int) -> Dict[str, Any]:
    row: Dict[str, Any] = {}
    t_name = table["name"].lower()

    for col in table.get("columns", []):
        c_name = col["name"].lower()
        c_type = (col.get("type") or "text").lower()

        # Primary & Foreign Keys
        if c_name == 'id':
            row[col["name"]] = row_index + 1
            continue
        if c_name == 'publicid':
            clean_prefix = t_name.replace('bc_', '').replace('bcst_', '').replace('bctl_', '').replace('bcx_', '')
            row[col["name"]] = f"{clean_prefix}:{row_index + 1001}"
            continue
        if c_name.endswith('id') and ('int' in c_type):
            row[col["name"]] = (row_index % 3) + 1
            continue

        # Booleans
        if 'bool' in c_type:
            row[col["name"]] = (row_index % 2 == 0)
            continue

        # Numeric / Floats
        if any(k in c_type for k in ('numeric', 'decimal', 'double', 'real', 'float')):
            if any(k in c_name for k in ('amount', 'paid', 'due', 'balance', 'premium')):
                row[col["name"]] = round((row_index + 1) * 1250.50, 2)
            elif any(k in c_name for k in ('pct', 'rate', 'percent')):
                row[col["name"]] = round(12.50 + row_index * 2.5, 2)
            else:
                row[col["name"]] = round((row_index + 1) * 100.00, 2)
            continue

        # Check if this column maps to an ingested bctl_ typelist
        bctl_items = _resolve_bctl_items_for_column(t_name, c_name)
        if bctl_items:
            chosen = bctl_items[row_index % len(bctl_items)]
            if 'int' in c_type:
                row[col["name"]] = chosen.get("id", row_index + 1)
            else:
                row[col["name"]] = chosen.get("name") or chosen.get("typecode")
            continue

        # Integers
        if 'int' in c_type:
            if 'currency' in c_name or c_name.endswith('_cur'):
                row[col["name"]] = 10001
            elif 'status' in c_name or 'method' in c_name:
                row[col["name"]] = row_index + 1
            elif 'year' in c_name:
                row[col["name"]] = 2026
            elif 'day' in c_name or 'dom' in c_name:
                row[col["name"]] = (row_index * 5) + 1
            else:
                row[col["name"]] = row_index + 1
            continue

        # Timestamps & Dates
        if 'time' in c_type or 'date' in c_type:
            day = str(10 + row_index * 5).zfill(2)
            if 'expir' in c_name or 'end' in c_name:
                row[col["name"]] = f"2027-04-{day} 10:00:00"
            else:
                row[col["name"]] = f"2026-09-{day} 09:30:00"
            continue

        # Text strings
        if 'policynumber' in c_name or 'policy_number' in c_name:
            row[col["name"]] = f"TWIA-POL-{row_index + 1001}"
        elif 'accountnumber' in c_name or 'account_number' in c_name:
            row[col["name"]] = f"BC-TWIA-80010{row_index + 1}"
        elif 'invoicenumber' in c_name or 'invoice_number' in c_name:
            row[col["name"]] = f"INV-TWIA-2026-00{row_index + 1}"
        elif 'accountname' in c_name or 'account_name' in c_name:
            names = ['Galveston Coastal Resort LLC', 'Corpus Christi Bay Marina', 'Vance Beachfront Properties']
            row[col["name"]] = names[row_index % len(names)]
        elif 'firstname' in c_name or 'first_name' in c_name:
            first_names = ['Marcus', 'Sarah', 'David']
            row[col["name"]] = first_names[row_index % len(first_names)]
        elif 'lastname' in c_name or 'last_name' in c_name:
            last_names = ['Vance', 'Jennings', 'Thornton']
            row[col["name"]] = last_names[row_index % len(last_names)]
        elif 'email' in c_name:
            row[col["name"]] = f"contact{row_index + 1}@twia-insurance.example.com"
        elif 'phone' in c_name:
            row[col["name"]] = f"(512) 555-010{row_index + 1}"
        elif any(k in c_name for k in ('ssn', 'fein', 'taxid')):
            tax_ids = ['74-3298142', '74-8819203', '458-22-9182']
            row[col["name"]] = tax_ids[row_index % len(tax_ids)]
        elif 'status' in c_name:
            if 'disbursement' in t_name:
                disb_statuses = ['Approved', 'Awaiting Approval', 'Sent']
                row[col["name"]] = disb_statuses[row_index % len(disb_statuses)]
            else:
                statuses = ['In-Force', 'Open', 'Complete']
                row[col["name"]] = statuses[row_index % len(statuses)]
        elif c_name == 'name':
            if 'disbursement' in t_name:
                disb_statuses = ['Approved', 'Awaiting Approval', 'Sent']
                row[col["name"]] = disb_statuses[row_index % len(disb_statuses)]
            else:
                row[col["name"]] = f"{col['name']}_val_{row_index + 1}"
        elif 'type' in c_name:
            if 'disbursement' in t_name:
                disb_types = ['Approved', 'AwaitingApproval', 'Sent']
                row[col["name"]] = disb_types[row_index % len(disb_types)]
            else:
                types = ['Homeowners', 'Dwelling/Fire', 'Condominium']
                row[col["name"]] = types[row_index % len(types)]
        elif 'city' in c_name:
            cities = ['Galveston', 'Corpus Christi', 'Port Arthur']
            row[col["name"]] = cities[row_index % len(cities)]
        elif 'state' in c_name:
            row[col["name"]] = 'TX'
        elif 'postal' in c_name or 'zip' in c_name:
            row[col["name"]] = '77550'
        elif 'refnumber' in c_name or 'reference' in c_name:
            row[col["name"]] = f"REF-TX-882{row_index + 1}"
        elif 'controlcode' in c_name:
            row[col["name"]] = f"CTRL-BOA-80{row_index + 1}"
        elif 'sequencenumber' in c_name:
            row[col["name"]] = f"SEQ-00{row_index + 1}"
        elif 'coupon' in c_name:
            row[col["name"]] = 'Scanline Remittance' if row_index == 1 else 'Standard Coupon'
        elif 'description' in c_name or 'desc' in c_name:
            row[col["name"]] = f"Guidewire BillingCenter record {row_index + 1} for {t_name}"
        else:
            row[col["name"]] = f"{col['name']}_val_{row_index + 1}"

    return row


def generate_all_tables_synthetic_data(schema: Dict[str, Any], curated_data: Dict[str, List[Dict[str, Any]]] = None) -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = dict(curated_data or {})
    empty_tables = get_empty_tables_set()
    tables = schema.get("tables", []) if schema else []

    for table in tables:
        t_name = table["name"].lower()
        # Never generate synthetic fake rows for any bctl_ typelist table; strictly preserve ingested Excel data
        if t_name.startswith('bctl_'):
            if table["name"] not in result:
                result[table["name"]] = result.get(t_name, [])
            continue

        if table["name"] in result and result[table["name"]]:
            result[table["name"]] = [
                {**generate_row_for_table(table, idx), **curated_row}
                for idx, curated_row in enumerate(result[table["name"]])
            ]
            continue

        if t_name in empty_tables:
            result[table["name"]] = []
            continue

        result[table["name"]] = [generate_row_for_table(table, i) for i in range(3)]

    return result
