"""
Anti-Hallucination & Catalog Verification Engine
Strictly enforces Anti-HalluconationRule - Querybuilder.md:
1. Grounded solely in verified database schema catalog.
2. Returns "Insufficient information to determine." when data is absent.
3. Labels assumptions as "Inference (low confidence)".
4. Pre-flight verification of all tables and columns against catalog.
"""

import os
import re
import json
from typing import Any, Dict, List, Optional, Set, Tuple

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

# Load empty tables set (559 empty tables in live dump)
def load_empty_tables() -> Set[str]:
    search_paths = [
        os.path.join(CURRENT_DIR, "emptyTables.json"),
        os.path.join(PROJECT_ROOT, "server", "src", "emptyTables.json"),
        os.path.join(PROJECT_ROOT, "emptyTables.json"),
    ]
    for path in search_paths:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    table_list = json.load(f)
                    return {t.lower() for t in table_list}
            except Exception:
                pass
    return set()

EMPTY_TABLES_SET = load_empty_tables()

# Load Typelist Catalog (bctl_*) from bctl_catalog.json
def load_bctl_catalog() -> Dict[str, Any]:
    search_paths = [
        os.path.join(CURRENT_DIR, "bctl_catalog.json"),
        os.path.join(PROJECT_ROOT, "backend", "bctl_catalog.json"),
    ]
    for p in search_paths:
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
    return {}

BCTL_CATALOG = load_bctl_catalog()


def get_relevant_typelist_grounding(active_tables: List[Dict[str, Any]], prompt: str = "") -> str:
    """Generates ground-truth enum & typecode mappings for any bctl_ tables in context."""
    if not BCTL_CATALOG:
        return ""

    p_lower = (prompt or "").lower()
    prompt_words = set(re.split(r'[^a-z0-9_]+', p_lower))

    target_tables = set()
    for t in active_tables:
        t_name = t.get('name', '').lower()
        if t_name.startswith('bctl_') and t_name in BCTL_CATALOG:
            target_tables.add(t_name)

    # Detect if any catalog table codes or names are mentioned in the user prompt
    for tbl_name, info in BCTL_CATALOG.items():
        if len(target_tables) >= 5:
            break
        typecodes = {str(c).lower() for c in info.get('typecodes', [])}
        names = {str(n).lower() for n in info.get('names', [])}
        if prompt_words.intersection(typecodes) or any(n in p_lower for n in names if len(n) > 3):
            target_tables.add(tbl_name)

    if not target_tables:
        return ""

    lines = ["Typelist Reference (bctl_*):"]
    for tbl in sorted(target_tables):
        info = BCTL_CATALOG[tbl]
        items = info.get('items', [])
        sample_items = items[:8]
        items_summary = ", ".join([f"'{it['typecode']}' ({it['name']})" for it in sample_items])
        lines.append(f"- {tbl}: Valid typecodes: [{items_summary}]")

    return "\n".join(lines)

# Load Golden Training Queries & Domain Rules from training_queries.json
def load_training_queries() -> List[Dict[str, Any]]:
    search_paths = [
        os.path.join(PROJECT_ROOT, "training_queries.json"),
        os.path.join(CURRENT_DIR, "training_queries.json"),
        os.path.join(PROJECT_ROOT, "server", "src", "training_queries.json"),
    ]
    for path in search_paths:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
    return []

# Unsupported concepts that users might ask for which are outside Guidewire core schema
UNSUPPORTED_CONCEPTS = [
    (re.compile(r'\bcredit\s*scores?\b', re.IGNORECASE), 'credit_score'),
    (re.compile(r'\bsocial\s*media\b', re.IGNORECASE), 'social_media_profiles'),
    (re.compile(r'\bstock\s*price\b', re.IGNORECASE), 'stock_ticker'),
    (re.compile(r'\bblood\s*type\b', re.IGNORECASE), 'blood_type'),
    (re.compile(r'\bvehicle\s*(vin|model|make)\b', re.IGNORECASE), 'vehicle_telematics_vin'),
    (re.compile(r'\bcustomer\s*churn\s*risk\b', re.IGNORECASE), 'predictive_churn_score')
]


def check_information_sufficiency(prompt: str, schema: Dict[str, Any] = None) -> Tuple[bool, Optional[str]]:
    """
    Step 1 & 2: Checks if user query can be answered by the available schema.
    Returns: (is_sufficient, message)
    """
    if not prompt or not isinstance(prompt, str) or not prompt.strip():
        return False, "Insufficient information to determine: Empty prompt provided."

    for pattern, attribute in UNSUPPORTED_CONCEPTS:
        if pattern.search(prompt):
            return False, (
                f"Insufficient information to determine: Requested attribute '{attribute}' "
                f"does not exist in the verified Guidewire schema catalog (PolicyCenter, BillingCenter, ClaimCenter)."
            )

    return True, None


def verify_sql_against_catalog(sql: str, schema: Dict[str, Any]) -> Tuple[bool, Optional[str], List[str]]:
    """
    Step 4: Pre-flight catalog verification.
    Verifies that all tables referenced in the generated SQL actually exist in the schema.
    Returns: (is_valid, error_msg, verified_tables)
    """
    if not schema or 'tables' not in schema:
        return True, None, []

    valid_tables: Set[str] = {t['name'].lower() for t in schema.get('tables', [])}

    # Core table aliases and extension support
    aliases = [
        'bc_payment', 'bc_basemoneyreceived', 'bc_account', 'bc_invoice', 'bc_policyperiod',
        'bc_history', 'bctl_historyeventtype', 'bctl_historytype', 'pc_history', 'cc_history',
        'bc_lockboxlineitem_ext', 'bcx_lockboxlineitem_ext', 'bcst_lockboxlineitem_ext'
    ]
    for a in aliases:
        valid_tables.add(a.lower())

    clean_sql = sql.lower()

    # Extract CTE aliases: "WITH cte_name AS (...)" or ", cte_name AS (...)"
    cte_matches = re.findall(r'\b(?:with|,)\s+([a-zA-Z0-9_]+)\s+as\b', clean_sql)
    for cte in cte_matches:
        valid_tables.add(cte.lower())

    # Strip SQL functions that use the FROM keyword internally (e.g. EXTRACT(DOW FROM CAST(x AS DATE)), TRIM(... FROM ...), SUBSTRING(... FROM ...))
    sql_for_table_scan = re.sub(r'\b(?:extract|trim|substring|overlay)\s*\((?:[^()]|\([^()]*\))*\)', '', clean_sql, flags=re.IGNORECASE)

    # Find table names after FROM or JOIN, handling optional schema prefix (e.g. public.bc_account)
    table_matches = re.findall(r'\b(?:from|join)\s+(?:([a-zA-Z0-9_]+)\.)?([a-zA-Z0-9_]+)', sql_for_table_scan)
    
    sql_reserved_non_tables = {
        'select', 'lateral', 'unnest', 'values', 'table', 'tables', 'columns', 'cast',
        'current_date', 'current_timestamp', 'current_time', 'localtime', 'localtimestamp', 'now'
    }
    referenced_tables: Set[str] = set()
    for _, tbl in table_matches:
        tbl_clean = tbl.lower()
        if tbl_clean not in sql_reserved_non_tables:
            referenced_tables.add(tbl_clean)

    verified_tables = []
    for tbl in referenced_tables:
        if tbl not in valid_tables:
            return (
                False,
                f"Anti-Hallucination Violation: Table '{tbl}' does not exist in the verified Guidewire schema.",
                []
            )
        verified_tables.append(tbl)

    return True, None, verified_tables


def is_bc_table(name: str) -> bool:
    n = (name or '').lower()
    return n.startswith(('bc_', 'bcst_', 'bctl_', 'bcx_', 'bc'))


def is_pc_table(name: str) -> bool:
    n = (name or '').lower()
    return n.startswith(('pc_', 'pcst_', 'pctl_', 'pcx_', 'pc'))


def is_cc_table(name: str) -> bool:
    n = (name or '').lower()
    return n.startswith(('cc_', 'ccst_', 'cctl_', 'ccx_', 'cc'))


def select_relevant_tables(tables: List[Dict[str, Any]], prompt: str = '', suite: Optional[str] = None) -> List[Dict[str, Any]]:
    """Prunes full catalog down to top relevant tables based on query semantics and suite."""
    if not tables:
        return []

    p_lower = (prompt or '').lower()
    suite_lower = (suite or '').lower()
    prompt_words = [w for w in re.split(r'[^a-z0-9_]+', p_lower) if len(w) > 2]

    scored = []
    for t in tables:
        score = 0
        t_name = t['name'].lower()

        # Suite boosts & cross-suite penalties
        if suite_lower == 'bc' and is_bc_table(t_name): score += 40
        if suite_lower == 'pc' and is_pc_table(t_name): score += 40
        if suite_lower == 'cc' and is_cc_table(t_name): score += 40

        if suite_lower == 'bc' and (is_pc_table(t_name) or is_cc_table(t_name)): score -= 30
        if suite_lower == 'pc' and (is_bc_table(t_name) or is_cc_table(t_name)): score -= 30
        if suite_lower == 'cc' and (is_bc_table(t_name) or is_pc_table(t_name)): score -= 30

        # Penalize test tables
        is_test = t_name.endswith('test') or '_test_' in t_name or t_name.startswith('test_')
        user_wants_test = bool(re.search(r'\b(?:test|tests|testing)\b', p_lower))
        if is_test and not user_wants_test:
            score -= 100

        # Empty tables penalty
        if t_name in EMPTY_TABLES_SET or t.get('isEmpty') is True or (t.get('rowCount') == 0 and not t_name.endswith('_ext')):
            score -= 500

        # Direct table hit
        if any(w == t_name or w in t_name for w in prompt_words):
            score += 15

        # Stripped concept match (e.g. "bc_history" -> "history")
        concept_name = re.sub(r'^(?:bc|pc|cc)(?:st|tl|x)?_', '', t_name)
        if concept_name in prompt_words:
            score += 35

        # Insurance domain keywords
        if any(w in prompt_words for w in ('policy', 'policies', 'expired')) and 'policy' in t_name: score += 12
        if any(w in prompt_words for w in ('invoice', 'invoices', 'billed', 'due')) and 'invoice' in t_name: score += 12
        if any(w in prompt_words for w in ('account', 'accounts')) and 'account' in t_name: score += 12
        if any(w in prompt_words for w in ('payment', 'paid')) and ('payment' in t_name or 'money' in t_name): score += 12

        # History & Audit
        if any(k in p_lower for k in ('history', 'audit', 'event')):
            if t_name in ('bc_history', 'pc_history', 'cc_history'): score += 60
            elif t_name in ('bctl_historyeventtype', 'bctl_historytype', 'bctl_history'): score += 25

        # Core anchor tables
        if t_name in (
            'bc_account', 'bc_invoice', 'bc_payment', 'bc_policyperiod', 'bc_basemoneyreceived',
            'bc_accountpaymentplan', 'bc_producer', 'bc_history', 'pc_policy', 'pc_policyperiod',
            'pc_history', 'cc_claim', 'cc_history'
        ):
            score += 10

        # Custom extensions (_ext)
        if t_name.endswith('_ext') or t_name.startswith(('bcx_', 'pcx_', 'ccx_')):
            score += 8

        # Lockbox & Remittances
        if any(k in p_lower for k in ('lockbox', 'remittance', 'batch payment', 'guest pay', 'token', 'funding')):
            if t_name in ('bcx_lockboxlineitem_ext', 'bc_lockboxlineitem_ext'): score += 80
            if t_name == 'bc_paymentinstrument': score += 75
            if t_name == 'bctl_paymentsource_ext': score += 75
            if t_name in ('bctl_paymentmethod', 'bctl_acipaymentmethod_sp'): score += 70

        # Autopay & Invoicestream
        if any(k in p_lower for k in ('autopay', 'auto pay', 'auto-pay', 'draft', 'autodraft', 'invoicestream')):
            if t_name == 'bc_invoicestream': score += 75
            if t_name in ('bc_plan', 'bc_accountpaymentplan'): score += 55
            if t_name in ('bc_policyperiod', 'bc_policy'): score += 45
            if t_name == 'bc_account': score += 35

        # Delinquency & Notice of Cancellation (NOC)
        if any(k in p_lower for k in ('noc', 'grace period', 'cancellation', 'delinquen')):
            if t_name == 'bc_invoice': score += 70
            if t_name == 'bc_account': score += 50
            if t_name == 'bc_policyperiod': score += 30

        # Underwriting company (TWIA & TFPA)
        if any(k in p_lower for k in ('twia', 'tfpa', 'uw', 'underwriting company', 'fair plan', 'windstorm')):
            if t_name == 'bctl_uwcompany': score += 75
            if t_name == 'bc_policyperiod': score += 50

        # Typelist (bctl_*) keyword and typecode matches
        if t_name in BCTL_CATALOG:
            cat_entry = BCTL_CATALOG[t_name]
            typecodes_lower = {str(c).lower() for c in cat_entry.get('typecodes', [])}
            names_lower = {str(n).lower() for n in cat_entry.get('names', [])}
            if set(prompt_words).intersection(typecodes_lower) or any(n in p_lower for n in names_lower if len(n) > 3):
                score += 55

        # Column name matches
        cols = t.get('columns', [])
        for col in cols:
            col_name = col.get('name', '').lower()
            if col_name in prompt_words:
                score += 3

        scored.append((t, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    non_penalized = [item[0] for item in scored if item[1] >= 0]
    positive_scored = [item[0] for item in scored if item[1] > 0]

    if positive_scored:
        return positive_scored[:10]
    return non_penalized[:6]


def build_anti_hallucination_system_prompt(schema: Dict[str, Any], prompt: str = '', suite: Optional[str] = None) -> str:
    """Builds strict Anti-Hallucination system prompt."""
    tables = schema.get('tables', [])
    active_tables = select_relevant_tables(tables, prompt, suite)
    suite_names = {'bc': 'BillingCenter (bc_*)', 'pc': 'PolicyCenter (pc_*)', 'cc': 'ClaimCenter (cc_*)'}
    suite_header = f"TARGET APPLICATION: Guidewire {suite_names[suite]}.\nSTRICT CONSTRAINT: ONLY use tables from {suite_names[suite]}.\n\n" if suite in suite_names else ""

    schema_lines = []
    for t in active_tables:
        cols = t.get('columns', [])
        relevant_cols = [
            c for c in cols
            if c.get('isNpi') or any(k in c.get('name', '').lower() for k in ('id', 'name', 'number', 'status', 'type', 'date', 'amount', 'premium', 'due', 'currency'))
        ]
        cols_to_use = relevant_cols[:25] if len(relevant_cols) >= 4 else cols[:25]
        cols_str = ', '.join([f"{c['name']}{' [NPI]' if c.get('isNpi') else ''}" for c in cols_to_use])
        schema_lines.append(f"TABLE {t['name']}({cols_str})")

    schema_desc = '\n'.join(schema_lines)

    typelist_grounding = get_relevant_typelist_grounding(active_tables, prompt)
    if typelist_grounding:
        schema_desc += f"\n\nTYPELIST ENUM VALUES:\n{typelist_grounding}"

    return f"""ROLE: Expert Guidewire Insurance Text-to-SQL Generator.
{suite_header}CATALOG:
{schema_desc}

STRICT RULES:
1. Use ONLY the tables and columns in the CATALOG above.
2. Map natural phrasing and minor typos to catalog tables (e.g. 'accounts' -> bc_account; 'invoices' -> bc_invoice; 'payments' -> bc_payment).
3. If the user asks for concepts completely outside the database (e.g. credit score, stock price, social media), return JSON: {{"sql": null, "insufficientInfo": "Insufficient information to determine: Requested attribute does not exist in Guidewire schema catalog.", "explanation": "Attribute not in schema", "confidence": "low"}}
4. Only output PostgreSQL SELECT queries. Never DROP/UPDATE/DELETE.
5. Return ONLY valid JSON:
{{
  "sql": "SELECT ...",
  "explanation": "Brief explanation",
  "confidence": "high",
  "insufficientInfo": null,
  "suggestedChartType": "bar"|"table"|"pie"|"line"
}}"""


def build_defog_sqlcoder_prompt(schema: Dict[str, Any], prompt: str = '', suite: Optional[str] = None) -> str:
    """Builds native Defog SQLcoder prompt including DDL definitions, domain rules, and few-shot examples."""
    tables = schema.get('tables', [])
    active_tables = select_relevant_tables(tables, prompt, suite)[:5]
    suite_names = {'bc': 'BillingCenter', 'pc': 'PolicyCenter', 'cc': 'ClaimCenter'}
    suite_text = f"Guidewire {suite_names[suite]}" if suite in suite_names else 'Guidewire Insurance Suite'

    ddl_blocks = []
    for t in active_tables:
        cols = t.get('columns', [])
        relevant_cols = [
            c for c in cols
            if c.get('isNpi') or any(k in c.get('name', '').lower() for k in ('id', 'name', 'number', 'status', 'type', 'date', 'amount', 'premium', 'due', 'plan', 'instrument', 'stream', 'code'))
        ]
        cols_to_use = relevant_cols[:15] if len(relevant_cols) >= 3 else cols[:15]
        col_defs = ',\n'.join([f"  {c['name']} {c.get('type', 'varchar')}" for c in cols_to_use])
        ddl_blocks.append(f"CREATE TABLE {t['name']} (\n{col_defs}\n);")

    schema_ddl = '\n\n'.join(ddl_blocks)

    # Load matching training queries / domain rules
    training_queries = load_training_queries()
    p_lower = prompt.lower()
    matched_rules = []
    matched_few_shot = []

    for tq in training_queries:
        variations = tq.get('variations', [])
        tq_prompt = tq.get('prompt', '').lower()
        tq_id = tq.get('id', '')

        is_match = (
            any(v.lower() in p_lower or p_lower in v.lower() for v in variations) or
            (tq_prompt and (tq_prompt in p_lower or p_lower in tq_prompt)) or
            ('autopay' in p_lower and 'autopay' in tq_id) or
            (('noc' in p_lower or 'grace period' in p_lower or 'delinquen' in p_lower) and 'delinquency' in tq_id) or
            ('disburse' in p_lower and 'disbursement' in tq_id) or
            ('lockbox' in p_lower and 'lockbox' in tq_id)
        )
        if is_match:
            if tq.get('domain_rules'):
                matched_rules.extend(tq['domain_rules'])
            if tq.get('sql'):
                matched_few_shot.append(f"-- Question: {tq.get('prompt')}\n{tq['sql']}")

    instructions = [
        "- Output ONLY valid PostgreSQL code.",
        "- Enclose the query in ```sql ... ```.",
        "- Use only tables listed in the schema below.",
        "- Underwriting Companies: TWIA policies match (pp.PolicyNumber LIKE 'TW%' OR LOWER(uw.typecode) = 'twia'). TFPA policies match (pp.PolicyNumber LIKE 'TF%' OR pp.PolicyNumber LIKE 'FP%' OR LOWER(uw.typecode) = 'tfpa'). Link via LEFT JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id."
    ] + [f"- {r}" for r in matched_rules]

    typelist_grounding = get_relevant_typelist_grounding(active_tables, prompt)
    if typelist_grounding:
        instructions.append(f"- {typelist_grounding}")

    instructions_block = '\n'.join(instructions)
    few_shot_block = f"\n\n### Examples\n{'\n\n'.join(matched_few_shot)}" if matched_few_shot else ""

    return f"""### Task
Generate a SQL query to answer the following question:
`{prompt}`

### Instructions
{instructions_block}{few_shot_block}

### Database Schema
The query will run on a PostgreSQL database for {suite_text}.
{schema_ddl}

### Answer
Given the database schema, here is the SQL query that answers `{prompt}`:
```sql
"""
