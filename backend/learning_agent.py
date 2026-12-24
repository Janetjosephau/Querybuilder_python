"""
Autonomous Learning Agent & Self-Healing Reflexion Engine
Guidewire Insurance AI Query Studio

Capabilities:
1. Semantic Memory Store: Indexes and retrieves learned queries with zero-latency (<10ms).
2. Autonomous Auto-Learning: Automatically records verified, successful queries and new prompt variations without manual user action.
3. Self-Healing Reflexion Loop: Autonomously detects SQL execution / binder errors, analyzes the schema catalog, and repairs SQL on-the-fly.
"""

import os
import re
import json
import time
import difflib
from typing import Any, Dict, List, Optional, Set, Tuple
from datetime import datetime, timezone

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

LEARNED_MEMORY_PATH = os.path.join(CURRENT_DIR, "learned_memory.json")
TRAINING_QUERIES_PATH = os.path.join(PROJECT_ROOT, "training_queries.json")
if not os.path.exists(TRAINING_QUERIES_PATH):
    TRAINING_QUERIES_PATH = os.path.join(CURRENT_DIR, "training_queries.json")

# Core English & SQL Stopwords
STOP_WORDS: Set[str] = {
    'a', 'an', 'the', 'give', 'me', 'show', 'list', 'find', 'get', 'fetch',
    'tell', 'display', 'what', 'which', 'who', 'has', 'have', 'having', 'with',
    'and', 'or', 'for', 'to', 'in', 'on', 'of', 'at', 'is', 'are', 'was', 'were',
    'been', 'be', 'please', 'all', 'some', 'any', 'from', 'where', 'records', 'rows',
    'that'
}

# Common Insurance Stem Mappings for Semantic Normalization
STEM_MAPPINGS = {
    'policies': 'policy',
    'policyperiod': 'policy',
    'policyperiods': 'policy',
    'disbursements': 'disbursement',
    'disburse': 'disbursement',
    'disbursing': 'disbursement',
    'invoices': 'invoice',
    'billing': 'invoice',
    'accounts': 'account',
    'payments': 'payment',
    'paying': 'payment',
    'claims': 'claim',
    'claimants': 'claim',
    'coverages': 'coverage',
    'producers': 'producer',
    'agents': 'producer',
    'expirations': 'expir',
    'expiring': 'expir',
    'expiry': 'expir',
    'expired': 'expir',
    'renewals': 'renew',
    'renewing': 'renew',
    'renews': 'renew',
    'autodraft': 'autopay',
    'draft': 'autopay',
    'auto-pay': 'autopay',
    'auto-draft': 'autopay',
    'lockbox': 'lockbox',
    'remittance': 'lockbox',
    'requests': 'request',
    'delinquencies': 'delinquen',
    'delinquent': 'delinquen',
    'delinquency': 'delinquen',
    'balances': 'balance',
    'status': 'status',
    'statuses': 'status',
    'loss': 'loss',
    'losses': 'loss',
    'address': 'address',
    'addresses': 'address',
    'planned': 'planned',
    'billed': 'billed',
    'paid': 'paid',
    'unpaid': 'unpaid',
    'writtenoff': 'writtenoff',
    'carriedforward': 'carriedforward',
    'paymentplan': 'paymentplan'
}

# Domain Vocabulary for Fuzzy Typo Normalization (1-2 letter typos like deliquent, disbursment, invocie, tomorow)
DOMAIN_VOCABULARY: List[str] = [
    'delinquent', 'delinquency', 'delinquencies',
    'disbursement', 'disbursements',
    'policy', 'policies',
    'invoice', 'invoices',
    'account', 'accounts',
    'payment', 'payments',
    'cancellation', 'canceled', 'cancelled',
    'autopay', 'autodraft',
    'tomorrow', 'yesterday',
    'expiration', 'expiring', 'expired', 'effective',
    'renewal', 'renewals', 'renewing',
    'residential', 'commercial',
    'lockbox', 'remittance',
    'history', 'activity', 'activities',
    'underwriting', 'commission', 'writeoff', 'collateral', 'coinsurance',
    'typelist', 'notice', 'document', 'windstorm', 'status', 'balance', 'balances',
    'approved', 'requested', 'draft', 'drafted', 'claim', 'claims', 'coverage', 'coverages',
    'producer', 'producers'
]

# Known valid words that should never be altered by fuzzy matching
KNOWN_VALID_WORDS: Set[str] = set(DOMAIN_VOCABULARY) | set(STEM_MAPPINGS.keys()) | STOP_WORDS | {
    'amount', 'amounts', 'number', 'numbers', 'period', 'periods', 'start', 'started',
    'starting', 'ending', 'between', 'recent', 'active', 'closed', 'pending', 'source',
    'system', 'company', 'stream', 'instrument', 'method', 'reason', 'reasons',
    'category', 'pattern', 'priority', 'record', 'records', 'table', 'tables',
    'column', 'columns', 'select', 'where', 'order', 'limit', 'total', 'count',
    'current', 'grace', 'draft', 'check', 'checks', 'agent', 'agents', 'unpaid',
    'billed', 'billing', 'open', 'fixed', 'hold', 'holds', 'charge', 'charges',
    'request', 'requests', 'expiry', 'expire', 'expires',
    'homeowner', 'homeowners', 'dwelling', 'condominium', 'condo', 'tenant',
    'january', 'february', 'march', 'april', 'august', 'september', 'october', 'november', 'december'
}


def fuzzy_correct_word(word: str) -> str:
    """Corrects 1-2 character domain spelling typos using sequence similarity."""
    w = word.lower()
    if len(w) < 5 or w in KNOWN_VALID_WORDS or '_' in w or any(ch.isdigit() for ch in w):
        return w
    matches = difflib.get_close_matches(w, DOMAIN_VOCABULARY, n=1, cutoff=0.84)
    if matches and matches[0][0] == w[0]:
        return matches[0]
    return w


def normalize_prompt_typos(text: str) -> str:
    """Normalizes spelling typos across a natural language prompt while preserving structure."""
    if not text:
        return ""
    return re.sub(r'\b([a-zA-Z]{5,})\b', lambda m: fuzzy_correct_word(m.group(1)), text)


def stem_token(t: str) -> str:
    """Stems English domain tokens to singular root form (with fuzzy typo recovery)."""
    t = fuzzy_correct_word(t)
    if t in STEM_MAPPINGS:
        return STEM_MAPPINGS[t]
    if t.endswith('ies') and len(t) > 4:
        return t[:-3] + 'y'
    if (t.endswith('ches') or t.endswith('shes') or t.endswith('sses')) and len(t) > 4:
        return t[:-2]
    if (t.endswith('xes') or t.endswith('zes')) and len(t) > 3:
        return t[:-2]
    if t.endswith('s') and not t.endswith('ss') and len(t) > 2:
        return t[:-1]
    if t.endswith('ing') and len(t) > 4:
        return t[:-3]
    if t.endswith('ed') and len(t) > 3:
        return t[:-2]
    return t


def normalize_tokens(text: str) -> List[str]:
    """Extracts normalized, stemmed domain tokens from natural language text."""
    raw_lower = (text or '').lower()
    # Strip limit clauses (e.g. "top 5", "limit 25", "limit to 25", "10 rows") so limit variations don't alter semantic tokens
    raw_lower = re.sub(r'\b(?:top|limit|first)\s*(?:to|by|of|as|=|:)?\s*\d+\b', ' ', raw_lower)
    raw_lower = re.sub(r'\b\d+\s*(?:records?|rows?|results?)\b', ' ', raw_lower)

    # Normalize multi-word domain phrases before tokenizing so they don't collide with statuses
    raw_lower = re.sub(r'\b(?:past\s+)?due\s+(?:amount|balance)s?\b', ' amountdue ', raw_lower)
    raw_lower = re.sub(r'\b(?:amount|balance)s?\s+due\b', ' amountdue ', raw_lower)
    raw_lower = re.sub(r'\bpayment\s+plans?\b', ' paymentplan ', raw_lower)
    raw_lower = re.sub(r'\b(\d+)\s*[-]?\s*pay\b', r' \1pay ', raw_lower)
    raw_lower = re.sub(r'\bfull\s*[-]?\s*pay\b', ' fullpay ', raw_lower)
    raw_lower = re.sub(r'\bwritten\s*off\b', ' writtenoff ', raw_lower)
    raw_lower = re.sub(r'\bcarried\s*forward\b', ' carriedforward ', raw_lower)
    raw_lower = re.sub(r'\b(?:move|transition|change)s?\s+to\s+billed\b', ' transition_to_billed ', raw_lower)
    raw_lower = re.sub(r'\b(?:move|transition|change)s?\s+to\s+due\b', ' transition_to_due ', raw_lower)

    # Preserve comparison operators and numbers as distinct semantic tokens
    op_tokens = []
    if (
        re.search(r'\b(?:no|zero|without)\s+amountdue\b', raw_lower)
        or re.search(r'\bamountdue\s+(?:is\s+)?(?:paid|zero|none|nil)\b', raw_lower)
        or (('= 0' in raw_lower or '=0' in raw_lower or 'equal to 0' in raw_lower) and '!=' not in raw_lower and 'not equal' not in raw_lower)
    ):
        op_tokens.append('op_zero')
    elif '!=' in raw_lower or '<>' in raw_lower or 'not equal' in raw_lower:
        op_tokens.append('op_neq')
    elif '>=' in raw_lower:
        op_tokens.append('op_gte')
    elif '<=' in raw_lower:
        op_tokens.append('op_lte')
    elif '>' in raw_lower or 'greater than' in raw_lower or 'more than' in raw_lower:
        op_tokens.append('op_gt')
    elif '<' in raw_lower or 'less than' in raw_lower:
        op_tokens.append('op_lt')

    clean = re.sub(r'[^a-zA-Z0-9\s_-]', ' ', raw_lower)
    tokens = clean.split()
    stemmed = list(op_tokens)
    for t in tokens:
        if t in STOP_WORDS or (len(t) <= 1 and not t.isdigit()):
            continue
        stemmed_token = stem_token(t)
        if stemmed_token not in stemmed:
            stemmed.append(stemmed_token)
    return sorted(stemmed)


def calculate_jaccard_similarity(tokens_a: List[str], tokens_b: List[str]) -> float:
    """Computes Jaccard semantic token similarity between two token sets."""
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    return intersection / union if union > 0 else 0.0


class LearningAgent:
    """Autonomous Knowledge & Reflexion Engine."""

    def __init__(self):
        self.learned_memory: List[Dict[str, Any]] = []
        self.load_learned_memory()

    def load_learned_memory(self) -> None:
        """Loads learned queries from persistent JSON file."""
        if os.path.exists(LEARNED_MEMORY_PATH):
            try:
                with open(LEARNED_MEMORY_PATH, "r", encoding="utf-8") as f:
                    self.learned_memory = json.load(f)
            except Exception as e:
                print(f"[LEARNING_AGENT] Error loading learned memory: {e}")
                self.learned_memory = []
        else:
            self.learned_memory = []

    def save_learned_memory(self) -> None:
        """Persists learned queries to disk."""
        try:
            with open(LEARNED_MEMORY_PATH, "w", encoding="utf-8") as f:
                json.dump(self.learned_memory, f, indent=2)
        except Exception as e:
            print(f"[LEARNING_AGENT] Error saving learned memory: {e}")

    def load_baseline_queries(self) -> List[Dict[str, Any]]:
        """Loads static curated training queries."""
        if os.path.exists(TRAINING_QUERIES_PATH):
            try:
                with open(TRAINING_QUERIES_PATH, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return []

    def find_learned_match(self, prompt: str, schema: Optional[Dict[str, Any]] = None, suite: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Searches deterministic compositional rules first (when schema is provided),
        then baseline training queries + dynamic learned memory for semantic matches.
        Returns verified query object if confidence is high, bypassing LLM CPU latency.
        """
        if schema is not None:
            try:
                import ollama_service
                det = ollama_service.get_deterministic_guidewire_query(prompt, schema, suite)
                if det:
                    return det
            except Exception as e:
                print(f"[LEARNING_AGENT] Deterministic check warning: {e}")

        self.load_learned_memory()
        p_raw = (prompt or "").strip()
        p_lower = p_raw.lower()
        prompt_tokens = normalize_tokens(p_lower)

        # Extract user-requested limit if any (e.g. "top 5", "limit 25", "limit to 25")
        custom_limit = None
        limit_match = (
            re.search(r'\b(?:top|limit|first)\s*(?:to|by|of|as|=|:)?\s*(\d+)\b', p_lower)
            or re.search(r'\b(\d+)\s*(?:records?|rows?|results?)\b', p_lower)
        )
        if limit_match:
            try:
                parsed = int(limit_match.group(1))
                if 0 < parsed <= 500:
                    custom_limit = parsed
            except ValueError:
                pass

        # Distinct qualifier & filter words that must not be mismatched across semantic candidates
        distinct_qualifiers = {
            'due', 'bill', 'billed', 'plan', 'planned', 'written', 'writtenoff', 'carri', 'carried', 'carriedforward',
            'paymentplan', '1pay', '2pay', '4pay', '10pay', '12pay', 'fullpay', 'quarterly', 'monthly', 'semiannual',
            'single', 'half', 'annual',
            'transition_to_billed', 'transition_to_due', 'weekend', 'saturday', 'sunday', 'holiday', 'day', 'days',
            'tomorrow', 'yesterday', 'today', 'next', 'week', 'month', 'within', 'overdue', 'past',
            'approv', 'approved', 'sent', 'request',
            'draft', 'fix', 'fixed', 'clos', 'closed', 'cancel', 'canceled',
            'greater', 'less', 'equal', 'least', 'most', 'null', 'not', 'no', 'zero', 'without', 'paid', 'unpaid', 'amountdue',
            'op_gt', 'op_lt', 'op_neq', 'op_gte', 'op_lte', 'op_zero'
        }
        prompt_quals = (set(prompt_tokens) & distinct_qualifiers) | {t for t in prompt_tokens if any(ch.isdigit() for ch in t)}
        norm_p = re.sub(r'\s+', ' ', p_lower)

        # 1. Search dynamically learned memory first (most recent / reinforced queries)
        for item in reversed(self.learned_memory):
            variations = [v.lower() for v in item.get('variations', [])]
            canonical = item.get('canonical_prompt', '').lower()

            # Exact normalized match only (do NOT use substring match `v in p_lower`, which falsely matches when user adds filters)
            if any(norm_p == re.sub(r'\s+', ' ', v) for v in variations) or norm_p == re.sub(r'\s+', ' ', canonical):
                item['execution_count'] = item.get('execution_count', 0) + 1
                self.save_learned_memory()
                return self._format_result(item, custom_limit, "Autonomous Semantic Memory")

            # Token overlap match
            for v in [canonical] + variations:
                v_tokens = normalize_tokens(v)
                v_quals = (set(v_tokens) & distinct_qualifiers) | {t for t in v_tokens if any(ch.isdigit() for ch in t)}
                if prompt_quals != v_quals:
                    continue
                sim = calculate_jaccard_similarity(prompt_tokens, v_tokens)
                if sim >= 0.75:
                    # Reinforce variation
                    if p_raw not in item.setdefault('variations', []):
                        item['variations'].append(p_raw)
                    item['execution_count'] = item.get('execution_count', 0) + 1
                    self.save_learned_memory()
                    return self._format_result(item, custom_limit, "Autonomous Semantic Memory")

        # 2. Search curated baseline queries
        baseline = self.load_baseline_queries()
        for tq in baseline:
            variations = [v.lower() for v in tq.get('variations', [])]
            tq_prompt = tq.get('prompt', '').lower()

            is_direct_hit = (
                any(norm_p == re.sub(r'\s+', ' ', v) for v in variations) or
                norm_p == re.sub(r'\s+', ' ', tq_prompt)
            )

            if is_direct_hit:
                return self._format_result(tq, custom_limit, "Verified Domain Catalog")

            # Intent semantic matching
            for v in [tq_prompt] + variations:
                v_tokens = normalize_tokens(v)
                v_quals = (set(v_tokens) & distinct_qualifiers) | {t for t in v_tokens if any(ch.isdigit() for ch in t)}
                if prompt_quals != v_quals:
                    continue
                sim = calculate_jaccard_similarity(prompt_tokens, v_tokens)
                if sim >= 0.75:
                    return self._format_result(tq, custom_limit, "Verified Domain Catalog")

        return None

    def _format_result(self, record: Dict[str, Any], custom_limit: Optional[int], source_label: str) -> Dict[str, Any]:
        """Applies custom limits and formats final query response."""
        sql = record.get("sql", "").strip()

        if custom_limit is not None and re.search(r'\bLIMIT\s+\d+', sql, re.IGNORECASE):
            sql = re.sub(r'\bLIMIT\s+\d+', f'LIMIT {custom_limit}', sql, flags=re.IGNORECASE)

        return {
            "sql": sql,
            "explanation": record.get("explanation", f"Verified query resolved from {source_label}."),
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": record.get("suggestedChartType", "table"),
            "learnedSource": source_label
        }

    def auto_learn_query(self, prompt: str, sql: str, explanation: str = "", suite: Optional[str] = None, auto_healed: bool = False) -> bool:
        """
        Autonomously ingests a verified, successful prompt-SQL pair into memory.
        No user interaction required.
        """
        if not prompt or not sql:
            return False

        self.load_learned_memory()
        p_clean = prompt.strip()
        p_lower = p_clean.lower()
        norm_sql = re.sub(r'\s+', ' ', sql.strip().rstrip(';')).lower()

        # Check if already in learned memory
        for item in self.learned_memory:
            existing_sql = re.sub(r'\s+', ' ', item.get('sql', '').strip().rstrip(';')).lower()
            if existing_sql == norm_sql:
                # Same query logic, record prompt as new variation
                variations = item.setdefault('variations', [])
                if not any(v.lower() == p_lower for v in variations) and item.get('canonical_prompt', '').lower() != p_lower:
                    variations.append(p_clean)
                    item['success_count'] = item.get('success_count', 0) + 1
                    item['last_used'] = datetime.now(timezone.utc).isoformat()
                    self.save_learned_memory()
                    return True
                return False

        # Create new learned item
        new_item = {
            "id": f"learned-{int(time.time() * 1000)}",
            "canonical_prompt": p_clean,
            "variations": [p_clean],
            "sql": sql.strip(),
            "explanation": explanation or "Autonomously learned and verified against database schema.",
            "suite": suite or "bc",
            "learned_at": datetime.now(timezone.utc).isoformat(),
            "execution_count": 1,
            "success_count": 1,
            "auto_healed": auto_healed
        }

        self.learned_memory.append(new_item)
        self.save_learned_memory()
        print(f"[LEARNING_AGENT] Auto-learned new verified query pattern: '{p_clean}'")
        return True

    def self_heal_sql(self, sql: str, error_msg: str, schema: Dict[str, Any], prompt: str = "") -> Optional[str]:
        """
        Agentic Reflexion & Repair Loop:
        Analyzes database execution errors and schema catalog to automatically heal broken SQL.
        """
        if not sql or not error_msg:
            return None

        healed_sql = sql
        err_lower = error_msg.lower()

        # 0. Guidewire Domain Reflexion: Delinquency hallucinated on policyperiod (pp)
        if any(k in err_lower for k in ('delinquen', 'deliquen', 'policyperiodid', 'policyperioddelinquencydate')) and any(k in err_lower for k in ('pp', 'policyperiod')):
            if prompt and any(k in prompt.lower() for k in ('delinquen', 'deliquen', 'past due')):
                limit_match = re.search(r'\bLIMIT\s+(\d+)', sql, re.IGNORECASE)
                limit = limit_match.group(1) if limit_match else "10"
                print("[SELF_HEAL] Rewrote hallucinated policyperiod delinquency query to verified Guidewire join path.")
                return f"""SELECT DISTINCT 
  pp.policynumber,
  ba.accountnumber,
  ba.accountname,
  pp.policypereffdate AS effective_date,
  pp.policyperexpirdate AS expiration_date,
  COALESCE(pp.cancelstatus, 'In Force') AS policy_status,
  COALESCE(ba.delinquencystatus, 'Delinquent') AS delinquency_status,
  bi.invoicenumber,
  bi.amountdue AS outstanding_amount
FROM bc_policyperiod pp
JOIN bc_policy bp ON pp.policyid = bp.id
JOIN bc_account ba ON bp.accountid = ba.id
JOIN bc_invoice bi ON bi.accountid = ba.id
WHERE (bi.amountdue > 0 OR ba.delinquencystatus LIKE '%Past Due%' OR ba.delinquencystatus LIKE '%Delinquent%')
  AND (pp.cancelstatus = 'In Force' OR pp.cancelstatus IS NULL)
ORDER BY bi.amountdue DESC
LIMIT {limit};"""

        # 1. Handle DuckDB Binder Error: Table "x" does not have a column named "y"
        # Format: Table "l" does not have a column named "amount"\nCandidate bindings: : "amountdue", "amountpaid"
        binder_match = re.search(r'table\s+["\']?(\w+)["\']?\s+does not have a column named\s+["\']?(\w+)["\']?', error_msg, re.IGNORECASE)
        candidate_match = re.search(r'candidate bindings:\s*:?\s*([^\n]+)', error_msg, re.IGNORECASE)

        if binder_match:
            table_alias = binder_match.group(1)
            missing_col = binder_match.group(2)

            candidates: List[str] = []
            if candidate_match:
                candidates = [c.strip().strip('"').strip("'") for c in candidate_match.group(1).split(',')]

            # If no candidates provided by engine, inspect schema catalog for the table
            if not candidates and schema:
                for t in schema.get('tables', []):
                    # Check if table matches alias or table name
                    if t['name'].lower() == table_alias.lower() or t['name'].lower().endswith(table_alias.lower()):
                        candidates = [col['name'] for col in t.get('columns', [])]
                        break

            if candidates:
                # Find best matching candidate for missing column
                best_cand = self._select_best_column_candidate(missing_col, candidates)
                if best_cand:
                    # Replace column in SQL
                    pattern = rf'\b{re.escape(table_alias)}\.{re.escape(missing_col)}\b'
                    if re.search(pattern, healed_sql, re.IGNORECASE):
                        healed_sql = re.sub(pattern, f"{table_alias}.{best_cand}", healed_sql, flags=re.IGNORECASE)
                    else:
                        pattern_bare = rf'\b{re.escape(missing_col)}\b'
                        healed_sql = re.sub(pattern_bare, best_cand, healed_sql, flags=re.IGNORECASE)

                    print(f"[SELF_HEAL] Repaired column: {table_alias}.{missing_col} -> {table_alias}.{best_cand}")

        # 2. Handle Table does not exist (misspelling or missing extension)
        table_err_match = re.search(r'table\s+["\']?(\w+)["\']?\s+does not exist', error_msg, re.IGNORECASE)
        if table_err_match and schema:
            bad_table = table_err_match.group(1).lower()
            catalog_tables = [t['name'] for t in schema.get('tables', [])]

            # Try common variations e.g. bc_lockboxlineitem -> bcx_lockboxlineitem_ext
            replacement_table = None
            for ct in catalog_tables:
                ct_clean = ct.lower().replace('bc_', '').replace('bcx_', '').replace('_ext', '')
                if ct_clean == bad_table or bad_table in ct.lower():
                    replacement_table = ct
                    break

            if replacement_table:
                healed_sql = re.sub(rf'\b{re.escape(bad_table)}\b', replacement_table, healed_sql, flags=re.IGNORECASE)
                print(f"[SELF_HEAL] Repaired table name: {bad_table} -> {replacement_table}")

        # 3. Handle Date interval adjustments (PostgreSQL vs DuckDB compatibility)
        if 'binder error' in err_lower and 'interval' in err_lower:
            # Normalize interval syntax e.g. INTERVAL 3 DAYS -> INTERVAL '3 days'
            healed_sql = re.sub(r"INTERVAL\s+(\d+)\s+DAY(S)?", r"INTERVAL '\1 days'", healed_sql, flags=re.IGNORECASE)

        return healed_sql if healed_sql != sql else None

    def _select_best_column_candidate(self, missing_col: str, candidates: List[str]) -> Optional[str]:
        """Chooses the most semantically relevant candidate column."""
        m_lower = missing_col.lower()

        # Direct prefix/suffix match (e.g. "amount" -> "amountdue", "amountpaid")
        for cand in candidates:
            c_lower = cand.lower()
            if (m_lower in c_lower or c_lower in m_lower) and not c_lower.endswith('_cur'):
                return cand

        # Specific domain fallbacks
        if 'amount' in m_lower:
            for cand in candidates:
                if any(k in cand.lower() for k in ('amountdue', 'amountpaid', 'amount', 'total', 'premium')):
                    return cand

        if 'id' in m_lower:
            for cand in candidates:
                if cand.lower() in ('id', 'publicid', f"{m_lower}id"):
                    return cand

        # Avoid wildly irrelevant candidates (e.g. bounddate for delinquencyenddate)
        for cand in candidates:
            c_words = [w for w in re.split(r'[^a-z0-9]', cand.lower()) if len(w) > 2]
            if any(w in m_lower for w in c_words):
                return cand

        return None

    def get_stats(self) -> Dict[str, Any]:
        """Returns learning metrics."""
        total_queries = len(self.learned_memory)
        total_variations = sum(len(item.get('variations', [])) for item in self.learned_memory)
        healed_count = sum(1 for item in self.learned_memory if item.get('auto_healed'))

        return {
            "totalLearnedQueries": total_queries,
            "totalVariationsLearned": total_variations,
            "autoHealedQueries": healed_count,
            "memoryPath": LEARNED_MEMORY_PATH
        }


# Global singleton instance
agent = LearningAgent()
