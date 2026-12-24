"""
SQL Safety & Guardrail Engine
Enforces strict Read-Only constraints, rejects malicious commands,
prevents multi-statement injection, and enforces pagination limits.
"""

import re
from typing import Dict, Any

FORBIDDEN_KEYWORDS = [
    'DROP', 'DELETE', 'UPDATE', 'INSERT', 'TRUNCATE', 'ALTER', 
    'GRANT', 'REVOKE', 'EXEC', 'EXECUTE', 'CREATE', 'REPLACE', 
    'MERGE', 'UPSERT', 'LOCK', 'COPY', 'VACUUM', 'REINDEX'
]


def validate_sql_safety(sql: str) -> Dict[str, Any]:
    """
    Validates that an SQL query is safe and strictly read-only.
    
    Returns:
        dict: {"isSafe": bool, "error": str | None, "sanitizedSql": str | None}
    """
    if not sql or not isinstance(sql, str):
        return {"isSafe": False, "error": "Empty or invalid SQL query provided."}

    # Strip single-line (--) and multi-line (/* ... */) comments
    clean_sql = re.sub(r'--.*$', '', sql, flags=re.MULTILINE)
    clean_sql = re.sub(r'/\*[\s\S]*?\*/', '', clean_sql).strip()

    if not clean_sql:
        return {"isSafe": False, "error": "Query contains only comments or whitespace."}

    # Check for statement stacking / multi-statement injection (semicolons with more SQL)
    statements = [s.strip() for s in clean_sql.split(';') if s.strip()]
    if len(statements) > 1:
        return {
            "isSafe": False,
            "error": "Security Violation: Multi-statement queries are strictly prohibited."
        }

    single_query = statements[0]

    # Tokenize words ignoring delimiters
    tokens = [t.upper() for t in re.split(r'[\s,()]+', single_query) if t]
    if not tokens:
        return {"isSafe": False, "error": "Query contains no executable SQL tokens."}

    first_token = tokens[0]

    # Must begin with SELECT or WITH (Common Table Expression)
    if first_token not in ('SELECT', 'WITH'):
        return {
            "isSafe": False,
            "error": f"Security Violation: Only SELECT or WITH statements are permitted. Found '{first_token}'."
        }

    # Scan all tokens for forbidden write/DDL keywords
    for token in tokens:
        if token in FORBIDDEN_KEYWORDS:
            return {
                "isSafe": False,
                "error": f"Security Violation: Forbidden command '{token}' detected. Only read-only operations are allowed."
            }

    # Ensure LIMIT clamp is present to prevent denial of service (max 200 rows by default)
    clamped_sql = single_query
    if not re.search(r'\bLIMIT\s+\d+', single_query, re.IGNORECASE):
        clamped_sql += ' LIMIT 200'

    return {
        "isSafe": True,
        "sanitizedSql": clamped_sql
    }
