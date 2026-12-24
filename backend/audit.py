"""
Compliance Audit Logger
Writes immutable JSONL audit entries for all natural language prompts,
generated SQL queries, and NPI masking events.
"""

import os
import json
from datetime import datetime, timezone
from typing import Any, Dict, List

# Locate audit_log.jsonl in backend directory or workspace root
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIT_FILE = os.path.join(CURRENT_DIR, "audit_log.jsonl")


def log_audit_record(record: Dict[str, Any]) -> None:
    """Appends an immutable audit entry into audit_log.jsonl."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session": record.get("sessionId") or "local-session",
        "prompt": record.get("prompt") or "",
        "sql": record.get("sql") or "",
        "mode": record.get("mode") or "demo",
        "tablesAccessed": record.get("tablesAccessed") or [],
        "maskedCount": record.get("maskedCount", 0),
        "maskedFields": record.get("maskedFields") or [],
        "rowCount": record.get("rowCount", 0),
        "executionTimeMs": record.get("executionTimeMs", 0),
        "status": record.get("status") or "SUCCESS",
        "error": record.get("error")
    }

    try:
        with open(AUDIT_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        print(f"[AUDIT ERROR] Failed to append audit record: {e}")


def get_recent_audit_logs(limit: int = 50) -> List[Dict[str, Any]]:
    """Returns recent audit logs in reverse chronological order."""
    if not os.path.exists(AUDIT_FILE):
        return []

    try:
        with open(AUDIT_FILE, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        
        recent_entries = []
        for line in lines[-limit:]:
            try:
                recent_entries.append(json.loads(line))
            except Exception:
                continue

        return list(reversed(recent_entries))
    except Exception as e:
        print(f"[AUDIT ERROR] Failed to read audit records: {e}")
        return []
