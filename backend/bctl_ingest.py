"""
Guidewire Typelist (bctl_) Excel Ingestion Service
Parses Excel workbooks containing bctl_* tables (e.g. bctl_1to50_data.xlsx,
Master_QueryBuilder50to100.xlsx, etc.), normalizes columns, and generates
DuckDB seed data and compact LLM grounding catalogs.
"""

import os
import glob
import json
from typing import Any, Dict, List, Optional
import openpyxl

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

DEFAULT_EXCEL_FILES = [
    os.path.join(PROJECT_ROOT, "bctl_1to50_data.xlsx"),
    os.path.join(PROJECT_ROOT, "Master_QueryBuilder50to100.xlsx"),
    os.path.join(PROJECT_ROOT, "Master_QueryBuiler_part3.xlsx"),
    os.path.join(PROJECT_ROOT, "MasterQuerybuilder_part 4.xlsx"),
    os.path.join(PROJECT_ROOT, "Master Query_part5.xlsx"),
    os.path.join(PROJECT_ROOT, "MasterQuery_part6.xlsx"),
    os.path.join(PROJECT_ROOT, "MasterQuery_part7.xlsx"),
    os.path.join(PROJECT_ROOT, "MasterQuery_part8.xlsx")
]
DEFAULT_EXCEL_PATH = DEFAULT_EXCEL_FILES[0]

BCTL_SEED_PATH = os.path.join(CURRENT_DIR, "bctl_seed.json")
BCTL_CATALOG_PATH = os.path.join(CURRENT_DIR, "bctl_catalog.json")


def clean_cell_value(val: Any) -> Any:
    """Sanitizes Excel cell values for JSON / DuckDB persistence."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        if isinstance(val, float) and val.is_integer():
            return int(val)
        return val
    if isinstance(val, str):
        cleaned = val.strip()
        if cleaned.lower() == 'true':
            return True
        if cleaned.lower() == 'false':
            return False
        return cleaned
    return str(val)


def discover_excel_workbooks() -> List[str]:
    """Finds all available bctl / QueryBuilder Excel workbooks in project root."""
    found = []
    # Check default known files first in order
    for p in DEFAULT_EXCEL_FILES:
        if os.path.exists(p) and p not in found:
            found.append(p)

    # Also discover any other matching workbooks
    patterns = [
        os.path.join(PROJECT_ROOT, "*bctl*.xlsx"),
        os.path.join(PROJECT_ROOT, "*QueryBuilder*.xlsx"),
        os.path.join(PROJECT_ROOT, "*Querybuilder*.xlsx"),
        os.path.join(PROJECT_ROOT, "*QueryBuiler*.xlsx"),
        os.path.join(PROJECT_ROOT, "*Master*part*.xlsx")
    ]
    for pattern in patterns:
        for match in glob.glob(pattern):
            if match not in found and not os.path.basename(match).startswith('~$'):
                found.append(match)

    return found


def ingest_bctl_excel(excel_paths: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Ingests all sheets from one or more bctl Excel workbooks, merges them,
    and writes out bctl_seed.json and bctl_catalog.json.
    """
    paths = excel_paths or discover_excel_workbooks()
    if not paths:
        raise FileNotFoundError("No bctl Excel files found to ingest.")

    all_tables: Dict[str, List[Dict[str, Any]]] = {}
    catalog: Dict[str, Any] = {}

    for path in paths:
        if not os.path.exists(path):
            continue

        print(f"[BCTL Ingest] Reading {os.path.basename(path)}...")
        wb = openpyxl.load_workbook(path, data_only=True)

        for sheet_name in wb.sheetnames:
            clean_tbl_name = sheet_name.strip().lower()
            ws = wb[sheet_name]
            raw_rows = list(ws.iter_rows(values_only=True))

            if not raw_rows:
                if clean_tbl_name not in all_tables:
                    all_tables[clean_tbl_name] = []
                continue

            raw_headers = raw_rows[0]
            headers = [
                str(h).strip().lower() if h is not None else f"col_{idx}"
                for idx, h in enumerate(raw_headers)
            ]

            table_rows: List[Dict[str, Any]] = []
            catalog_items: List[Dict[str, Any]] = []

            for r in raw_rows[1:]:
                if not any(r):
                    continue

                row_dict = {}
                for h, v in zip(headers, r):
                    row_dict[h] = clean_cell_value(v)

                raw_id = row_dict.get('id')
                if raw_id is not None:
                    try:
                        row_dict['id'] = int(raw_id)
                    except (ValueError, TypeError):
                        pass

                raw_priority = row_dict.get('priority')
                if raw_priority is not None:
                    try:
                        row_dict['priority'] = int(raw_priority)
                    except (ValueError, TypeError):
                        pass

                raw_retired = row_dict.get('retired')
                if raw_retired is not None:
                    row_dict['retired'] = bool(raw_retired)

                table_rows.append(row_dict)

                catalog_items.append({
                    "id": row_dict.get('id'),
                    "typecode": str(row_dict.get('typecode', '') or ''),
                    "name": str(row_dict.get('name', '') or ''),
                    "description": str(row_dict.get('description', '') or '')
                })

            # If table already encountered, keep the richer rowset or update
            if clean_tbl_name not in all_tables or len(table_rows) >= len(all_tables[clean_tbl_name]):
                all_tables[clean_tbl_name] = table_rows
                catalog[clean_tbl_name] = {
                    "name": clean_tbl_name,
                    "rowCount": len(table_rows),
                    "columns": headers,
                    "items": catalog_items,
                    "typecodes": [it['typecode'] for it in catalog_items if it.get('typecode')],
                    "names": [it['name'] for it in catalog_items if it.get('name')]
                }

    total_rows = sum(len(rows) for rows in all_tables.values())

    # Save full bctl seed
    with open(BCTL_SEED_PATH, "w", encoding="utf-8") as f:
        json.dump(all_tables, f, indent=2)

    # Save compact catalog
    with open(BCTL_CATALOG_PATH, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)

    print(f"[BCTL Ingest] Ingestion complete: {len(all_tables)} unique tables, {total_rows} total rows saved.")
    return {
        "success": True,
        "table_count": len(all_tables),
        "total_rows": total_rows,
        "tables": all_tables,
        "catalog": catalog
    }


def load_bctl_data() -> Dict[str, List[Dict[str, Any]]]:
    """Loads bctl seed data from JSON cache, or runs ingestion if cache is missing."""
    if os.path.exists(BCTL_SEED_PATH):
        try:
            with open(BCTL_SEED_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[BCTL] Error reading bctl_seed.json: {e}")

    # Fallback to ingestion from discovered workbooks
    res = ingest_bctl_excel()
    return res["tables"]


def load_bctl_catalog() -> Dict[str, Any]:
    """Loads compact bctl catalog for LLM anti-hallucination and prompt grounding."""
    if os.path.exists(BCTL_CATALOG_PATH):
        try:
            with open(BCTL_CATALOG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[BCTL] Error reading bctl_catalog.json: {e}")

    # Fallback: re-ingest
    res = ingest_bctl_excel()
    return res["catalog"]


if __name__ == "__main__":
    result = ingest_bctl_excel()
    print(f"Summary: {result['table_count']} tables, {result['total_rows']} rows.")
