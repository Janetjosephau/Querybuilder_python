"""
Dynamic Data Masking (DDM) Engine
Protects Non-Public Personal Information (NPI / PII) in compliance with GLBA & HIPAA.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

SSN_REGEX = re.compile(r'^\d{3}-?\d{2}-?\d{4}$')
EMAIL_REGEX = re.compile(r'^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$')
PHONE_REGEX = re.compile(r'^\+?1?[-.\s]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}$')
CREDIT_CARD_REGEX = re.compile(r'^\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}$')

NPI_COLUMN_RULES = [
    (re.compile(r'ssn|social_security|tax_id|taxid|fein', re.IGNORECASE), 'SSN'),
    (re.compile(r'bank_account|account_num|routing|card_num|credit_card', re.IGNORECASE), 'FINANCIAL'),
    (re.compile(r'email', re.IGNORECASE), 'EMAIL'),
    (re.compile(r'phone|mobile|fax', re.IGNORECASE), 'PHONE'),
    (re.compile(r'dob|birth_date|date_of_birth|dateofbirth', re.IGNORECASE), 'DOB'),
    (re.compile(r'claimant_name', re.IGNORECASE), 'CLAIMANT'),
    (re.compile(r'street_address|home_address', re.IGNORECASE), 'ADDRESS'),
]


def classify_column(col_name: str) -> Optional[str]:
    """Inspects a column name to determine if it is an NPI field."""
    for pattern, npi_type in NPI_COLUMN_RULES:
        if pattern.search(col_name):
            return npi_type
    return None


def mask_value(val: Any, val_type: str) -> Any:
    """Masks a single value based on classified type."""
    if val is None:
        return val
    s = str(val).strip()
    if not s:
        return s

    if val_type == 'SSN':
        digits = re.sub(r'\D', '', s)
        last4 = digits[-4:] if len(digits) >= 4 else '9999'
        return f"***-**-{last4}"

    elif val_type == 'FINANCIAL':
        digits = re.sub(r'\D', '', s)
        last4 = digits[-4:] if len(digits) >= 4 else '0000'
        return f"****-****-****-{last4}"

    elif val_type == 'EMAIL':
        parts = s.split('@')
        if len(parts) == 2:
            name, domain = parts
            first = name[0] if name else 'u'
            return f"{first}***@{domain}"
        return "***@masked.com"

    elif val_type == 'PHONE':
        digits = re.sub(r'\D', '', s)
        last4 = digits[-4:] if len(digits) >= 4 else '0000'
        return f"(***) ***-{last4}"

    elif val_type == 'DOB':
        if len(s) >= 4:
            year = s[:4]
            return f"{year}-**-**"
        return "****-**-**"

    elif val_type == 'ADDRESS':
        words = s.split(' ')
        if len(words) > 1:
            return f"*** {' '.join(words[1:])}"
        return "*** [MASKED ADDRESS]"

    elif val_type == 'CLAIMANT':
        names = s.split(' ')
        if len(names) > 1:
            return f"{names[0]} {names[1][0]}***"
        return f"{s[0]}*** [RESTRICTED]"

    return s


def apply_data_masking(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int, List[str]]:
    """
    Apply Dynamic Data Masking to a list of row dictionaries.
    
    Returns:
        (masked_rows, total_masked_cells, masked_fields_list)
    """
    if not rows or not isinstance(rows, list):
        return [], 0, []

    columns = list(rows[0].keys())
    col_classifications: Dict[str, str] = {}
    masked_fields_set = set()

    for col in columns:
        detected_type = classify_column(col)
        if detected_type:
            col_classifications[col] = detected_type
            masked_fields_set.add(col)

    total_masked_cells = 0
    masked_rows = []

    for row in rows:
        new_row = dict(row)
        for col in columns:
            val = row.get(col)
            if val is None:
                continue

            val_type = col_classifications.get(col)

            # Fallback cell-value inspection if column header wasn't flagged
            if not val_type and isinstance(val, str):
                if SSN_REGEX.match(val):
                    val_type = 'SSN'
                    masked_fields_set.add(col)
                elif EMAIL_REGEX.match(val):
                    val_type = 'EMAIL'
                    masked_fields_set.add(col)
                elif PHONE_REGEX.match(val):
                    val_type = 'PHONE'
                    masked_fields_set.add(col)
                elif CREDIT_CARD_REGEX.match(val):
                    val_type = 'FINANCIAL'
                    masked_fields_set.add(col)

            if val_type:
                new_row[col] = mask_value(val, val_type)
                total_masked_cells += 1

        masked_rows.append(new_row)

    return masked_rows, total_masked_cells, sorted(list(masked_fields_set))
