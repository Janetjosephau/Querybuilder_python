"""
Local Ollama Integration Engine
100% offline, air-gapped Text-to-SQL generation for Guidewire Insurance Suite.
"""

import os
import sys
import re
import json
import importlib
import httpx
from typing import Any, Dict, List, Optional

import anti_hallucination as _ah_mod
import learning_agent as _la_mod
if "main" in sys.modules:
    importlib.reload(_la_mod)

from anti_hallucination import (
    build_anti_hallucination_system_prompt,
    build_defog_sqlcoder_prompt,
    verify_sql_against_catalog,
    check_information_sufficiency
)
from learning_agent import normalize_prompt_typos

# Ensure in-memory DuckDB seed data and main.learning_agent reference stay synced on hot-reload without server restart
_base_dir = os.path.dirname(os.path.abspath(__file__))
_seed_mtime = max(
    os.path.getmtime(os.path.join(_base_dir, f))
    for f in ("db.py", "seed_data.py", "twia_seed.json")
    if os.path.exists(os.path.join(_base_dir, f))
)
if "db" in sys.modules and getattr(sys.modules["db"], "_LOADED_SEED_MTIME", None) != _seed_mtime:
    if "seed_data" in sys.modules:
        importlib.reload(sys.modules["seed_data"])
    importlib.reload(sys.modules["db"])
    setattr(sys.modules["db"], "_LOADED_SEED_MTIME", _seed_mtime)
elif "db" in sys.modules and not hasattr(sys.modules["db"], "_LOADED_SEED_MTIME"):
    setattr(sys.modules["db"], "_LOADED_SEED_MTIME", _seed_mtime)
if "main" in sys.modules:
    setattr(sys.modules["main"], "learning_agent", _la_mod.agent)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "127.0.0.1")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", 11434))
OLLAMA_BASE_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}"
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", 180.0))

selected_model = "pxlksr/defog_sqlcoder-7b-2:Q4_K_S"


async def get_available_models() -> Dict[str, Any]:
    """Retrieves list of installed Ollama models."""
    global selected_model
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            if resp.status_code == 200:
                data = resp.json()
                models = [m["name"] for m in data.get("models", [])]
                if models and (not selected_model or selected_model not in models or selected_model == "qwen2.5-coder:7b"):
                    exact_ci = next((m for m in models if selected_model and m.lower() == selected_model.lower()), None)
                    sqlcoder = next((m for m in models if "sqlcoder" in m.lower()), None)
                    if exact_ci:
                        selected_model = exact_ci
                    elif sqlcoder:
                        selected_model = sqlcoder
                    else:
                        selected_model = models[0]
                return {
                    "success": True,
                    "models": models,
                    "current": selected_model
                }
    except Exception as e:
        pass

    return {
        "success": False,
        "models": ["pxlksr/defog_sqlcoder-7b-2:Q4_K_S", "qwen2.5-coder:7b", "llama3:latest", "mistral:7b"],
        "current": selected_model
    }


def set_model(model_name: str) -> Dict[str, Any]:
    global selected_model
    selected_model = model_name
    return {"success": True, "current": selected_model}


def _parse_explicit_dates(text: str) -> List[str]:
    """Extracts explicit date literals from prompt text and normalizes them to ISO YYYY-MM-DD."""
    if not text:
        return []
    month_map = {
        'jan': 1, 'january': 1, 'feb': 2, 'february': 2, 'mar': 3, 'march': 3,
        'apr': 4, 'april': 4, 'may': 5, 'jun': 6, 'june': 6, 'jul': 7, 'july': 7,
        'aug': 8, 'august': 8, 'sep': 9, 'sept': 9, 'september': 9,
        'oct': 10, 'october': 10, 'nov': 11, 'november': 11, 'dec': 12, 'december': 12
    }
    found: List[tuple] = []
    # 1. Numeric dates: YYYY-MM-DD, YYYY/MM/DD, MM/DD/YYYY, MM-DD-YYYY, MM/DD/YY
    for m in re.finditer(r"['\"]?(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})['\"]?", text):
        raw = m.group(1)
        parts = re.split(r'[-/]', raw)
        if len(parts) != 3:
            continue
        try:
            if len(parts[0]) == 4:
                y, mo, d = int(parts[0]), int(parts[1]), int(parts[2])
            else:
                p1, p2, y_raw = int(parts[0]), int(parts[1]), parts[2]
                y = int(f"20{y_raw}") if len(y_raw) == 2 else int(y_raw)
                if p1 > 12 and p2 <= 12:
                    d, mo = p1, p2
                else:
                    mo, d = p1, p2
            if 1 <= mo <= 12 and 1 <= d <= 31:
                found.append((m.start(), f"{y:04d}-{mo:02d}-{d:02d}"))
        except ValueError:
            continue
    # 2. Named month dates: "Dec 8, 2026", "December 08 2026", "8 Dec 2026"
    month_pat = '|'.join(sorted(month_map.keys(), key=len, reverse=True))
    for m in re.finditer(rf"\b({month_pat})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", text, re.IGNORECASE):
        mo = month_map[m.group(1).lower()]
        d, y = int(m.group(2)), int(m.group(3))
        if 1 <= d <= 31:
            found.append((m.start(), f"{y:04d}-{mo:02d}-{d:02d}"))
    for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({month_pat})\.?,?\s+(\d{{4}})\b", text, re.IGNORECASE):
        d = int(m.group(1))
        mo = month_map[m.group(2).lower()]
        y = int(m.group(3))
        if 1 <= d <= 31:
            found.append((m.start(), f"{y:04d}-{mo:02d}-{d:02d}"))
    found.sort(key=lambda x: x[0])
    return [iso for _, iso in found]


def _build_explicit_date_filter(text: str, col: str) -> Optional[tuple]:
    """Builds a SQL date predicate + description from any explicit date(s) in prompt text."""
    dates = _parse_explicit_dates(text)
    if not dates:
        return None
    if len(dates) >= 2:
        d1, d2 = dates[0], dates[1]
        return (f"CAST({col} AS DATE) BETWEEN DATE '{d1}' AND DATE '{d2}'", f"between {d1} and {d2}")
    d1 = dates[0]
    if any(k in text for k in ('on or after', 'from', 'since')):
        return (f"CAST({col} AS DATE) >= DATE '{d1}'", f"on or after {d1}")
    if 'after' in text:
        return (f"CAST({col} AS DATE) > DATE '{d1}'", f"after {d1}")
    if any(k in text for k in ('on or before', 'through', 'until')):
        return (f"CAST({col} AS DATE) <= DATE '{d1}'", f"on or before {d1}")
    if any(k in text for k in ('before', 'prior to')):
        return (f"CAST({col} AS DATE) < DATE '{d1}'", f"before {d1}")
    return (f"CAST({col} AS DATE) = DATE '{d1}'", f"on {d1}")


def get_deterministic_guidewire_query(prompt: str, schema: Optional[Dict[str, Any]] = None, suite: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Rule-based query generation for standard Guidewire insurance workflows."""
    p = normalize_prompt_typos((prompt or "").lower())

    # Extract custom limit if specified (e.g. "limit 25", "limit to 25", "top 25", "first 25", "25 rows")
    limit = 10
    limit_match = (
        re.search(r'\b(?:top|limit|first)\s*(?:to|by|of|as|=|:)?\s*(\d+)\b', p)
        or re.search(r'\b(\d+)\s*(?:records?|rows?|results?)\b', p)
    )
    if limit_match:
        try:
            parsed = int(limit_match.group(1))
            if 0 < parsed <= 200:
                limit = parsed
        except ValueError:
            pass

    # 0. Typelist & Lookup Tables (bctl_*)
    # Meta-query: list all table names starting with bctl_
    if ('bctl_' in p or 'bctl ' in p or 'typelist' in p) and any(k in p for k in ('table name', 'table names', 'all tables', 'tables starting', 'list of tables', 'how many bctl')):
        return {
            "sql": "SELECT table_name FROM information_schema.tables WHERE LOWER(table_name) LIKE 'bctl_%' ORDER BY table_name ASC LIMIT 500;",
            "explanation": "Retrieves all Guidewire typelist table names starting with 'bctl_' from information_schema.tables.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # Direct table mention: e.g. "show bctl_accounttype", "select from bctl_activestatus"
    bctl_match = re.search(r'\b(bctl_[a-z0-9_]+)\b', p)
    if bctl_match:
        target_bctl = bctl_match.group(1).lower()
        from anti_hallucination import BCTL_CATALOG
        if target_bctl in BCTL_CATALOG:
            return {
                "sql": f"SELECT id, typecode, name, description, priority, retired FROM {target_bctl} ORDER BY priority ASC, id ASC;",
                "explanation": f"Retrieves all valid typecodes and definitions from Guidewire typelist {target_bctl}.",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }

    # Natural language typelist dictionary lookups
    typelist_phrase_map = {
        'account type': 'bctl_accounttype',
        'account types': 'bctl_accounttype',
        'activity status': 'bctl_activitystatus',
        'activity statuses': 'bctl_activitystatus',
        'autodraft disable': 'bctl_autodraftdisablecode',
        'auto draft disable': 'bctl_autodraftdisablecode',
        'additional interest': 'bctl_additionalinteresttype',
        'account segment': 'bctl_accountsegment',
        'account segments': 'bctl_accountsegment',
        'active status': 'bctl_activestatus',
        'active statuses': 'bctl_activestatus',
        'approval status': 'bctl_approvalstatus',
        'approval statuses': 'bctl_approvalstatus',
        'address type': 'bctl_addresstype',
        'address types': 'bctl_addresstype',
        'anchor event': 'bctl_anchorevent',
        'anchor events': 'bctl_anchorevent',
        'account role': 'bctl_accountrole',
        'account roles': 'bctl_accountrole',
        'account evaluation': 'bctl_accountevaluation',
        'account evaluations': 'bctl_accountevaluation',
        'cancellation type': 'bctl_cancellationtype',
        'cancellation types': 'bctl_cancellationtype',
        'cancellation target': 'bctl_cancellationtarget',
        'catastrophe status': 'bctl_catastrophestatus_ext',
        'catastrophe statuses': 'bctl_catastrophestatus_ext',
        'charge category': 'bctl_chargecategory',
        'charge categories': 'bctl_chargecategory',
        'charge pattern': 'bctl_chargepattern',
        'charge patterns': 'bctl_chargepattern',
        'charge priority': 'bctl_chargepriority',
        'charge priorities': 'bctl_chargepriority',
        'charge hold status': 'bctl_chargeholdstatus',
        'bank account type': 'bctl_bankaccounttype',
        'bank account types': 'bctl_bankaccounttype',
        'bank account category': 'bctl_bankaccountcategory',
        'billing instruction': 'bctl_billinginstruction',
        'billing instructions': 'bctl_billinginstruction',
        'billing level': 'bctl_billinglevel',
        'billing levels': 'bctl_billinglevel',
        'batch payment status': 'bctl_batchpaymentstatus_sp',
        'batch payment statuses': 'bctl_batchpaymentstatus_sp',
        'batch process type': 'bctl_batchprocesstype',
        'batch process types': 'bctl_batchprocesstype',
        'base distribution': 'bctl_basedist',
        'base money received': 'bctl_basemoneyreceived',
        'business rule overrides': 'bctl_bizruleoverrides_sp',
        'check register status': 'bctl_checkregisterstatus_ext',
        'check register statuses': 'bctl_checkregisterstatus_ext',
        'check type': 'bctl_checktype_ext',
        'check types': 'bctl_checktype_ext',
        'clearing logic target': 'bctl_clearinglogictarget',
        'commission adjustment reason': 'bctl_cmsnadjreason_ext',
        'commission adjustment reasons': 'bctl_cmsnadjreason_ext',
        'commission plan override': 'bctl_cmsnplanoverridemethod',
        'coinsurance model': 'bctl_coinsurancemodel',
        'coinsurance models': 'bctl_coinsurancemodel',
        'coinsurance role': 'bctl_coinsurancerole',
        'coinsurance roles': 'bctl_coinsurancerole',
        'collateral context': 'bctl_collateralcontext',
        'collateral level': 'bctl_collaterallevel',
        'collateral levels': 'bctl_collaterallevel',
        'collateral requirement type': 'bctl_collateralrequirementtype',
        'collateral requirement types': 'bctl_collateralrequirementtype',
        'commission override': 'bctl_commissionoverride',
        'commission overrides': 'bctl_commissionoverride',
        'commission payment time': 'bctl_commissionpaymenttime',
        'commission payment type': 'bctl_commissionpaymenttype',
        'commission payment types': 'bctl_commissionpaymenttype',
        'commission subplan': 'bctl_commissionsubplan',
        'commission subplans': 'bctl_commissionsubplan',
        'commission transfer option': 'bctl_commissiontransferoption',
        'commission transfer options': 'bctl_commissiontransferoption',
        'compliance status': 'bctl_compliancestatus',
        'compliance statuses': 'bctl_compliancestatus',
        'component type': 'bctl_componenttype',
        'component types': 'bctl_componenttype',
        'confirmation notification': 'bctl_confirmationnotification',
        'consistency check category': 'bctl_consistencycheckcategory',
        'consistency check categories': 'bctl_consistencycheckcategory',
        'consistency check severity': 'bctl_consistencycheckseverity',
        'consistency check type': 'bctl_consistencychecktype',
        'consistency check types': 'bctl_consistencychecktype',
        'contact approval status': 'bctl_contactapprovalstatus',
        'contact class': 'bctl_contactclass',
        'contact classes': 'bctl_contactclass',
        'contact destruction status': 'bctl_contactdestructionstatus',
        'contact link status': 'bctl_contactlinkstatustype',
        'contact match result': 'bctl_contactmatchresulttype',
        'contact relationship': 'bctl_contactrel',
        'contact relationships': 'bctl_contactrel',
        'contact tag type': 'bctl_contacttagtype',
        'contact tag types': 'bctl_contacttagtype',
        'contact type': 'bctl_contacttype',
        'contact types': 'bctl_contacttype',
        'courier code': 'bctl_couriercode',
        'courier codes': 'bctl_couriercode',
        'credit card issuer': 'bctl_creditcardissuer',
        'credit card issuers': 'bctl_creditcardissuer',
        'credit type': 'bctl_credittype',
        'credit types': 'bctl_credittype',
        'currencies': 'bctl_currency',
        'currency typelist': 'bctl_currency',
        'customer service tier': 'bctl_customerservicetier',
        'customer service tiers': 'bctl_customerservicetier',
        'data change status': 'bctl_datachangestatus',
        'data change statuses': 'bctl_datachangestatus',
        'data distribution type': 'bctl_datadistributiontype',
        'data migration status': 'bctl_datamigrationstatus',
        'date range choice': 'bctl_daterangechoicetype',
        'day of month logic': 'bctl_dayofmonthlogic',
        'day of week': 'bctl_dayofweek',
        'days of week': 'bctl_dayofweek',
        'day unit': 'bctl_dayunit',
        'day units': 'bctl_dayunit',
        'delinquency cause': 'bctl_delinquencycause',
        'delinquency causes': 'bctl_delinquencycause',
        'delinquency event name': 'bctl_delinquencyeventname',
        'delinquency event names': 'bctl_delinquencyeventname',
        'delinquency events': 'bctl_delinquencyeventname',
        'delinquency process phase': 'bctl_delinquencyprocessphase',
        'delinquency process status': 'bctl_delinquencyprocessstatus',
        'delinquency process statuses': 'bctl_delinquencyprocessstatus',
        'delinquency reason': 'bctl_delinquencyreason',
        'delinquency reasons': 'bctl_delinquencyreason',
        'delinquency status': 'bctl_delinquencystatus',
        'delinquency statuses': 'bctl_delinquencystatus',
        'delinquency trigger basis': 'bctl_delinquencytriggerbasis',
        'deposit status': 'bctl_depositstatus_sp',
        'deposit statuses': 'bctl_depositstatus_sp',
        'deposit type': 'bctl_deposittype_sp',
        'deposit types': 'bctl_deposittype_sp',
        'destruction request status': 'bctl_destructionrequeststatus',
        'disbursement status': 'bctl_disbursementstatus',
        'disbursement statuses': 'bctl_disbursementstatus',
        'disbursement target': 'bctl_disbursementtarget_ext',
        'disbursement targets': 'bctl_disbursementtarget_ext',
        'disbursement types': 'bctl_disbursement',
        'distribution item disposition': 'bctl_distitemdisposition',
        'distribution filter type': 'bctl_distributionfiltertype',
        'distribution filter types': 'bctl_distributionfiltertype',
        'distribution limit type': 'bctl_distributionlimittype',
        'distribution limit types': 'bctl_distributionlimittype',
        'document status type': 'bctl_documentstatustype',
        'document status types': 'bctl_documentstatustype',
        'document statuses': 'bctl_documentstatustype',
        'document type': 'bctl_documenttype',
        'document types': 'bctl_documenttype',
        'dps document status': 'bctl_dpsdocumentstatus_ext',
        'entity source type': 'bctl_entitysourcetype',
        'error category': 'bctl_errorcategory',
        'error categories': 'bctl_errorcategory',
        'etl strings': 'bctl_etlstrings',
        'exception lock': 'bctl_exceptionlock',
        'external tool type': 'bctl_externaltooltype',
        'external tool types': 'bctl_externaltooltype',
        'failover state': 'bctl_failoverstate',
        'failover states': 'bctl_failoverstate',
        'fee override type': 'bctl_feeoverridetype',
        'fee override types': 'bctl_feeoverridetype',
        'funds source type': 'bctl_fundssourcetype',
        'funds source types': 'bctl_fundssourcetype',
        'funds tracker': 'bctl_fundstracker',
        'funds use event context': 'bctl_fundsuseeventcontext',
        'funds use type': 'bctl_fundsusetype',
        'funds use types': 'bctl_fundsusetype',
        'fx rate market': 'bctl_fxratemarket',
        'gender type': 'bctl_gendertype',
        'gender types': 'bctl_gendertype',
        'geocode status': 'bctl_geocodestatus',
        'geocode statuses': 'bctl_geocodestatus',
        'group type': 'bctl_grouptype',
        'group types': 'bctl_grouptype',
        'history event type': 'bctl_historyeventtype',
        'history event types': 'bctl_historyeventtype',
        'history type': 'bctl_historytype',
        'history types': 'bctl_historytype',
        'hold type': 'bctl_holdtype',
        'hold types': 'bctl_holdtype',
        'ho policy type': 'bctl_hopolicytype_hoe',
        'ho policy types': 'bctl_hopolicytype_hoe',
        'homeowners policy type': 'bctl_hopolicytype_hoe',
        'inbound chunk status': 'bctl_inboundchunkstatus',
        'inbound file status': 'bctl_inboundfilestatus',
        'inbound record status': 'bctl_inboundrecordstatus',
        'invoice assembler context': 'bctl_invoiceassemblercontext',
        'invoice date override': 'bctl_invoicedateoverride',
        'invoice delivery method': 'bctl_invoicedeliverymethod',
        'invoice delivery methods': 'bctl_invoicedeliverymethod',
        'invoice item filter type': 'bctl_invoiceitemfiltertype',
        'invoice item ordering type': 'bctl_invoiceitemorderingtype',
        'invoice item type': 'bctl_invoiceitemtype',
        'invoice item types': 'bctl_invoiceitemtype',
        'invoice item view option': 'bctl_invoiceitemviewoption',
        'invoice paid status': 'bctl_invoicepaidstatus',
        'invoice paid statuses': 'bctl_invoicepaidstatus',
        'invoice status': 'bctl_invoicestatus',
        'invoice statuses': 'bctl_invoicestatus',
        'invoice treatment': 'bctl_invoicetreatment',
        'invoice treatments': 'bctl_invoicetreatment',
        'item event type': 'bctl_itemeventtype',
        'item event types': 'bctl_itemeventtype',
        'jurisdiction type': 'bctl_jurisdictiontype',
        'jurisdiction types': 'bctl_jurisdictiontype',
        'jurisdictions': 'bctl_jurisdiction',
        'language type': 'bctl_languagetype',
        'language types': 'bctl_languagetype',
        'lead time type': 'bctl_leadtimetype',
        'lead time types': 'bctl_leadtimetype',
        'lease termination reason': 'bctl_leaseterminationreason',
        'lease termination reasons': 'bctl_leaseterminationreason',
        'ledger side': 'bctl_ledgerside',
        'ledger sides': 'bctl_ledgerside',
        'letter of credit status': 'bctl_letterofcreditstatus',
        'letter of credit statuses': 'bctl_letterofcreditstatus',
        'load command type': 'bctl_loadcommandtype',
        'load command types': 'bctl_loadcommandtype',
        'load error type': 'bctl_loaderrortype',
        'load error types': 'bctl_loaderrortype',
        'load step type': 'bctl_loadsteptype',
        'load step types': 'bctl_loadsteptype',
        'lob code': 'bctl_lobcode',
        'lob codes': 'bctl_lobcode',
        'line of business code': 'bctl_lobcode',
        'line of business codes': 'bctl_lobcode',
        'locale type': 'bctl_localetype',
        'locale types': 'bctl_localetype',
        'lockbox line item error': 'bctl_lockboxlineitemerror_ext',
        'lockbox line item errors': 'bctl_lockboxlineitemerror_ext',
        'lockbox errors': 'bctl_lockboxlineitemerror_ext',
        'lockbox line item status': 'bctl_lockboxlineitemstatus_ext',
        'lockbox line item statuses': 'bctl_lockboxlineitemstatus_ext',
        'lockbox line item type': 'bctl_lockboxlineitemtype_ext',
        'lockbox line item types': 'bctl_lockboxlineitemtype_ext',
        'low balance method': 'bctl_lowbalancemethod',
        'low balance methods': 'bctl_lowbalancemethod',
        'manual check reversal reason': 'bctl_manualcheckrevreason_ext',
        'manual check reversal reasons': 'bctl_manualcheckrevreason_ext',
        'marital status': 'bctl_maritalstatus',
        'marital statuses': 'bctl_maritalstatus',
        'message destination status': 'bctl_messagedestinationstatus',
        'message destination statuses': 'bctl_messagedestinationstatus',
        'mortgage position type': 'bctl_mortgagepositiontype_ext',
        'mortgage position types': 'bctl_mortgagepositiontype_ext',
        'multi payment type': 'bctl_multipaymenttype',
        'multi payment types': 'bctl_multipaymenttype',
        'name prefix': 'bctl_nameprefix',
        'name prefixes': 'bctl_nameprefix',
        'name suffix': 'bctl_namesuffix',
        'name suffixes': 'bctl_namesuffix',
        'note security type': 'bctl_notesecuritytype',
        'note security types': 'bctl_notesecuritytype',
        'note topic type': 'bctl_notetopictype',
        'note topic types': 'bctl_notetopictype',
        'outgoing payment status': 'bctl_outgoingpaymentstatus',
        'outgoing payment statuses': 'bctl_outgoingpaymentstatus',
        'payable criteria': 'bctl_payablecriteria',
        'payment item group reason': 'bctl_paymentitemgroupreason',
        'payment item group reasons': 'bctl_paymentitemgroupreason',
        'payment method typelist': 'bctl_paymentmethod',
        'payment methods': 'bctl_paymentmethod',
        'payment plan modifier': 'bctl_paymentplanmodifier',
        'payment plan modifiers': 'bctl_paymentplanmodifier',
        'payment request status': 'bctl_paymentrequeststatus',
        'payment request statuses': 'bctl_paymentrequeststatus',
        'payment reversal reason': 'bctl_paymentreversalreason',
        'payment reversal reasons': 'bctl_paymentreversalreason',
        'payment source system': 'bctl_paymentsourcesystem',
        'payment source systems': 'bctl_paymentsourcesystem',
        'payment source': 'bctl_paymentsource_ext',
        'payment sources': 'bctl_paymentsource_ext',
        'periodicity': 'bctl_periodicity',
        'phone country code': 'bctl_phonecountrycode',
        'phone country codes': 'bctl_phonecountrycode',
        'phone type': 'bctl_phonetype',
        'phone types': 'bctl_phonetype',
        'plan types': 'bctl_plan',
        'policy cancel status': 'bctl_policycancelstatus',
        'policy cancel statuses': 'bctl_policycancelstatus',
        'policy closure condition': 'bctl_policyclosurecondition',
        'policy closure conditions': 'bctl_policyclosurecondition',
        'policy closure status': 'bctl_policyclosurestatus',
        'policy closure statuses': 'bctl_policyclosurestatus',
        'policy period billing method': 'bctl_policyperiodbillingmethod',
        'policy period billing methods': 'bctl_policyperiodbillingmethod',
        'billing methods': 'bctl_policyperiodbillingmethod',
        'policy period role': 'bctl_policyperiodrole',
        'policy period roles': 'bctl_policyperiodrole',
        'policy period status': 'bctl_policyperiodstatus',
        'policy period statuses': 'bctl_policyperiodstatus',
        'policy role': 'bctl_policyrole',
        'policy roles': 'bctl_policyrole',
        'prior debt source': 'bctl_priordebtsource_ext',
        'prior debt sources': 'bctl_priordebtsource_ext',
        'priority levels': 'bctl_priority',
        'producer payment status': 'bctl_producerpaymentstatus',
        'producer payment statuses': 'bctl_producerpaymentstatus',
        'producer role': 'bctl_producerrole',
        'producer roles': 'bctl_producerrole',
        'producer statement type': 'bctl_producerstatementtype',
        'producer statement types': 'bctl_producerstatementtype',
        'producer tier': 'bctl_producertier',
        'producer tiers': 'bctl_producertier',
        'prorata charge status': 'bctl_proratachargestatus',
        'relationship type': 'bctl_relationshiptype',
        'relationship types': 'bctl_relationshiptype',
        'remaining payment option': 'bctl_remainingpaymentoption',
        'remaining payment options': 'bctl_remainingpaymentoption',
        'return premium allocate method': 'bctl_retpremallocatemethod',
        'return premium allocate timing': 'bctl_retpremallocatetiming',
        'return premium handling condition': 'bctl_retpremhandlingcondition',
        'reversal reason': 'bctl_reversalreason',
        'reversal reasons': 'bctl_reversalreason',
        'reversal requested by': 'bctl_reversalrequestedby_ext',
        'rule set type': 'bctl_rulesettype',
        'rule set types': 'bctl_rulesettype',
        'runtime property group': 'bctl_runtimepropertygroup',
        'runtime property groups': 'bctl_runtimepropertygroup',
        'section type': 'bctl_sectiontype',
        'section types': 'bctl_sectiontype',
        'special handling': 'bctl_specialhandling',
        'sql statement type': 'bctl_sqlstatementtype',
        'sql statement types': 'bctl_sqlstatementtype',
        'startup page': 'bctl_startuppage',
        'startup pages': 'bctl_startuppage',
        'state abbreviation': 'bctl_stateabbreviation',
        'state abbreviations': 'bctl_stateabbreviation',
        'suspense payment apply to': 'bctl_suspensepaymentapplyto',
        'suspense payment status': 'bctl_suspensepaymentstatus',
        'suspense payment statuses': 'bctl_suspensepaymentstatus',
        'system permission type': 'bctl_systempermissiontype',
        'system permission types': 'bctl_systempermissiontype',
        'system permissions': 'bctl_systempermissiontype',
        'system user type': 'bctl_systemusertype',
        'system user types': 'bctl_systemusertype',
        'taccount container': 'bctl_taccountcontainer',
        'taccount containers': 'bctl_taccountcontainer',
        'taccount owner type': 'bctl_taccountownertype',
        'taccount owner types': 'bctl_taccountownertype',
        'taccount pattern suffix': 'bctl_taccountpatternsuffix',
        'taccount pattern': 'bctl_taccountpattern',
        'taccount patterns': 'bctl_taccountpattern',
        'taccount type': 'bctl_taccounttype',
        'taccount types': 'bctl_taccounttype',
        't-account type': 'bctl_taccounttype',
        't-account types': 'bctl_taccounttype',
        'tax status': 'bctl_taxstatus',
        'tax statuses': 'bctl_taxstatus',
        'threshold override type': 'bctl_thresholdoverridetype',
        'threshold override types': 'bctl_thresholdoverridetype',
        'transaction row type': 'bctl_transactionrowtypes_ext',
        'transaction row types': 'bctl_transactionrowtypes_ext',
        'transaction types': 'bctl_transaction',
        'transfer reason': 'bctl_transferreason',
        'transfer reasons': 'bctl_transferreason',
        'trouble ticket status': 'bctl_troubleticketstatus',
        'trouble ticket statuses': 'bctl_troubleticketstatus',
        'trouble ticket type': 'bctl_troubletickettype',
        'trouble ticket types': 'bctl_troubletickettype',
        'unit of distance': 'bctl_unitofdistance',
        'user role': 'bctl_userrole',
        'user roles': 'bctl_userrole',
        'uw company': 'bctl_uwcompany',
        'uw companies': 'bctl_uwcompany',
        'underwriting company': 'bctl_uwcompany',
        'underwriting companies': 'bctl_uwcompany',
        'vacation status': 'bctl_vacationstatustype',
        'vacation statuses': 'bctl_vacationstatustype',
        'validation issue type': 'bctl_validationissuetype',
        'validation issue types': 'bctl_validationissuetype',
        'venue type': 'bctl_venuetype',
        'venue types': 'bctl_venuetype',
        'void reason': 'bctl_voidreason',
        'void reasons': 'bctl_voidreason',
        'weekdays': 'bctl_weekdays',
        'workflow action type': 'bctl_workflowactiontype',
        'workflow action types': 'bctl_workflowactiontype',
        'workflow active state': 'bctl_workflowactivestate',
        'workflow active states': 'bctl_workflowactivestate',
        'workflow state': 'bctl_workflowstate',
        'workflow states': 'bctl_workflowstate',
        'workflow trigger key': 'bctl_workflowtriggerkey',
        'workflow trigger keys': 'bctl_workflowtriggerkey',
        'workflow types': 'bctl_workflow',
        'work item set state': 'bctl_workitemsetstate',
        'work item status type': 'bctl_workitemstatustype',
        'writeoff channel': 'bctl_writeoffchannel',
        'writeoff channels': 'bctl_writeoffchannel',
        'writeoff reason': 'bctl_writeoffreason',
        'writeoff reasons': 'bctl_writeoffreason',
        'write-off reason': 'bctl_writeoffreason',
        'write-off reasons': 'bctl_writeoffreason',
        'writeoff reversal reason': 'bctl_writeoffreversalreason',
        'writeoff reversal reasons': 'bctl_writeoffreversalreason',
        'writeoff type': 'bctl_writeofftype',
        'writeoff types': 'bctl_writeofftype',
        'write-off type': 'bctl_writeofftype',
        'write-off types': 'bctl_writeofftype',
    }
    # Dedicated Policy Type & Code Lookup (bctl_hopolicytype_hoe) for TFPA / TWIA / All
    if any(k in p for k in ('policy type', 'policy types', 'hopolicytype')) and not any(k in p for k in ('expir', 'renew', 'autopay', 'delinquen', 'invoice', 'balance', 'payment request', 'disburse')):
        wants_tfpa_pt = any(k in p for k in ('tfpa', 'fair plan'))
        wants_twia_pt = any(k in p for k in ('twia', 'windstorm'))
        if wants_tfpa_pt and not wants_twia_pt:
            return {
                "sql": """SELECT
  id,
  typecode AS policy_type_code,
  name AS policy_type_name,
  description
FROM bctl_hopolicytype_hoe
WHERE retired = 0
  AND UPPER(typecode) NOT LIKE 'TW%'
ORDER BY id ASC;""",
                "explanation": "Retrieves all TFPA policy types and typecodes (HO3, HO4, HO6, DP2) from Guidewire typelist bctl_hopolicytype_hoe.",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }
        elif wants_twia_pt and not wants_tfpa_pt:
            return {
                "sql": """SELECT
  id,
  typecode AS policy_type_code,
  name AS policy_type_name,
  description
FROM bctl_hopolicytype_hoe
WHERE retired = 0
  AND UPPER(typecode) LIKE 'TW%'
ORDER BY id ASC;""",
                "explanation": "Retrieves all TWIA policy types and typecodes (TWRD, TWRP, TWRC, TWRM) from Guidewire typelist bctl_hopolicytype_hoe.",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }
        else:
            return {
                "sql": """SELECT
  id,
  typecode AS policy_type_code,
  name AS policy_type_name,
  description
FROM bctl_hopolicytype_hoe
WHERE retired = 0
ORDER BY id ASC;""",
                "explanation": "Retrieves all TFPA and TWIA policy types and typecodes from Guidewire typelist bctl_hopolicytype_hoe.",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }

    # Dedicated Cancellation Reason Lookup (stored as free-text VARCHAR on bc_policyperiod.cancelreason)
    if any(k in p for k in ('cancellation reason', 'cancellation reasons', 'cancel reason', 'cancel reasons')) and not any(k in p for k in ('policy number', 'policies that', 'policy that', 'last month', 'last 3')):
        return {
            "sql": """SELECT
  pp.cancelreason AS cancellation_reason,
  COUNT(*) AS policy_count
FROM bc_policyperiod pp
JOIN bctl_policycancelstatus pcs ON pcs.id = pp.cancelstatus
WHERE pp.retired = 0
  AND LOWER(pcs.typecode) = 'canceled'
  AND pp.cancelreason IS NOT NULL
GROUP BY pp.cancelreason
ORDER BY policy_count DESC
LIMIT 50;""",
            "explanation": "Retrieves all distinct cancellation reasons present on canceled policy periods in bc_policyperiod (BillingCenter stores cancelreason as text rather than a bctl_ typelist).",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    if any(k in p for k in ('show', 'list', 'what are', 'display', 'get', 'view')) and not any(k in p for k in ('policy', 'policies', 'invoice', 'invoices', 'due', 'balance', 'join', 'which has')):
        for phrase, bctl_tbl in typelist_phrase_map.items():
            if phrase in p:
                return {
                    "sql": f"SELECT id, typecode, name, description, priority, retired FROM {bctl_tbl} ORDER BY priority ASC, id ASC;",
                    "explanation": f"Retrieves all valid typecodes and definitions from Guidewire typelist {bctl_tbl}.",
                    "confidence": "high",
                    "insufficientInfo": None,
                    "suggestedChartType": "table"
                }

    # 1. Autopay / Auto-Draft Policies
    is_autopay = not any(k in p for k in ('renew', 'renewal', 'expir', 'invoice', 'invoices', 'billed', 'code', 'codes', 'reason', 'reasons', 'typelist', 'lookup', 'payment request', 'payment requests', 'draft date', 'draftdate', 'requestdate')) and not re.search(r'\bpr\b', p) and (
        'autopay' in p or 'auto pay' in p or 'auto-pay' in p or 'autodraft' in p or 'auto draft' in p or
        ('draft' in p and any(k in p for k in ('policy', 'policies', 'payment plan')))
    )
    if is_autopay:
        is_no_autopay = any(k in p for k in ('not on autopay', 'no autopay', 'without autopay', 'disabled', 'not autopay'))
        status_desc = "disabled (not enrolled)" if is_no_autopay else "enabled for autopay/auto-draft"

        wants_tfpa = 'tfpa' in p or 'fair plan' in p
        wants_twia = 'twia' in p or 'windstorm' in p
        where_conds = [
            "pp.retired = 0",
            "CAST(pp.policyperexpirdate AS DATE) > CURRENT_DATE"
        ]
        uw_join = "LEFT JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id"
        company_label = "TWIA & TFPA"
        if wants_tfpa and not wants_twia:
            uw_join = "JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id"
            where_conds.append("(LOWER(uw.name) LIKE '%fair plan%' OR LOWER(uw.description) LIKE '%tfpa%' OR uw.typecode = '1001_00001')")
            company_label = "TFPA"
        elif wants_twia and not wants_tfpa:
            uw_join = "JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id"
            where_conds.append("(LOWER(uw.name) LIKE '%windstorm%' OR LOWER(uw.description) LIKE '%twia%' OR uw.typecode = '2001_00001')")
            company_label = "TWIA"

        if is_no_autopay:
            pi_joins = """LEFT JOIN bc_paymentinstrument pi ON pi.id = inv.overridingpaymentinstrumentid AND pi.retired = 0
LEFT JOIN bctl_paymentmethod pm ON pm.id = pi.paymentmethod"""
            where_conds.append("(inv.overridingpaymentinstrumentid IS NULL OR LOWER(pm.typecode) = 'responsive' OR pi.active_ext = false)")
        else:
            pi_joins = """JOIN bc_paymentinstrument pi ON pi.id = inv.overridingpaymentinstrumentid AND pi.retired = 0
JOIN bctl_paymentmethod pm ON pm.id = pi.paymentmethod"""
            where_conds.extend([
                "LOWER(pm.typecode) != 'responsive'",
                "(pi.active_ext IS NULL OR pi.active_ext = true)",
                "(pi.onetimeuse_ext IS NULL OR pi.onetimeuse_ext = false)",
            ])

        where_sql = "\n  AND ".join(where_conds)
        return {
            "sql": f"""SELECT DISTINCT 
  pp.policynumber,
  ba.accountnumber,
  uw.name AS uw_company,
  COALESCE(pm.name, 'None / Manual') AS payment_method,
  pp.policypereffdate AS effective_date,
  pp.policyperexpirdate AS expiration_date,
  pln.name AS payment_plan
FROM bc_invoicestream inv
JOIN bc_policy bp ON inv.policyid = bp.id
JOIN bc_policyperiod pp ON bp.id = pp.policyid
JOIN bc_account ba ON bp.accountid = ba.id
{pi_joins}
{uw_join}
LEFT JOIN bc_plan pln ON pp.paymentplanid = pln.id
WHERE inv.retired = 0
  AND {where_sql}
ORDER BY pp.policyperexpirdate DESC
LIMIT {limit};""",
            "explanation": f"Retrieves active {company_label} policies with autopay {status_desc} joined with bc_invoicestream, bc_paymentinstrument, bctl_paymentmethod, bctl_uwcompany, bc_policy, bc_policyperiod, bc_account, and bc_plan.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 2. Grace Period Ends / Notice of Cancellation (NOC) — only for grace period / NOC / future delinquency starting tomorrow
    has_delinq_kw = any(d in p for d in ('delinquen', 'deliquen'))
    is_noc = (
        'grace period' in p or 'noc' in p or
        ('cancellation' in p and any(k in p for k in ('notice', 'document', 'send'))) or
        (has_delinq_kw and any(k in p for k in ('grace', 'tomorrow', 'noc')))
    )
    if is_noc:
        noc_dates = _parse_explicit_dates(p)
        if noc_dates:
            d1 = noc_dates[0]
            noc_date_cond = f"CAST(bi.paymentduedate AS DATE) = DATE '{d1}' - INTERVAL '3' DAY"
            noc_desc = f"on {d1} (unpaid invoice due date 3 days prior to {d1})"
        else:
            noc_date_cond = "CAST(bi.paymentduedate AS DATE) = CURRENT_DATE - INTERVAL '3' DAY"
            noc_desc = "tomorrow (unpaid invoice due date was 3 days ago)"
        return {
            "sql": f"""SELECT DISTINCT
  pp.policynumber,
  bi.invoicenumber,
  bi.amountdue,
  ba.accountnumber,
  ba.accountname,
  bi.paymentduedate
FROM bc_invoice bi
JOIN bc_account ba ON ba.id = bi.accountid
JOIN bc_policy bp ON bp.accountid = ba.id
JOIN bc_policyperiod pp ON pp.policyid = bp.id
WHERE {noc_date_cond}
  AND bi.amountdue > 0
ORDER BY bi.amountdue DESC
LIMIT {limit};""",
            "explanation": f"Retrieves policies and accounts where delinquency is starting / grace period is ending {noc_desc} with amountdue > 0, joined across bc_invoice, bc_account, bc_policy, and bc_policyperiod.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 2.1 Delinquent Policies / Entered or Started Delinquency (via bc_delinquencyprocess + typelist typecodes)
    is_delinquent_policy = (
        (
            (has_delinq_kw or 'past due' in p)
            and any(k in p for k in ('policy', 'policies', 'period', 'open'))
        )
        or (
            has_delinq_kw
            and not any(k in p for k in ('account', 'accounts', 'typelist', 'typecode'))
        )
    ) and not any(k in p for k in ('invoice', 'invoices'))
    if is_delinquent_policy:
        explicit_dates = _parse_explicit_dates(p)
        days_match = re.search(r'(\d+)\s*days?', p)
        months_match = re.search(r'(\d+)\s*months?', p)

        # Closed delinquency process (e.g., "policy which had delinquency opened and got closed in last 30 days")
        is_policy_closed_phrase = (
            bool(re.search(r'\b(?:policy|policies|period)\s+(?:that\s+)?(?:was|were|is|are|got)?\s*closed\b', p))
            or 'closed policy' in p or 'closed policies' in p or 'prior' in p
        )
        if 'closed' in p and not is_policy_closed_phrase:
            dclose_where = [
                "dp.retired = 0",
                "pp.retired = 0",
                "LOWER(dps.typecode) = 'closed'",
                "dp.closedate IS NOT NULL"
            ]
            dclose_desc = "policies whose delinquency process was opened and closed"
            if len(explicit_dates) >= 2:
                d1, d2 = explicit_dates[0], explicit_dates[1]
                dclose_where.append(f"dp.closedate >= TIMESTAMP '{d1} 00:00:00'")
                dclose_where.append(f"dp.closedate < DATE '{d2}' + INTERVAL '1' DAY")
                dclose_desc += f" between {d1} and {d2}"
            elif len(explicit_dates) == 1:
                d1 = explicit_dates[0]
                dclose_where.append(f"dp.closedate >= TIMESTAMP '{d1} 00:00:00'")
                dclose_where.append(f"dp.closedate < DATE '{d1}' + INTERVAL '1' DAY")
                dclose_desc += f" on {d1}"
            elif days_match:
                d_val = days_match.group(1)
                dclose_where.append(f"dp.closedate >= CURRENT_DATE - INTERVAL '{d_val}' DAY")
                dclose_desc += f" in the last {d_val} days"
            elif months_match:
                m_val = months_match.group(1)
                dclose_where.append(f"dp.closedate >= CURRENT_DATE - INTERVAL '{m_val}' MONTH")
                dclose_desc += f" in the last {m_val} months"
            elif any(k in p for k in ('last month', 'previous month', 'past month')):
                dclose_where.append("dp.closedate >= DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '1' MONTH")
                dclose_where.append("dp.closedate < DATE_TRUNC('month', CURRENT_DATE)")
                dclose_desc += " last month"
            elif 'this month' in p or 'current month' in p:
                dclose_where.append("dp.closedate >= DATE_TRUNC('month', CURRENT_DATE)")
                dclose_desc += " this month"

            dc_select = [
                "pp.policynumber",
                "pp.termnumber",
                "a.accountnumber",
                "a.accountname",
            ]
            dc_joins = []
            wants_twia_dc = any(k in p for k in ('twia', 'windstorm'))
            wants_tfpa_dc = any(k in p for k in ('tfpa', 'fair plan'))
            if wants_twia_dc and not wants_tfpa_dc:
                dc_select.append("uw.name AS uw_company")
                dc_joins.append("JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id")
                dclose_where.append("(LOWER(uw.name) LIKE '%windstorm%' OR LOWER(uw.description) LIKE '%twia%' OR uw.typecode = '2001_00001')")
                dclose_desc = "TWIA " + dclose_desc
            elif wants_tfpa_dc and not wants_twia_dc:
                dc_select.append("uw.name AS uw_company")
                dc_joins.append("JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id")
                dclose_where.append("(LOWER(uw.name) LIKE '%fair plan%' OR LOWER(uw.description) LIKE '%tfpa%' OR uw.typecode = '1001_00001')")
                dclose_desc = "TFPA " + dclose_desc

            dc_select.extend([
                "dps.name AS delinquency_status",
                "dr.name AS delinquency_reason",
                "dp.startdate AS delinquency_start_date",
                "dp.closedate AS delinquency_close_date",
                "dp.exitdate AS delinquency_exit_date",
                "dp.amount AS delinquent_amount",
                "pcs.name AS policy_cancel_status",
            ])
            dc_select_sql = ",\n  ".join(dc_select)
            dc_joins_sql = ("\n" + "\n".join(dc_joins)) if dc_joins else ""
            dc_where_sql = "\n  AND ".join(dclose_where)

            return {
                "sql": f"""SELECT
  {dc_select_sql}
FROM bc_delinquencyprocess dp
JOIN bctl_delinquencyprocessstatus dps ON dps.id = dp.status
JOIN bc_policyperiod pp ON pp.id = dp.policyperiodid
LEFT JOIN bc_account a ON a.id = dp.accountid
LEFT JOIN bctl_delinquencyreason dr ON dr.id = dp.reason
LEFT JOIN bctl_policycancelstatus pcs ON pcs.id = pp.cancelstatus{dc_joins_sql}
WHERE {dc_where_sql}
ORDER BY dp.closedate DESC
LIMIT {limit};""",
                "explanation": f"Retrieves {dclose_desc} from bc_delinquencyprocess (bctl_delinquencyprocessstatus typecode = 'closed') joined with bc_policyperiod and bc_account.",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }

        # Closed policies with prior delinquency (e.g., "policies closed in last 30 days which were delinquent prior")
        if 'closed' in p and any(k in p for k in ('policy', 'policies', 'period')):
            close_where = [
                "pp.retired = 0",
                "dp.retired = 0",
                "LOWER(cls.typecode) = 'closed'",
                "dp.startdate <= pp.closedate"
            ]
            close_desc = "closed policies with prior delinquency"
            if len(explicit_dates) >= 2:
                d1, d2 = explicit_dates[0], explicit_dates[1]
                close_where.append(f"pp.closedate >= TIMESTAMP '{d1} 00:00:00'")
                close_where.append(f"pp.closedate < DATE '{d2}' + INTERVAL '1' DAY")
                close_desc = f"policies closed between {d1} and {d2} with prior delinquency"
            elif len(explicit_dates) == 1:
                d1 = explicit_dates[0]
                close_where.append(f"pp.closedate >= TIMESTAMP '{d1} 00:00:00'")
                close_where.append(f"pp.closedate < DATE '{d1}' + INTERVAL '1' DAY")
                close_desc = f"policies closed on {d1} with prior delinquency"
            elif days_match:
                d_val = days_match.group(1)
                close_where.append(f"pp.closedate >= CURRENT_DATE - INTERVAL '{d_val}' DAY")
                close_desc = f"policies closed in the last {d_val} days with prior delinquency"
            elif months_match:
                m_val = months_match.group(1)
                close_where.append(f"pp.closedate >= CURRENT_DATE - INTERVAL '{m_val}' MONTH")
                close_desc = f"policies closed in the last {m_val} months with prior delinquency"
            elif any(k in p for k in ('last month', 'previous month', 'past month')):
                close_where.append("pp.closedate >= DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '1' MONTH")
                close_where.append("pp.closedate < DATE_TRUNC('month', CURRENT_DATE)")
                close_desc = "policies closed last month with prior delinquency"
            elif 'this month' in p or 'current month' in p:
                close_where.append("pp.closedate >= DATE_TRUNC('month', CURRENT_DATE)")
                close_desc = "policies closed this month with prior delinquency"

            close_select = [
                "pp.policynumber",
                "pp.termnumber",
                "a.accountnumber",
                "a.accountname",
            ]
            close_joins = []
            wants_twia_c = any(k in p for k in ('twia', 'windstorm'))
            wants_tfpa_c = any(k in p for k in ('tfpa', 'fair plan'))
            if wants_twia_c and not wants_tfpa_c:
                close_select.append("uw.name AS uw_company")
                close_joins.append("JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id")
                close_where.append("(LOWER(uw.name) LIKE '%windstorm%' OR LOWER(uw.description) LIKE '%twia%' OR uw.typecode = '2001_00001')")
                close_desc = "TWIA " + close_desc
            elif wants_tfpa_c and not wants_twia_c:
                close_select.append("uw.name AS uw_company")
                close_joins.append("JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id")
                close_where.append("(LOWER(uw.name) LIKE '%fair plan%' OR LOWER(uw.description) LIKE '%tfpa%' OR uw.typecode = '1001_00001')")
                close_desc = "TFPA " + close_desc

            close_select.extend([
                "cls.name AS closure_status",
                "pp.closedate AS policy_close_date",
                "pcs.name AS cancel_status",
                "dps.name AS delinquency_status",
                "dr.name AS delinquency_reason",
                "dp.startdate AS delinquency_start_date",
                "dp.closedate AS delinquency_close_date",
                "dp.amount AS delinquent_amount",
            ])
            c_select_sql = ",\n  ".join(close_select)
            c_joins_sql = ("\n" + "\n".join(close_joins)) if close_joins else ""
            c_where_sql = "\n  AND ".join(close_where)

            return {
                "sql": f"""SELECT DISTINCT
  {c_select_sql}
FROM bc_policyperiod pp
JOIN bctl_policyclosurestatus cls ON cls.id = pp.closurestatus
JOIN bc_delinquencyprocess dp ON dp.policyperiodid = pp.id
JOIN bc_policy bp ON bp.id = pp.policyid
LEFT JOIN bc_account a ON a.id = bp.accountid
LEFT JOIN bctl_policycancelstatus pcs ON pcs.id = pp.cancelstatus
LEFT JOIN bctl_delinquencyprocessstatus dps ON dps.id = dp.status
LEFT JOIN bctl_delinquencyreason dr ON dr.id = dp.reason{c_joins_sql}
WHERE {c_where_sql}
ORDER BY pp.closedate DESC
LIMIT {limit};""",
                "explanation": f"Retrieves {close_desc} from bc_policyperiod (bctl_policyclosurestatus typecode = 'closed') joined with bc_delinquencyprocess.",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }

        select_cols = [
            "pp.policynumber",
            "pp.termnumber",
            "a.accountnumber",
            "a.accountname",
        ]
        extra_joins = []
        where_conds = [
            "dp.retired = 0",
            "pp.retired = 0"
        ]
        has_date_filter = False
        date_desc = "currently in active delinquency (Open or On Hold)"

        if len(explicit_dates) >= 2:
            d1, d2 = explicit_dates[0], explicit_dates[1]
            where_conds.append(f"dp.startdate >= TIMESTAMP '{d1} 00:00:00'")
            where_conds.append(f"dp.startdate < DATE '{d2}' + INTERVAL '1' DAY")
            date_desc = f"that entered delinquency between {d1} and {d2}"
            has_date_filter = True
        elif len(explicit_dates) == 1:
            d1 = explicit_dates[0]
            where_conds.append(f"dp.startdate >= TIMESTAMP '{d1} 00:00:00'")
            where_conds.append(f"dp.startdate < DATE '{d1}' + INTERVAL '1' DAY")
            date_desc = f"that entered delinquency on {d1}"
            has_date_filter = True
        elif 'today' in p:
            where_conds.append("dp.startdate >= CURRENT_DATE")
            where_conds.append("dp.startdate < CURRENT_DATE + INTERVAL '1' DAY")
            date_desc = "that entered delinquency today"
            has_date_filter = True
        elif 'yesterday' in p:
            where_conds.append("dp.startdate >= CURRENT_DATE - INTERVAL '1' DAY")
            where_conds.append("dp.startdate < CURRENT_DATE")
            date_desc = "that entered delinquency yesterday"
            has_date_filter = True
        elif days_match:
            d_val = days_match.group(1)
            where_conds.append(f"dp.startdate >= CURRENT_DATE - INTERVAL '{d_val}' DAY")
            date_desc = f"that entered delinquency in the last {d_val} days"
            has_date_filter = True
        elif months_match:
            m_val = months_match.group(1)
            where_conds.append(f"dp.startdate >= CURRENT_DATE - INTERVAL '{m_val}' MONTH")
            date_desc = f"that entered delinquency in the last {m_val} months"
            has_date_filter = True
        elif any(k in p for k in ('last month', 'previous month', 'past month')):
            where_conds.append("dp.startdate >= DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '1' MONTH")
            where_conds.append("dp.startdate < DATE_TRUNC('month', CURRENT_DATE)")
            date_desc = "that entered delinquency last month"
            has_date_filter = True
        elif 'this month' in p or 'current month' in p:
            where_conds.append("dp.startdate >= DATE_TRUNC('month', CURRENT_DATE)")
            date_desc = "that entered delinquency this month"
            has_date_filter = True

        # Only restrict to Open/On Hold when asking for currently delinquent (or no specific start date)
        if not has_date_filter or re.search(r'\b(currently|active|open|still)\b', p):
            where_conds.append("LOWER(dps.typecode) IN ('open', 'onhold')")

        # Optional delinquency process event filter (e.g., completed late fee, dunning letter, notice of intent, collections, writeoff)
        event_typecode = None
        event_label = None
        if any(k in p for k in ('late fee', 'late fees', 'latefee')):
            event_typecode = 'latefee'
            event_label = 'Late Fee'
        elif any(k in p for k in ('dunning letter 1', 'dunning 1', 'dunningletter1')):
            event_typecode = 'dunningletter1'
            event_label = 'Dunning Letter 1'
        elif any(k in p for k in ('dunning letter 2', 'dunning 2', 'dunningletter2')):
            event_typecode = 'dunningletter2'
            event_label = 'Dunning Letter 2'
        elif 'dunning' in p:
            event_typecode = 'dunning'
            event_label = 'Dunning Letter'
        elif any(k in p for k in ('intent to cancel', 'notice of intent')):
            event_typecode = 'cancellation'
            event_label = 'Notice of Intent To Cancel'
        elif 'cancelinpas' in p or 'cancellation request' in p:
            event_typecode = 'cancelinpas'
            event_label = 'Cancellation Request'
        elif 'collection' in p:
            event_typecode = 'collections'
            event_label = 'Collections'
        elif 'writeoff' in p or 'write-off' in p or 'write off' in p:
            event_typecode = 'writeoff'
            event_label = 'Writeoff'

        has_event_filter = event_typecode is not None or 'event' in p
        if has_event_filter:
            extra_joins.append("JOIN bc_delinquencyprocessevent dpe ON dpe.delinquencyprocessid = dp.id")
            extra_joins.append("JOIN bctl_delinquencyeventname den ON den.id = dpe.eventname")
            where_conds.append("dpe.retired = 0")
            if event_typecode == 'dunning':
                where_conds.append("LOWER(den.typecode) IN ('dunningletter1', 'dunningletter2')")
            elif event_typecode:
                where_conds.append(f"LOWER(den.typecode) = '{event_typecode}'")
            if any(k in p for k in ('not completed', 'incomplete', 'pending', 'uncompleted', 'upcoming')):
                where_conds.append("dpe.completiontime IS NULL")
                date_desc += f" with pending {event_label or 'delinquency'} events"
            elif any(k in p for k in ('completed', 'complete', 'finished', 'triggered', 'sent')):
                where_conds.append("dpe.completiontime IS NOT NULL")
                date_desc += f" with completed {event_label or 'delinquency'} events"
            elif event_label:
                date_desc += f" with {event_label} events"

        company_desc = ""
        wants_twia_d = any(k in p for k in ('twia', 'windstorm'))
        wants_tfpa_d = any(k in p for k in ('tfpa', 'fair plan'))
        if wants_twia_d and not wants_tfpa_d:
            select_cols.append("uw.name AS uw_company")
            extra_joins.append("JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id")
            where_conds.append("(LOWER(uw.name) LIKE '%windstorm%' OR LOWER(uw.description) LIKE '%twia%' OR uw.typecode = '2001_00001')")
            company_desc = "TWIA "
        elif wants_tfpa_d and not wants_twia_d:
            select_cols.append("uw.name AS uw_company")
            extra_joins.append("JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id")
            where_conds.append("(LOWER(uw.name) LIKE '%fair plan%' OR LOWER(uw.description) LIKE '%tfpa%' OR uw.typecode = '1001_00001')")
            company_desc = "TFPA "

        if has_event_filter:
            select_cols.extend([
                "dps.name AS delinquency_status",
                "den.name AS event_name",
                "dpe.exacttargetdate AS event_target_date",
                "dpe.completiontime AS event_completion_time",
                "dp.startdate AS delinquency_start_date",
                "dp.inceptiondate AS delinquency_inception_date",
                "dp.amount AS delinquent_amount",
            ])
            order_col = "dpe.completiontime DESC" if 'completed' in p or 'complete' in p else "dpe.exacttargetdate DESC"
        else:
            select_cols.extend([
                "dps.name AS delinquency_status",
                "dr.name AS delinquency_reason",
                "dpp.name AS delinquency_phase",
                "pcs.name AS policy_cancel_status",
                "dp.startdate AS delinquency_start_date",
                "dp.inceptiondate AS delinquency_inception_date",
                "dp.amount AS delinquent_amount",
                "pp.policypereffdate",
                "pp.policyperexpirdate",
            ])
            order_col = "dp.startdate DESC"
        select_sql = ",\n  ".join(select_cols)
        joins_sql = ("\n" + "\n".join(extra_joins)) if extra_joins else ""
        where_sql = "\n  AND ".join(where_conds)

        if has_event_filter:
            return {
                "sql": f"""SELECT
  {select_sql}
FROM bc_delinquencyprocess dp
JOIN bctl_delinquencyprocessstatus dps ON dps.id = dp.status
JOIN bc_policyperiod pp ON pp.id = dp.policyperiodid
LEFT JOIN bc_account a ON a.id = dp.accountid{joins_sql}
WHERE {where_sql}
ORDER BY {order_col}
LIMIT {limit};""",
                "explanation": f"Retrieves {company_desc}policies {date_desc} from bc_delinquencyprocess joined with bc_delinquencyprocessevent, bctl_delinquencyeventname, bc_policyperiod, and bc_account.",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }

        return {
            "sql": f"""SELECT
  {select_sql}
FROM bc_delinquencyprocess dp
JOIN bctl_delinquencyprocessstatus dps ON dps.id = dp.status
JOIN bc_policyperiod pp ON pp.id = dp.policyperiodid
LEFT JOIN bc_account a ON a.id = dp.accountid
LEFT JOIN bctl_delinquencyreason dr ON dr.id = dp.reason
LEFT JOIN bctl_delinquencyprocessphase dpp ON dpp.id = dp.phase
LEFT JOIN bctl_policycancelstatus pcs ON pcs.id = pp.cancelstatus{joins_sql}
WHERE {where_sql}
ORDER BY {order_col}
LIMIT {limit};""",
            "explanation": f"Retrieves {company_desc}policies {date_desc} from bc_delinquencyprocess joined with bc_policyperiod, bc_account, and delinquency/cancel status typelists.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 2.2 Delinquent Accounts & Accounts with Multiple Delinquency Events
    is_delinquent_account = (
        (has_delinq_kw or 'past due' in p) and
        any(k in p for k in ('account', 'accounts')) and
        not any(k in p for k in ('policy', 'policies', 'invoice', 'invoices'))
    )
    if is_delinquent_account:
        wants_multiple = bool(re.search(r'\b(multiple|more than|at least|repeat(?:ed)?|frequent)\b', p))
        min_count_match = re.search(r'(?:more than|at least|>=|>)\s*(\d+)', p)
        min_count = int(min_count_match.group(1)) if min_count_match else 1
        op = ">=" if 'at least' in p or '>=' in p else ">"

        if wants_multiple and 'event' in p:
            return {
                "sql": f"""SELECT
  a.accountnumber,
  a.accountname,
  COUNT(DISTINCT dp.id) AS delinquency_process_count,
  COUNT(dpe.id) AS total_event_count,
  COUNT(dpe.completiontime) AS completed_event_count,
  MAX(dp.startdate) AS latest_delinquency_date
FROM bc_account a
JOIN bc_delinquencyprocess dp ON dp.accountid = a.id
JOIN bc_delinquencyprocessevent dpe ON dpe.delinquencyprocessid = dp.id
WHERE a.retired = 0
  AND dp.retired = 0
  AND dpe.retired = 0
GROUP BY a.id, a.accountnumber, a.accountname
HAVING COUNT(dpe.id) {op} {min_count}
ORDER BY total_event_count DESC
LIMIT {limit};""",
                "explanation": f"Retrieves accounts with multiple delinquency events (COUNT(dpe.id) {op} {min_count}) across bc_account, bc_delinquencyprocess, and bc_delinquencyprocessevent.",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }

        if wants_multiple:
            return {
                "sql": f"""SELECT
  a.accountnumber,
  a.accountname,
  COUNT(dp.id) AS delinquency_count,
  MAX(dp.startdate) AS latest_delinquency_date
FROM bc_account a
JOIN bc_delinquencyprocess dp ON dp.accountid = a.id
WHERE a.retired = 0
  AND dp.retired = 0
GROUP BY a.id, a.accountnumber, a.accountname
HAVING COUNT(dp.id) {op} {min_count}
ORDER BY delinquency_count DESC
LIMIT {limit};""",
                "explanation": f"Retrieves accounts with multiple delinquency processes (COUNT(dp.id) {op} {min_count}) across bc_account and bc_delinquencyprocess.",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }

        return {
            "sql": f"""SELECT
  a.accountnumber,
  a.accountname,
  ds.name AS delinquency_status,
  acct_type.name AS account_type,
  a.updatetime
FROM bc_account a
JOIN bctl_delinquencystatus ds ON ds.id = a.delinquencystatus
LEFT JOIN bctl_accounttype acct_type ON acct_type.id = a.accounttype
WHERE a.retired = 0
  AND LOWER(ds.typecode) = 'delinquent'
ORDER BY a.updatetime DESC
LIMIT {limit};""",
            "explanation": "Retrieves all accounts currently in delinquency from bc_account joined with bctl_delinquencystatus (typecode = 'delinquent') and bctl_accounttype.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 3. General Billed Invoices / Policies by Billed Date (tomorrow, today, past N days, date range)
    has_explicit_date = bool(re.search(r'\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}', p))
    has_billed_date_context = (
        any(k in p for k in ('billed date', 'bill date', 'billing date', 'eventdate', 'event date')) or
        (
            any(k in p for k in ('invoice', 'invoices', 'policy', 'policies')) and
            'billed' in p and
            (has_explicit_date or any(k in p for k in ('tomorrow', 'today', 'yesterday', 'recent', 'past', 'last', 'days', 'between'))) and
            'status' not in p
        )
    )
    is_general_billed = has_billed_date_context and not any(k in p for k in ('autopay', 'auto pay', 'draft', 'aci', 'stream', 'instrument', 'planned', 'both', 'carried forward', 'written off'))
    if is_general_billed:
        past_days_match = re.search(r'(?:past|last)\s*(\d+)\s*days?', p)
        parsed_dates = _parse_explicit_dates(p)

        date_desc = "most recent billing dates"
        where_conds = [
            "bi.retired = 0",
            "pp.retired = 0"
        ]

        is_future_billed = any(k in p for k in ('will be billed', 'going to be billed', 'to be billed', 'scheduled to be billed', 'will bill', 'tomorrow'))
        if is_future_billed:
            where_conds.append("LOWER(ist.typecode) = 'planned'")

        if len(parsed_dates) >= 2:
            d1, d2 = parsed_dates[0], parsed_dates[1]
            where_conds.append(f"CAST(bi.eventdate AS DATE) BETWEEN DATE '{d1}' AND DATE '{d2}'")
            date_desc = f"billed between {d1} and {d2}"
        elif len(parsed_dates) == 1:
            d1 = parsed_dates[0]
            where_conds.append(f"CAST(bi.eventdate AS DATE) = DATE '{d1}'")
            date_desc = f"scheduled to be billed on {d1}" if is_future_billed else f"billed on {d1}"
        elif 'tomorrow' in p:
            where_conds.append("CAST(bi.eventdate AS DATE) = CURRENT_DATE + INTERVAL '1' DAY")
            date_desc = "scheduled to be billed tomorrow (eventdate = CURRENT_DATE + INTERVAL '1' DAY)"
        elif 'yesterday' in p:
            where_conds.append("CAST(bi.eventdate AS DATE) = CURRENT_DATE - INTERVAL '1' DAY")
            date_desc = "billed yesterday"
        elif 'today' in p:
            where_conds.append("CAST(bi.eventdate AS DATE) = CURRENT_DATE")
            date_desc = "billed today"
        elif past_days_match:
            days = past_days_match.group(1)
            where_conds.append(f"CAST(bi.eventdate AS DATE) >= CURRENT_DATE - INTERVAL '{days}' DAY")
            date_desc = f"billed in the past {days} days"
        else:
            where_conds.append("bi.eventdate IS NOT NULL")

        uw_col = ""
        uw_join = ""
        company_lbl = ""
        wants_tfpa_gb = 'tfpa' in p or 'fair plan' in p
        wants_twia_gb = 'twia' in p or 'windstorm' in p
        if wants_tfpa_gb and not wants_twia_gb:
            uw_col = ",\n  uw.name AS uw_company"
            uw_join = "\nJOIN bctl_uwcompany uw ON pp.uwcompany = uw.id"
            where_conds.append("(LOWER(uw.name) LIKE '%fair plan%' OR LOWER(uw.description) LIKE '%tfpa%' OR uw.typecode = '1001_00001')")
            company_lbl = "TFPA "
        elif wants_twia_gb and not wants_tfpa_gb:
            uw_col = ",\n  uw.name AS uw_company"
            uw_join = "\nJOIN bctl_uwcompany uw ON pp.uwcompany = uw.id"
            where_conds.append("(LOWER(uw.name) LIKE '%windstorm%' OR LOWER(uw.description) LIKE '%twia%' OR uw.typecode = '2001_00001')")
            company_lbl = "TWIA "

        where_sql = "WHERE " + "\n  AND ".join(where_conds)

        return {
            "sql": f"""SELECT DISTINCT
  pp.policynumber,
  bi.invoicenumber,
  ba.accountnumber,
  ba.accountname{uw_col},
  ist.name AS status,
  bi.amount AS billed_amount,
  bi.amountdue,
  bi.eventdate AS billed_date,
  bi.paymentduedate AS payment_due_date
FROM bc_invoice bi
JOIN bctl_invoicestatus ist ON ist.id = bi.status
JOIN bc_account ba ON ba.id = bi.accountid
JOIN bc_policy bp ON bp.accountid = ba.id
JOIN bc_policyperiod pp ON pp.policyid = bp.id{uw_join}
{where_sql}
ORDER BY bi.eventdate DESC
LIMIT {limit};""",
            "explanation": f"Retrieves {company_lbl}policies and invoices ({date_desc}) from bc_invoice (eventdate) joined with bctl_invoicestatus, bc_account, bc_policy, and bc_policyperiod.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 3.1 Policies / Invoices with AutoPay & Invoice Status / Bill Date
    is_invoice_autopay_billed = (
        ('invoice' in p or 'invoices' in p)
        and any(k in p for k in ('autopay', 'auto pay', 'auto-pay', 'autodraft', 'auto draft', 'aci', 'instrument'))
        and any(k in p for k in ('billed', 'due', 'planned', 'carried forward', 'written off', 'bill date', 'billing date', 'eventdate', 'status'))
    )
    if is_invoice_autopay_billed:
        explicit_inv_dates = _parse_explicit_dates(p)
        where_conds = [
            "inv.retired = 0",
            "pp.retired = 0"
        ]
        desc_parts = []

        # Invoice status filter (via bctl_invoicestatus typecodes)
        status_codes = []
        if 'billed' in p and not any(k in p for k in ('billed tomorrow', 'billed today', 'billed yesterday', 'billed between', 'billed on')):
            status_codes.append('billed')
        elif 'billed status' in p or 'status billed' in p or 'in billed' in p:
            status_codes.append('billed')
        if any(k in p for k in ('due status', 'status due', 'in due', 'due invoice', 'due invoices')):
            status_codes.append('due')
        if 'planned' in p:
            status_codes.append('planned')
        if 'carried forward' in p or 'carriedforward' in p:
            status_codes.append('carriedforward')
        if 'written off' in p or 'writtenoff' in p:
            status_codes.append('writtenoff')

        if len(status_codes) == 1:
            where_conds.append(f"LOWER(ist.typecode) = '{status_codes[0]}'")
            desc_parts.append(f"in '{status_codes[0]}' status")
        elif len(status_codes) > 1:
            codes_sql = ", ".join(f"'{c}'" for c in status_codes)
            where_conds.append(f"LOWER(ist.typecode) IN ({codes_sql})")
            desc_parts.append(f"in {', '.join(status_codes)} status")

        # Date filter
        if len(explicit_inv_dates) >= 2:
            d1, d2 = explicit_inv_dates[0], explicit_inv_dates[1]
            where_conds.append(f"inv.eventdate >= TIMESTAMP '{d1} 00:00:00'")
            where_conds.append(f"inv.eventdate < DATE '{d2}' + INTERVAL '1' DAY")
            desc_parts.append(f"billed between {d1} and {d2}")
        elif len(explicit_inv_dates) == 1:
            d1 = explicit_inv_dates[0]
            where_conds.append(f"inv.eventdate >= TIMESTAMP '{d1} 00:00:00'")
            where_conds.append(f"inv.eventdate < DATE '{d1}' + INTERVAL '1' DAY")
            desc_parts.append(f"billed on {d1}")
        elif 'tomorrow' in p:
            where_conds.append("CAST(inv.eventdate AS DATE) = CURRENT_DATE + INTERVAL '1' DAY")
            desc_parts.append("billed tomorrow")
        elif 'yesterday' in p:
            where_conds.append("CAST(inv.eventdate AS DATE) = CURRENT_DATE - INTERVAL '1' DAY")
            desc_parts.append("billed yesterday")
        elif 'today' in p:
            where_conds.append("CAST(inv.eventdate AS DATE) = CURRENT_DATE")
            desc_parts.append("billed today")

        # AutoPay filter (exclude Responsive, inactive, and one-time-use instruments)
        wants_no_ap = any(k in p for k in ('no autopay', 'without autopay', 'not on autopay', 'not autopay', 'autopay disabled', 'no auto pay', 'without auto pay', 'disabled'))
        if wants_no_ap:
            stream_joins = """LEFT JOIN bc_invoicestream AS stream ON stream.id = inv.invoicestreamid AND stream.retired = 0
LEFT JOIN bc_paymentinstrument AS pi ON pi.id = stream.overridingpaymentinstrumentid AND pi.retired = 0
LEFT JOIN bctl_paymentmethod AS pm ON pm.id = pi.paymentmethod"""
            where_conds.append("(stream.overridingpaymentinstrumentid IS NULL OR LOWER(pm.typecode) = 'responsive' OR pi.active_ext = false)")
            desc_parts.append("without AutoPay enabled")
        else:
            stream_joins = """JOIN bc_invoicestream AS stream ON stream.id = inv.invoicestreamid AND stream.retired = 0
JOIN bc_paymentinstrument AS pi ON pi.id = stream.overridingpaymentinstrumentid AND pi.retired = 0
JOIN bctl_paymentmethod AS pm ON pm.id = pi.paymentmethod"""
            where_conds.extend([
                "LOWER(pm.typecode) != 'responsive'",
                "(pi.active_ext IS NULL OR pi.active_ext = true)",
                "(pi.onetimeuse_ext IS NULL OR pi.onetimeuse_ext = false)",
            ])
            desc_parts.append("with active AutoPay enabled")

        # Underwriting company filter (TWIA / TFPA via real bctl_uwcompany values)
        wants_tfpa = 'tfpa' in p or 'fair plan' in p
        wants_twia = 'twia' in p or 'windstorm' in p
        uw_join = "LEFT JOIN bctl_uwcompany AS uw ON pp.uwcompany = uw.id"
        company_label = "TWIA & TFPA"
        if wants_tfpa and not wants_twia:
            uw_join = "JOIN bctl_uwcompany AS uw ON pp.uwcompany = uw.id"
            where_conds.append("(LOWER(uw.name) LIKE '%fair plan%' OR LOWER(uw.description) LIKE '%tfpa%' OR uw.typecode = '1001_00001')")
            company_label = "TFPA"
        elif wants_twia and not wants_tfpa:
            uw_join = "JOIN bctl_uwcompany AS uw ON pp.uwcompany = uw.id"
            where_conds.append("(LOWER(uw.name) LIKE '%windstorm%' OR LOWER(uw.description) LIKE '%twia%' OR uw.typecode = '2001_00001')")
            company_label = "TWIA"

        where_sql = "\n  AND ".join(where_conds)
        return {
            "sql": f"""SELECT DISTINCT
  pp.policynumber,
  pp.termnumber,
  a.accountnumber,
  a.accountname,
  uw.name AS uw_company,
  inv.invoicenumber,
  ist.name AS invoice_status,
  inv.eventdate AS bill_date,
  inv.paymentduedate AS due_date,
  inv.amountdue,
  COALESCE(pm.name, 'None / Manual') AS payment_method,
  pi.description AS autopay_instrument
FROM bc_invoice AS inv
JOIN bctl_invoicestatus AS ist ON ist.id = inv.status
{stream_joins}
JOIN bc_policy AS pol ON stream.policyid = pol.id
JOIN bc_policyperiod AS pp ON pp.policyid = pol.id
LEFT JOIN bc_account AS a ON pol.accountid = a.id
{uw_join}
WHERE {where_sql}
ORDER BY inv.eventdate DESC
LIMIT {limit};""",
            "explanation": f"Retrieves {company_label} policies with invoices ({', '.join(desc_parts)}) joined across bc_invoice, bctl_invoicestatus, bc_invoicestream, bc_paymentinstrument, bctl_paymentmethod, bc_policy, bc_policyperiod, and bctl_uwcompany.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 4. Lockbox Line Items / Remittance
    if any(k in p for k in ('lockbox', 'remittance', 'batch payment', 'guest pay', 'funding')):
        lb_df = _build_explicit_date_filter(p, "l.createtime")
        lb_where = f"\nWHERE {lb_df[0]}" if lb_df else ""
        lb_desc = f" ({lb_df[1]})" if lb_df else ""
        return {
            "sql": f"""SELECT 
  l.controlcode,
  l.sequencenumber,
  l.accountnumber,
  l.amountdue,
  l.amountpaid,
  COALESCE(ls.name, CAST(l.status AS VARCHAR)) AS status,
  pm.name AS payment_method,
  pss.name AS source_system,
  l.createtime,
  l.refnumberinternal
FROM bcx_lockboxlineitem_ext l
LEFT JOIN bctl_lockboxlineitemstatus_ext ls ON ls.id = l.status
LEFT JOIN bctl_paymentmethod pm ON pm.id = l.paymentmethod
LEFT JOIN bctl_paymentsourcesystem pss ON pss.id = l.sourcesystem{lb_where}
ORDER BY l.createtime DESC
LIMIT {limit};""",
            "explanation": f"Retrieves lockbox batch remittance line items{lb_desc} from bcx_lockboxlineitem_ext joined with bctl_lockboxlineitemstatus_ext, bctl_paymentmethod, and bctl_paymentsourcesystem.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 4.1 Disbursements & Policies with Disbursements
    if 'disburse' in p or 'disbursement' in p:
        disb_conds = []
        is_sent_or_awaiting = any(k in p for k in ('sent', 'awaiting', 'pending', 'awaiting approval'))
        if is_sent_or_awaiting:
            disb_conds.append("(LOWER(ds.name) IN ('sent', 'awaiting approval') OR d.status IN (2, 5))")
            status_desc = "with status 'Sent' or 'Awaiting Approval'"
        elif 'approved' in p:
            disb_conds.append("(LOWER(ds.name) = 'approved' OR d.status = 1)")
            status_desc = "with status 'Approved'"
        else:
            status_desc = "with associated policy, account, and status details"

        disb_date_col = "d.createtime" if 'created' in p else "d.duedate"
        disb_df = _build_explicit_date_filter(p, disb_date_col)
        if disb_df:
            disb_conds.append(disb_df[0])
            status_desc += f" {disb_df[1]}"
        status_filter = ("WHERE " + "\n  AND ".join(disb_conds)) if disb_conds else ""

        return {
            "sql": f"""SELECT DISTINCT 
  pp.policynumber,
  a.accountnumber,
  pp.termnumber,
  pp.policypereffdate AS effective_date,
  pp.policyperexpirdate AS expiration_date,
  d.disbursementnumber,
  d.amount AS disbursement_amount,
  COALESCE(ds.name, 'Approved') AS disbursement_status
FROM bc_account a
JOIN bc_disbursement d ON d.accountid = a.id
LEFT JOIN bctl_disbursementstatus ds ON ds.id = d.status
JOIN bc_policy pol ON pol.accountid = a.id
JOIN bc_policyperiod pp ON pp.policyid = pol.id
{status_filter}
ORDER BY d.amount DESC
LIMIT {limit};""",
            "explanation": f"Retrieves policies with disbursements ({status_desc}) joined with bc_disbursement, bc_account, bc_policy, and bc_policyperiod.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 4.2 Policy Expiration & Renewal Workflow
    if ('expir' in p or 'renew' in p) and any(k in p for k in ('policy', 'policies')):
        if any(k in p for k in ('workflow', 'stage', 'offer', 'timeline', 'milestone', 'outcome')):
            return {
                "sql": f"""SELECT 
  pp.policynumber, 
  a.accountnumber, 
  a.accountname, 
  pp.policypereffdate AS effective_date, 
  pp.policyperexpirdate AS expiration_date, 
  (CAST(pp.policyperexpirdate AS DATE) - INTERVAL '60' DAY) AS renewal_start_date, 
  (CAST(pp.policyperexpirdate AS DATE) - INTERVAL '35' DAY) AS offer_submitted_date, 
  CASE WHEN inv.overridingpaymentinstrumentid IS NOT NULL THEN 'AutoPay Enrolled - Auto Renews Effective' ELSE 'No AutoPay - Stays in Renewing Status' END AS renewal_outcome 
FROM bc_policyperiod pp 
JOIN bc_policy bp ON pp.policyid = bp.id 
JOIN bc_account a ON bp.accountid = a.id 
LEFT JOIN bc_invoicestream inv ON inv.policyid = bp.id 
WHERE pp.policyperexpirdate >= CURRENT_DATE 
ORDER BY pp.policyperexpirdate ASC 
LIMIT {limit};""",
                "explanation": "Calculates Guidewire renewal timeline milestones (60 days prior renewal start, 35 days prior offer submitted) and autopay outcome.",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }
        else:
            explicit_dates = _parse_explicit_dates(p)
            is_tomorrow = 'tomorrow' in p
            is_today = 'today' in p
            is_yesterday = 'yesterday' in p
            days_match = re.search(r'(\d+)\s*days?', p)

            if len(explicit_dates) >= 2:
                d1, d2 = explicit_dates[0], explicit_dates[1]
                date_filter = f"CAST(pp.policyperexpirdate AS DATE) BETWEEN DATE '{d1}' AND DATE '{d2}'"
                date_desc = f"expiring between {d1} and {d2}"
            elif len(explicit_dates) == 1:
                d1 = explicit_dates[0]
                if any(k in p for k in ('on or after', 'from', 'since')):
                    date_filter = f"CAST(pp.policyperexpirdate AS DATE) >= DATE '{d1}'"
                    date_desc = f"expiring on or after {d1}"
                elif 'after' in p:
                    date_filter = f"CAST(pp.policyperexpirdate AS DATE) > DATE '{d1}'"
                    date_desc = f"expiring after {d1}"
                elif any(k in p for k in ('on or before', 'through', 'until')):
                    date_filter = f"CAST(pp.policyperexpirdate AS DATE) <= DATE '{d1}'"
                    date_desc = f"expiring on or before {d1}"
                elif any(k in p for k in ('before', 'prior to')):
                    date_filter = f"CAST(pp.policyperexpirdate AS DATE) < DATE '{d1}'"
                    date_desc = f"expiring before {d1}"
                else:
                    date_filter = f"CAST(pp.policyperexpirdate AS DATE) = DATE '{d1}'"
                    date_desc = f"expiring on {d1}"
            elif is_tomorrow:
                date_filter = "CAST(pp.policyperexpirdate AS DATE) = CURRENT_DATE + INTERVAL '1' DAY"
                date_desc = "expiring tomorrow"
            elif is_today:
                date_filter = "CAST(pp.policyperexpirdate AS DATE) = CURRENT_DATE"
                date_desc = "expiring today"
            elif is_yesterday:
                date_filter = "CAST(pp.policyperexpirdate AS DATE) = CURRENT_DATE - INTERVAL '1' DAY"
                date_desc = "expired yesterday"
            elif days_match:
                d_val = days_match.group(1)
                is_range_phrase = any(k in p for k in ('within', 'next', 'coming', 'upcoming', 'under', 'less than'))
                is_exact_day = (
                    not is_range_phrase and (
                        bool(re.search(r'\b\d+\s*days?\s*(?:from|before|prior\s+to|away|out)\b', p))
                        or bool(re.search(r'\bin\s+\d+\s*days?\b', p))
                        or 'exactly' in p
                    )
                )
                if any(k in p for k in ('last', 'past', 'ago')):
                    date_filter = f"CAST(pp.policyperexpirdate AS DATE) BETWEEN (CURRENT_DATE - INTERVAL '{d_val}' DAY) AND CURRENT_DATE"
                    date_desc = f"expired in the last {d_val} days"
                elif is_exact_day:
                    date_filter = f"CAST(pp.policyperexpirdate AS DATE) = CURRENT_DATE + INTERVAL '{d_val}' DAY"
                    date_desc = f"expiring in {d_val} days (exactly {d_val} days from expiry)"
                else:
                    date_filter = f"CAST(pp.policyperexpirdate AS DATE) BETWEEN CURRENT_DATE AND (CURRENT_DATE + INTERVAL '{d_val}' DAY)"
                    date_desc = f"expiring in the next {d_val} days"
            elif 'month' in p and any(k in p for k in ('last', 'past', 'ago')):
                date_filter = "CAST(pp.policyperexpirdate AS DATE) BETWEEN (CURRENT_DATE - INTERVAL '30' DAY) AND CURRENT_DATE"
                date_desc = "expired in the last 30 days"
            elif 'month' in p and any(k in p for k in ('next', 'coming')):
                date_filter = "CAST(pp.policyperexpirdate AS DATE) BETWEEN CURRENT_DATE AND (CURRENT_DATE + INTERVAL '30' DAY)"
                date_desc = "expiring in the next 30 days"
            else:
                date_filter = "pp.policyperexpirdate >= CURRENT_DATE"
                date_desc = "with future expiration dates"

            select_cols = [
                "pp.policynumber",
                "pp.termnumber",
                "a.accountnumber",
                "a.accountname",
            ]
            extra_joins = [
                "JOIN bctl_policycancelstatus pcs ON pcs.id = pp.cancelstatus",
                "JOIN bctl_policyclosurestatus cls ON cls.id = pp.closurestatus",
            ]
            where_conds = [
                "pp.retired = 0",
                "LOWER(pcs.typecode) = 'open'",
                "LOWER(cls.typecode) IN ('open', 'openlocked')",
                "pp.termconfirmed = true",
                date_filter,
            ]
            desc_parts = [date_desc]

            # Underwriting company filter (TWIA / TFPA)
            wants_twia = any(k in p for k in ('twia', 'windstorm'))
            wants_tfpa = any(k in p for k in ('tfpa', 'fair plan'))
            if wants_twia and not wants_tfpa:
                select_cols.append("uw.name AS uw_company")
                extra_joins.append("JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id")
                where_conds.append("(LOWER(uw.name) LIKE '%windstorm%' OR LOWER(uw.description) LIKE '%twia%' OR uw.typecode = '2001_00001')")
                desc_parts.insert(0, "TWIA")
            elif wants_tfpa and not wants_twia:
                select_cols.append("uw.name AS uw_company")
                extra_joins.append("JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id")
                where_conds.append("(LOWER(uw.name) LIKE '%fair plan%' OR LOWER(uw.description) LIKE '%tfpa%' OR uw.typecode = '1001_00001')")
                desc_parts.insert(0, "TFPA")

            # Line of business / policy type filter (Homeowners, Commercial, Dwelling, Condo, Tenant)
            wants_homeowners = any(k in p for k in ('homeowner', 'homeowners', 'residential', 'ho3', 'ho-3'))
            wants_commercial = 'commercial' in p
            wants_dwelling = 'dwelling' in p
            wants_condo = any(k in p for k in ('condo', 'condominium'))
            wants_tenant = 'tenant' in p

            if wants_homeowners and not wants_commercial:
                select_cols.append("lob.name AS line_of_business")
                extra_joins.append("LEFT JOIN bctl_lobcode lob ON bp.lobcode = lob.id")
                where_conds.append("(LOWER(lob.name) LIKE '%homeowner%' OR LOWER(lob.typecode) LIKE '%homeowner%')")
                desc_parts.insert(0, "Homeowners")
            elif wants_commercial and not wants_homeowners:
                select_cols.append("lob.name AS line_of_business")
                extra_joins.append("LEFT JOIN bctl_lobcode lob ON bp.lobcode = lob.id")
                where_conds.append("(LOWER(lob.name) LIKE '%commercial%' OR LOWER(lob.typecode) LIKE '%commercial%')")
                desc_parts.insert(0, "Commercial")
            elif wants_dwelling:
                select_cols.append("pt.name AS policy_type")
                extra_joins.append("LEFT JOIN bctl_hopolicytype_hoe pt ON pp.policytype_ext = pt.id")
                where_conds.append("LOWER(pt.name) LIKE '%dwelling%'")
                desc_parts.insert(0, "Dwelling")
            elif wants_condo:
                select_cols.append("pt.name AS policy_type")
                extra_joins.append("LEFT JOIN bctl_hopolicytype_hoe pt ON pp.policytype_ext = pt.id")
                where_conds.append("LOWER(pt.name) LIKE '%condo%'")
                desc_parts.insert(0, "Condominium")
            elif wants_tenant:
                select_cols.append("pt.name AS policy_type")
                extra_joins.append("LEFT JOIN bctl_hopolicytype_hoe pt ON pp.policytype_ext = pt.id")
                where_conds.append("LOWER(pt.name) LIKE '%tenant%'")
                desc_parts.insert(0, "Tenant")

            # AutoPay / AutoDraft filter (Enabled vs Disabled/Not Enrolled)
            mentions_autopay = any(k in p for k in ('autopay', 'auto pay', 'auto-pay', 'autodraft', 'auto draft', 'auto-draft'))
            if mentions_autopay:
                wants_no_autopay = any(k in p for k in (
                    'no autopay', 'without autopay', 'not on autopay', 'not autopay', 'autopay disabled',
                    'no auto pay', 'without auto pay', 'no autodraft', 'without autodraft', 'not enrolled', 'disabled'
                ))
                if wants_no_autopay:
                    select_cols.append("COALESCE(pm.name, 'None / Manual') AS payment_method")
                    extra_joins.extend([
                        "LEFT JOIN bc_invoicestream inv ON inv.policyid = bp.id AND inv.retired = 0",
                        "LEFT JOIN bc_paymentinstrument pi ON pi.id = inv.overridingpaymentinstrumentid AND pi.retired = 0",
                        "LEFT JOIN bctl_paymentmethod pm ON pm.id = pi.paymentmethod",
                    ])
                    where_conds.append("(inv.overridingpaymentinstrumentid IS NULL OR LOWER(pm.typecode) = 'responsive' OR pi.active_ext = false)")
                    desc_parts.append("without AutoPay enabled")
                else:
                    select_cols.extend([
                        "pm.name AS payment_method",
                        "pi.description AS autopay_instrument",
                        "inv.autodraftaddeddate_ext AS autopay_added_date",
                    ])
                    extra_joins.extend([
                        "JOIN bc_invoicestream inv ON inv.policyid = bp.id AND inv.retired = 0",
                        "JOIN bc_paymentinstrument pi ON pi.id = inv.overridingpaymentinstrumentid AND pi.retired = 0",
                        "JOIN bctl_paymentmethod pm ON pm.id = pi.paymentmethod",
                    ])
                    where_conds.extend([
                        "LOWER(pm.typecode) != 'responsive'",
                        "(pi.active_ext IS NULL OR pi.active_ext = true)",
                        "(pi.onetimeuse_ext IS NULL OR pi.onetimeuse_ext = false)",
                    ])
                    desc_parts.append("with AutoPay enabled")

            select_cols.extend([
                "pp.policypereffdate",
                "pp.policyperexpirdate",
                "pcs.name AS cancel_status",
                "cls.name AS closure_status"
            ])
            select_sql = ", \n  ".join(select_cols)
            joins_sql = ("\n" + "\n".join(extra_joins)) if extra_joins else ""
            where_sql = "\n  AND ".join(where_conds)
            full_desc = " ".join(desc_parts)

            return {
                "sql": f"""SELECT DISTINCT 
  {select_sql} 
FROM bc_policyperiod pp 
JOIN bc_policy bp ON pp.policyid = bp.id 
LEFT JOIN bc_account a ON bp.accountid = a.id{joins_sql} 
WHERE {where_sql}
ORDER BY pp.policyperexpirdate ASC 
LIMIT {limit};""",
                "explanation": f"Retrieves active/open policy periods ({full_desc}) from bc_policyperiod joined with bctl_policycancelstatus (Open) and bctl_policyclosurestatus (Open/Open Locked).",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }

    # 4.2b Canceled / Cancelled Policies (Fast, Direct bc_policyperiod Query using Typelist Typecodes)
    if any(k in p for k in ('cancel', 'canceled', 'cancelled')) and any(k in p for k in ('policy', 'policies')) and not any(k in p for k in ('payment request', 'notice', 'noc', 'delinquen', 'typelist', 'typecode', 'reason code')):
        explicit_dates = _parse_explicit_dates(p)
        days_match = re.search(r'(\d+)\s*days?', p)
        months_match = re.search(r'(\d+)\s*months?', p)
        years_match = re.search(r'(\d+)\s*years?', p)
        where_conds = [
            "pp.retired = 0",
            "LOWER(pcs.typecode) = 'canceled'"
        ]
        desc_parts = ["canceled policies"]

        if len(explicit_dates) >= 2:
            d1, d2 = explicit_dates[0], explicit_dates[1]
            where_conds.append(f"pp.updatetime >= TIMESTAMP '{d1} 00:00:00'")
            where_conds.append(f"pp.updatetime < DATE '{d2}' + INTERVAL '1' DAY")
            desc_parts.append(f"between {d1} and {d2}")
        elif len(explicit_dates) == 1:
            d1 = explicit_dates[0]
            where_conds.append(f"pp.updatetime >= TIMESTAMP '{d1} 00:00:00'")
            where_conds.append(f"pp.updatetime < DATE '{d1}' + INTERVAL '1' DAY")
            desc_parts.append(f"on {d1}")
        elif months_match:
            m_val = months_match.group(1)
            where_conds.append(f"pp.updatetime >= CURRENT_DATE - INTERVAL '{m_val}' MONTH")
            desc_parts.append(f"in the last {m_val} months")
        elif any(k in p for k in ('last month', 'previous month', 'past month')):
            where_conds.append("pp.updatetime >= DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '1' MONTH")
            where_conds.append("pp.updatetime < DATE_TRUNC('month', CURRENT_DATE)")
            desc_parts.append("last month")
        elif 'this month' in p or 'current month' in p:
            where_conds.append("pp.updatetime >= DATE_TRUNC('month', CURRENT_DATE)")
            desc_parts.append("this month")
        elif years_match:
            y_val = years_match.group(1)
            where_conds.append(f"pp.updatetime >= CURRENT_DATE - INTERVAL '{y_val}' YEAR")
            desc_parts.append(f"in the last {y_val} years")
        elif 'last year' in p or 'past year' in p:
            where_conds.append("pp.updatetime >= CURRENT_DATE - INTERVAL '1' YEAR")
            desc_parts.append("in the last year")
        elif 'yesterday' in p:
            where_conds.append("pp.updatetime >= CURRENT_DATE - INTERVAL '1' DAY")
            where_conds.append("pp.updatetime < CURRENT_DATE")
            desc_parts.append("yesterday")
        elif 'today' in p:
            where_conds.append("pp.updatetime >= CURRENT_DATE")
            desc_parts.append("today")
        elif days_match:
            d_val = days_match.group(1)
            where_conds.append(f"pp.updatetime >= CURRENT_DATE - INTERVAL '{d_val}' DAY")
            desc_parts.append(f"in the last {d_val} days")

        # Cancellation reason / type filters
        if any(k in p for k in ('non pay', 'non-pay', 'nonpay', 'nonpayment', 'non-payment', 'unpaid premium', 'failure to pay')):
            where_conds.append("LOWER(pp.cancelreason) LIKE '%non%pay%'")
            desc_parts.append("due to non-payment of premium")
        elif any(k in p for k in ('insured request', 'customer request', 'policyholder request')):
            where_conds.append("LOWER(pp.cancelreason) LIKE '%insured%'")
            desc_parts.append("by insured request")
        elif 'underwrit' in p:
            where_conds.append("LOWER(pp.cancelreason) LIKE '%underwrit%'")
            desc_parts.append("for underwriting reasons")

        if 'flat' in p:
            where_conds.append("LOWER(ct.typecode) = 'flat'")
            desc_parts.append("(flat cancellation)")
        elif 'pro rata' in p or 'prorata' in p:
            where_conds.append("LOWER(ct.typecode) = 'prorata'")
            desc_parts.append("(pro rata cancellation)")
        elif 'short rate' in p or 'shortrate' in p:
            where_conds.append("LOWER(ct.typecode) = 'shortrate'")
            desc_parts.append("(short rate cancellation)")

        select_cols = [
            "pp.policynumber",
            "pp.termnumber",
            "a.accountnumber",
            "a.accountname",
        ]
        extra_joins = []
        wants_twia = any(k in p for k in ('twia', 'windstorm'))
        wants_tfpa = any(k in p for k in ('tfpa', 'fair plan'))
        if wants_twia and not wants_tfpa:
            select_cols.append("uw.name AS uw_company")
            extra_joins.append("JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id")
            where_conds.append("(LOWER(uw.name) LIKE '%windstorm%' OR LOWER(uw.description) LIKE '%twia%' OR uw.typecode = '2001_00001')")
            desc_parts.insert(0, "TWIA")
        elif wants_tfpa and not wants_twia:
            select_cols.append("uw.name AS uw_company")
            extra_joins.append("JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id")
            where_conds.append("(LOWER(uw.name) LIKE '%fair plan%' OR LOWER(uw.description) LIKE '%tfpa%' OR uw.typecode = '1001_00001')")
            desc_parts.insert(0, "TFPA")

        select_cols.extend([
            "pcs.name AS cancel_status",
            "pp.updatetime AS cancellation_date",
            "ct.name AS cancellation_type",
            "pp.cancelreason",
            "pp.policypereffdate",
            "pp.policyperexpirdate",
        ])
        select_sql = ",\n  ".join(select_cols)
        joins_sql = ("\n" + "\n".join(extra_joins)) if extra_joins else ""
        where_sql = "\n  AND ".join(where_conds)

        return {
            "sql": f"""SELECT
  {select_sql}
FROM bc_policyperiod pp
JOIN bctl_policycancelstatus pcs ON pcs.id = pp.cancelstatus
JOIN bc_policy bp ON pp.policyid = bp.id
LEFT JOIN bc_account a ON bp.accountid = a.id
LEFT JOIN bctl_cancellationtype ct ON ct.id = pp.cancellationtype{joins_sql}
WHERE {where_sql}
LIMIT {limit};""",
            "explanation": f"Retrieves {' '.join(desc_parts)} directly from bc_policyperiod joined with bctl_policycancelstatus (typecode = 'canceled'), bc_policy, bc_account, and bctl_cancellationtype.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 4.2c Policy Charges (VFF, Surcharge, Assessment, Fee, Tax, etc. via bc_charge + bc_chargepattern)
    if (
        ('vff' in p or 'volunteer fire' in p or ('charge' in p and any(k in p for k in ('policy', 'policies', 'surcharge', 'assessment', 'fee', 'tax', 'premium'))))
        and not any(k in p for k in ('payment request', 'disburse', 'typelist', 'typecode', 'charge pattern', 'charge category'))
    ):
        select_cols = [
            "pp.policynumber",
            "pp.termnumber",
            "a.accountnumber",
            "a.accountname",
        ]
        extra_joins = []
        where_conds = [
            "cp.retired = 0",
            "pp.retired = 0",
            "(c.reversed IS NULL OR c.reversed = false)",
        ]
        charge_desc = "charges"

        if 'vff' in p or 'volunteer fire' in p:
            where_conds.append(
                "(LOWER(cp.chargecode) LIKE '%vff%' OR LOWER(cp.chargename) LIKE '%vff%' OR LOWER(cp.chargename) LIKE '%volunteer fire%' OR LOWER(COALESCE(c.chargegroup, '')) LIKE '%vff%')"
            )
            charge_desc = "VFF charges"
        elif 'surcharge' in p:
            where_conds.append("(LOWER(cp.chargecode) LIKE '%surcharge%' OR LOWER(cp.chargename) LIKE '%surcharge%')")
            charge_desc = "surcharge charges"
        elif 'assessment' in p:
            where_conds.append("(LOWER(cc.typecode) = 'assessment' OR LOWER(cp.chargename) LIKE '%assessment%')")
            charge_desc = "assessment charges"
        elif 'tax' in p:
            where_conds.append("(LOWER(cc.typecode) = 'tax' OR LOWER(cp.chargename) LIKE '%tax%')")
            charge_desc = "tax charges"
        elif 'fee' in p:
            where_conds.append("(LOWER(cc.typecode) = 'fee' OR LOWER(cp.chargename) LIKE '%fee%')")
            charge_desc = "fee charges"

        ch_df = _build_explicit_date_filter(p, "c.chargedate")
        if ch_df:
            where_conds.append(ch_df[0])
            charge_desc += f" {ch_df[1]}"

        wants_twia_ch = any(k in p for k in ('twia', 'windstorm'))
        wants_tfpa_ch = any(k in p for k in ('tfpa', 'fair plan'))
        if wants_twia_ch and not wants_tfpa_ch:
            select_cols.append("uw.name AS uw_company")
            extra_joins.append("JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id")
            where_conds.append("(LOWER(uw.name) LIKE '%windstorm%' OR LOWER(uw.description) LIKE '%twia%' OR uw.typecode = '2001_00001')")
            charge_desc = "TWIA " + charge_desc
        elif wants_tfpa_ch and not wants_twia_ch:
            select_cols.append("uw.name AS uw_company")
            extra_joins.append("JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id")
            where_conds.append("(LOWER(uw.name) LIKE '%fair plan%' OR LOWER(uw.description) LIKE '%tfpa%' OR uw.typecode = '1001_00001')")
            charge_desc = "TFPA " + charge_desc

        select_cols.extend([
            "cp.chargecode",
            "cp.chargename",
            "cc.name AS charge_category",
            "c.chargegroup",
            "c.amount AS charge_amount",
            "c.chargedate AS charge_date",
            "pp.policypereffdate",
            "pp.policyperexpirdate",
        ])
        select_sql = ",\n  ".join(select_cols)
        joins_sql = ("\n" + "\n".join(extra_joins)) if extra_joins else ""
        where_sql = "\n  AND ".join(where_conds)

        return {
            "sql": f"""SELECT
  {select_sql}
FROM bc_chargepattern cp
JOIN bc_charge c ON c.chargepatternid = cp.id
JOIN bc_policyperiod pp ON pp.hiddentaccountcontainerid = c.taccountcontainerid
JOIN bc_policy bp ON bp.id = pp.policyid
LEFT JOIN bc_account a ON a.id = bp.accountid
LEFT JOIN bctl_chargecategory cc ON cc.id = cp.category{joins_sql}
WHERE {where_sql}
LIMIT {limit};""",
            "explanation": f"Retrieves policies with {charge_desc} from bc_chargepattern and bc_charge joined to bc_policyperiod via taccountcontainerid.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 4.2e History Events (bc_history joined with bctl_history subtype, bctl_historyeventtype, bctl_historytype, bc_account, bc_policyperiod)
    if 'history' in p and not any(k in p for k in ('typelist', 'typecode', 'history event type', 'history event types', 'history type', 'history types')):
        explicit_h_dates = _parse_explicit_dates(p)
        h_days_m = re.search(r'(\d+)\s*days?', p)
        h_where = []
        h_desc = "latest history events"

        wants_policy_level = any(k in p for k in ('policy level', 'policy-level', 'policy history', 'policyhistory'))
        wants_account_level = any(k in p for k in ('account level', 'account-level', 'account history', 'accounthistory'))
        wants_producer_level = any(k in p for k in ('producer level', 'producer-level', 'producer history', 'producerhistory'))

        if wants_policy_level:
            h_where.append("LOWER(hs.typecode) = 'policyhistory'")
            h_desc = "policy-level history events"
        elif wants_account_level:
            h_where.append("LOWER(hs.typecode) = 'accounthistory'")
            h_desc = "account-level history events"
        elif wants_producer_level:
            h_where.append("LOWER(hs.typecode) = 'producerhistory'")
            h_desc = "producer-level history events"

        if len(explicit_h_dates) >= 2:
            d1, d2 = explicit_h_dates[0], explicit_h_dates[1]
            h_where.append(f"h.eventtimestamp >= TIMESTAMP '{d1} 00:00:00'")
            h_where.append(f"h.eventtimestamp < DATE '{d2}' + INTERVAL '1' DAY")
            h_desc += f" between {d1} and {d2}"
        elif len(explicit_h_dates) == 1:
            d1 = explicit_h_dates[0]
            h_where.append(f"h.eventtimestamp >= TIMESTAMP '{d1} 00:00:00'")
            h_where.append(f"h.eventtimestamp < DATE '{d1}' + INTERVAL '1' DAY")
            h_desc += f" on {d1}"
        elif 'today' in p:
            h_where.append("h.eventtimestamp >= CURRENT_DATE")
            h_where.append("h.eventtimestamp < CURRENT_DATE + INTERVAL '1' DAY")
            h_desc += " added today"
        elif 'yesterday' in p:
            h_where.append("h.eventtimestamp >= CURRENT_DATE - INTERVAL '1' DAY")
            h_where.append("h.eventtimestamp < CURRENT_DATE")
            h_desc += " added yesterday"
        elif h_days_m:
            d_val = h_days_m.group(1)
            h_where.append(f"h.eventtimestamp >= CURRENT_DATE - INTERVAL '{d_val}' DAY")
            h_desc += f" from the last {d_val} days"

        h_where_sql = ("\nWHERE " + "\n  AND ".join(h_where)) if h_where else ""
        pp_join = "JOIN bc_policyperiod pp ON pp.id = h.policyperiodid" if wants_policy_level else "LEFT JOIN bc_policyperiod pp ON pp.id = h.policyperiodid"
        return {
            "sql": f"""SELECT
  pp.policynumber,
  pp.termnumber,
  a.accountnumber,
  hs.name AS history_level,
  het.name AS event_type,
  ht.name AS history_type,
  h.eventtimestamp,
  h.description,
  h.refnumber,
  h.amountext AS amount
FROM bc_history h
JOIN bctl_history hs ON hs.id = h.subtype
{pp_join}
LEFT JOIN bc_account a ON a.id = h.accountid
LEFT JOIN bctl_historyeventtype het ON het.id = h.eventtype
LEFT JOIN bctl_historytype ht ON ht.id = h.type{h_where_sql}
ORDER BY h.eventtimestamp DESC
LIMIT {limit};""",
            "explanation": f"Retrieves {h_desc} from bc_history joined with bctl_history (subtype), bctl_historyeventtype, bctl_historytype, bc_policyperiod, and bc_account.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 4.3 Payment Requests (Full Questionnaire Coverage: Questions 1 to 14)
    if 'payment request' in p or 'payment requests' in p or 'requestdate' in p or 'draftdate' in p:
        p_nums = re.sub(
            r'\b(one|two|three|four|five|six|seven|eight|nine|ten|fourteen|fifteen|thirty|sixty)\b',
            lambda m: {'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5',
                       'six': '6', 'seven': '7', 'eight': '8', 'nine': '9', 'ten': '10',
                       'fourteen': '14', 'fifteen': '15', 'thirty': '30', 'sixty': '60'}[m.group(1)],
            p
        )

        where_conds = ["pr.retired = 0"]
        desc_parts = []

        # 1. Status Filter
        prs_status = None
        if 'created status' in p or 'status created' in p or 'status as created' in p or 'status is created' in p:
            prs_status = 'Created'
        elif 'fixed' in p:
            prs_status = 'Fixed'
        elif 'drafted' in p or re.search(r'\bdraft(?:ed)?\s+status\b', p):
            prs_status = 'Drafted'
        elif 'canceled' in p or 'cancelled' in p:
            prs_status = 'Canceled'
        elif 'closed' in p:
            prs_status = 'Closed'
        elif re.search(r'\brequested\b', p):
            prs_status = 'Requested'
        elif 'created' in p and not any(k in p for k in ('created on', 'created today', 'created yesterday', 'created in')):
            prs_status = 'Created'

        if prs_status:
            status_map = {
                'Created': "(LOWER(prs.name) = 'created' OR LOWER(prs.typecode) = 'created')",
                'Requested': "(LOWER(prs.name) = 'requested' OR LOWER(prs.typecode) = 'requested')",
                'Drafted': "(LOWER(prs.name) = 'drafted' OR LOWER(prs.typecode) = 'drafted')",
                'Fixed': "(LOWER(prs.name) = 'fixed' OR LOWER(prs.typecode) = 'fixed')",
                'Closed': "(LOWER(prs.name) = 'closed' OR LOWER(prs.typecode) = 'closed')",
                'Canceled': "(LOWER(prs.name) IN ('canceled', 'cancelled') OR LOWER(prs.typecode) IN ('canceled', 'cancelled'))"
            }
            where_conds.append(status_map.get(prs_status, f"LOWER(prs.name) = '{prs_status.lower()}'"))
            desc_parts.append(f"with status '{prs_status}'")

        # 2. Payment Plan Filter
        plan_match = re.search(r'(\d+)\s*(?:payment\s+plan|pay\b)', p_nums)
        wants_4_pay = '4 payment plan' in p_nums or '4 pay' in p_nums or 'quarterly' in p or (plan_match and plan_match.group(1) == '4')
        wants_2_pay = '2 payment plan' in p_nums or '2 pay' in p_nums or 'semi-annual' in p or (plan_match and plan_match.group(1) == '2')
        wants_full_pay = 'full pay' in p or (plan_match and plan_match.group(1) == '1')
        wants_monthly = 'monthly' in p or (plan_match and plan_match.group(1) in ('10', '12'))
        has_plan = wants_4_pay or wants_2_pay or wants_full_pay or wants_monthly or 'payment plan' in p

        if wants_4_pay:
            where_conds.append("(pln.name LIKE '%4%Pay%' OR LOWER(pln.name) LIKE '%quarterly%')")
            desc_parts.append("on a 4 Pay payment plan")
        elif wants_2_pay:
            where_conds.append("(pln.name LIKE '%2%Pay%' OR LOWER(pln.name) LIKE '%semi%annual%')")
            desc_parts.append("on a 2 Pay payment plan")
        elif wants_full_pay:
            where_conds.append("pln.name LIKE '%Full Pay%'")
            desc_parts.append("on a Full Pay plan")
        elif wants_monthly:
            where_conds.append("pln.name LIKE '%Monthly%'")
            desc_parts.append("on a Monthly plan")

        # 3. Confirmation Number Filter
        without_conf = any(k in p for k in ('without confirmation', 'no confirmation', 'missing confirmation', 'without conf', 'no conf'))
        if without_conf:
            where_conds.append("(pr.confirmationnumber_ext IS NULL OR TRIM(pr.confirmationnumber_ext) = '' OR LOWER(pr.confirmationnumber_ext) = 'none')")
            desc_parts.append("without a confirmation number")

        # 4. Error / Integration Message Filter
        has_error = any(k in p for k in ('error message', 'error msg', 'integration message', 'failed', 'error in integration'))
        if has_error:
            where_conds.append("pr.errormessage_ext IS NOT NULL AND TRIM(pr.errormessage_ext) != ''")
            desc_parts.append("with an error message in Integration Message")

        # 5. Amount Filter
        gt_amt = re.search(r'(?:greater than|more than|above|over|>)\s*\$?(\d+(?:,\d+)*(?:\.\d+)?)', p_nums)
        lt_amt = re.search(r'(?:less than|below|under|<)\s*\$?(\d+(?:,\d+)*(?:\.\d+)?)', p_nums)
        if gt_amt:
            val = gt_amt.group(1).replace(',', '')
            where_conds.append(f"pr.amount > {val}")
            desc_parts.append(f"with amount > ${val}")
        elif lt_amt:
            val = lt_amt.group(1).replace(',', '')
            where_conds.append(f"pr.amount < {val}")
            desc_parts.append(f"with amount < ${val}")

        # 6. Date Filter
        within_days_m = re.search(r'(?:created\s+)?(?:in\s+the\s+last|in\s+past|within\s+the\s+last|within\s+last|in\s+last|past|last)\s*(\d+)\s*days?', p_nums)
        is_draft_date = any(k in p for k in ('draft date', 'draftdate', 'draft on', 'draft as', 'will draft', 'to draft', 'scheduled to draft')) or ('draft' in p and not any(k in p for k in ('drafted', 'draft status', 'autodraft', 'auto draft', 'auto-draft')))
        is_request_date = any(k in p for k in ('request date', 'requestdate'))
        is_due_date = any(k in p for k in ('due date', 'duedate'))
        is_draft_tomorrow = is_draft_date and 'tomorrow' in p
        explicit_pr_dates = _parse_explicit_dates(p)

        if is_draft_date:
            target_date_col, target_date_label = "pr.draftdate", "draft date"
        elif is_request_date:
            target_date_col, target_date_label = "pr.requestdate", "request date"
        elif is_due_date:
            target_date_col, target_date_label = "pr.duedate", "due date"
        else:
            target_date_col, target_date_label = "pr.createtime", "creation date"

        if is_draft_tomorrow:
            where_conds.append("pr.draftdate >= CURRENT_DATE + INTERVAL '1' DAY")
            where_conds.append("pr.draftdate < CURRENT_DATE + INTERVAL '2' DAY")
            desc_parts.append("scheduled to draft tomorrow")
        elif is_draft_date and 'today' in p:
            where_conds.append("pr.draftdate >= CURRENT_DATE")
            where_conds.append("pr.draftdate < CURRENT_DATE + INTERVAL '1' DAY")
            desc_parts.append("with draft date today")
        elif len(explicit_pr_dates) >= 2:
            d1, d2 = explicit_pr_dates[0], explicit_pr_dates[1]
            where_conds.append(f"{target_date_col} >= TIMESTAMP '{d1} 00:00:00'")
            where_conds.append(f"{target_date_col} < DATE '{d2}' + INTERVAL '1' DAY")
            desc_parts.append(f"with {target_date_label} between {d1} and {d2}")
        elif len(explicit_pr_dates) == 1:
            iso_d = explicit_pr_dates[0]
            where_conds.append(f"{target_date_col} >= TIMESTAMP '{iso_d} 00:00:00'")
            where_conds.append(f"{target_date_col} < DATE '{iso_d}' + INTERVAL '1' DAY")
            desc_parts.append(f"with {target_date_label} on {iso_d}")
        elif 'created today' in p or ('today' in p and 'created' in p):
            where_conds.append("(LOWER(prs.name) = 'created' OR LOWER(prs.typecode) = 'created')")
            where_conds.append("(CAST(i.eventdate AS DATE) = CURRENT_DATE OR CAST(pr.createtime AS DATE) = CURRENT_DATE OR CAST(pr.requestdate AS DATE) = CURRENT_DATE OR CAST(pr.statusdate AS DATE) = CURRENT_DATE)")
            desc_parts.append("in Created status for invoices billed today")
        elif 'created yesterday' in p or ('yesterday' in p and 'created' in p):
            where_conds.append("(LOWER(prs.name) = 'created' OR LOWER(prs.typecode) = 'created')")
            where_conds.append("(CAST(i.eventdate AS DATE) = CURRENT_DATE - INTERVAL '1' DAY OR CAST(pr.createtime AS DATE) = CURRENT_DATE - INTERVAL '1' DAY OR CAST(pr.requestdate AS DATE) = CURRENT_DATE - INTERVAL '1' DAY)")
            desc_parts.append("created yesterday")
        elif within_days_m:
            n_d = within_days_m.group(1)
            where_conds.append(f"(CAST(i.eventdate AS DATE) >= CURRENT_DATE - INTERVAL '{n_d}' DAY OR CAST(pr.createtime AS DATE) >= CURRENT_DATE - INTERVAL '{n_d}' DAY OR CAST(pr.requestdate AS DATE) >= CURRENT_DATE - INTERVAL '{n_d}' DAY)")
            desc_parts.append(f"created in the last {n_d} days")
        elif 'specific date' in p:
            where_conds.append(f"{target_date_col} IS NOT NULL")
            desc_parts.append(f"with a specific {target_date_label}")

        # 7. Payment Method & Underwriting Company Filter
        wants_pm = 'payment method' in p or 'associated payment method' in p or 'instrument' in p
        wants_twia_pr = any(k in p for k in ('twia', 'windstorm'))
        wants_tfpa_pr = any(k in p for k in ('tfpa', 'fair plan'))
        has_company_pr = (wants_twia_pr != wants_tfpa_pr)

        if wants_twia_pr and not wants_tfpa_pr:
            where_conds.append("(LOWER(uw.name) LIKE '%windstorm%' OR LOWER(uw.description) LIKE '%twia%' OR uw.typecode = '2001_00001')")
            desc_parts.insert(0, "for TWIA policies")
        elif wants_tfpa_pr and not wants_twia_pr:
            where_conds.append("(LOWER(uw.name) LIKE '%fair plan%' OR LOWER(uw.description) LIKE '%tfpa%' OR uw.typecode = '1001_00001')")
            desc_parts.insert(0, "for TFPA policies")

        # 8. Sorting
        if 'creation date' in p or 'createtime' in p or ('created' in p and 'descending' in p):
            order_by = "pr.createtime DESC"
        elif gt_amt or lt_amt:
            order_by = "pr.amount DESC"
        elif is_draft_date:
            order_by = "pr.draftdate ASC"
        else:
            order_by = "pr.requestdate DESC"

        # AutoPay / Invoice Stream filter (Responsive = Not Enrolled; Non-Responsive = Enrolled)
        wants_autopay = any(k in p for k in ('autopay', 'auto pay', 'auto-pay', 'autodraft', 'auto draft', 'invoice stream', 'invoicestream', 'overriding'))
        wants_no_ap_pr = any(k in p for k in ('no autopay', 'without autopay', 'not on autopay', 'not autopay', 'autopay disabled', 'disabled'))
        if wants_autopay:
            if wants_no_ap_pr:
                where_conds.append("(invs.overridingpaymentinstrumentid IS NULL OR LOWER(pm.typecode) = 'responsive' OR pi.active_ext = false)")
                desc_parts.append("without AutoPay enabled")
            else:
                where_conds.extend([
                    "invs.overridingpaymentinstrumentid IS NOT NULL",
                    "LOWER(pm.typecode) != 'responsive'",
                    "(pi.active_ext IS NULL OR pi.active_ext = true)",
                    "(pi.onetimeuse_ext IS NULL OR pi.onetimeuse_ext = false)",
                ])
                desc_parts.append("with active AutoPay enabled")

        # Joins and columns: modular - only add policy/stream/method if asked
        wants_policy = any(k in p for k in ('policy', 'policies', 'policynumber')) or has_company_pr
        needs_extended_joins = has_plan or wants_policy or wants_autopay or wants_pm

        conf_col = ",\n  pr.confirmationnumber_ext AS confirmation_number" if without_conf else ""
        err_col = ",\n  pr.errormessage_ext AS integration_message" if has_error else ""

        where_str = "\nWHERE " + "\n  AND ".join(where_conds) if where_conds else ""
        explanation_desc = f" ({', '.join(desc_parts)})" if desc_parts else ""

        if not needs_extended_joins:
            return {
                "sql": f"""SELECT DISTINCT
  pr.id AS payment_request_id,
  ba.accountnumber,
  ba.accountname,
  pr.amount,
  prs.name AS status{conf_col}{err_col},
  pr.createtime AS creation_date,
  pr.requestdate,
  pr.draftdate,
  pr.duedate
FROM bc_paymentrequest pr
JOIN bctl_paymentrequeststatus prs ON prs.id = pr.status
LEFT JOIN bc_account ba ON ba.id = pr.accountid
LEFT JOIN bc_invoice i ON i.id = pr.invoiceid{where_str}
ORDER BY {order_by}
LIMIT {limit};""",
                "explanation": f"Retrieves payment requests{explanation_desc} from bc_paymentrequest joined with bctl_paymentrequeststatus, bc_account, and bc_invoice.",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }

        plan_join = "\nLEFT JOIN bc_plan pln ON pp.paymentplanid = pln.id" if has_plan else ""
        plan_col = ",\n  pln.name AS payment_plan" if has_plan else ""
        uw_join = "\nJOIN bctl_uwcompany uw ON uw.id = pp.uwcompany" if has_company_pr else ""
        uw_col = ",\n  uw.name AS uw_company" if has_company_pr else ""
        needs_pm_join = wants_autopay or wants_pm
        pm_join = (
            "\nLEFT JOIN bc_paymentinstrument pi ON pi.id = COALESCE(invs.overridingpaymentinstrumentid, pr.paymentinstrumentid) AND pi.retired = 0"
            "\nLEFT JOIN bctl_paymentmethod pm ON pm.id = pi.paymentmethod"
        ) if needs_pm_join else ""
        pm_col = ",\n  COALESCE(pm.name, 'None / Manual') AS payment_method" if needs_pm_join else ""

        return {
            "sql": f"""SELECT DISTINCT
  pr.id AS payment_request_id,
  ba.accountnumber,
  ba.accountname,
  pp.policynumber{uw_col}{plan_col}{pm_col},
  i.invoicenumber,
  pr.amount,
  prs.name AS status{conf_col}{err_col},
  pr.createtime AS creation_date,
  pr.requestdate,
  pr.draftdate,
  pr.duedate
FROM bc_paymentrequest pr
JOIN bctl_paymentrequeststatus prs ON prs.id = pr.status
LEFT JOIN bc_account ba ON ba.id = pr.accountid
LEFT JOIN bc_invoice i ON i.id = pr.invoiceid
LEFT JOIN bc_invoicestream invs ON invs.id = COALESCE(pr.invoicestreamid, i.invoicestreamid)
JOIN bc_policy bp ON bp.id = invs.policyid
JOIN bc_policyperiod pp ON pp.policyid = bp.id AND pp.retired = 0{uw_join}{plan_join}{pm_join}{where_str}
ORDER BY {order_by}
LIMIT {limit};""",
            "explanation": f"Retrieves payment requests{explanation_desc} from bc_paymentrequest joined with bctl_paymentrequeststatus, bc_account, and bc_policyperiod.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 5. Policies by Line (Residential vs Commercial)
    if 'residential' in p and 'commercial' not in p and 'claim' not in p:
        return {
            "sql": f"""SELECT p.policynumber, p.status, p.effectivedate, pp.totalpremium, pp.underwritingcompany
FROM pc_policy p
JOIN pc_policyperiod pp ON p.id = pp.policy_id
WHERE p.productcode = 'Residential'
ORDER BY pp.totalpremium DESC
LIMIT {limit};""",
            "explanation": "Retrieves residential insurance policies with active premium amounts and underwriting entities.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    if 'commercial' in p and 'residential' not in p and 'claim' not in p:
        return {
            "sql": f"""SELECT p.policynumber, p.status, p.effectivedate, pp.totalpremium, pp.underwritingcompany
FROM pc_policy p
JOIN pc_policyperiod pp ON p.id = pp.policy_id
WHERE p.productcode = 'Commercial'
ORDER BY pp.totalpremium DESC
LIMIT {limit};""",
            "explanation": "Retrieves commercial insurance policies with premiums and underwriting details.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 6. Open Claims & Loss Cause
    if 'claim' in p and any(k in p for k in ('open', 'cause', 'damage', 'loss')):
        return {
            "sql": f"""SELECT c.claimnumber, c.losscause, c.status, c.lossdate, f.netincurred, f.totalreserves
FROM cc_claim c
LEFT JOIN cc_financials f ON c.id = f.claim_id
WHERE c.status = 'Open'
ORDER BY f.netincurred DESC
LIMIT {limit};""",
            "explanation": "Retrieves open claims with loss causes, loss dates, and net incurred financial totals.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "bar"
        }

    # 6.5 Standalone Payment Plans Catalog Lookup ("give me available payment plans", "give me available payment plans only", "what are types of payment plan available")
    if ('payment plan' in p or 'payment_plan' in p or 'bc_plan' in p) and not any(k in p for k in (
        'invoice', 'invoices', 'policy', 'policies', 'account', 'accounts',
        'planned', 'billed', 'due', 'written off', 'written-off', 'write off', 'carried forward', 'autopay', 'auto pay', 'autodraft'
    )):
        return {
            "sql": f"""SELECT
  pln.id,
  pln.name AS payment_plan,
  btp.typecode AS plan_subtype,
  per.name AS billing_periodicity,
  pln.description
FROM bc_plan pln
LEFT JOIN bctl_plan btp ON pln.subtype = btp.id
LEFT JOIN bctl_periodicity per ON pln.periodicity = per.id
WHERE pln.retired = 0
ORDER BY pln.id ASC
LIMIT {limit};""",
            "explanation": "Retrieves all available payment plans from bc_plan joined with bctl_plan (plan subtype) and bctl_periodicity (billing frequency).",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 6.6 Prior Debt Policies ("show me the policy with prior debt", "prior debt")
    if 'prior debt' in p or 'priordebt' in p:
        pd_df = _build_explicit_date_filter(p, "pd.debtdate")
        pd_where = f"\nWHERE {pd_df[0]}" if pd_df else ""
        pd_desc = f" ({pd_df[1]})" if pd_df else ""
        return {
            "sql": f"""SELECT
  pd.policynumber,
  pd.insuredname,
  pd.balancedue AS prior_debt_balance,
  pd.debtdate,
  pds.name AS debt_source,
  uw.name AS uw_company,
  pd.insuredmailingcity AS city,
  pd.insuredmailingstate AS state
FROM bcx_priordebtreference_ext pd
LEFT JOIN bctl_priordebtsource_ext pds ON pd.source = pds.id
LEFT JOIN bctl_uwcompany uw ON pd.uwcompany = uw.id{pd_where}
ORDER BY pd.balancedue DESC
LIMIT {limit};""",
            "explanation": f"Retrieves policies with prior debt{pd_desc} from bcx_priordebtreference_ext joined with bctl_priordebtsource_ext and bctl_uwcompany.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 6.7 Payment Questionnaire Engine (covers all 20 scenarios from Questionaire.ods "Payment" tab)
    word_to_num = {
        'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5',
        'six': '6', 'seven': '7', 'eight': '8', 'nine': '9', 'ten': '10',
        'twelve': '12', 'fourteen': '14', 'fifteen': '15', 'twenty': '20', 'thirty': '30'
    }
    p_norm_nums = re.sub(
        r'\b(' + '|'.join(word_to_num.keys()) + r')\b',
        lambda m: word_to_num[m.group(1)],
        p
    )

    # 6.7.1 Payment Reversals
    is_reversal = any(k in p for k in ('reversed', 'reversal', 'reverse reason'))
    if is_reversal:
        rev_conds = ["bmr.reversaldate IS NOT NULL"]
        desc_parts = ["reversed payments"]

        past_rev_days = re.search(r'(?:past|last|in)\s+(\d+)\s*days?', p_norm_nums)
        rev_date_match = re.search(r'(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})', p)
        if past_rev_days:
            n_d = past_rev_days.group(1)
            rev_conds.append(f"bmr.reversaldate >= CURRENT_DATE - INTERVAL '{n_d}' DAY")
            desc_parts.append(f"in the past {n_d} days")
        elif rev_date_match:
            d_str = rev_date_match.group(1).replace('/', '-')
            parts = d_str.split('-')
            if len(parts[0]) == 4:
                iso_d = d_str
            else:
                iso_d = f"{parts[2]}-{parts[0].zfill(2)}-{parts[1].zfill(2)}"
            rev_conds.append(f"CAST(bmr.reversaldate AS DATE) = DATE '{iso_d}'")
            desc_parts.append(f"on {iso_d}")
        elif 'yesterday' in p:
            rev_conds.append("CAST(bmr.reversaldate AS DATE) = CURRENT_DATE - INTERVAL '1' DAY")
            desc_parts.append("yesterday")
        elif 'today' in p:
            rev_conds.append("CAST(bmr.reversaldate AS DATE) = CURRENT_DATE")
            desc_parts.append("today")

        if 'returned check' in p:
            rev_conds.append("(LOWER(prr.name) LIKE '%returned check%' OR bmr.reversalreason = 10003)")
            desc_parts.append("with reason 'Returned Check'")
        elif 'returned payment' in p:
            rev_conds.append("(LOWER(prr.name) LIKE '%returned payment%' OR bmr.reversalreason = 10007)")
            desc_parts.append("with reason 'Returned Payment'")
        elif 'entry error' in p:
            rev_conds.append("(LOWER(prr.name) LIKE '%entry error%' OR bmr.reversalreason = 10002)")
            desc_parts.append("with reason 'Entry Error'")
        elif 'account closed' in p:
            rev_conds.append("(LOWER(prr.name) LIKE '%account closed%' OR bmr.reversalreason = 10001)")
            desc_parts.append("with reason 'Account Closed'")
        elif 'reverse reason' in p:
            rev_conds.append("bmr.reversalreason IS NOT NULL")
            desc_parts.append("with reverse reason specified")

        where_str = "\n  AND ".join(rev_conds)
        return {
            "sql": f"""SELECT DISTINCT
  bmr.id,
  a.accountnumber,
  a.accountname,
  bmr.amount,
  bmr.receiveddate AS received_date,
  bmr.reversaldate,
  COALESCE(prr.name, 'Reversed') AS reversal_reason,
  prr.typecode AS reversal_typecode,
  COALESCE(pm.name, 'Unknown') AS payment_method,
  bmr.refnumber AS check_or_ref_number
FROM bc_basemoneyreceived bmr
JOIN bc_account a ON bmr.accountid = a.id
LEFT JOIN bc_paymentinstrument pi ON bmr.paymentinstrumentid = pi.id
LEFT JOIN bctl_paymentmethod pm ON pi.paymentmethod = pm.id
LEFT JOIN bctl_paymentreversalreason prr ON bmr.reversalreason = prr.id
WHERE {where_str}
ORDER BY bmr.reversaldate DESC
LIMIT {limit};""",
            "explanation": f"Retrieves {' '.join(desc_parts)} from bc_basemoneyreceived joined with bc_account, bctl_paymentmethod, and bctl_paymentreversalreason.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 6.7.2 Partially Allocated Payments
    if any(k in p for k in ('partially allocated', 'partial allocation', 'amount vs amount distributed')):
        pa_df = _build_explicit_date_filter(p, "bd.distributeddate")
        pa_extra = f"\n  AND {pa_df[0]}" if pa_df else ""
        pa_desc = f" ({pa_df[1]})" if pa_df else ""
        return {
            "sql": f"""SELECT DISTINCT
  bmr.id,
  a.accountnumber,
  a.accountname,
  bmr.amount AS payment_amount,
  bd.netdistributedtoinvoiceitems AS amount_distributed,
  (CAST(bmr.amount AS NUMERIC) - CAST(bd.netdistributedtoinvoiceitems AS NUMERIC)) AS unallocated_amount,
  bd.distributeddate,
  COALESCE(pm.name, 'Unknown') AS payment_method,
  bmr.refnumber
FROM bc_basemoneyreceived bmr
JOIN bc_account a ON bmr.accountid = a.id
JOIN bc_basedist bd ON bmr.basedistid = bd.id
LEFT JOIN bc_paymentinstrument pi ON bmr.paymentinstrumentid = pi.id
LEFT JOIN bctl_paymentmethod pm ON pi.paymentmethod = pm.id
WHERE CAST(bmr.amount AS NUMERIC) > CAST(bd.netdistributedtoinvoiceitems AS NUMERIC){pa_extra}
ORDER BY (CAST(bmr.amount AS NUMERIC) - CAST(bd.netdistributedtoinvoiceitems AS NUMERIC)) DESC
LIMIT {limit};""",
            "explanation": f"Retrieves payments that are partially allocated{pa_desc} (comparing payment amount against net distributed to invoice items) from bc_basemoneyreceived joined with bc_basedist.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 6.7.3 Payments Without Check / Ref / Confirmation Number
    is_missing_ref = (
        any(k in p for k in (
            'without', 'missing', 'no ', 'not have', 'does not have', 'do not have',
            "doesn't have", "don't have", 'has no', 'have no', 'not having', 'lacking'
        )) and
        any(k in p for k in ('check', 'ref', 'reference', 'confirmation'))
    )
    if is_missing_ref:
        return {
            "sql": f"""SELECT DISTINCT
  bmr.id,
  a.accountnumber,
  a.accountname,
  bmr.amount,
  bmr.receiveddate AS received_date,
  COALESCE(bmr.refnumber, 'No Ref/Check #') AS ref_number,
  COALESCE(pm.name, 'Unknown') AS payment_method
FROM bc_basemoneyreceived bmr
JOIN bc_account a ON bmr.accountid = a.id
LEFT JOIN bc_paymentinstrument pi ON bmr.paymentinstrumentid = pi.id
LEFT JOIN bctl_paymentmethod pm ON pi.paymentmethod = pm.id
WHERE (bmr.refnumber IS NULL OR TRIM(bmr.refnumber) = '' OR LOWER(bmr.refnumber) = 'none')
ORDER BY bmr.receiveddate DESC
LIMIT {limit};""",
            "explanation": "Retrieves payments without check or reference number (where bmr.refnumber is NULL or empty) from bc_basemoneyreceived joined with bc_account and bctl_paymentmethod.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 6.7.4 Payments with Error Message
    if ('error' in p or 'err ' in p) and any(k in p for k in ('msg', 'message', 'failed', 'failure')) and any(k in p for k in ('payment', 'payments', 'request', 'draft')):
        return {
            "sql": f"""SELECT DISTINCT
  pr.id,
  a.accountnumber,
  a.accountname,
  pr.amount,
  pr.requestdate,
  prs.name AS request_status,
  pr.errormessage_ext AS error_message,
  COALESCE(pm.name, 'Unknown') AS payment_method
FROM bc_paymentrequest pr
JOIN bc_account a ON pr.accountid = a.id
LEFT JOIN bctl_paymentrequeststatus prs ON pr.status = prs.id
LEFT JOIN bc_paymentinstrument pi ON pr.paymentinstrumentid = pi.id
LEFT JOIN bctl_paymentmethod pm ON pi.paymentmethod = pm.id
WHERE pr.errormessage_ext IS NOT NULL AND TRIM(pr.errormessage_ext) != ''
ORDER BY pr.requestdate DESC
LIMIT {limit};""",
            "explanation": "Retrieves payments with error messages from bc_paymentrequest joined with bc_account and bctl_paymentrequeststatus.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 6.7.5 Policy Numbers where Invoice is Paid with Payment Method (Questions 7-11)
    if ('policy' in p or 'policies' in p) and ('paid' in p or 'payment' in p) and any(k in p for k in ('credit card', 'debit card', 'echeck', 'eft', 'dbp', 'ach', 'autodraft', 'check', 'wire', 'cash')):
        pm_conds = []
        desc_parts = []
        if 'aci credit card' in p or ('aci' in p and 'credit' in p):
            pm_conds.append("(LOWER(pm.name) LIKE '%aci%credit%' OR (LOWER(pm.name) LIKE '%credit%' AND LOWER(pi.description) LIKE '%aci%'))")
            desc_parts.append("paid with ACI credit card")
        elif 'aci debit card' in p or ('aci' in p and 'debit' in p):
            pm_conds.append("(LOWER(pm.name) LIKE '%aci%debit%' OR (LOWER(pm.name) LIKE '%debit%' AND LOWER(pi.description) LIKE '%aci%'))")
            desc_parts.append("paid with ACI debit card")
        elif 'dbp credit card' in p or ('dbp' in p and 'credit' in p):
            pm_conds.append("(LOWER(pm.name) LIKE '%dbp%' OR LOWER(pi.description) LIKE '%dbp%')")
            desc_parts.append("paid with DBP credit card")
        elif 'echeck' in p or 'e-check' in p:
            pm_conds.append("(LOWER(pm.name) LIKE '%echeck%' OR LOWER(pm.name) LIKE '%e-check%')")
            desc_parts.append("paid with eCheck")
        elif 'eft' in p or 'ach' in p:
            pm_conds.append("(LOWER(pm.name) LIKE '%eft%' OR LOWER(pm.name) LIKE '%ach%')")
            desc_parts.append("paid with EFT/ACH")
        elif 'credit card' in p:
            pm_conds.append("LOWER(pm.name) LIKE '%credit%'")
            desc_parts.append("paid with credit card")
        elif 'debit card' in p:
            pm_conds.append("LOWER(pm.name) LIKE '%debit%'")
            desc_parts.append("paid with debit card")
        elif 'check' in p:
            pm_conds.append("pm.name = 'Check'")
            desc_parts.append("paid with Check")

        pm_df = _build_explicit_date_filter(p, "bmr.receiveddate")
        within_days_m = re.search(r'(?:within|in|made\s+within)\s*(?:the\s*)?(?:last|past)?\s*(\d+)\s*days?', p_norm_nums)
        if pm_df:
            pm_conds.append(pm_df[0])
            desc_parts.append(f"payment made {pm_df[1]}")
        elif within_days_m:
            n_d = within_days_m.group(1)
            pm_conds.append(f"bmr.receiveddate >= CURRENT_DATE - INTERVAL '{n_d}' DAY")
            desc_parts.append(f"payment made within last {n_d} days")
        elif 'yesterday' in p:
            pm_conds.append("CAST(bmr.receiveddate AS DATE) = CURRENT_DATE - INTERVAL '1' DAY")
            desc_parts.append("payment made yesterday")
        elif 'today' in p:
            pm_conds.append("CAST(bmr.receiveddate AS DATE) = CURRENT_DATE")
            desc_parts.append("payment made today")

        where_str = "\n  AND ".join(pm_conds) if pm_conds else "bmr.receiveddate IS NOT NULL"
        return {
            "sql": f"""SELECT DISTINCT
  pp.policynumber,
  i.invoicenumber,
  a.accountnumber,
  a.accountname,
  bmr.amount AS paid_amount,
  bmr.receiveddate AS received_date,
  pm.name AS payment_method,
  bmr.refnumber AS check_or_ref_number
FROM bc_invoice i
JOIN bc_account a ON i.accountid = a.id
JOIN bc_policy bp ON bp.accountid = a.id
JOIN bc_policyperiod pp ON pp.policyid = bp.id
JOIN bc_basemoneyreceived bmr ON (bmr.invoiceid = i.id OR bmr.accountid = a.id)
JOIN bc_paymentinstrument pi ON bmr.paymentinstrumentid = pi.id
JOIN bctl_paymentmethod pm ON pm.id = pi.paymentmethod
WHERE {where_str}
ORDER BY bmr.receiveddate DESC
LIMIT {limit};""",
            "explanation": f"Retrieves policy numbers where invoices were {' and '.join(desc_parts)} from bc_invoice joined with bc_policyperiod and bc_basemoneyreceived.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 6.7.5 Payment Instrument Queries (e.g. "show payment instrument with ID = 1672051")
    is_payment_instrument = (
        'payment instrument' in p or 'paymentinstrument' in p or 'bc_paymentinstrument' in p or
        ('instrument' in p and any(k in p for k in ('payment', 'id', 'account', 'autopay', 'token')))
    )
    if is_payment_instrument:
        pi_conds = []
        desc_parts = []
        id_match = re.search(r'\b(?:id|instrument\s+id)?\s*(?:is|=|as)?\s*(\d{5,})\b', p)
        if id_match:
            pi_id = id_match.group(1)
            pi_conds.append(f"pi.id = {pi_id}")
            desc_parts.append(f"with ID {pi_id}")

        acc_match = re.search(r'\b(?:account|acc|acct)?\s*(?:number|num|#)?\s*(?:as|is|for|=)?\s*[\'"]?(BC-[A-Za-z0-9-]+|[0-9]{5,})[\'"]?', p, re.IGNORECASE)
        if acc_match and not id_match:
            acc_val = acc_match.group(1).strip()
            pi_conds.append(f"(UPPER(a.accountnumber) = '{acc_val.upper()}' OR a.accountnumber LIKE '%{acc_val}%')")
            desc_parts.append(f"for account {acc_val}")

        where_str = "\nWHERE " + "\n  AND ".join(pi_conds) if pi_conds else ""
        desc_str = f" ({', '.join(desc_parts)})" if desc_parts else ""

        return {
            "sql": f"""SELECT DISTINCT
  pi.id AS payment_instrument_id,
  pi.publicid,
  a.accountnumber,
  a.accountname,
  COALESCE(pm.name, 'Unknown') AS payment_method,
  pm.typecode AS payment_method_typecode,
  pi.description,
  pi.detail,
  pi.accountnumber_ext AS masked_account_number,
  pi.routingnumber_ext AS routing_number,
  pi.token,
  pi.active_ext AS is_active,
  invs.id AS invoicestream_id,
  pp.policynumber,
  pi.createtime,
  pi.updatetime
FROM bc_paymentinstrument pi
LEFT JOIN bctl_paymentmethod pm ON pi.paymentmethod = pm.id
LEFT JOIN bc_account a ON pi.accountid = a.id
LEFT JOIN bc_invoicestream invs ON invs.overridingpaymentinstrumentid = pi.id
LEFT JOIN bc_policy bp ON bp.id = invs.policyid
LEFT JOIN bc_policyperiod pp ON pp.policyid = bp.id{where_str}
ORDER BY pi.id DESC
LIMIT {limit};""",
            "explanation": f"Retrieves payment instrument details{desc_str} from bc_paymentinstrument joined with bctl_paymentmethod, bc_account, and bc_invoicestream.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 6.7.6 Pure Payment Queries (Questions 1, 2, 3, 4, 5, 6)
    is_pure_payment = (
        ('payment' in p or 'payments' in p or 'money received' in p) and
        not ('payment request' in p or 'payment plan' in p or 'payment instrument' in p or 'paymentinstrument' in p or 'instrument' in p)
    )
    if is_pure_payment:
        pay_conds = []
        desc_parts = []
        order_clause = "bmr.receiveddate DESC"

        pay_df = _build_explicit_date_filter(p, "bmr.receiveddate")
        in_days_m = re.search(r'(?:in|within|past|last)\s*(?:the\s*)?(?:last|past)?\s*(\d+)\s*days?', p_norm_nums)
        if pay_df:
            pay_conds.append(pay_df[0])
            desc_parts.append(f"received {pay_df[1]}")
        elif in_days_m:
            n_d = in_days_m.group(1)
            pay_conds.append(f"bmr.receiveddate >= CURRENT_DATE - INTERVAL '{n_d}' DAY")
            desc_parts.append(f"received in the last {n_d} days")
        elif 'yesterday' in p:
            pay_conds.append("CAST(bmr.receiveddate AS DATE) = CURRENT_DATE - INTERVAL '1' DAY")
            desc_parts.append("received yesterday")
        elif 'today' in p:
            pay_conds.append("CAST(bmr.receiveddate AS DATE) = CURRENT_DATE")
            desc_parts.append("received today")

        if 'successful' in p or 'success' in p:
            pay_conds.append("bmr.reversaldate IS NULL")
            desc_parts.append("successful (unreversed)")

        acc_num_m = re.search(r'\b(?:account|acc|acct)?\s*(?:number|num|#)?\s*(?:as|is|for|=)?\s*[\'"]?(BC-[A-Za-z0-9-]+|[0-9]{5,})[\'"]?', p, re.IGNORECASE)
        if acc_num_m:
            acc_val = acc_num_m.group(1).strip()
            pay_conds.append(f"(UPPER(a.accountnumber) = '{acc_val.upper()}' OR a.accountnumber LIKE '%{acc_val}%')")
            desc_parts.append(f"for account {acc_val}")
        elif 'specific account' in p or 'account number' in p:
            pay_conds.append("a.accountnumber IS NOT NULL")
            desc_parts.append("by account number")

        amt_gt_m = re.search(r'(?:greater than|more than|exceeding|above|>)\s*\$?\s*([\d,]+(?:\.\d+)?)', p)
        amt_lt_m = re.search(r'(?:less than|under|below|<)\s*\$?\s*([\d,]+(?:\.\d+)?)', p)
        if amt_gt_m:
            val_clean = amt_gt_m.group(1).replace(',', '')
            pay_conds.append(f"bmr.amount > {val_clean}")
            desc_parts.append(f"greater than ${val_clean}")
            order_clause = "bmr.amount DESC"
        elif amt_lt_m:
            val_clean = amt_lt_m.group(1).replace(',', '')
            pay_conds.append(f"bmr.amount < {val_clean}")
            desc_parts.append(f"less than ${val_clean}")
            order_clause = "bmr.amount ASC"

        if 'aci credit card' in p or ('aci' in p and 'credit' in p):
            pay_conds.append("(LOWER(pm.name) LIKE '%aci%credit%' OR (LOWER(pm.name) LIKE '%credit%' AND LOWER(pi.description) LIKE '%aci%'))")
            desc_parts.append("using ACI credit cards")
        elif 'aci debit card' in p or ('aci' in p and 'debit' in p):
            pay_conds.append("(LOWER(pm.name) LIKE '%aci%debit%' OR (LOWER(pm.name) LIKE '%debit%' AND LOWER(pi.description) LIKE '%aci%'))")
            desc_parts.append("using ACI debit cards")
        elif 'echeck' in p:
            pay_conds.append("LOWER(pm.name) LIKE '%echeck%'")
            desc_parts.append("using eCheck")
        elif 'credit card' in p:
            pay_conds.append("LOWER(pm.name) LIKE '%credit%'")
            desc_parts.append("using credit cards")

        if any(k in p for k in ('without check', 'without ref', 'no check', 'no ref', 'does not have check', 'does not have ref', 'not have check', 'not have ref')):
            pay_conds.append("(bmr.refnumber IS NULL OR TRIM(bmr.refnumber) = '' OR LOWER(bmr.refnumber) = 'none')")
            desc_parts.append("without check or reference number")

        if 'recent' in p:
            desc_parts.append("most recent")
            order_clause = "bmr.receiveddate DESC"

        where_str = "\n  AND ".join(pay_conds) if pay_conds else "bmr.receiveddate IS NOT NULL"
        return {
            "sql": f"""SELECT DISTINCT
  bmr.id,
  a.accountnumber,
  a.accountname,
  bmr.amount,
  bmr.receiveddate AS received_date,
  COALESCE(pm.name, 'Unknown') AS payment_method,
  bmr.refnumber AS reference_number
FROM bc_basemoneyreceived bmr
JOIN bc_account a ON bmr.accountid = a.id
LEFT JOIN bc_paymentinstrument pi ON bmr.paymentinstrumentid = pi.id
LEFT JOIN bctl_paymentmethod pm ON pi.paymentmethod = pm.id
WHERE {where_str}
ORDER BY {order_clause}
LIMIT {limit};""",
            "explanation": f"Retrieves payments {' '.join(desc_parts)} from bc_basemoneyreceived joined with bc_account and bctl_paymentmethod.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 7. Compositional Invoice / Policy / Account Query Builder (covers all 13 Invoice Status questionnaire scenarios + arbitrary variations)
    word_to_num = {
        'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5',
        'six': '6', 'seven': '7', 'eight': '8', 'nine': '9', 'ten': '10',
        'twelve': '12', 'fourteen': '14', 'fifteen': '15', 'twenty': '20', 'thirty': '30'
    }
    p_norm_nums = re.sub(
        r'\b(' + '|'.join(word_to_num.keys()) + r')\b',
        lambda m: word_to_num[m.group(1)],
        p
    )

    has_invoice_or_status_context = (
        'invoice' in p_norm_nums or 'inv ' in p_norm_nums or
        any(k in p_norm_nums for k in (
            'planned status', 'billed status', 'due status', 'written off', 'written-off', 'write off', 'write-off', 'writeoff',
            'carried forward', 'carry forward', 'carriedforward', 'past due', 'overdue', 'due tomorrow', 'due today',
            'due date', 'due amount', 'amount due', 'days past due', 'move to billed', 'move to due', 'payment plan'
        ))
    )

    if has_invoice_or_status_context and any(k in p_norm_nums for k in (
        'past due', 'overdue', 'unpaid', 'paid', 'delinquent', 'due', 'billed', 'planned',
        'written off', 'written-off', 'write off', 'write-off', 'writeoff',
        'carried forward', 'carry forward', 'carriedforward', 'amount', 'balance', 'status',
        'account', 'tomorrow', 'today', 'yesterday', 'weekend', 'holiday', 'saturday', 'sunday',
        'days', 'week', 'month', 'payment plan', 'pay'
    )):
        p_work = p_norm_nums

        # Helper to extract status filters for composable sub-rules
        def _extract_statuses(text_to_check: str):
            t_clean = re.sub(r'\b(?:past\s+)?due\s+(?:amount|balance|date)s?\b', ' ', text_to_check)
            t_clean = re.sub(r'\b(?:amount|balance)s?\s+due\b', ' ', t_clean)
            t_clean = re.sub(r'\bdue\s+(?:tomorrow|today|yesterday|on|in|within|between|next|this)\b', ' ', t_clean)
            sts, lbls = [], []
            if re.search(r'\bdue\b', t_clean) or 'past due' in t_clean or 'overdue' in t_clean or 'delinquent' in t_clean:
                sts.append("'Due'")
                lbls.append("'Due'")
            if 'billed' in t_clean:
                sts.append("'Billed'")
                lbls.append("'Billed'")
            if 'planned' in t_clean:
                sts.append("'Planned'")
                lbls.append("'Planned'")
            if re.search(r'\b(?:written|write)\s*[-]?\s*off\b', t_clean) or 'writtenoff' in t_clean:
                sts.append("'Written Off'")
                lbls.append("'Written Off'")
            if re.search(r'\b(?:carried|carry)\s*[-]?\s*forward\b', t_clean) or 'carriedforward' in t_clean:
                sts.append("'Carried Forward'")
                lbls.append("'Carried Forward'")
            return sts, lbls

        # 7.1 Multi-Invoice Policy Condition: e.g. "at least one paid due invoice and one unpaid billed invoice" (or swapped statuses)
        if re.search(r'\bpaid\b', p_work) and re.search(r'\bunpaid\b', p_work):
            paid_st_match = re.search(r'\bpaid\s+(due|billed|planned)\b|\b(due|billed|planned)\s+(?:status\s+)?(?:invoices?\s+)?(?:that\s+is\s+|is\s+)?paid\b', p_work)
            unpaid_st_match = re.search(r'\bunpaid\s+(due|billed|planned)\b|\b(due|billed|planned)\s+(?:status\s+)?(?:invoices?\s+)?(?:that\s+is\s+|is\s+)?unpaid\b', p_work)
            paid_st = (paid_st_match.group(1) or paid_st_match.group(2)) if paid_st_match else 'due'
            unpaid_st = (unpaid_st_match.group(1) or unpaid_st_match.group(2)) if unpaid_st_match else 'billed'

            return {
                "sql": f"""SELECT DISTINCT
  pp.policynumber,
  a.accountnumber,
  a.accountname,
  i_paid.invoicenumber AS paid_{paid_st}_invoice,
  i_paid.amount AS paid_invoice_billed_amt,
  i_paid.amountdue AS paid_invoice_remaining_bal,
  i_unpaid.invoicenumber AS unpaid_{unpaid_st}_invoice,
  i_unpaid.amount AS unpaid_invoice_amt,
  i_unpaid.amountdue AS unpaid_invoice_balance
FROM bc_policyperiod pp
JOIN bc_policy bp ON pp.policyid = bp.id
JOIN bc_account a ON bp.accountid = a.id
JOIN bc_invoice i_paid ON i_paid.accountid = a.id
JOIN bctl_invoicestatus ist_paid ON ist_paid.id = i_paid.status
JOIN bc_invoice i_unpaid ON i_unpaid.accountid = a.id
JOIN bctl_invoicestatus ist_unpaid ON ist_unpaid.id = i_unpaid.status
WHERE ist_paid.name = '{paid_st.title()}'
  AND (i_paid.amountdue = 0 OR i_paid.netamountpaid > 0)
  AND ist_unpaid.name = '{unpaid_st.title()}'
  AND i_unpaid.amountdue > 0
ORDER BY unpaid_invoice_balance DESC
LIMIT {limit};""",
                "explanation": f"Retrieves policy numbers that have at least one paid '{paid_st.title()}' invoice (amountdue = 0 or netamountpaid > 0) and at least one unpaid '{unpaid_st.title()}' invoice (amountdue > 0).",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }

        # 7.2 Status Transition Queries: "currently in Planned status and will move to Billed status tomorrow" / "currently in billed status and will move to due status tomorrow"
        transition_match = re.search(
            r'(?:currently\s+in\s+|currently\s+|in\s+|with\s+)?(planned|billed|due)\s+(?:status\s+)?(?:invoices?\s+)?(?:and\s+|that\s+|which\s+)?(?:will\s+|to\s+|are\s+)?(?:move|moving|transition|transitioning|change|changing|go|going|become|becoming|be)s?\s+(?:to\s+|into\s+|in\s+)?(billed|due|past\s*due)',
            p_work
        )
        if transition_match:
            curr_status = transition_match.group(1).strip().lower()
            target_status = transition_match.group(2).strip().lower()
            if curr_status != target_status:
                date_col = "i.eventdate" if target_status == "billed" else "i.paymentduedate"
                date_alias = "bill_date" if target_status == "billed" else "duedate"
                explicit_t_dates = _parse_explicit_dates(p_work)
                in_days_m = re.search(r'(?:in|within|next)\s+(\d+)\s*days?', p_work)
                if len(explicit_t_dates) >= 2:
                    d1, d2 = explicit_t_dates[0], explicit_t_dates[1]
                    date_cond = f"CAST({date_col} AS DATE) BETWEEN DATE '{d1}' AND DATE '{d2}'"
                    when_label = f"between {d1} and {d2}"
                elif len(explicit_t_dates) == 1:
                    d1 = explicit_t_dates[0]
                    date_cond = f"CAST({date_col} AS DATE) = DATE '{d1}'"
                    when_label = f"on {d1}"
                elif 'tomorrow' in p_work:
                    date_cond = f"CAST({date_col} AS DATE) = CAST(CURRENT_DATE + INTERVAL '1' DAY AS DATE)"
                    when_label = "tomorrow"
                elif 'today' in p_work:
                    date_cond = f"CAST({date_col} AS DATE) = CURRENT_DATE"
                    when_label = "today"
                elif 'yesterday' in p_work:
                    date_cond = f"CAST({date_col} AS DATE) = CAST(CURRENT_DATE - INTERVAL '1' DAY AS DATE)"
                    when_label = "yesterday"
                elif in_days_m:
                    d_n = in_days_m.group(1)
                    date_cond = f"CAST({date_col} AS DATE) BETWEEN CURRENT_DATE AND CAST(CURRENT_DATE + INTERVAL '{d_n}' DAY AS DATE)"
                    when_label = f"within {d_n} days"
                else:
                    date_cond = f"CAST({date_col} AS DATE) >= CURRENT_DATE"
                    when_label = "upcoming"

                t_where = [
                    "i.retired = 0",
                    "pp.retired = 0",
                    f"LOWER(ist.typecode) = '{curr_status}'",
                    date_cond
                ]
                uw_col = ""
                uw_join = ""
                company_lbl = ""
                wants_tfpa_t = 'tfpa' in p_work or 'fair plan' in p_work
                wants_twia_t = 'twia' in p_work or 'windstorm' in p_work
                if wants_tfpa_t and not wants_twia_t:
                    uw_col = ",\n  uw.name AS uw_company"
                    uw_join = "\nJOIN bctl_uwcompany uw ON pp.uwcompany = uw.id"
                    t_where.append("(LOWER(uw.name) LIKE '%fair plan%' OR LOWER(uw.description) LIKE '%tfpa%' OR uw.typecode = '1001_00001')")
                    company_lbl = "TFPA "
                elif wants_twia_t and not wants_tfpa_t:
                    uw_col = ",\n  uw.name AS uw_company"
                    uw_join = "\nJOIN bctl_uwcompany uw ON pp.uwcompany = uw.id"
                    t_where.append("(LOWER(uw.name) LIKE '%windstorm%' OR LOWER(uw.description) LIKE '%twia%' OR uw.typecode = '2001_00001')")
                    company_lbl = "TWIA "

                t_where_sql = "\n  AND ".join(t_where)
                return {
                    "sql": f"""SELECT DISTINCT
  pp.policynumber,
  i.invoicenumber,
  a.accountnumber,
  a.accountname{uw_col},
  i.eventdate AS bill_date,
  i.paymentduedate AS duedate,
  i.amount AS billed_amount,
  i.amountdue AS past_due_balance,
  ist.name AS current_status
FROM bc_invoice i
JOIN bctl_invoicestatus ist ON ist.id = i.status
JOIN bc_account a ON i.accountid = a.id
JOIN bc_policy bp ON bp.accountid = a.id
JOIN bc_policyperiod pp ON pp.policyid = bp.id{uw_join}
WHERE {t_where_sql}
ORDER BY {date_alias} ASC
LIMIT {limit};""",
                    "explanation": f"Retrieves {company_lbl}policy numbers whose invoices are currently in '{curr_status.title()}' status and will transition to '{target_status.title()}' status {when_label} ({date_col}).",
                    "confidence": "high",
                    "insufficientInfo": None,
                    "suggestedChartType": "table"
                }

        # 7.3 Weekend or Holiday Due Date Queries ("weekend", "holiday", "saturday", "sunday", or combinations with status)
        if any(k in p_work for k in ('weekend', 'holiday', 'saturday', 'sunday')):
            day_conds = []
            day_labels = []
            if 'weekend' in p_work:
                day_conds.append("EXTRACT(DOW FROM CAST(i.paymentduedate AS DATE)) IN (0, 6)")
                day_labels.append("weekend (Saturday/Sunday)")
            else:
                if 'saturday' in p_work:
                    day_conds.append("EXTRACT(DOW FROM CAST(i.paymentduedate AS DATE)) = 6")
                    day_labels.append("Saturday")
                if 'sunday' in p_work:
                    day_conds.append("EXTRACT(DOW FROM CAST(i.paymentduedate AS DATE)) = 0")
                    day_labels.append("Sunday")
            if 'holiday' in p_work:
                day_conds.append("h.id IS NOT NULL")
                day_labels.append("holiday")

            combined_day_cond = f"({' OR '.join(day_conds)})" if len(day_conds) > 1 else day_conds[0]
            sts, _ = _extract_statuses(p_work)
            status_extra = f"\n  AND ist.name IN ({', '.join(sts)})" if len(sts) > 1 else (f"\n  AND ist.name = {sts[0]}" if len(sts) == 1 else "")

            return {
                "sql": f"""SELECT DISTINCT
  pp.policynumber,
  i.invoicenumber,
  a.accountnumber,
  a.accountname,
  i.eventdate AS bill_date,
  i.paymentduedate AS duedate,
  CASE
    WHEN h.id IS NOT NULL THEN 'Holiday (' || COALESCE(h.name, 'Observed') || ')'
    WHEN EXTRACT(DOW FROM CAST(i.paymentduedate AS DATE)) = 0 THEN 'Sunday (Weekend)'
    WHEN EXTRACT(DOW FROM CAST(i.paymentduedate AS DATE)) = 6 THEN 'Saturday (Weekend)'
    ELSE 'Weekday'
  END AS due_day_type,
  i.amount AS billed_amount,
  i.amountdue AS past_due_balance,
  ist.name AS status
FROM bc_invoice i
JOIN bctl_invoicestatus ist ON ist.id = i.status
JOIN bc_account a ON i.accountid = a.id
JOIN bc_policy bp ON bp.accountid = a.id
JOIN bc_policyperiod pp ON pp.policyid = bp.id
LEFT JOIN bc_holiday h ON CAST(h.occurrencedate AS DATE) = CAST(i.paymentduedate AS DATE)
WHERE {combined_day_cond}{status_extra}
ORDER BY i.paymentduedate ASC
LIMIT {limit};""",
                "explanation": f"Retrieves invoices whose payment due date falls on a {' or '.join(day_labels)}.",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }

        # 7.4 Past Due by Days / More Than, Less Than, At Least, Equal to N Days
        past_due_days_match = re.search(
            r'(?:past\s+due|overdue)\s+(?:by\s+|for\s+)?(?:(more\s+than|greater\s+than|over|at\s+least|less\s+than|under|below|equal\s+to|exactly|>=|<=|>|<|=)\s*)?(\d+)\s*days?',
            p_work
        )
        if 'how many days' in p_work or 'days past due' in p_work or past_due_days_match:
            min_days_cond = ""
            desc_days = "past due along with the number of days past due"
            if past_due_days_match:
                op_raw = (past_due_days_match.group(1) or '>').strip()
                n_days = past_due_days_match.group(2)
                if op_raw in ('less than', 'under', 'below', '<'):
                    sql_op, op_lbl = '<', 'less than'
                elif op_raw in ('<=',):
                    sql_op, op_lbl = '<=', 'at most'
                elif op_raw in ('at least', '>='):
                    sql_op, op_lbl = '>=', 'at least'
                elif op_raw in ('equal to', 'exactly', '='):
                    sql_op, op_lbl = '=', 'exactly'
                else:
                    sql_op, op_lbl = '>', 'more than'
                min_days_cond = f"\n  AND (CAST(CURRENT_DATE AS DATE) - CAST(i.paymentduedate AS DATE)) {sql_op} {n_days}"
                desc_days = f"past due by {op_lbl} {n_days} days"

            return {
                "sql": f"""SELECT DISTINCT
  pp.policynumber,
  i.invoicenumber,
  a.accountnumber,
  a.accountname,
  i.eventdate AS bill_date,
  i.paymentduedate AS duedate,
  (CAST(CURRENT_DATE AS DATE) - CAST(i.paymentduedate AS DATE)) AS days_past_due,
  i.amount AS billed_amount,
  i.amountdue AS past_due_balance,
  ist.name AS status
FROM bc_invoice i
JOIN bctl_invoicestatus ist ON ist.id = i.status
JOIN bc_account a ON i.accountid = a.id
JOIN bc_policy bp ON bp.accountid = a.id
JOIN bc_policyperiod pp ON pp.policyid = bp.id
WHERE i.amountdue > 0
  AND CAST(i.paymentduedate AS DATE) < CURRENT_DATE{min_days_cond}
ORDER BY days_past_due DESC
LIMIT {limit};""",
                "explanation": f"Retrieves invoices that are {desc_days} (CURRENT_DATE - paymentduedate).",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }

        # 7.5 Invoices Due in Next N Days / Next Week / Next Month (e.g. "Which invoices are due in the next 7, 14, or 30 days?", "due in 10 days", "due next week")
        next_days_match = re.search(
            r'due(?:\s+date)?\s+(?:is\s+)?(?:in\s+)?(?:the\s+)?(?:next\s+|within\s+|upcoming\s+|for\s+)?([\d,\s]+(?:(?:or|and)\s+\d+)?)\s*days?',
            p_work
        )
        is_due_next_week = re.search(r'\bdue(?:\s+date)?\s+(?:in\s+)?(?:the\s+)?(?:next|this|upcoming)\s+week\b', p_work)
        is_due_next_month = re.search(r'\bdue(?:\s+date)?\s+(?:in\s+)?(?:the\s+)?(?:next|this|upcoming)\s+month\b', p_work)
        if (next_days_match and 'past due' not in p_work and 'overdue' not in p_work) or is_due_next_week or is_due_next_month:
            if is_due_next_week:
                day_nums = [7]
            elif is_due_next_month:
                day_nums = [30]
            else:
                day_nums = [int(x) for x in re.findall(r'\d+', next_days_match.group(1))]
            max_days = max(day_nums) if day_nums else 30
            days_label = ", ".join(str(d) for d in day_nums)
            sts, _ = _extract_statuses(p_work)
            status_extra = f"\n  AND ist.name IN ({', '.join(sts)})" if len(sts) > 1 else (f"\n  AND ist.name = {sts[0]}" if len(sts) == 1 else "")

            return {
                "sql": f"""SELECT DISTINCT
  pp.policynumber,
  i.invoicenumber,
  a.accountnumber,
  a.accountname,
  i.eventdate AS bill_date,
  i.paymentduedate AS duedate,
  (CAST(i.paymentduedate AS DATE) - CAST(CURRENT_DATE AS DATE)) AS days_until_due,
  CASE
    WHEN CAST(i.paymentduedate AS DATE) <= CAST(CURRENT_DATE + INTERVAL '7' DAY AS DATE) THEN 'Within 7 Days'
    WHEN CAST(i.paymentduedate AS DATE) <= CAST(CURRENT_DATE + INTERVAL '14' DAY AS DATE) THEN '8 to 14 Days'
    ELSE '15 to {max_days} Days'
  END AS due_window,
  i.amount AS billed_amount,
  i.amountdue AS past_due_balance,
  ist.name AS status
FROM bc_invoice i
JOIN bctl_invoicestatus ist ON ist.id = i.status
JOIN bc_account a ON i.accountid = a.id
JOIN bc_policy bp ON bp.accountid = a.id
JOIN bc_policyperiod pp ON pp.policyid = bp.id
WHERE CAST(i.paymentduedate AS DATE) >= CURRENT_DATE
  AND CAST(i.paymentduedate AS DATE) <= CAST(CURRENT_DATE + INTERVAL '{max_days}' DAY AS DATE){status_extra}
ORDER BY i.paymentduedate ASC
LIMIT {limit};""",
                "explanation": f"Retrieves invoices due within the next {days_label} days (up to {max_days} days from CURRENT_DATE), categorized by due window.",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }

        where_clauses = []
        desc_parts = []

        # Slot A: Invoice Status (bctl_invoicestatus)
        matched_statuses, matched_labels = _extract_statuses(p_work)

        # Multi-Status "BOTH / AND" Combo on Policy (e.g., "TFPA policy which has both billed and planned invoice")
        is_combo_both = (
            len(matched_statuses) >= 2
            and any(k in p_work for k in ('policy', 'policies'))
            and (
                'both' in p_work
                or 'combo' in p_work
                or 'combination' in p_work
                or (' and ' in p_work and ' or ' not in p_work)
            )
            and not any(k in p_work for k in ('paid', 'unpaid', 'payment method', 'check', 'credit card', 'ach', 'eft'))
        )
        if is_combo_both:
            typecode_map = {
                'billed': 'billed',
                'planned': 'planned',
                'due': 'due',
                'carried forward': 'carriedforward',
                'carriedforward': 'carriedforward',
                'written off': 'writtenoff',
                'writtenoff': 'writtenoff',
            }
            combo_codes = []
            for s in matched_statuses:
                tc = typecode_map.get(s.strip("'").lower(), s.strip("'").lower().replace(' ', ''))
                if tc not in combo_codes:
                    combo_codes.append(tc)

            combo_select = [
                "pp.policynumber",
                "pp.termnumber",
                "a.accountnumber",
                "a.accountname",
            ]
            combo_group = [
                "pp.policynumber",
                "pp.termnumber",
                "a.accountnumber",
                "a.accountname",
            ]
            combo_joins = []
            combo_where = [
                "pp.retired = 0",
                "i.retired = 0",
                f"LOWER(ist.typecode) IN ({', '.join(repr(c) for c in combo_codes)})"
            ]
            combo_df = _build_explicit_date_filter(p_work, "i.eventdate" if ('bill' in p_work and 'due' not in p_work) else "i.paymentduedate")
            if combo_df:
                combo_where.append(combo_df[0])
            company_label = ""
            if ('tfpa' in p_work or 'fair plan' in p_work) and not ('twia' in p_work or 'windstorm' in p_work):
                combo_select.append("uw.name AS uw_company")
                combo_group.append("uw.name")
                combo_joins.append("JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id")
                combo_where.append("(LOWER(uw.name) LIKE '%fair plan%' OR LOWER(uw.description) LIKE '%tfpa%' OR uw.typecode = '1001_00001')")
                company_label = "TFPA "
            elif ('twia' in p_work or 'windstorm' in p_work) and not ('tfpa' in p_work or 'fair plan' in p_work):
                combo_select.append("uw.name AS uw_company")
                combo_group.append("uw.name")
                combo_joins.append("JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id")
                combo_where.append("(LOWER(uw.name) LIKE '%windstorm%' OR LOWER(uw.description) LIKE '%twia%' OR uw.typecode = '2001_00001')")
                company_label = "TWIA "

            having_conds = []
            for tc in combo_codes:
                combo_select.append(f"COUNT(DISTINCT CASE WHEN LOWER(ist.typecode) = '{tc}' THEN i.id END) AS {tc}_invoice_count")
                having_conds.append(f"COUNT(DISTINCT CASE WHEN LOWER(ist.typecode) = '{tc}' THEN i.id END) > 0")
            combo_select.append("SUM(i.amountdue) AS total_amount_due")

            c_select_sql = ",\n  ".join(combo_select)
            c_joins_sql = ("\n" + "\n".join(combo_joins)) if combo_joins else ""
            c_where_sql = "\n  AND ".join(combo_where)
            c_group_sql = ", ".join(combo_group)
            c_having_sql = "\n   AND ".join(having_conds)

            return {
                "sql": f"""SELECT
  {c_select_sql}
FROM bc_policyperiod pp
JOIN bc_policy bp ON pp.policyid = bp.id
JOIN bc_account a ON bp.accountid = a.id{c_joins_sql}
JOIN bc_invoice i ON i.accountid = a.id AND i.retired = 0
JOIN bctl_invoicestatus ist ON ist.id = i.status
WHERE {c_where_sql}
GROUP BY {c_group_sql}
HAVING {c_having_sql}
ORDER BY total_amount_due DESC
LIMIT {limit};""",
                "explanation": f"Retrieves {company_label}policies that have BOTH {' and '.join(matched_labels)} invoices simultaneously (enforced via GROUP BY + HAVING counts > 0 for every required status).",
                "confidence": "high",
                "insufficientInfo": None,
                "suggestedChartType": "table"
            }

        if len(matched_statuses) == 1:
            st = matched_statuses[0].strip("'")
            where_clauses.append(f"(LOWER(ist.name) = '{st.lower()}' OR LOWER(ist.typecode) = '{st.lower()}')")
            desc_parts.append(f"in {matched_labels[0]} status")
        elif len(matched_statuses) > 1:
            st_list = ", ".join("'" + s.strip("'").lower() + "'" for s in matched_statuses)
            where_clauses.append(f"(LOWER(ist.name) IN ({st_list}) OR LOWER(ist.typecode) IN ({st_list}))")
            desc_parts.append(f"in {' or '.join(matched_labels)} status")

        # Slot B: Numeric / Amount / Balance / Paid / Unpaid Comparison
        gt_match = re.search(r'(?:greater than|more than|above|over|>)\s*\$?(\d+(?:\.\d+)?)', p_work)
        gte_match = re.search(r'(?:at least|>=)\s*\$?(\d+(?:\.\d+)?)', p_work)
        lt_match = re.search(r'(?:less than|below|under|<)\s*\$?(\d+(?:\.\d+)?)', p_work)
        lte_match = re.search(r'(?:at most|<=)\s*\$?(\d+(?:\.\d+)?)', p_work)
        neq_match = re.search(r'(?:not equal to|!=|<>|not)\s*\$?(\d+(?:\.\d+)?)', p_work)
        eq_match = re.search(r'(?:equal to|equals|=)\s*\$?(\d+(?:\.\d+)?)', p_work)
        is_paid_via_method = bool(re.search(r'\bpaid\s+(?:with|by|via|using|through)\b', p_work))
        no_due_match = (
            re.search(r'\b(?:no|zero|without)\s+(?:past\s+)?(?:due\s+)?(?:amount|balance)\b', p_work)
            or re.search(r'\b(?:due\s+amount|amount\s+due|balance)\s+(?:is\s+)?(?:paid|zero|none|nil)\b', p_work)
            or (re.search(r'\bpaid\b', p_work) and not re.search(r'\bunpaid\b', p_work) and not is_paid_via_method)
        )

        if no_due_match:
            where_clauses.append("(i.amountdue = 0 OR i.amountdue IS NULL)")
            desc_parts.append("with no due amount (paid / balance = 0)")
        elif neq_match:
            val = neq_match.group(1)
            where_clauses.append(f"i.amountdue != {val}")
            where_clauses.append("i.amountdue IS NOT NULL")
            desc_parts.append(f"with past due amount != {val} (and not NULL)")
        elif gte_match:
            val = gte_match.group(1)
            where_clauses.append(f"i.amountdue >= {val}")
            where_clauses.append("i.amountdue IS NOT NULL")
            desc_parts.append(f"with past due amount >= {val}")
        elif gt_match:
            val = gt_match.group(1)
            where_clauses.append(f"i.amountdue > {val}")
            where_clauses.append("i.amountdue IS NOT NULL")
            desc_parts.append(f"with past due amount > {val} (and not NULL)")
        elif lte_match:
            val = lte_match.group(1)
            where_clauses.append(f"i.amountdue <= {val}")
            desc_parts.append(f"with past due amount <= {val}")
        elif lt_match:
            val = lt_match.group(1)
            where_clauses.append(f"i.amountdue < {val}")
            desc_parts.append(f"with past due amount < {val}")
        elif eq_match:
            val = eq_match.group(1)
            if float(val) == 0 and 'or null' in p_work:
                where_clauses.append("(i.amountdue = 0 OR i.amountdue IS NULL)")
                desc_parts.append("with past due amount = 0 or NULL")
            else:
                where_clauses.append(f"i.amountdue = {val}")
                desc_parts.append(f"with past due amount = {val}")
        elif re.search(r'\bunpaid\b', p_work) or (('past due' in p_work or 'overdue' in p_work) and not matched_statuses):
            where_clauses.append("i.amountdue > 0")
            where_clauses.append("i.amountdue IS NOT NULL")
            desc_parts.append("with unpaid balance > 0")

        # Pre-compute payment method intent for date filtering
        p_no_chk_num = re.sub(r'\b(?:check|ref|reference)\s*(?:number|num|no|#)\b', '', p_work)
        wants_echeck = any(k in p_work for k in ('echeck', 'e-check', 'electronic check'))
        wants_paper_check = not wants_echeck and bool(re.search(r'\bcheck\b', p_no_chk_num))
        wants_credit_card = any(k in p_work for k in ('credit card', 'creditcard', 'mastercard', 'visa'))
        wants_debit_card = any(k in p_work for k in ('debit card', 'debitcard'))
        wants_ach = any(k in p_work for k in ('ach', 'ach/eft'))
        wants_eft = not wants_ach and bool(re.search(r'\beft\b', p_work))
        wants_autodraft = any(k in p_work for k in ('autodraft', 'auto draft', 'auto-draft'))
        wants_cash = bool(re.search(r'\bcash\b', p_work))
        wants_wire = bool(re.search(r'\bwire\b', p_work))
        wants_lockbox = any(k in p_work for k in ('elockbox', 'lockbox'))
        wants_responsive = bool(re.search(r'\bresponsive\b', p_work))
        wants_misc = bool(re.search(r'\bmisc\b', p_work))
        wants_unapplied = bool(re.search(r'\bunapplied\b', p_work))
        wants_check_num = bool(re.search(r'\b(?:check|ref|reference)\s*(?:number|num|no|#)\b', p_work))
        wants_payment_method = (
            'payment method' in p_work or wants_echeck or wants_paper_check or wants_credit_card
            or wants_debit_card or wants_ach or wants_eft or wants_autodraft or wants_cash
            or wants_wire or wants_lockbox or wants_responsive or wants_misc or wants_unapplied or wants_check_num
            or bool(re.search(r'\bpaid\s+(?:with|by|via|using|through)\b', p_work))
            or bool(re.search(r'\bpayment\s+(?:is\s+)?made\b', p_work))
        )

        # Slot C: Optional Date Filter (explicit dates, relative days, tomorrow, today, yesterday)
        explicit_slot_dates = _parse_explicit_dates(p_work)
        within_last_days_m = re.search(r'(?:within|in)?\s*(?:the\s+)?(?:last|past)\s+(\d+)\s*days?', p_work)
        is_future_due = any(k in p_work for k in ('will be due', 'going to be due', 'to be due', 'scheduled to be due'))
        if is_future_due and not matched_statuses:
            where_clauses.append("LOWER(ist.typecode) IN ('billed', 'planned')")
            desc_parts.append("scheduled to become Due (currently Billed/Planned)")

        if len(explicit_slot_dates) >= 2:
            d1, d2 = explicit_slot_dates[0], explicit_slot_dates[1]
            date_col = "i.eventdate" if ('bill' in p_work and 'due' not in p_work) else "i.paymentduedate"
            where_clauses.append(f"CAST({date_col} AS DATE) BETWEEN DATE '{d1}' AND DATE '{d2}'")
            desc_parts.append(f"between {d1} and {d2}")
        elif len(explicit_slot_dates) == 1:
            d1 = explicit_slot_dates[0]
            date_col = "i.eventdate" if ('bill' in p_work and 'due' not in p_work) else "i.paymentduedate"
            where_clauses.append(f"CAST({date_col} AS DATE) = DATE '{d1}'")
            desc_parts.append(f"on {d1}")
        elif within_last_days_m:
            n_days = within_last_days_m.group(1)
            if wants_payment_method or 'payment' in p_work:
                where_clauses.append(f"CAST(bmr.receiveddate AS DATE) >= CAST(CURRENT_DATE - INTERVAL '{n_days}' DAY AS DATE)")
                desc_parts.append(f"with payment made within the last {n_days} days")
            elif 'bill' in p_work:
                where_clauses.append(f"CAST(i.eventdate AS DATE) >= CAST(CURRENT_DATE - INTERVAL '{n_days}' DAY AS DATE)")
                desc_parts.append(f"billed within the last {n_days} days")
            else:
                where_clauses.append(f"CAST(i.paymentduedate AS DATE) >= CAST(CURRENT_DATE - INTERVAL '{n_days}' DAY AS DATE)")
                desc_parts.append(f"due within the last {n_days} days")
        elif 'tomorrow' in p_work:
            date_col = "i.eventdate" if 'bill' in p_work and 'due tomorrow' not in p_work and 'due date' not in p_work else "i.paymentduedate"
            where_clauses.append(f"CAST({date_col} AS DATE) = CAST(CURRENT_DATE + INTERVAL '1' DAY AS DATE)")
            desc_parts.append("due tomorrow" if date_col == "i.paymentduedate" else "for tomorrow")
        elif 'today' in p_work:
            if wants_payment_method or 'payment' in p_work:
                where_clauses.append("CAST(bmr.receiveddate AS DATE) = CURRENT_DATE")
                desc_parts.append("with payment made today")
            else:
                date_col = "i.eventdate" if 'bill' in p_work and 'due today' not in p_work and 'due date' not in p_work else "i.paymentduedate"
                where_clauses.append(f"CAST({date_col} AS DATE) = CURRENT_DATE")
                desc_parts.append("for today")
        elif 'yesterday' in p_work:
            if wants_payment_method or 'payment' in p_work:
                where_clauses.append("CAST(bmr.receiveddate AS DATE) = CAST(CURRENT_DATE - INTERVAL '1' DAY AS DATE)")
                desc_parts.append("with payment made yesterday")
            else:
                date_col = "i.eventdate" if 'bill' in p_work and 'due yesterday' not in p_work and 'due date' not in p_work else "i.paymentduedate"
                where_clauses.append(f"CAST({date_col} AS DATE) = CAST(CURRENT_DATE - INTERVAL '1' DAY AS DATE)")
                desc_parts.append("for yesterday")

        # Slot D: Optional Company Filter (TWIA / TFPA via real bctl_uwcompany)
        uw_select = ""
        uw_join = ""
        wants_tfpa_s7 = 'tfpa' in p_work or 'fair plan' in p_work
        wants_twia_s7 = 'twia' in p_work or 'windstorm' in p_work
        if wants_tfpa_s7 and not wants_twia_s7:
            uw_select = ",\n  uw.name AS uw_company"
            uw_join = "\nJOIN bctl_uwcompany uw ON pp.uwcompany = uw.id"
            where_clauses.append("(LOWER(uw.name) LIKE '%fair plan%' OR LOWER(uw.description) LIKE '%tfpa%' OR uw.typecode = '1001_00001')")
            desc_parts.append("for TFPA")
        elif wants_twia_s7 and not wants_tfpa_s7:
            uw_select = ",\n  uw.name AS uw_company"
            uw_join = "\nJOIN bctl_uwcompany uw ON pp.uwcompany = uw.id"
            where_clauses.append("(LOWER(uw.name) LIKE '%windstorm%' OR LOWER(uw.description) LIKE '%twia%' OR uw.typecode = '2001_00001')")
            desc_parts.append("for TWIA")

        # Slot E: Optional Account Number Filter ("Show all invoices for a given account number", "for account BC-TWIA-800101", "for account 800102")
        acc_code_match = re.search(r'\b(bc-[a-z0-9-]+|acc-[a-z0-9-]+)\b', p_work)
        acc_digits_match = re.search(r'\baccount(?:\s+number|\s+id|\s+#)?\s*[:=]?\s*(\d+)\b', p_work)
        if acc_code_match:
            acc_val = acc_code_match.group(1).upper()
            tail_digits = re.search(r'(\d{3,})$', acc_val)
            if tail_digits:
                where_clauses.append(f"(UPPER(a.accountnumber) = '{acc_val}' OR a.accountnumber LIKE '%{tail_digits.group(1)}%')")
            else:
                where_clauses.append(f"UPPER(a.accountnumber) = '{acc_val}'")
            desc_parts.append(f"for account {acc_val}")
        elif acc_digits_match:
            acc_digits = acc_digits_match.group(1)
            where_clauses.append(f"(a.accountnumber LIKE '%{acc_digits}%' OR CAST(a.id AS VARCHAR) = '{acc_digits}')")
            desc_parts.append(f"for account {acc_digits}")
        elif 'account' in p_work and not where_clauses:
            where_clauses.append("a.accountnumber IS NOT NULL")
            desc_parts.append("grouped by account number")

        # Slot F: Optional Payment Plan Join & Filter ("with payment plan", "4 pay", "2 pay", "10 pay", "full pay", "quarterly", "semi-annual", "monthly", or bctl_periodicity names)
        n_pay_match = re.search(r'\b(\d+)\s*[-]?\s*pay\b', p_work)
        wants_full_pay = any(k in p_work for k in ('full pay', 'full-pay', 'single pay', '100%', 'annual pay', 'annual plan', 'every year')) or (n_pay_match and n_pay_match.group(1) == '1')
        wants_quarterly = any(k in p_work for k in ('quarterly', 'quarter pay')) or (n_pay_match and n_pay_match.group(1) == '4')
        wants_semiannual = any(k in p_work for k in ('semi-annual', 'semiannual', 'semi annual', '50/50', 'half pay', 'every six months')) or (n_pay_match and n_pay_match.group(1) == '2')
        wants_monthly = any(k in p_work for k in ('monthly', 'month pay')) or (n_pay_match and n_pay_match.group(1) in ('10', '12'))
        wants_payment_plan = (
            'payment plan' in p_work or n_pay_match is not None or wants_full_pay
            or wants_quarterly or wants_semiannual or wants_monthly
            or 'periodicity' in p_work
        )

        plan_select = ",\n  pln.name AS payment_plan,\n  btp.typecode AS plan_subtype,\n  per.name AS billing_periodicity" if wants_payment_plan else ""
        plan_join = "\nLEFT JOIN bc_plan pln ON pp.paymentplanid = pln.id\nLEFT JOIN bctl_plan btp ON pln.subtype = btp.id\nLEFT JOIN bctl_periodicity per ON pln.periodicity = per.id" if wants_payment_plan else ""

        if wants_quarterly:
            where_clauses.append("pln.name = '4 Pay'")
            desc_parts.append("on a 4 Pay payment plan")
        elif wants_semiannual:
            where_clauses.append("pln.name = '2 Pay'")
            desc_parts.append("on a 2 Pay payment plan")
        elif wants_monthly:
            n_val = n_pay_match.group(1) if n_pay_match else '10'
            where_clauses.append(f"pln.name = '{n_val} Pay'")
            desc_parts.append(f"on a {n_val} Pay payment plan")
        elif wants_full_pay:
            where_clauses.append("pln.name = 'Full Pay'")
            desc_parts.append("on a Full Pay payment plan")
        elif n_pay_match:
            n_val = n_pay_match.group(1)
            where_clauses.append(f"pln.name = '{n_val} Pay'")
            desc_parts.append(f"on a {n_val} Pay payment plan")
        elif wants_payment_plan:
            desc_parts.append("with payment plan details")

        # Slot G: Optional Payment Method & Check/Reference Number Join & Filter (bctl_paymentmethod, bc_paymentinstrument, bc_basemoneyreceived)
        pm_select = ",\n  pm.name AS payment_method,\n  bmr.refnumber AS check_number,\n  bmr.amount AS paid_amount,\n  bmr.receiveddate AS received_date" if wants_payment_method else ""
        pm_join = "\nJOIN bc_basemoneyreceived bmr ON bmr.accountid = a.id\nJOIN bc_paymentinstrument pi ON bmr.paymentinstrumentid = pi.id\nJOIN bctl_paymentmethod pm ON pm.id = pi.paymentmethod" if wants_payment_method else ""

        if wants_echeck:
            if 'aci echeck' in p_work:
                where_clauses.append("pm.name = 'ACI eCheck'")
                desc_parts.append("paid via ACI eCheck")
            elif 'agent echeck' in p_work:
                where_clauses.append("pm.name = 'Agent eCheck'")
                desc_parts.append("paid via Agent eCheck")
            elif 'dbp echeck tfpa' in p_work:
                where_clauses.append("pm.name = 'DBP eCheck TFPA'")
                desc_parts.append("paid via DBP eCheck TFPA")
            elif 'dbp echeck' in p_work:
                where_clauses.append("pm.name = 'DBP eCheck'")
                desc_parts.append("paid via DBP eCheck")
            elif 'guest pay echeck' in p_work:
                where_clauses.append("pm.name = 'Guest Pay eCheck'")
                desc_parts.append("paid via Guest Pay eCheck")
            else:
                where_clauses.append("pm.name = 'ECheck'")
                desc_parts.append("paid via ECheck")
        elif wants_paper_check:
            where_clauses.append("pm.name = 'Check'")
            desc_parts.append("paid via Check")
        elif wants_credit_card:
            if 'aci credit card' in p_work:
                where_clauses.append("pm.name = 'ACI Credit Card'")
                desc_parts.append("paid via ACI Credit Card")
            elif 'guest pay credit card' in p_work:
                where_clauses.append("pm.name = 'Guest Pay Credit Card'")
                desc_parts.append("paid via Guest Pay Credit Card")
            else:
                where_clauses.append("pm.name = 'Credit Card'")
                desc_parts.append("paid via Credit Card")
        elif wants_debit_card:
            if 'aci debit card' in p_work:
                where_clauses.append("pm.name = 'ACI Debit Card'")
                desc_parts.append("paid via ACI Debit Card")
            elif 'guest pay debit card' in p_work:
                where_clauses.append("pm.name = 'Guest Pay Debit Card'")
                desc_parts.append("paid via Guest Pay Debit Card")
            else:
                where_clauses.append("pm.name = 'ACI Debit Card'")
                desc_parts.append("paid via ACI Debit Card")
        elif wants_ach:
            where_clauses.append("pm.name = 'ACH/EFT'")
            desc_parts.append("paid via ACH/EFT")
        elif wants_eft:
            if 'agent eft' in p_work:
                where_clauses.append("pm.name = 'Agent EFT'")
                desc_parts.append("paid via Agent EFT")
            elif 'dbp eft' in p_work:
                where_clauses.append("pm.name = 'DBP EFT'")
                desc_parts.append("paid via DBP EFT")
            else:
                where_clauses.append("pm.name = 'EFT'")
                desc_parts.append("paid via EFT")
        elif wants_autodraft:
            where_clauses.append("pm.name = 'AutoDraft'")
            desc_parts.append("paid via AutoDraft")
        elif wants_cash:
            where_clauses.append("pm.name = 'Cash'")
            desc_parts.append("paid via Cash")
        elif wants_wire:
            where_clauses.append("pm.name = 'Wire'")
            desc_parts.append("paid via Wire")
        elif wants_lockbox:
            where_clauses.append("pm.name = 'ELockbox'")
            desc_parts.append("paid via ELockbox")
        elif wants_responsive:
            where_clauses.append("pm.name = 'Responsive'")
            desc_parts.append("paid via Responsive")
        elif wants_misc:
            where_clauses.append("pm.name = 'Misc'")
            desc_parts.append("paid via Misc")
        elif wants_unapplied:
            where_clauses.append("pm.name = 'Unapplied fund (Account)'")
            desc_parts.append("paid via Unapplied Fund")
        elif wants_payment_method:
            desc_parts.append("with payment method and check/reference number details")

        base_retired = ["i.retired = 0", "pp.retired = 0"]
        all_where = base_retired + where_clauses if where_clauses else base_retired + ["i.amountdue >= 0"]
        where_str = "\n  AND ".join(all_where)
        desc_str = " ".join(desc_parts) if desc_parts else "matching criteria"
        order_col = "a.accountnumber ASC, i.paymentduedate DESC" if ('account' in p_work and len(where_clauses) == 1 and 'a.accountnumber' in where_clauses[0]) else ("bmr.amount DESC" if wants_payment_method else "past_due_balance DESC")

        return {
            "sql": f"""SELECT DISTINCT
  pp.policynumber,
  i.invoicenumber,
  a.accountnumber,
  a.accountname{uw_select}{plan_select}{pm_select},
  i.eventdate AS bill_date,
  i.paymentduedate AS duedate,
  i.amount AS billed_amount,
  i.amountdue AS past_due_balance,
  ist.name AS status
FROM bc_invoice i
JOIN bctl_invoicestatus ist ON ist.id = i.status
JOIN bc_account a ON i.accountid = a.id
JOIN bc_policy bp ON bp.accountid = a.id
JOIN bc_policyperiod pp ON pp.policyid = bp.id{uw_join}{plan_join}{pm_join}
WHERE {where_str}
ORDER BY {order_col}
LIMIT {limit};""",
            "explanation": f"Retrieves policies and invoices {desc_str} from bc_invoice joined with bctl_invoicestatus, bc_account, bc_policy, and bc_policyperiod.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    # 8. Open Activities with Typelist Status Join
    if 'activit' in p and any(k in p for k in ('open', 'status', 'pending', 'assigned')):
        return {
            "sql": f"""SELECT 
  act.id,
  act.subject,
  act.targetdate,
  s.name AS activity_status,
  act.description
FROM bc_activity act
JOIN bctl_activitystatus s ON act.status = s.id
WHERE s.typecode = 'open'
ORDER BY act.targetdate ASC
LIMIT {limit};""",
            "explanation": "Retrieves open activities joined with bctl_activitystatus typelist to resolve status typecode.",
            "confidence": "high",
            "insufficientInfo": None,
            "suggestedChartType": "table"
        }

    return None


async def generate_sql(prompt: str, schema: Dict[str, Any], suite: Optional[str] = None) -> Dict[str, Any]:
    """Generates verified SQL query from natural language prompt."""
    # Step 1 & 2: Check information sufficiency
    is_sufficient, insufficiency_msg = check_information_sufficiency(prompt, schema)
    if not is_sufficient:
        return {
            "sql": None,
            "insufficientInfo": insufficiency_msg,
            "explanation": "Requested attribute does not exist in the database schema catalog.",
            "confidence": "low",
            "suggestedChartType": "table"
        }

    # Check deterministic rules for zero-latency responses
    deterministic = get_deterministic_guidewire_query(prompt, schema, suite)
    if deterministic:
        return deterministic

    # Build prompt for Ollama
    is_sqlcoder = "sqlcoder" in selected_model.lower()
    if is_sqlcoder:
        formatted_prompt = build_defog_sqlcoder_prompt(schema, prompt, suite)
    else:
        system_prompt = build_anti_hallucination_system_prompt(schema, prompt, suite)
        formatted_prompt = f"{system_prompt}\n\nUSER QUESTION: {prompt}\n\nRespond with JSON:"

    # Call Ollama API
    try:
        async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT_SECONDS) as client:
            resp = await client.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": selected_model,
                    "prompt": formatted_prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.0,
                        "num_predict": 512
                    }
                }
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Ollama returned HTTP {resp.status_code}: {resp.text}")

            result = resp.json()
            raw_text = result.get("response", "").strip()

            # Parse SQL from response
            generated_sql = None
            explanation = "Generated by local Ollama model."
            confidence = "high"
            suggested_chart = "table"

            if is_sqlcoder:
                sql_match = re.search(r'```(?:sql)?\s*([\s\S]*?)```', raw_text, re.IGNORECASE)
                if sql_match:
                    generated_sql = sql_match.group(1).strip()
                elif raw_text.upper().startswith("SELECT") or raw_text.upper().startswith("WITH"):
                    generated_sql = raw_text.split(";")[0] + ";"
                else:
                    generated_sql = raw_text
                explanation = f"SQL query generated by {selected_model} grounded in Guidewire schema."
            else:
                # Expect JSON
                try:
                    json_match = re.search(r'\{[\s\S]*\}', raw_text)
                    if json_match:
                        parsed = json.loads(json_match.group(0))
                        generated_sql = parsed.get("sql")
                        explanation = parsed.get("explanation", explanation)
                        confidence = parsed.get("confidence", "high")
                        suggested_chart = parsed.get("suggestedChartType", "table")
                        if parsed.get("insufficientInfo"):
                            return parsed
                except Exception:
                    pass

            if not generated_sql:
                raise RuntimeError("Model did not return a valid SQL query.")

            # Sanitize common Guidewire LLM column hallucinations before catalog verification
            generated_sql = re.sub(r'\bpp\.policyperiodid\b', 'pp.id', generated_sql, flags=re.IGNORECASE)
            generated_sql = re.sub(r'\b(i|bi|inv)\.account_id\b', r'\1.accountid', generated_sql, flags=re.IGNORECASE)
            generated_sql = re.sub(r'\b(b|bmr)\.invoice_id\b', r'\1.invoiceid', generated_sql, flags=re.IGNORECASE)
            generated_sql = re.sub(r'\b(b|bmr)\.policyperiod_id\b', r'\1.policyperiodid', generated_sql, flags=re.IGNORECASE)

            # Step 4: Pre-flight catalog check
            is_valid, catalog_err, _ = verify_sql_against_catalog(generated_sql, schema)
            if not is_valid:
                raise ValueError(catalog_err)

            return {
                "sql": generated_sql,
                "explanation": explanation,
                "confidence": confidence,
                "insufficientInfo": None,
                "suggestedChartType": suggested_chart
            }

    except httpx.TimeoutException:
        raise RuntimeError(f"Ollama local inference timed out after {int(OLLAMA_TIMEOUT_SECONDS)}s on CPU. Consider selecting a faster model in Settings.")
    except Exception as e:
        err_msg = str(e) or type(e).__name__
        raise RuntimeError(f"Ollama text-to-SQL generation failed: {err_msg}")
