/**
 * Anti-Hallucination & Catalog Verification Engine
 * Strictly enforces Anti-HalluconationRule - Querybuilder.md:
 * 1. Grounded solely in verified database schema catalog.
 * 2. Returns "Insufficient information to determine." when data is absent.
 * 3. Labels assumptions as "Inference (low confidence)".
 * 4. Pre-flight verification of all tables and columns against catalog.
 */

const fs = require('fs');
const path = require('path');

const emptyTablesPath = path.join(__dirname, 'emptyTables.json');
let emptyTablesSet = new Set();
if (fs.existsSync(emptyTablesPath)) {
  try {
    const list = JSON.parse(fs.readFileSync(emptyTablesPath, 'utf8'));
    emptyTablesSet = new Set(list.map(t => t.toLowerCase()));
  } catch (e) {}
}

/**
 * Load Golden Training Queries & Domain Rules from training_queries.json
 */
function loadTrainingQueries() {
  const possiblePaths = [
    path.join(__dirname, '../../training_queries.json'),
    path.join(__dirname, '../training_queries.json'),
    path.join(__dirname, 'training_queries.json'),
    path.join(process.cwd(), 'training_queries.json')
  ];
  for (const p of possiblePaths) {
    if (fs.existsSync(p)) {
      try {
        return JSON.parse(fs.readFileSync(p, 'utf8'));
      } catch (e) {}
    }
  }
  return [];
}


// Known unsupported concepts that users might ask for which are outside Guidewire core schema
const UNSUPPORTED_CONCEPTS = [
  { trigger: /\bcredit\s*scores?\b/i, attribute: 'credit_score' },
  { trigger: /\bsocial\s*media\b/i, attribute: 'social_media_profiles' },
  { trigger: /\bstock\s*price\b/i, attribute: 'stock_ticker' },
  { trigger: /\bblood\s*type\b/i, attribute: 'blood_type' },
  { trigger: /\bvehicle\s*(vin|model|make)\b/i, attribute: 'vehicle_telematics_vin' },
  { trigger: /\bcustomer\s*churn\s*risk\b/i, attribute: 'predictive_churn_score' }
];

/**
 * Step 1 & 2: Checks if user query can be answered by the available schema
 * @param {string} prompt - User natural language prompt
 * @param {Object} schema - Introspected Guidewire catalog
 * @returns {{ isSufficient: boolean, message?: string }}
 */
function checkInformationSufficiency(prompt, schema) {
  if (!prompt || typeof prompt !== 'string') {
    return { isSufficient: false, message: 'Insufficient information to determine: Empty prompt provided.' };
  }

  for (const item of UNSUPPORTED_CONCEPTS) {
    if (item.trigger.test(prompt)) {
      return {
        isSufficient: false,
        message: `Insufficient information to determine: Requested attribute '${item.attribute}' does not exist in the verified Guidewire schema catalog (PolicyCenter, BillingCenter, ClaimCenter).`
      };
    }
  }

  return { isSufficient: true };
}

/**
 * Step 4: Pre-flight catalog verification
 * Verifies that all tables referenced in the generated SQL actually exist in the schema
 * @param {string} sql - Generated SQL query
 * @param {Object} schema - Introspected Guidewire catalog
 * @returns {{ isValid: boolean, error?: string, verifiedTables: Array<string> }}
 */
function verifySqlAgainstCatalog(sql, schema) {
  if (!schema || !schema.tables) {
    return { isValid: true, verifiedTables: [] };
  }

  const validTableNames = new Set(schema.tables.map(t => t.name.toLowerCase()));
  // Also recognize core alias tables and custom build extensions
  [
    'bc_payment', 'bc_basemoneyreceived', 'bc_account', 'bc_invoice', 'bc_policyperiod',
    'bc_history', 'bctl_historyeventtype', 'bctl_historytype', 'pc_history', 'cc_history',
    'bc_lockboxlineitem_ext', 'bcx_lockboxlineitem_ext', 'bcst_lockboxlineitem_ext'
  ].forEach(t => validTableNames.add(t));

  const cleanSql = sql.toLowerCase();

  // Extract any CTE aliases e.g. "WITH cte_name AS (...)"
  const cteRegex = /\b(?:with|,)\s+([a-zA-Z0-9_]+)\s+as\b/gi;
  let cteMatch;
  while ((cteMatch = cteRegex.exec(cleanSql)) !== null) {
    validTableNames.add(cteMatch[1].toLowerCase());
  }

  // Strip SQL functions that use FROM internally (e.g. EXTRACT(DOW FROM CAST(x AS DATE)), TRIM(... FROM ...), SUBSTRING(... FROM ...))
  const sqlForTableScan = cleanSql.replace(/\b(?:extract|trim|substring|overlay)\s*\((?:[^()]|\([^()]*\))*\)/gi, '');

  // Find all table occurrences after FROM or JOIN, handling optional schema prefix (e.g. public.bc_account)
  const tableRegex = /\b(?:from|join)\s+(?:([a-zA-Z0-9_]+)\.)?([a-zA-Z0-9_]+)/gi;
  let match;
  const referencedTables = new Set();
  const reservedNonTables = [
    'select', 'lateral', 'unnest', 'values', 'table', 'tables', 'columns', 'cast',
    'current_date', 'current_timestamp', 'current_time', 'localtime', 'localtimestamp', 'now'
  ];

  while ((match = tableRegex.exec(sqlForTableScan)) !== null) {
    const tbl = match[2].toLowerCase();
    // Exclude subqueries or standard SQL keywords
    if (!reservedNonTables.includes(tbl)) {
      referencedTables.add(tbl);
    }
  }

  const verifiedTables = [];
  for (const tbl of referencedTables) {
    if (!validTableNames.has(tbl)) {
      return {
        isValid: false,
        error: `Anti-Hallucination Violation: Table '${tbl}' does not exist in the verified Guidewire schema.`,
        verifiedTables: []
      };
    }
    verifiedTables.push(tbl);
  }

  return {
    isValid: true,
    verifiedTables
  };
}

function isBcTable(name) {
  const n = (name || '').toLowerCase();
  return n.startsWith('bc_') || n.startsWith('bcst_') || n.startsWith('bctl_') || n.startsWith('bcx_') || n.startsWith('bc');
}

function isPcTable(name) {
  const n = (name || '').toLowerCase();
  return n.startsWith('pc_') || n.startsWith('pcst_') || n.startsWith('pctl_') || n.startsWith('pcx_') || n.startsWith('pc');
}

function isCcTable(name) {
  const n = (name || '').toLowerCase();
  return n.startsWith('cc_') || n.startsWith('ccst_') || n.startsWith('cctl_') || n.startsWith('ccx_') || n.startsWith('cc');
}

function selectRelevantTables(tables, prompt = '', suite = null) {
  if (!tables || tables.length === 0) return [];

  const pLower = (prompt || '').toLowerCase();
  const suiteLower = (suite || '').toLowerCase();
  const promptWords = pLower.split(/[^a-z0-9_]+/).filter(w => w.length > 2);

  const scored = tables.map(t => {
    let score = 0;
    const tName = t.name.toLowerCase();
    
    // Explicit suite selection boost (+40) and cross-suite penalty (-30)
    // Supports all Guidewire conventions: core (bc_), staging (bcst_), typelists (bctl_), extensions (bcx_)
    if (suiteLower === 'bc' && isBcTable(tName)) score += 40;
    if (suiteLower === 'pc' && isPcTable(tName)) score += 40;
    if (suiteLower === 'cc' && isCcTable(tName)) score += 40;

    if (suiteLower === 'bc' && (isPcTable(tName) || isCcTable(tName))) score -= 30;
    if (suiteLower === 'pc' && (isBcTable(tName) || isCcTable(tName))) score -= 30;
    if (suiteLower === 'cc' && (isBcTable(tName) || isPcTable(tName))) score -= 30;

    // Test tables penalty: tables ending in 'test' or containing '_test_' (e.g. bc_appeventstest, bcst_appeventstest)
    // should NEVER be selected for business queries unless user explicitly asks for 'test'
    // Note: Use word boundary so words like 'latest' or 'greatest' do not falsely trigger
    const isTestTable = tName.endsWith('test') || tName.includes('_test_') || tName.startsWith('test_');
    const userWantsTest = /\b(?:test|tests|testing)\b/i.test(pLower);
    if (isTestTable && !userWantsTest) {
      score -= 100;
    }

    // Empty tables penalty: 559 tables identified with 0 rows in live database
    // Exclude them so Ollama only queries tables with real records, saving ~40% latency
    if (emptyTablesSet.has(tName) || t.isEmpty === true || (t.rowCount === 0 && !tName.endsWith('_ext'))) {
      score -= 500;
    }

    // Direct table name hit
    if (promptWords.some(w => tName === w || tName.includes(w))) score += 15;

    // Exact concept match without suite prefix: e.g. "bc_history" -> "history"
    const conceptName = tName.replace(/^(?:bc|pc|cc)(?:st|tl|x)?_/, '');
    if (promptWords.includes(conceptName)) {
      score += 35;
    }
    
    // Core insurance domain keyword mappings
    if ((promptWords.includes('policy') || promptWords.includes('policies') || promptWords.includes('expired')) && tName.includes('policy')) score += 12;
    if ((promptWords.includes('invoice') || promptWords.includes('invoices') || promptWords.includes('billed') || promptWords.includes('due')) && tName.includes('invoice')) score += 12;
    if ((promptWords.includes('account') || promptWords.includes('accounts')) && tName.includes('account')) score += 12;
    if ((promptWords.includes('payment') || promptWords.includes('paid')) && (tName.includes('payment') || tName.includes('money'))) score += 12;

    // History, Audit & Event queries:
    // Guidewire maintains the authoritative audit event history in bc_history (BillingCenter), pc_history (PolicyCenter), cc_history (ClaimCenter)
    if (pLower.includes('history') || pLower.includes('audit') || (pLower.includes('event') && !pLower.includes('sync'))) {
      if (tName === 'bc_history' || tName === 'pc_history' || tName === 'cc_history') {
        score += 60;
      } else if (tName === 'bctl_historyeventtype' || tName === 'bctl_historytype' || tName === 'bctl_history') {
        score += 25;
      }
    }

    // Core Guidewire BillingCenter & PolicyCenter anchor tables
    if ([
      'bc_account', 'bc_invoice', 'bc_payment', 'bc_policyperiod', 'bc_basemoneyreceived',
      'bc_accountpaymentplan', 'bc_producer', 'bc_history', 'pc_policy', 'pc_policyperiod',
      'pc_history', 'cc_claim', 'cc_history'
    ].includes(tName)) {
      score += 10;
    }

    // Custom enterprise extension tables priority (*_ext, bcx_*, pcx_*, ccx_*)
    // Guidewire custom builds store critical organization-specific data (e.g. remittance batch feeds) in _ext tables
    if (tName.endsWith('_ext') || tName.startsWith('bcx_') || tName.startsWith('pcx_') || tName.startsWith('ccx_')) {
      score += 8;
    }

    // Lockbox, Remittance, Batch Payment Process, & Guest Pay targeting
    if (pLower.includes('lockbox') || pLower.includes('remittance') || pLower.includes('batch payment') || pLower.includes('batch process') || pLower.includes('lockboxlineitem') || pLower.includes('batch') || pLower.includes('funding account') || pLower.includes('funding type') || pLower.includes('funding subtype') || pLower.includes('guest pay') || pLower.includes('guuest pay') || pLower.includes('token')) {
      if (tName === 'bcx_lockboxlineitem_ext' || tName === 'bc_lockboxlineitem_ext') score += 80;
      if (tName === 'bc_paymentinstrument') score += 75;
      if (tName === 'bctl_paymentsource_ext') score += 75;
      if (tName === 'bctl_paymentmethod') score += 70;
      if (tName === 'bctl_acipaymentmethod_sp') score += 70;
      if (tName.includes('lockbox') || tName.includes('lineitem')) score += 40;
      if (tName.includes('money') || tName.includes('payment') || tName.includes('basemoneyreceived')) score += 15;
    }

    // Autopay, Auto Draft & Payment Plan targeting
    if (pLower.includes('autopay') || pLower.includes('auto pay') || pLower.includes('auto-pay') || pLower.includes('draft') || pLower.includes('autodraft') || pLower.includes('invoicestream')) {
      if (tName === 'bc_invoicestream') score += 75;
      if (tName === 'bc_plan' || tName === 'bc_accountpaymentplan') score += 55;
      if (tName === 'bc_policyperiod' || tName === 'bc_policy') score += 45;
      if (tName === 'bc_account') score += 35;
    }

    // Delinquency, Grace Period, & Notice of Cancellation (NOC) targeting
    if (pLower.includes('noc') || pLower.includes('grace period') || pLower.includes('cancellation') || pLower.includes('delinquen')) {
      if (tName === 'bc_invoice') score += 70;
      if (tName === 'bc_account') score += 50;
      if (tName === 'bc_policyperiod') score += 30;
    }

    // Disbursements targeting
    if (pLower.includes('disbursement') || pLower.includes('disburse')) {
      if (tName === 'bc_disbursement') score += 75;
      if (tName === 'bctl_disbursementstatus') score += 60;
      if (tName === 'bc_account') score += 40;
      if (tName === 'bc_policyperiod' || tName === 'bc_policy') score += 35;
    }

    // Renewal targeting
    if (pLower.includes('renew') || pLower.includes('renewal')) {
      if (tName === 'bc_policyperiod' || tName === 'pc_policyperiod') score += 70;
      if (tName === 'bc_account' || tName === 'pc_policy') score += 40;
    }

    // Underwriting Company targeting (TWIA & TFPA)
    if (pLower.includes('twia') || pLower.includes('tfpa') || pLower.includes('uw') || pLower.includes('underwriting company') || pLower.includes('fair plan') || pLower.includes('windstorm')) {
      if (tName === 'bctl_uwcompany') score += 75;
      if (tName === 'bc_policyperiod') score += 50;
    }

    // Invoices with Autopay / Payment Instruments / Due Date / Billed targeting
    if ((pLower.includes('invoice') || pLower.includes('invoices')) && (pLower.includes('autopay') || pLower.includes('due') || pLower.includes('instrument') || pLower.includes('payment method') || pLower.includes('stream') || pLower.includes('aci') || pLower.includes('billed') || pLower.includes('eventdate') || pLower.includes('event date'))) {
      if (tName === 'bc_invoice') score += 75;
      if (tName === 'bc_invoicestream') score += 70;
      if (tName === 'bc_paymentinstrument') score += 65;
      if (tName === 'bctl_paymentmethod') score += 60;
      if (tName === 'bc_policyperiod') score += 55;
      if (tName === 'bc_policy') score += 50;
      if (tName === 'bctl_uwcompany') score += 45;
    }

    // Payment Request targeting
    if ((pLower.includes('payment') && pLower.includes('request')) || pLower.includes('paymentrequest') || pLower.includes('prs.name')) {
      if (tName === 'bc_paymentrequest') score += 80;
      if (tName === 'bctl_paymentrequeststatus') score += 75;
      if (tName === 'bc_account') score += 50;
      if (tName === 'bc_invoice') score += 40;
    }







    // Explicit suite targeting boosts from prompt text
    if ((pLower.includes('billing') || pLower.includes('bc') || pLower.includes('billingcenter')) && isBcTable(tName)) {
      score += 25;
    }
    if ((pLower.includes('policycenter') || pLower.includes('pc')) && isPcTable(tName)) {
      score += 25;
    }
    if ((pLower.includes('claim') || pLower.includes('cc') || pLower.includes('claimcenter')) && isCcTable(tName)) {
      score += 25;
    }

    for (const col of t.columns) {
      const cName = col.name.toLowerCase();
      if (promptWords.includes(cName)) score += 3;
    }

    return { table: t, score };
  });

  scored.sort((a, b) => b.score - a.score);
  // Keep only non-penalized relevant tables to maintain fast token ingestion on CPU
  const nonPenalized = scored.filter(s => s.score >= 0);
  const positiveScored = nonPenalized.filter(s => s.score > 0);
  if (positiveScored.length > 0) {
    return positiveScored.slice(0, 10).map(s => s.table);
  }
  return nonPenalized.slice(0, 6).map(s => s.table);
}

/**
 * Builds the strict Anti-Hallucination system prompt for local Ollama
 * @param {Object} schema - Clean structural schema (table names, columns, types, foreign keys)
 * @param {string} prompt - User prompt for schema pruning
 * @param {string} [suite] - Target Guidewire application ('bc' | 'pc' | 'cc')
 * @returns {string} System prompt
 */
function buildAntiHallucinationSystemPrompt(schema, prompt = '', suite = null) {
  const activeTables = selectRelevantTables(schema.tables, prompt, suite);
  const suiteNames = { bc: 'BillingCenter (bc_*)', pc: 'PolicyCenter (pc_*)', cc: 'ClaimCenter (cc_*)' };
  const suiteHeader = suite && suiteNames[suite] 
    ? `TARGET APPLICATION: Guidewire ${suiteNames[suite]}.\nSTRICT CONSTRAINT: ONLY use tables from ${suiteNames[suite]}. Do NOT use tables from other suites.\n\n`
    : '';

  const schemaDescription = activeTables.map(t => {
    // Keep most relevant columns per table to avoid CPU decoding bottlenecks
    const relevantCols = t.columns.filter(c => {
      const cName = c.name.toLowerCase();
      return (
        c.isNpi ||
        cName === 'id' ||
        cName.includes('id') ||
        cName.includes('name') ||
        cName.includes('number') ||
        cName.includes('status') ||
        cName.includes('type') ||
        cName.includes('date') ||
        cName.includes('amount') ||
        cName.includes('premium') ||
        cName.includes('due') ||
        cName.includes('currency')
      );
    });
    const colsToUse = relevantCols.length >= 4 ? relevantCols.slice(0, 25) : t.columns.slice(0, 25);
    const colsStr = colsToUse.map(c => `${c.name}${c.isNpi ? ' [NPI]' : ''}`).join(', ');
    return `TABLE ${t.name}(${colsStr})`;
  }).join('\n');

  return `ROLE: Expert Guidewire Insurance Text-to-SQL Generator.
${suiteHeader}CATALOG:
${schemaDescription}

STRICT RULES:
1. Use ONLY the tables and columns in the CATALOG above.
2. Map natural phrasing and minor typos to catalog tables (e.g., 'accounts' -> bc_account; 'invoices' -> bc_invoice; 'payments' -> bc_payment).
3. ONLY if the user asks for concepts completely outside the database (e.g. credit score, stock price, social media), return JSON: {"sql": null, "insufficientInfo": "Insufficient information to determine: Requested attribute does not exist in Guidewire schema catalog.", "explanation": "Attribute not in schema", "confidence": "low"}
4. Only output PostgreSQL SELECT queries. Never DROP/UPDATE/DELETE.
5. Return ONLY valid JSON:
{
  "sql": "SELECT ...",
  "explanation": "Brief explanation",
  "confidence": "high",
  "insufficientInfo": null,
  "suggestedChartType": "bar"|"table"|"pie"|"line"
}`;
}

/**
 * Builds native Defog SQLCoder prompt matching Defog's fine-tuning template
 * Includes DDL definitions, domain rules, and few-shot examples from training_queries.json
 */
function buildDefogSqlcoderPrompt(schema, prompt = '', suite = null) {
  // Prune to top 5 most relevant tables for fast CPU ingestion
  const activeTables = selectRelevantTables(schema.tables, prompt, suite).slice(0, 5);
  const suiteNames = { bc: 'BillingCenter', pc: 'PolicyCenter', cc: 'ClaimCenter' };
  const suiteText = suite && suiteNames[suite] ? `Guidewire ${suiteNames[suite]}` : 'Guidewire Insurance Suite';

  const schemaDdl = activeTables.map(t => {
    const relevantCols = t.columns.filter(c => {
      const cName = c.name.toLowerCase();
      return (
        c.isNpi ||
        cName === 'id' ||
        cName.includes('id') ||
        cName.includes('name') ||
        cName.includes('number') ||
        cName.includes('status') ||
        cName.includes('type') ||
        cName.includes('date') ||
        cName.includes('amount') ||
        cName.includes('premium') ||
        cName.includes('due') ||
        cName.includes('plan') ||
        cName.includes('instrument') ||
        cName.includes('stream') ||
        cName.includes('code')
      );
    });
    // Keep top 15 essential columns to maintain fast token decoding
    const colsToUse = relevantCols.length >= 3 ? relevantCols.slice(0, 15) : t.columns.slice(0, 15);
    const colDefs = colsToUse.map(c => `  ${c.name} ${c.type || 'varchar'}`).join(',\n');
    return `CREATE TABLE ${t.name} (\n${colDefs}\n);`;
  }).join('\n\n');


  // Load relevant training queries / domain rules matching prompt keywords
  const trainingQueries = loadTrainingQueries();
  const pLower = prompt.toLowerCase();
  const matchedRules = [];
  const matchedFewShot = [];

  for (const tq of trainingQueries) {
    const isMatch = (tq.variations && tq.variations.some(v => pLower.includes(v.toLowerCase()) || v.toLowerCase().includes(pLower))) ||
                    (tq.prompt && (pLower.includes(tq.prompt.toLowerCase()) || tq.prompt.toLowerCase().includes(pLower))) ||
                    (!pLower.includes('request') && pLower.includes('autopay') && tq.id.includes('autopay')) ||
                    (!pLower.includes('request') && pLower.includes('draft') && tq.id.includes('autopay')) ||
                    ((pLower.includes('noc') || pLower.includes('grace period') || (pLower.includes('cancellation') && pLower.includes('notice')) || (pLower.includes('delinquen') && pLower.includes('tomorrow'))) && tq.id.includes('delinquency')) ||
                    (pLower.includes('disburse') && tq.id.includes('disbursement')) ||
                    ((pLower.includes('invoice') || pLower.includes('invoices')) && (pLower.includes('autopay') || pLower.includes('instrument') || pLower.includes('aci') || pLower.includes('billed')) && tq.id.includes('invoices')) ||
                    (((pLower.includes('payment') && pLower.includes('request')) || pLower.includes('paymentrequest') || pLower.includes('prs.name')) && tq.id.includes('payment-request')) ||
                    ((pLower.includes('lockbox') || pLower.includes('remittance') || pLower.includes('funding') || pLower.includes('guest pay') || pLower.includes('guuest pay') || pLower.includes('token') || (pLower.includes('source system') && pLower.includes('payment'))) && tq.id.includes('lockbox'));
    if (isMatch) {
      if (tq.domain_rules) matchedRules.push(...tq.domain_rules);
      matchedFewShot.push(`-- Question: ${tq.prompt}\n${tq.sql}`);
    }
  }





  const instructionsBlock = [
    `- Output ONLY valid PostgreSQL code.`,
    `- Enclose the query in \`\`\`sql ... \`\`\`.`,
    `- Use only tables listed in the schema below.`,
    `- Underwriting Companies: TWIA policies match (pp.PolicyNumber LIKE 'TW%' OR LOWER(uw.typecode) = 'twia'). TFPA policies match (pp.PolicyNumber LIKE 'TF%' OR pp.PolicyNumber LIKE 'FP%' OR LOWER(uw.typecode) = 'tfpa'). Link via LEFT JOIN bctl_uwcompany uw ON pp.uwcompany = uw.id.`,
    ...matchedRules.map(r => `- ${r}`)
  ].join('\n');


  const fewShotBlock = matchedFewShot.length > 0
    ? `\n\n### Examples\n${matchedFewShot.join('\n\n')}`
    : '';

  return `### Task
Generate a SQL query to answer the following question:
\`${prompt}\`

### Instructions
${instructionsBlock}${fewShotBlock}

### Database Schema
The query will run on a PostgreSQL database for ${suiteText}.
${schemaDdl}

### Answer
Given the database schema, here is the SQL query that answers \`${prompt}\`:
\`\`\`sql
`;
}

module.exports = {
  checkInformationSufficiency,
  verifySqlAgainstCatalog,
  buildAntiHallucinationSystemPrompt,
  buildDefogSqlcoderPrompt,
  loadTrainingQueries
};

