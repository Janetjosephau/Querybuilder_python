/**
 * Local Ollama Integration Engine
 * 100% offline, air-gapped Text-to-SQL generation for Guidewire Insurance Suite.
 */

const http = require('http');
const os = require('os');
const { buildAntiHallucinationSystemPrompt, buildDefogSqlcoderPrompt, verifySqlAgainstCatalog, checkInformationSufficiency } = require('./antiHallucination');

const OLLAMA_HOST = process.env.OLLAMA_HOST || '127.0.0.1';
const OLLAMA_PORT = process.env.OLLAMA_PORT || 11434;
const OLLAMA_TIMEOUT_MS = parseInt(process.env.OLLAMA_TIMEOUT_MS, 10) || 180000;
let selectedModel = 'pxlksr/defog_sqlcoder-7b-2:Q4_K_S';



/**
 * Make an HTTP request to local Ollama daemon
 */
function callOllamaApi(endpoint, method = 'GET', data = null) {
  return new Promise((resolve, reject) => {
    const postData = data ? JSON.stringify(data) : null;
    const options = {
      hostname: OLLAMA_HOST,
      port: OLLAMA_PORT,
      path: endpoint,
      method: method,
      headers: {
        'Content-Type': 'application/json',
        ...(postData ? { 'Content-Length': Buffer.byteLength(postData) } : {})
      },
      timeout: OLLAMA_TIMEOUT_MS
    };

    const req = http.request(options, (res) => {
      let body = '';
      res.on('data', chunk => { body += chunk; });
      res.on('end', () => {
        if (res.statusCode >= 200 && res.statusCode < 300) {
          try {
            resolve(JSON.parse(body));
          } catch (e) {
            resolve(body);
          }
        } else {
          reject(new Error(`Ollama API error (${res.statusCode}): ${body}`));
        }
      });
    });

    req.on('error', (err) => {
      reject(new Error(`Unable to connect to local Ollama at ${OLLAMA_HOST}:${OLLAMA_PORT} - ${err.message}`));
    });

    req.on('timeout', () => {
      req.destroy();
      reject(new Error(`Ollama request timed out after ${Math.round(OLLAMA_TIMEOUT_MS / 1000)} seconds.`));
    });

    if (postData) {
      req.write(postData);
    }
    req.end();
  });
}

/**
 * Get list of installed Ollama models
 */
async function getAvailableModels() {
  try {
    const res = await callOllamaApi('/api/tags', 'GET');
    const models = (res.models || []).map(m => m.name);
    if (!selectedModel || selectedModel === 'qwen2.5-coder:7b') {
      const sqlcoderModel = models.find(m => m.toLowerCase().includes('sqlcoder'));
      if (sqlcoderModel) {
        selectedModel = sqlcoderModel;
      }
    }
    return {
      success: true,
      models,
      current: selectedModel
    };
  } catch (err) {
    return {
      success: false,
      error: err.message,
      models: ['pxlksr/defog_sqlcoder-7b-2:Q4_K_S', 'qwen2.5-coder:7b', 'qwen3:4b', 'qwen:7b', 'llama3:latest', 'mistral:7b'],
      current: selectedModel
    };
  }
}


/**
 * Set active Ollama model
 */
function setModel(modelName) {
  selectedModel = modelName;
  return { success: true, current: selectedModel };
}

/**
 * Normalizes common Guidewire domain spelling typos before deterministic rule matching
 */
function normalizePromptTypos(text) {
  if (!text) return '';
  const typoMap = {
    deliquent: 'delinquent',
    deliquency: 'delinquency',
    deliquencies: 'delinquencies',
    disbursment: 'disbursement',
    disbursments: 'disbursements',
    polcy: 'policy',
    polcies: 'policies',
    policeis: 'policies',
    invocie: 'invoice',
    invocies: 'invoices',
    invoce: 'invoice',
    invoces: 'invoices',
    accout: 'account',
    accouts: 'accounts',
    acount: 'account',
    acounts: 'accounts',
    tomorow: 'tomorrow',
    tommorow: 'tomorrow',
    tommorrow: 'tomorrow',
    cancled: 'canceled',
    cancelation: 'cancellation',
    expiraton: 'expiration',
    paymnet: 'payment',
    paymnets: 'payments'
  };
  return text.toLowerCase().replace(/\b([a-z]{5,})\b/g, (m) => typoMap[m] || m);
}

/**
 * Rule-based fallback for common Guidewire queries (ensures instant zero-latency responses for POC)
 */
function getDeterministicGuidewireQuery(prompt, schema = null, suite = null) {
  const p = normalizePromptTypos(prompt);

  // Extract custom limit if specified e.g. "top 10", "first 5", "limit 20", "limit to 25"
  let limit = 10;
  const limitMatch = p.match(/\b(?:top|limit|first)\s*(?:to|by|of|as|=|:)?\s*(\d+)\b/i) || p.match(/\b(\d+)\s*(?:records?|rows?|results?)\b/i);
  if (limitMatch) {
    limit = parseInt(limitMatch[1], 10);
    if (isNaN(limit) || limit <= 0) limit = 10;
    if (limit > 200) limit = 200;
  }

  // 0.04 Autopay / Auto-Draft Policies with Payment Plan (excluding renewal workflow and invoice queries)
  const isAutopayQuery = !p.includes('renew') && !p.includes('renewal') && !p.includes('invoice') && !p.includes('invoices') && !p.includes('billed') && (
    p.includes('autopay') || p.includes('auto pay') || p.includes('auto-pay') ||
    p.includes('auto draft') || p.includes('autodraft') ||
    (p.includes('draft') && (p.includes('policy') || p.includes('policies') || p.includes('payment plan')))
  );


  if (isAutopayQuery) {
    const isNoAutopay = p.includes('not on autopay') || p.includes('auto pay = no') || p.includes('no autopay') || p.includes('without autopay') || p.includes('disabled');
    const autopayCondition = isNoAutopay
      ? 'inv.overridingpaymentinstrumentid IS NULL'
      : 'inv.overridingpaymentinstrumentid IS NOT NULL';
    const statusDesc = isNoAutopay ? 'disabled (not enrolled)' : 'enabled for autopay/auto-draft';

    const wantsTfpa = p.includes('tfpa') || p.includes('fair plan');
    const wantsTwia = p.includes('twia') || p.includes('windstorm');

    let companyFilter = '';
    let companyLabel = 'TWIA & TFPA';
    if (wantsTfpa && !wantsTwia) {
      companyFilter = "AND (pp.policynumber LIKE 'TF%' OR pp.policynumber LIKE 'FP%' OR LOWER(uw.typecode) = 'tfpa')";
      companyLabel = 'TFPA';
    } else if (wantsTwia && !wantsTfpa) {
      companyFilter = "AND (pp.policynumber LIKE 'TW%' OR LOWER(uw.typecode) = 'twia')";
      companyLabel = 'TWIA';
    }

    return {
      sql: `SELECT DISTINCT 
  pp.policynumber,
  ba.accountnumber,
  pp.policypereffdate AS effective_date,
  pp.policyperexpirdate AS expiration_date,
  pln.name AS payment_plan,
  invoice.invoicenumber
FROM bc_invoicestream inv
JOIN bc_policy bp ON inv.policyid = bp.id
JOIN bc_policyperiod pp ON bp.id = pp.policyid
JOIN bc_account ba ON bp.accountid = ba.id
LEFT JOIN bc_invoice invoice ON ba.id = invoice.accountid
LEFT JOIN bc_plan pln ON pp.paymentplanid = pln.id
WHERE ${autopayCondition}
  ${companyFilter}
  AND pp.policyperexpirdate > CURRENT_DATE
ORDER BY pp.policyperexpirdate DESC
LIMIT ${limit};`,
      explanation: `Retrieves active ${companyLabel} policies with autopay ${statusDesc} (inv.overridingpaymentinstrumentid ${isNoAutopay ? 'IS NULL' : 'IS NOT NULL'}) joined with bc_policy, bc_policyperiod, bc_account, bc_invoice, and bc_plan.`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }


  // 0.045 Delinquency Started / Grace Period Ends / Notice of Cancellation (NOC)
  const hasDelinqKw = p.includes('delinquen') || p.includes('deliquen');
  const isNocGracePeriodQuery = (
    p.includes('grace period') ||
    p.includes('noc') ||
    (p.includes('cancellation') && (p.includes('notice') || p.includes('document') || p.includes('send'))) ||
    (hasDelinqKw && (p.includes('start') || p.includes('grace') || p.includes('tomorrow') || p.includes('noc')))
  );

  if (isNocGracePeriodQuery) {
    return {
      sql: `SELECT DISTINCT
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
WHERE bi.paymentduedate = CURRENT_DATE - INTERVAL '3' DAY
  AND bi.amountdue > 0
ORDER BY bi.amountdue DESC
LIMIT ${limit};`,
      explanation: `Retrieves policies and accounts where delinquency has started and the grace period is ending (unpaid invoice due date was 3 days ago with amountdue > 0), joined across bc_invoice, bc_account, bc_policy, and bc_policyperiod.`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  // 0.0458 Invoices / Policies Billed by Date (eventdate)
  const hasExplicitDate = /\d{4}[-\/]\d{1,2}[-\/]\d{1,2}|\d{1,2}[-\/]\d{1,2}[-\/]\d{2,4}/.test(p);
  const hasBilledPhrase = (
    p.includes('billed date') || p.includes('bill date') || p.includes('billing date') || p.includes('eventdate') || p.includes('event date') ||
    (
      (p.includes('invoice') || p.includes('invoices') || p.includes('policy') || p.includes('policies')) &&
      p.includes('billed') &&
      (hasExplicitDate || p.includes('tomorrow') || p.includes('today') || p.includes('yesterday') || p.includes('recent') || p.includes('past') || p.includes('last') || p.includes('days') || p.includes('between')) &&
      !p.includes('status')
    )
  );

  if (hasBilledPhrase && !p.includes('autopay') && !p.includes('auto pay') && !p.includes('draft') && !p.includes('aci') && !p.includes('instrument')) {
    const dateMatches = [...p.matchAll(/['"]?(\d{4}[-\/]\d{1,2}[-\/]\d{1,2}|\d{1,2}[-\/]\d{1,2}[-\/]\d{2,4})['"]?/g)];
    let dateFilter = "bi.eventdate IS NOT NULL";
    let dateDesc = "most recent billing dates";

    if (dateMatches.length >= 2) {
      const d1 = dateMatches[0][1].replace(/\//g, '-');
      const d2 = dateMatches[1][1].replace(/\//g, '-');
      dateFilter = `bi.eventdate >= DATE '${d1}' AND bi.eventdate <= DATE '${d2}'`;
      dateDesc = `billed between ${d1} and ${d2}`;
    } else if (dateMatches.length === 1) {
      const d1 = dateMatches[0][1].replace(/\//g, '-');
      dateFilter = `bi.eventdate = DATE '${d1}'`;
      dateDesc = `billed on ${d1}`;
    } else if (p.includes('tomorrow')) {
      dateFilter = "bi.eventdate = CURRENT_DATE + INTERVAL '1' DAY";
      dateDesc = "billed tomorrow";
    } else if (p.includes('yesterday')) {
      dateFilter = "bi.eventdate = CURRENT_DATE - INTERVAL '1' DAY";
      dateDesc = "billed yesterday";
    } else if (p.includes('today')) {
      dateFilter = "bi.eventdate = CURRENT_DATE";
      dateDesc = "billed today";
    }

    return {
      sql: `SELECT DISTINCT
  pp.policynumber,
  bi.invoicenumber,
  ba.accountnumber,
  ba.accountname,
  bi.amount AS billed_amount,
  bi.amountdue,
  bi.eventdate AS billed_date,
  bi.paymentduedate AS payment_due_date
FROM bc_invoice bi
JOIN bc_account ba ON ba.id = bi.accountid
JOIN bc_policy bp ON bp.accountid = ba.id
JOIN bc_policyperiod pp ON pp.policyid = bp.id
WHERE ${dateFilter}
ORDER BY bi.eventdate DESC
LIMIT ${limit};`,
      explanation: `Retrieves policies and invoices (${dateDesc}) from bc_invoice (eventdate) joined with bc_account, bc_policy, and bc_policyperiod.`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  // 0.0459 Invoices Billed (eventdate) with Autopay / TWIA / TFPA
  const isInvoiceBilledQuery = (
    (p.includes('invoice') || p.includes('invoices')) &&
    (p.includes('billed') || p.includes('bill date') || p.includes('billing date') || p.includes('eventdate') || p.includes('event date'))
  );

  if (isInvoiceBilledQuery) {
    // Check for explicit dates in prompt e.g. '2026-10-03' and '2026-10-08'
    const dateMatches = [...p.matchAll(/['"]?(\d{4}[-\/]\d{1,2}[-\/]\d{1,2}|\d{1,2}[-\/]\d{1,2}[-\/]\d{2,4})['"]?/g)];
    let dateFilter = "inv.eventdate = CURRENT_DATE + INTERVAL '1' DAY";
    let dateDesc = "billed tomorrow";

    if (dateMatches.length >= 2) {
      const formatDate = (raw) => {
        const parts = raw.split(/[-\/]/);
        if (parts[0].length === 4) return `${parts[0]}-${parts[1].padStart(2, '0')}-${parts[2].padStart(2, '0')}`;
        const yr = parts[2].length === 2 ? `20${parts[2]}` : parts[2];
        return `${yr}-${parts[0].padStart(2, '0')}-${parts[1].padStart(2, '0')}`;
      };
      const d1 = formatDate(dateMatches[0][1]);
      const d2 = formatDate(dateMatches[1][1]);
      dateFilter = `inv.eventdate >= DATE '${d1}' AND inv.eventdate < DATE '${d2}'`;
      dateDesc = `billed between ${d1} and ${d2}`;
    }

    const wantsTfpa = p.includes('tfpa') || p.includes('fair plan');
    const wantsTwia = p.includes('twia') || p.includes('windstorm') || !wantsTfpa;

    let companyFilter = '';
    let companyLabel = 'TWIA';
    if (wantsTfpa && !p.includes('twia')) {
      companyFilter = "AND (pp.policynumber LIKE 'TF%' OR pp.policynumber LIKE 'FP%' OR LOWER(uw.typecode) = 'tfpa')";
      companyLabel = 'TFPA';
    } else if (wantsTwia) {
      companyFilter = "AND (pp.policynumber LIKE 'TW%' OR LOWER(uw.typecode) = 'twia')";
      companyLabel = 'TWIA';
    }

    return {
      sql: `SELECT 
  inv.eventdate,
  pm.name AS payment_method,
  inv.invoicenumber,
  inv.amountdue,
  pp.policynumber
FROM bc_invoice AS inv
JOIN bc_invoicestream AS stream ON stream.id = inv.invoicestreamid
JOIN bc_paymentinstrument AS pi ON pi.id = stream.overridingpaymentinstrumentid
JOIN bctl_paymentmethod AS pm ON pm.id = pi.paymentmethod
JOIN bc_policy AS pol ON stream.policyid = pol.id
JOIN bc_policyperiod AS pp ON pp.policyid = pol.id
LEFT JOIN bctl_uwcompany AS uw ON pp.uwcompany = uw.id
WHERE (pm.id IN (10004, 10005, 10006) OR LOWER(pm.name) LIKE '%ach%' OR LOWER(pm.name) LIKE '%electronic%')
  ${companyFilter}
  AND ${dateFilter}
ORDER BY inv.eventdate ASC
LIMIT ${limit};`,
      explanation: `Retrieves invoices ${dateDesc} for ${companyLabel} policies on autopay via ACI payment methods (pm.id IN (10004, 10005, 10006)), joining bc_invoice, bc_invoicestream, bc_paymentinstrument, bctl_paymentmethod, bc_policy, and bc_policyperiod.`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  // 0.046 Invoices with Autopay Due Tomorrow / Date Range
  const isInvoiceAutopayDueQuery = (
    p.includes('invoice') &&
    (p.includes('autopay') || p.includes('auto pay') || p.includes('draft') || p.includes('instrument') || p.includes('aci')) &&
    (p.includes('due') || p.includes('tomorrow') || p.includes('range') || p.includes('date'))
  );

  if (isInvoiceAutopayDueQuery) {
    // Check for explicit dates in prompt e.g. '2026-10-06' and '2026-10-08'
    const dateMatches = [...p.matchAll(/['"]?(\d{4}[-\/]\d{1,2}[-\/]\d{1,2}|\d{1,2}[-\/]\d{1,2}[-\/]\d{2,4})['"]?/g)];
    let dateFilter = "i.PaymentDueDate = CURRENT_DATE + INTERVAL '1' DAY";
    let dateDesc = "due tomorrow";

    if (dateMatches.length >= 2) {
      const formatDate = (raw) => {
        const parts = raw.split(/[-\/]/);
        if (parts[0].length === 4) return `${parts[0]}-${parts[1].padStart(2, '0')}-${parts[2].padStart(2, '0')}`;
        const yr = parts[2].length === 2 ? `20${parts[2]}` : parts[2];
        return `${yr}-${parts[0].padStart(2, '0')}-${parts[1].padStart(2, '0')}`;
      };
      const d1 = formatDate(dateMatches[0][1]);
      const d2 = formatDate(dateMatches[1][1]);
      dateFilter = `i.PaymentDueDate >= DATE '${d1}' AND i.PaymentDueDate <= DATE '${d2}'`;
      dateDesc = `due between ${d1} and ${d2}`;
    }

    return {
      sql: `SELECT 
  i.PaymentDueDate,
  pm.NAME AS PaymentMethod,
  i.InvoiceNumber,
  i.AmountDue,
  a.AccountNumber,
  a.AccountName
FROM bc_invoice AS i
JOIN bc_invoicestream AS s ON i.InvoiceStreamID = s.ID
JOIN bc_paymentinstrument AS pi ON s.OverridingPaymentInstrumentID = pi.ID
JOIN bctl_paymentmethod AS pm ON pi.PaymentMethod = pm.ID
LEFT JOIN bc_account AS a ON i.AccountID = a.ID
WHERE (pm.ID IN (10004, 10005, 10006) OR LOWER(pm.NAME) LIKE '%ach%' OR LOWER(pm.NAME) LIKE '%electronic%')
  AND ${dateFilter}
ORDER BY i.PaymentDueDate ASC
LIMIT ${limit};`,
      explanation: `Retrieves invoices ${dateDesc} scheduled for automatic payment via payment instruments (ACI ACH / electronic methods) joined with bc_invoicestream, bc_paymentinstrument, and bctl_paymentmethod.`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  // 0.0475 Payment Requests by Status (Requested, Drafted, Canceled, Closed, Created, Fixed) & DraftDate range
  const isPaymentRequestQuery = (
    p.includes('payment request') ||
    p.includes('payment requests') ||
    (p.includes('payment') && p.includes('request') && !p.includes('disbursement')) ||
    p.includes('prs.name') ||
    p.includes('paymentreq')
  );

  if (isPaymentRequestQuery) {
    const numWordMap = {
      one: '1', two: '2', three: '3', four: '4', five: '5',
      six: '6', seven: '7', eight: '8', nine: '9', ten: '10',
      fourteen: '14', fifteen: '15', thirty: '30', sixty: '60'
    };
    const pNums = p.replace(/\b(one|two|three|four|five|six|seven|eight|nine|ten|fourteen|fifteen|thirty|sixty)\b/g, m => numWordMap[m] || m);

    const whereConds = ["pr.retired = 0"];
    const descParts = [];

    // 1. Status Filter
    let prsStatus = null;
    if (p.includes('created status') || p.includes('status created') || p.includes('status as created') || p.includes('status is created')) {
      prsStatus = 'Created';
    } else if (p.includes('requested')) {
      prsStatus = 'Requested';
    } else if (p.includes('fixed')) {
      prsStatus = 'Fixed';
    } else if (p.includes('drafted') || /\bdraft(?:ed)?\s+status\b/.test(p)) {
      prsStatus = 'Drafted';
    } else if (p.includes('canceled') || p.includes('cancelled')) {
      prsStatus = 'Canceled';
    } else if (p.includes('closed')) {
      prsStatus = 'Closed';
    } else if (p.includes('created') && !['created on', 'created today', 'created yesterday', 'created in'].some(k => p.includes(k))) {
      prsStatus = 'Created';
    }

    if (prsStatus) {
      const statusMap = {
        'Created': "(LOWER(prs.name) = 'created' OR LOWER(prs.typecode) = 'created' OR pr.status = 3)",
        'Requested': "(LOWER(prs.name) = 'requested' OR LOWER(prs.typecode) = 'requested' OR pr.status = 6)",
        'Drafted': "(LOWER(prs.name) = 'drafted' OR LOWER(prs.typecode) = 'drafted' OR pr.status = 4)",
        'Fixed': "(LOWER(prs.name) = 'fixed' OR LOWER(prs.typecode) = 'fixed' OR pr.status = 5)",
        'Closed': "(LOWER(prs.name) = 'closed' OR LOWER(prs.typecode) = 'closed' OR pr.status = 2)",
        'Canceled': "(LOWER(prs.name) IN ('canceled', 'cancelled') OR LOWER(prs.typecode) IN ('canceled', 'cancelled') OR pr.status = 1)"
      };
      whereConds.push(statusMap[prsStatus] || `prs.name = '${prsStatus}'`);
      descParts.push(`with status '${prsStatus}'`);
    }

    // 2. Payment Plan Filter
    const planMatch = pNums.match(/(\d+)\s*(?:payment\s+plan|pay\b)/);
    const wants4Pay = pNums.includes('4 payment plan') || pNums.includes('4 pay') || p.includes('quarterly') || (planMatch && planMatch[1] === '4');
    const wants2Pay = pNums.includes('2 payment plan') || pNums.includes('2 pay') || p.includes('semi-annual') || (planMatch && planMatch[1] === '2');
    const wantsFullPay = p.includes('full pay') || (planMatch && planMatch[1] === '1');
    const wantsMonthly = p.includes('monthly') || (planMatch && ['10', '12'].includes(planMatch[1]));
    const hasPlan = wants4Pay || wants2Pay || wantsFullPay || wantsMonthly || p.includes('payment plan');

    if (wants4Pay) {
      whereConds.push("(pln.name LIKE '%4%Pay%' OR LOWER(pln.name) LIKE '%quarterly%')");
      descParts.push("on a 4 Pay payment plan");
    } else if (wants2Pay) {
      whereConds.push("(pln.name LIKE '%2%Pay%' OR LOWER(pln.name) LIKE '%semi%annual%')");
      descParts.push("on a 2 Pay payment plan");
    } else if (wantsFullPay) {
      whereConds.push("pln.name LIKE '%Full Pay%'");
      descParts.push("on a Full Pay plan");
    } else if (wantsMonthly) {
      whereConds.push("pln.name LIKE '%Monthly%'");
      descParts.push("on a Monthly plan");
    }

    // 3. Confirmation Number Filter
    const withoutConf = ['without confirmation', 'no confirmation', 'missing confirmation', 'without conf', 'no conf'].some(k => p.includes(k));
    if (withoutConf) {
      whereConds.push("(pr.confirmationnumber_ext IS NULL OR TRIM(pr.confirmationnumber_ext) = '' OR LOWER(pr.confirmationnumber_ext) = 'none')");
      descParts.push("without a confirmation number");
    }

    // 4. Error / Integration Message Filter
    const hasError = ['error message', 'error msg', 'integration message', 'failed', 'error in integration'].some(k => p.includes(k));
    if (hasError) {
      whereConds.push("pr.errormessage_ext IS NOT NULL AND TRIM(pr.errormessage_ext) != ''");
      descParts.push("with an error message in Integration Message");
    }

    // 5. Amount Filter
    const gtAmtMatch = pNums.match(/(?:greater than|more than|above|over|>)\s*\$?(\d+(?:,\d+)*(?:\.\d+)?)/);
    const ltAmtMatch = pNums.match(/(?:less than|below|under|<)\s*\$?(\d+(?:,\d+)*(?:\.\d+)?)/);
    if (gtAmtMatch) {
      const val = gtAmtMatch[1].replace(/,/g, '');
      whereConds.push(`pr.amount > ${val}`);
      descParts.push(`with amount > $${val}`);
    } else if (ltAmtMatch) {
      const val = ltAmtMatch[1].replace(/,/g, '');
      whereConds.push(`pr.amount < ${val}`);
      descParts.push(`with amount < $${val}`);
    }

    // 6. Date Filter
    const withinDaysMatch = pNums.match(/(?:created\s+)?(?:in\s+the\s+last|in\s+past|within\s+the\s+last|within\s+last|in\s+last|past|last)\s*(\d+)\s*days?/);
    const isDraftTomorrow = p.includes('draft tomorrow') || (p.includes('draft') && p.includes('tomorrow'));
    const specificDateMatch = p.match(/(\d{4}[-\/]\d{1,2}[-\/]\d{1,2}|\d{1,2}[-\/]\d{1,2}[-\/]\d{2,4})/);

    if (isDraftTomorrow) {
      whereConds.push("CAST(pr.draftdate AS DATE) = CURRENT_DATE + INTERVAL '1' DAY");
      descParts.push("scheduled to draft tomorrow");
    } else if (p.includes('created today') || (p.includes('today') && p.includes('created'))) {
      whereConds.push("(LOWER(prs.name) = 'created' OR LOWER(prs.typecode) = 'created' OR pr.status = 3)");
      whereConds.push("(CAST(i.eventdate AS DATE) = CURRENT_DATE OR CAST(pr.createtime AS DATE) = CURRENT_DATE OR CAST(pr.requestdate AS DATE) = CURRENT_DATE OR CAST(pr.statusdate AS DATE) = CURRENT_DATE)");
      descParts.push("in Created status for invoices billed today");
    } else if (p.includes('created yesterday') || (p.includes('yesterday') && p.includes('created'))) {
      whereConds.push("(LOWER(prs.name) = 'created' OR LOWER(prs.typecode) = 'created' OR pr.status = 3)");
      whereConds.push("(CAST(i.eventdate AS DATE) = CURRENT_DATE - INTERVAL '1' DAY OR CAST(pr.createtime AS DATE) = CURRENT_DATE - INTERVAL '1' DAY OR CAST(pr.requestdate AS DATE) = CURRENT_DATE - INTERVAL '1' DAY)");
      descParts.push("created yesterday");
    } else if (withinDaysMatch) {
      const nD = withinDaysMatch[1];
      whereConds.push(`(CAST(i.eventdate AS DATE) >= CURRENT_DATE - INTERVAL '${nD}' DAY OR CAST(pr.createtime AS DATE) >= CURRENT_DATE - INTERVAL '${nD}' DAY OR CAST(pr.requestdate AS DATE) >= CURRENT_DATE - INTERVAL '${nD}' DAY)`);
      descParts.push(`created in the last ${nD} days`);
    } else if (specificDateMatch) {
      const dStr = specificDateMatch[1].replace(/\//g, '-');
      const parts = dStr.split('-');
      const isoD = parts[0].length === 4 ? dStr : `${parts[2]}-${parts[0].padStart(2, '0')}-${parts[1].padStart(2, '0')}`;
      whereConds.push(`CAST(pr.createtime AS DATE) = DATE '${isoD}'`);
      descParts.push(`created on ${isoD}`);
    } else if (p.includes('specific date')) {
      whereConds.push("pr.createtime IS NOT NULL");
      descParts.push("created on a specific date");
    }

    // 7. Payment Method Filter / Select
    const wantsPm = p.includes('payment method') || p.includes('associated payment method') || p.includes('instrument');

    // 8. Sorting
    let orderBy = "pr.requestdate DESC";
    if (p.includes('creation date') || p.includes('createtime') || (p.includes('created') && p.includes('descending'))) {
      orderBy = "pr.createtime DESC";
    } else if (gtAmtMatch || ltAmtMatch) {
      orderBy = "pr.amount DESC";
    } else if (isDraftTomorrow) {
      orderBy = "pr.draftdate ASC";
    }

    // AutoPay / Invoice Stream filter (Responsive = Not Enrolled; Non-Responsive = Enrolled)
    const wantsAutopay = ['autopay', 'auto pay', 'auto-pay', 'invoice stream', 'invoicestream', 'overriding'].some(k => p.includes(k));
    if (wantsAutopay) {
      whereConds.push("(invs.overridingpaymentinstrumentid IS NOT NULL AND (LOWER(pm.name) != 'responsive' OR pm.name IS NULL))");
      descParts.push("with AutoPay enabled (non-responsive payment method)");
    }

    // AutoPay / Invoice Stream filter (Responsive = Not Enrolled; Non-Responsive = Enrolled)
    const wantsAutopay = ['autopay', 'auto pay', 'auto-pay', 'invoice stream', 'invoicestream', 'overriding'].some(k => p.includes(k));
    if (wantsAutopay) {
      whereConds.push("(invs.overridingpaymentinstrumentid IS NOT NULL AND (LOWER(pm.name) != 'responsive' OR pm.name IS NULL))");
      descParts.push("with AutoPay enabled (non-responsive payment method)");
    }

    // Joins & Selects: modular - only add policy/stream/method if asked
    const wantsPolicy = ['policy', 'policies', 'policynumber'].some(k => p.includes(k));
    const needsExtendedJoins = hasPlan || wantsPolicy || wantsAutopay || wantsPm;

    const confCol = withoutConf ? `,\n  pr.confirmationnumber_ext AS confirmation_number` : '';
    const errCol = hasError ? `,\n  pr.errormessage_ext AS integration_message` : '';

    const cleanConds = whereConds.length > 1 ? whereConds.filter(c => c !== "pr.retired = 0") : whereConds;
    const whereStr = cleanConds.length > 0 ? `\nWHERE ${cleanConds.join('\n  AND ')}` : '';
    const explanationDesc = descParts.length > 0 ? ` (${descParts.join(', ')})` : '';

    if (!needsExtendedJoins) {
      return {
        sql: `SELECT DISTINCT
  pr.id AS payment_request_id,
  ba.accountnumber,
  ba.accountname,
  pr.amount,
  prs.name AS status${confCol}${errCol},
  pr.createtime AS creation_date,
  pr.requestdate,
  pr.draftdate,
  pr.duedate
FROM bc_paymentrequest pr
LEFT JOIN bctl_paymentrequeststatus prs ON prs.id = pr.status
LEFT JOIN bc_account ba ON ba.id = pr.accountid
LEFT JOIN bc_invoice i ON i.id = pr.invoiceid${whereStr}
ORDER BY ${orderBy}
LIMIT ${limit};`,
        explanation: `Retrieves payment requests${explanationDesc} from bc_paymentrequest joined with bctl_paymentrequeststatus, bc_account, and bc_invoice.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }

    const planJoin = hasPlan ? `\nLEFT JOIN bc_plan pln ON pp.paymentplanid = pln.id` : '';
    const planCol = hasPlan ? `,\n  pln.name AS payment_plan` : '';

    return {
      sql: `SELECT DISTINCT
  pr.id AS payment_request_id,
  ba.accountnumber,
  ba.accountname,
  pp.policynumber${planCol},
  i.invoicenumber,
  pr.amount,
  prs.name AS status${confCol}${errCol},
  pr.createtime AS creation_date,
  pr.requestdate,
  pr.draftdate,
  pr.duedate
FROM bc_paymentrequest pr
LEFT JOIN bctl_paymentrequeststatus prs ON prs.id = pr.status
LEFT JOIN bc_account ba ON ba.id = pr.accountid
LEFT JOIN bc_invoice i ON i.id = pr.invoiceid
LEFT JOIN bc_invoicestream invs ON (invs.id = pr.invoicestreamid OR invs.id = i.invoicestreamid)
LEFT JOIN bc_policy bp ON bp.id = invs.policyid
LEFT JOIN bc_policyperiod pp ON pp.policyid = bp.id${planJoin}${whereStr}
ORDER BY ${orderBy}
LIMIT ${limit};`,
      explanation: `Retrieves payment requests${explanationDesc} from bc_paymentrequest joined with bctl_paymentrequeststatus, bc_account, and bc_policyperiod.`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
      explanation: `Retrieves payment requests${explanationDesc} from bc_paymentrequest joined with bctl_paymentrequeststatus, bc_invoice, bc_invoicestream, and bc_account.`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  // 0.048 Disbursements by Status for Active Policies (Sent, Awaiting Approval, Approved, or All)
  const isDisbursementQuery = p.includes('disbursement') || p.includes('disbursements') || p.includes('disburse');

  if (isDisbursementQuery) {
    const wantsSent = p.includes('sent');
    const wantsAwaitingApproval = p.includes('awaiting approval') || p.includes('pending approval') || p.includes('awaiting');
    const wantsApproved = p.includes('approved') && !wantsAwaitingApproval;

    let whereClauses = ["pp.CloseDate IS NULL"];
    let statusDesc = "across all statuses";

    if (wantsSent && wantsAwaitingApproval) {
      whereClauses.push("(LOWER(ds.NAME) = 'sent' OR LOWER(ds.NAME) LIKE '%awaiting%approval%')");
      statusDesc = "with status 'Sent' or 'Awaiting approval'";
    } else if (wantsSent) {
      whereClauses.push("LOWER(ds.NAME) = 'sent'");
      statusDesc = "with status 'Sent'";
    } else if (wantsAwaitingApproval) {
      whereClauses.push("LOWER(ds.NAME) LIKE '%awaiting%approval%'");
      statusDesc = "with status 'Awaiting approval'";
    } else if (wantsApproved) {
      whereClauses.push("LOWER(ds.NAME) = 'approved'");
      statusDesc = "with status 'Approved'";
    }

    const whereStr = whereClauses.length > 0 ? `WHERE ${whereClauses.join(' AND ')}` : '';

    return {
      sql: `SELECT 
  a.AccountNumber,
  pp.PolicyNumber,
  pp.TermNumber,
  pp.PolicyPerEffDate,
  pp.PolicyPerExpirDate,
  pp.CloseDate,
  d.Amount,
  ds.NAME AS DisbursementStatus
FROM bc_account a
JOIN bc_disbursement d ON d.AccountID = a.ID
JOIN bctl_disbursementstatus ds ON ds.ID = d.Status
JOIN bc_policy pol ON pol.AccountID = a.ID
JOIN bc_policyperiod pp ON pp.PolicyID = pol.ID
${whereStr}
ORDER BY d.Amount DESC
LIMIT ${limit};`,
      explanation: `Retrieves disbursements ${statusDesc} from bc_disbursement joined with bctl_disbursementstatus, bc_account, and active unclosed policies from bc_policyperiod.`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  // 0.049 Policy Renewal Queries (e.g. "renew 60 days from expiration", "policies renewing in 60 days", "renewal window", "35 days offer submitted")
  const isRenewalQuery = p.includes('renew') || p.includes('renewal');
  if (isRenewalQuery) {
    const isMultiStageWorkflow = p.includes('35') || p.includes('offer') || p.includes('autodraft') || (p.includes('autopay') && p.includes('renew'));

    if (isMultiStageWorkflow) {
      return {
        sql: `SELECT 
  pp.PolicyNumber,
  a.AccountNumber,
  a.AccountName,
  pp.PolicyPerEffDate AS EffectiveDate,
  pp.PolicyPerExpirDate AS ExpirationDate,
  (pp.PolicyPerExpirDate - INTERVAL '60' DAY) AS RenewalStartDate,
  (pp.PolicyPerExpirDate - INTERVAL '35' DAY) AS OfferSubmittedDate,
  CASE 
    WHEN inv.OverridingPaymentInstrumentID IS NOT NULL THEN 'AutoPay Enrolled - Auto Renews Effective on Expiry'
    ELSE 'No AutoPay - Stays in Renewing Status'
  END AS RenewalExpiryOutcome
FROM bc_policyperiod pp
JOIN bc_policy bp ON pp.PolicyID = bp.ID
JOIN bc_account a ON bp.AccountID = a.ID
LEFT JOIN bc_invoicestream inv ON inv.PolicyID = bp.ID
WHERE pp.PolicyPerExpirDate >= CURRENT_DATE 
  AND (pp.CancelStatus = 'In Force' OR pp.CancelStatus IS NULL)
ORDER BY pp.PolicyPerExpirDate ASC
LIMIT ${limit};`,
        explanation: 'Calculates Guidewire renewal timeline milestones (60 days prior renewal start, 35 days prior offer submitted) and determines whether policies will auto-renew into Effective status on expiry date based on Autopay enrollment or remain in Renewing status.',
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }

    const daysMatch = p.match(/\b(\d+)\s*(?:days?|day)\b/i);
    const days = daysMatch ? parseInt(daysMatch[1], 10) : 60;

    return {
      sql: `SELECT 
  pp.policynumber,
  a.accountnumber,
  a.accountname,
  pp.policypereffdate AS effective_date,
  pp.policyperexpirdate AS expiration_date,
  (pp.policyperexpirdate - INTERVAL '${days}' DAY) AS renewal_notice_date,
  pp.cancelstatus AS status
FROM bc_policyperiod pp
JOIN bc_policy bp ON pp.policyid = bp.id
LEFT JOIN bc_account a ON bp.accountid = a.id
WHERE pp.policyperexpirdate BETWEEN CURRENT_DATE AND (CURRENT_DATE + INTERVAL '${days}' DAY)
  AND (pp.cancelstatus = 'In Force' OR pp.cancelstatus IS NULL)
ORDER BY pp.policyperexpirdate ASC
LIMIT ${limit};`,
      explanation: `Retrieves active policies due for renewal within the next ${days} days (from ${days} days prior to expiration date) from bc_policyperiod joined with bc_account.`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }


  // 0.05 Policy Status & Expiration Queries (e.g. "expired in last one month", "expired policies", "in-force policies", "cancelled policies")
  const isPolicyStatusQuery = (

    p.includes('policy') || p.includes('policies') || p.includes('pc_policy') || p.includes('bc_policyperiod')
  ) && (
    p.includes('expire') || p.includes('expired') || p.includes('expiration') || p.includes('expiry') ||
    p.includes('in-force') || p.includes('in force') || p.includes('active') ||
    p.includes('cancel') || p.includes('cancelled') || p.includes('canceled')
  ) && !p.includes('holder') && !p.includes('ssn') && !p.includes('loss ratio') && !p.includes('claim');

  if (isPolicyStatusQuery) {
    const isBc = suite === 'bc' || (!suite && schema?.mode === 'imported');
    const isExpired = p.includes('expire') || p.includes('expired') || p.includes('expiration') || p.includes('expiry');
    const isCancelled = p.includes('cancel') || p.includes('cancelled') || p.includes('canceled');

    // Extract any user-specified date in prompt e.g. '10/10/2026', '2026-10-10'
    const dateMatch = p.match(/(?:>=|>|after|from|on or after)?\s*['"]?(\d{1,2}[-\/]\d{1,2}[-\/]\d{2,4}|\d{4}[-\/]\d{1,2}[-\/]\d{1,2})['"]?/);
    let customDate = null;
    if (dateMatch && dateMatch[1]) {
      const parts = dateMatch[1].split(/[-\/]/);
      if (parts.length === 3) {
        if (parts[0].length === 4) {
          customDate = `${parts[0]}-${parts[1].padStart(2, '0')}-${parts[2].padStart(2, '0')}`;
        } else {
          const year = parts[2].length === 2 ? `20${parts[2]}` : parts[2];
          customDate = `${year}-${parts[0].padStart(2, '0')}-${parts[1].padStart(2, '0')}`;
        }
      }
    }

    if (isBc) {
      let whereClause = "pp.cancelstatus = 'Expired' OR pp.policyperexpirdate <= CURRENT_DATE";
      let explanationStatus = 'expired';
      if (customDate) {
        if (p.includes('on or after') || p.includes('since') || p.includes('from')) {
          whereClause = `CAST(pp.policyperexpirdate AS DATE) >= DATE '${customDate}'`;
          explanationStatus = `expiring on or after ${customDate}`;
        } else if (p.includes('after')) {
          whereClause = `CAST(pp.policyperexpirdate AS DATE) > DATE '${customDate}'`;
          explanationStatus = `expiring after ${customDate}`;
        } else if (p.includes('on or before') || p.includes('through') || p.includes('until')) {
          whereClause = `CAST(pp.policyperexpirdate AS DATE) <= DATE '${customDate}'`;
          explanationStatus = `expiring on or before ${customDate}`;
        } else if (p.includes('before') || p.includes('prior to')) {
          whereClause = `CAST(pp.policyperexpirdate AS DATE) < DATE '${customDate}'`;
          explanationStatus = `expiring before ${customDate}`;
        } else {
          whereClause = `CAST(pp.policyperexpirdate AS DATE) = DATE '${customDate}'`;
          explanationStatus = `expiring on ${customDate}`;
        }
      } else if (isCancelled) {
        whereClause = "pp.cancelstatus = 'Cancelled' OR pp.cancelstatus = 'Canceled'";
        explanationStatus = 'cancelled';
      } else if (!isExpired) {
        whereClause = "pp.cancelstatus = 'In Force' OR pp.policyperexpirdate > CURRENT_DATE";
        explanationStatus = 'in-force';
      } else if (p.includes('tomorrow')) {
        whereClause = "CAST(pp.policyperexpirdate AS DATE) = CURRENT_DATE + INTERVAL '1' DAY";
        explanationStatus = 'expiring tomorrow';
      } else if (p.includes('today')) {
        whereClause = "CAST(pp.policyperexpirdate AS DATE) = CURRENT_DATE";
        explanationStatus = 'expiring today';
      } else if (p.includes('yesterday')) {
        whereClause = "CAST(pp.policyperexpirdate AS DATE) = CURRENT_DATE - INTERVAL '1' DAY";
        explanationStatus = 'expired yesterday';
      } else if (p.includes('expiry') || p.includes('expiration') || p.includes('expire')) {
        whereClause = "pp.policyperexpirdate >= CURRENT_DATE";
        explanationStatus = 'with future expiration date';
      }

      return {
        sql: `SELECT 
  pp.policynumber, 
  pp.termnumber, 
  a.accountnumber, 
  a.accountname, 
  pp.policypereffdate, 
  pp.policyperexpirdate, 
  pp.cancelstatus 
FROM bc_policyperiod pp 
JOIN bc_policy bp ON pp.policyid = bp.id 
LEFT JOIN bc_account a ON bp.accountid = a.id 
WHERE ${whereClause}
ORDER BY pp.policyperexpirdate ASC
LIMIT ${limit};`,
        explanation: `Retrieves policies ${explanationStatus} from bc_policyperiod joined with account details from bc_account. Protected NPI columns are automatically sanitized.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    } else {

      let whereClause = "p.status = 'Expired' OR pp.periodend <= CURRENT_DATE";
      let explanationStatus = 'expired';
      if (isCancelled) {
        whereClause = "p.status = 'Canceled' OR p.status = 'Cancelled'";
        explanationStatus = 'cancelled';
      } else if (!isExpired) {
        whereClause = "p.status = 'In Force'";
        explanationStatus = 'in-force';
      }

      return {
        sql: `SELECT 
  p.policynumber,
  p.productcode,
  p.status,
  pp.periodstart AS effective_date,
  pp.periodend AS expiration_date,
  pp.totalpremium
FROM pc_policy p
JOIN pc_policyperiod pp ON p.id = pp.policy_id
WHERE ${whereClause}
ORDER BY pp.periodend DESC
LIMIT ${limit};`,
        explanation: `Retrieves ${explanationStatus} policies from pc_policy joined with pc_policyperiod terms. Protected NPI columns are automatically sanitized.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }
  }

  // 0. Policyholder Queries & Variations (pc_policyholder, pc_policholder, policy holder, etc.)
  const isPolicyholder = (
    p.includes('policyholder') ||
    p.includes('policy holder') ||
    p.includes('polic holder') ||
    p.includes('policholder') ||
    p.includes('pc_policyholder') ||
    p.includes('pc_policholder') ||
    p.includes('pc policyholder') ||
    p.includes('pc policy holder') ||
    p.includes('customer') ||
    p.includes('ssn') ||
    p.includes('insured')
  );

  if (isPolicyholder) {
    return {
      sql: `SELECT 
  p.policynumber,
  p.productcode,
  ph.firstname,
  ph.lastname,
  ph.ssn,
  ph.phone,
  ph.email,
  ph.city,
  ph.state
FROM pc_policyholder ph
LEFT JOIN pc_policyperiod pp ON ph.policyperiod_id = pp.id
LEFT JOIN pc_policy p ON pp.policy_id = p.id
LIMIT ${limit};`,
      explanation: `Retrieves top ${limit} policyholder records from pc_policyholder joined with policy details. Note: All sensitive NPI fields (SSN, Phone, Email) are automatically masked by the Dynamic Data Masking engine.`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  // 0.1 Prefix / String Filter Queries (e.g. "producer start with Texas", "accounts starting with Galveston")
  const startWithMatch = p.match(/(?:start\s*with|starts\s*with|starting\s*with|named|called|like)\s+['"]?([a-zA-Z0-9_\s]+?)['"]?(?:\s+table|\s*$)/i);
  if (startWithMatch) {
    const term = startWithMatch[1].trim();
    if (term) {
      if (p.includes('producer') || p.includes('agency') || p.includes('broker')) {
        return {
          sql: `SELECT * FROM bc_producer WHERE LOWER(name) LIKE '${term.toLowerCase()}%' OR LOWER(namedenorm) LIKE '${term.toLowerCase()}%' LIMIT ${limit};`,
          explanation: `Retrieves producers from bc_producer where name starts with '${term}'. Protected columns are dynamically sanitized.`,
          confidence: 'high',
          insufficientInfo: null,
          suggestedChartType: 'table'
        };
      }

      if (p.includes('account') || p.includes('bc_account')) {
        return {
          sql: `SELECT * FROM bc_account WHERE LOWER(accountname) LIKE '${term.toLowerCase()}%' OR LOWER(accountnumber) LIKE '${term.toLowerCase()}%' LIMIT ${limit};`,
          explanation: `Retrieves billing accounts from bc_account where account name starts with '${term}'. Protected columns are dynamically sanitized.`,
          confidence: 'high',
          insufficientInfo: null,
          suggestedChartType: 'table'
        };
      }

      if (p.includes('contact') || p.includes('bc_contact') || p.includes('person')) {
        return {
          sql: `SELECT * FROM bc_contact WHERE LOWER(firstname) LIKE '${term.toLowerCase()}%' OR LOWER(lastname) LIKE '${term.toLowerCase()}%' OR LOWER(name) LIKE '${term.toLowerCase()}%' LIMIT ${limit};`,
          explanation: `Retrieves billing contacts from bc_contact where name starts with '${term}'. Protected NPI columns are dynamically sanitized.`,
          confidence: 'high',
          insufficientInfo: null,
          suggestedChartType: 'table'
        };
      }
    }
  }

  // 0.2 Invoice Status & Questionnaire Compositional Builder
  const numWordMap = {
    zero: '0', one: '1', two: '2', three: '3', four: '4', five: '5',
    six: '6', seven: '7', eight: '8', nine: '9', ten: '10',
    eleven: '11', twelve: '12', fourteen: '14', fifteen: '15',
    twenty: '20', thirty: '30'
  };
  const pNorm = p.replace(/\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fourteen|fifteen|twenty|thirty)\b/g, m => numWordMap[m] || m);

  const hasInvoiceStatusKeywords = (
    pNorm.includes('planned') || pNorm.includes('billed') || pNorm.includes('written off') || pNorm.includes('writtenoff') ||
    pNorm.includes('carried forward') || pNorm.includes('carriedforward') || pNorm.includes('past due') || pNorm.includes('pastdue') ||
    pNorm.includes('overdue') || pNorm.includes('payment plan') || /\b\d+\s*[-]?\s*pay\b/.test(pNorm) ||
    pNorm.includes('full pay') || pNorm.includes('full-pay')
  );
  const isOtherStatusDomain = (
    pNorm.includes('disbursement') || pNorm.includes('claim') || pNorm.includes('delinquency process') ||
    pNorm.includes('activity') || pNorm.includes('hold') || pNorm.includes('trouble ticket') || pNorm.includes('writeoff')
  );

  if ((pNorm.includes('invoice') || (hasInvoiceStatusKeywords && !isOtherStatusDomain)) && (
    pNorm.includes('past due') || pNorm.includes('pastdue') || pNorm.includes('overdue') || pNorm.includes('delinquent') ||
    pNorm.includes('due') || pNorm.includes('billed') || pNorm.includes('planned') || pNorm.includes('written off') ||
    pNorm.includes('writtenoff') || pNorm.includes('carried forward') || pNorm.includes('carriedforward') ||
    pNorm.includes('account') || pNorm.includes('weekend') || pNorm.includes('saturday') || pNorm.includes('sunday') ||
    pNorm.includes('holiday') || pNorm.includes('tomorrow') || pNorm.includes('today') || pNorm.includes('yesterday') ||
    pNorm.includes('days') || pNorm.includes('day') || pNorm.includes('week') || pNorm.includes('month') ||
    pNorm.includes('payment plan') || /\b\d+\s*[-]?\s*pay\b/.test(pNorm) || pNorm.includes('full pay') ||
    pNorm.includes('full-pay') || pNorm.includes('quarterly') || pNorm.includes('monthly') ||
    pNorm.includes('semi-annual') || pNorm.includes('semiannual') || pNorm.includes('paid') || pNorm.includes('unpaid')
  )) {
    // 0.2.1 Multi-invoice correlation: paid <status A> invoice AND unpaid <status B> invoice
    if (/\bpaid\b/.test(pNorm) && /\bunpaid\b/.test(pNorm) && (pNorm.includes('due') || pNorm.includes('billed') || pNorm.includes('planned'))) {
      const paidBilled = /\bpaid\s+(?:in\s+|with\s+)?billed\b/.test(pNorm) || /\bbilled\s+(?:status\s+)?(?:invoice\s+)?(?:that\s+is\s+|is\s+)?paid\b/.test(pNorm);
      const unpaidDue = /\bunpaid\s+(?:in\s+|with\s+)?due\b/.test(pNorm) || /\bdue\s+(?:status\s+)?(?:invoice\s+)?(?:that\s+is\s+|is\s+)?unpaid\b/.test(pNorm);
      const paidStatus = (paidBilled || unpaidDue) ? 'billed' : 'due';
      const unpaidStatus = (paidBilled || unpaidDue) ? 'due' : 'billed';

      return {
        sql: `SELECT DISTINCT
  pp.policynumber,
  a.accountnumber,
  a.accountname,
  i_paid.invoicenumber AS paid_${paidStatus}_invoice,
  i_paid.amount AS paid_${paidStatus}_billed_amt,
  i_paid.amountdue AS paid_${paidStatus}_remaining_bal,
  i_unpaid.invoicenumber AS unpaid_${unpaidStatus}_invoice,
  i_unpaid.amount AS unpaid_${unpaidStatus}_amt,
  i_unpaid.amountdue AS unpaid_${unpaidStatus}_balance
FROM bc_policyperiod pp
JOIN bc_policy bp ON pp.policyid = bp.id
JOIN bc_account a ON bp.accountid = a.id
JOIN bc_invoice i_paid ON i_paid.accountid = a.id
JOIN bctl_invoicestatus ist_paid ON ist_paid.id = i_paid.status
JOIN bc_invoice i_unpaid ON i_unpaid.accountid = a.id
JOIN bctl_invoicestatus ist_unpaid ON ist_unpaid.id = i_unpaid.status
WHERE LOWER(ist_paid.name) = '${paidStatus}'
  AND (i_paid.amountdue = 0 OR i_paid.netamountpaid > 0)
  AND LOWER(ist_unpaid.name) = '${unpaidStatus}'
  AND i_unpaid.amountdue > 0
ORDER BY unpaid_${unpaidStatus}_balance DESC
LIMIT ${limit};`,
        explanation: `Retrieves policy numbers that have at least one paid '${paidStatus}' invoice and at least one unpaid '${unpaidStatus}' invoice.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }

    // 0.2.2 Status Transition Queries
    const transitionMatch = pNorm.match(/(?:currently\s+in\s+|in\s+|with\s+|from\s+)?(planned|billed|due)\s+(?:status\s+)?(?:invoices?\s+)?(?:and\s+|that\s+|which\s+)?(?:will\s+|are\s+going\s+to\s+|to\s+)?(?:move|moving|transition|transitioning|change|changing|go|going|become|becoming|convert|converting|turn|turning)s?\s+(?:to|into)\s+(billed|due|past\s*due|written\s*off|carried\s*forward)/i)
      || pNorm.match(/(?:currently\s+in\s+|in\s+|with\s+)(planned|billed|due)\s+(?:status\s+)?(?:invoices?\s+)?(?:and\s+|that\s+|which\s+)?(?:will\s+be|be)\s+(billed|due|past\s*due)\b/i);
    if (transitionMatch) {
      const currStatus = transitionMatch[1].trim().toLowerCase();
      const targetRaw = transitionMatch[2].trim().toLowerCase();
      const targetStatus = targetRaw.includes('due') ? 'due' : targetRaw;
      const dateCol = targetStatus === 'billed' ? 'i.eventdate' : 'i.paymentduedate';
      const dateAlias = targetStatus === 'billed' ? 'billed_date' : 'duedate';
      const inDaysMatch = pNorm.match(/\bin\s+(\d+)\s*days?\b/);
      let dateCond = `CAST(${dateCol} AS DATE) >= CURRENT_DATE`;
      if (pNorm.includes('tomorrow')) {
        dateCond = `CAST(${dateCol} AS DATE) = CAST(CURRENT_DATE + INTERVAL '1' DAY AS DATE)`;
      } else if (pNorm.includes('today')) {
        dateCond = `CAST(${dateCol} AS DATE) = CURRENT_DATE`;
      } else if (pNorm.includes('yesterday')) {
        dateCond = `CAST(${dateCol} AS DATE) = CAST(CURRENT_DATE - INTERVAL '1' DAY AS DATE)`;
      } else if (inDaysMatch) {
        dateCond = `CAST(${dateCol} AS DATE) = CAST(CURRENT_DATE + INTERVAL '${inDaysMatch[1]}' DAY AS DATE)`;
      }
      return {
        sql: `SELECT DISTINCT
  pp.policynumber,
  i.invoicenumber,
  a.accountnumber,
  a.accountname,
  i.eventdate AS billed_date,
  i.eventdate AS bill_date,
  i.paymentduedate AS duedate,
  i.amount AS billed_amount,
  i.amountdue AS past_due_balance,
  ist.name AS current_status
FROM bc_invoice i
JOIN bctl_invoicestatus ist ON ist.id = i.status
JOIN bc_account a ON i.accountid = a.id
JOIN bc_policy bp ON bp.accountid = a.id
JOIN bc_policyperiod pp ON pp.policyid = bp.id
WHERE LOWER(ist.name) = '${currStatus}'
  AND ${dateCond}
ORDER BY ${dateAlias} ASC
LIMIT ${limit};`,
        explanation: `Retrieves policy numbers whose invoices are currently in '${currStatus}' status and will move to '${targetStatus}' status.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }

    // 0.2.3 Weekend or Holiday Due Date
    if (pNorm.includes('weekend') || pNorm.includes('holiday') || pNorm.includes('saturday') || pNorm.includes('sunday')) {
      const wantsHoliday = pNorm.includes('holiday');
      const wantsSaturday = pNorm.includes('saturday');
      const wantsSunday = pNorm.includes('sunday');
      const wantsWeekend = pNorm.includes('weekend') || (!wantsHoliday && !wantsSaturday && !wantsSunday);
      const dayConds = [];
      if (wantsWeekend) {
        dayConds.push('EXTRACT(DOW FROM CAST(i.paymentduedate AS DATE)) IN (0, 6)');
      } else {
        if (wantsSunday) dayConds.push('EXTRACT(DOW FROM CAST(i.paymentduedate AS DATE)) = 0');
        if (wantsSaturday) dayConds.push('EXTRACT(DOW FROM CAST(i.paymentduedate AS DATE)) = 6');
      }
      if (wantsHoliday) {
        dayConds.push('h.id IS NOT NULL');
      }
      const whConds = [`(${dayConds.join(' OR ')})`];
      if (pNorm.includes('planned')) whConds.push("LOWER(ist.name) = 'planned'");
      else if (pNorm.includes('billed')) whConds.push("LOWER(ist.name) = 'billed'");
      else if (/\bdue\s+status\b/.test(pNorm) || /\bin\s+due\b/.test(pNorm)) whConds.push("LOWER(ist.name) = 'due'");

      return {
        sql: `SELECT DISTINCT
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
WHERE ${whConds.join('\n  AND ')}
ORDER BY i.paymentduedate ASC
LIMIT ${limit};`,
        explanation: 'Retrieves invoices whose payment due date falls on the requested weekend/holiday schedule.',
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }

    // 0.2.4 Past Due by Days / More or Less Than N Days
    const pastDueGtMatch = pNorm.match(/(?:past\s*due|overdue|delinquent)\s+(?:by\s+|for\s+)?(?:more\s+than|greater\s+than|over|above|exceeding|>)\s*(\d+)\s*days?/i);
    const pastDueGteMatch = pNorm.match(/(?:past\s*due|overdue|delinquent)\s+(?:by\s+|for\s+)?(?:at\s+least|minimum\s+of|>=)\s*(\d+)\s*days?/i);
    const pastDueLtMatch = pNorm.match(/(?:past\s*due|overdue|delinquent)\s+(?:by\s+|for\s+)?(?:less\s+than|fewer\s+than|under|below|within|<)\s*(\d+)\s*days?/i);
    const pastDueLteMatch = pNorm.match(/(?:past\s*due|overdue|delinquent)\s+(?:by\s+|for\s+)?(?:at\s+most|no\s+more\s+than|<=)\s*(\d+)\s*days?/i);
    const pastDueEqMatch = pNorm.match(/(?:past\s*due|overdue|delinquent)\s+(?:by\s+|for\s+)?(?:exactly\s+|=\s*)?(\d+)\s*days?/i);

    if (
      pNorm.includes('how many days') || pNorm.includes('number of days') ||
      pNorm.includes('days past due') || pNorm.includes('days overdue') ||
      pastDueGtMatch || pastDueGteMatch || pastDueLtMatch || pastDueLteMatch || pastDueEqMatch
    ) {
      let daysFilterSql = '';
      if (pastDueGteMatch) {
        daysFilterSql = `\n  AND (CAST(CURRENT_DATE AS DATE) - CAST(i.paymentduedate AS DATE)) >= ${pastDueGteMatch[1]}`;
      } else if (pastDueGtMatch) {
        daysFilterSql = `\n  AND (CAST(CURRENT_DATE AS DATE) - CAST(i.paymentduedate AS DATE)) > ${pastDueGtMatch[1]}`;
      } else if (pastDueLteMatch) {
        daysFilterSql = `\n  AND (CAST(CURRENT_DATE AS DATE) - CAST(i.paymentduedate AS DATE)) <= ${pastDueLteMatch[1]}`;
      } else if (pastDueLtMatch) {
        daysFilterSql = `\n  AND (CAST(CURRENT_DATE AS DATE) - CAST(i.paymentduedate AS DATE)) < ${pastDueLtMatch[1]}`;
      } else if (pastDueEqMatch) {
        daysFilterSql = `\n  AND (CAST(CURRENT_DATE AS DATE) - CAST(i.paymentduedate AS DATE)) = ${pastDueEqMatch[1]}`;
      }
      return {
        sql: `SELECT DISTINCT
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
  AND CAST(i.paymentduedate AS DATE) < CURRENT_DATE${daysFilterSql}
ORDER BY days_past_due DESC
LIMIT ${limit};`,
        explanation: 'Retrieves past-due invoices along with the number of days past due.',
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }

    // 0.2.5 Due in Next N Days ("due in the next 7, 14, or 30 days", "due within 15 days", "due next week")
    const nextDaysMatch = pNorm.match(/due\s+(?:in\s+|within\s+|over\s+|for\s+)?(?:the\s+)?(?:next\s+|upcoming\s+|coming\s+)?([\d,\s]+(?:(?:or|and|to|-)\s*\d+)?)\s*days?/i);
    const dueNextWeek = /due\s+(?:in\s+)?(?:the\s+)?next\s+week\b/i.test(pNorm);
    const dueNextMonth = /due\s+(?:in\s+)?(?:the\s+)?next\s+month\b/i.test(pNorm);
    if ((nextDaysMatch || dueNextWeek || dueNextMonth) && !pNorm.includes('past due')) {
      let maxDays = 30;
      if (dueNextWeek) maxDays = 7;
      else if (dueNextMonth) maxDays = 30;
      else {
        const nums = (nextDaysMatch[1].match(/\d+/g) || ['30']).map(Number);
        maxDays = Math.max(...nums);
      }
      const extraStatusFilter = pNorm.includes('planned')
        ? "\n  AND LOWER(ist.name) = 'planned'"
        : pNorm.includes('billed')
          ? "\n  AND LOWER(ist.name) = 'billed'"
          : '';
      return {
        sql: `SELECT DISTINCT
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
    ELSE '15 to ${maxDays} Days'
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
  AND CAST(i.paymentduedate AS DATE) <= CAST(CURRENT_DATE + INTERVAL '${maxDays}' DAY AS DATE)${extraStatusFilter}
ORDER BY i.paymentduedate ASC
LIMIT ${limit};`,
        explanation: `Retrieves invoices due within the next ${maxDays} days.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }

    const matchedStatuses = [];
    const matchedLabels = [];
    const pWithoutDueAmt = pNorm
      .replace(/\b(past\s+)?due\s+(amount|balance|date)s?\b/g, ' ')
      .replace(/\b(amount|balance)s?\s+due\b/g, ' ')
      .replace(/\bdue\s+(tomorrow|today|yesterday|on|in|within|between|next)\b/g, ' ');

    if (pWithoutDueAmt.includes('planned')) {
      matchedStatuses.push('planned');
      matchedLabels.push('Planned');
    }
    if (pWithoutDueAmt.includes('written off') || pWithoutDueAmt.includes('writtenoff')) {
      matchedStatuses.push('written off');
      matchedLabels.push('Written Off');
    }
    if (pWithoutDueAmt.includes('carried forward') || pWithoutDueAmt.includes('carriedforward')) {
      matchedStatuses.push('carried forward');
      matchedLabels.push('Carried Forward');
    }
    if (pWithoutDueAmt.includes('billed')) {
      matchedStatuses.push('billed');
      matchedLabels.push('Billed');
    }
    if (/\bdue\b/.test(pWithoutDueAmt) || pWithoutDueAmt.includes('past due') || pWithoutDueAmt.includes('pastdue') || pWithoutDueAmt.includes('overdue') || pWithoutDueAmt.includes('delinquent')) {
      matchedStatuses.push('due');
      matchedLabels.push('Due');
    }

    const whereClauses = [];
    if (matchedStatuses.length === 1) {
      whereClauses.push(`(LOWER(ist.name) = '${matchedStatuses[0]}' OR LOWER(ist.typecode) = '${matchedStatuses[0]}')`);
    } else if (matchedStatuses.length > 1) {
      whereClauses.push(`(LOWER(ist.name) IN (${matchedStatuses.map(s => `'${s}'`).join(', ')}) OR LOWER(ist.typecode) IN (${matchedStatuses.map(s => `'${s}'`).join(', ')}))`);
    }
    const statusLabel = matchedLabels.length > 0 ? matchedLabels.join(' / ') : 'matching';

    const hasZeroDueWord = (
      /\b(no|zero|without|nil|none)\s+(past\s+)?(due\s+)?(amount|balance)s?\b/.test(pNorm) ||
      /\b(due\s+amount|amount\s+due|balance)\s+(is\s+)?(paid|zero|none|nil|0)\b/.test(pNorm) ||
      (/\bpaid\b/.test(pNorm) && !/\bunpaid\b/.test(pNorm))
    );
    const hasUnpaidWord = /\bunpaid\b/.test(pNorm) || /\bnot\s+paid\b/.test(pNorm) || /\boutstanding\s+(?:amount|balance)\b/.test(pNorm);

    if (hasZeroDueWord) {
      whereClauses.push('(i.amountdue = 0 OR i.amountdue IS NULL)');
    } else if (pNorm.includes('greater than 0') || pNorm.includes('more than 0') || pNorm.includes('above 0') || pNorm.includes('> 0') || pNorm.includes('>0') || hasUnpaidWord) {
      whereClauses.push('i.amountdue > 0');
      whereClauses.push('i.amountdue IS NOT NULL');
    } else if (pNorm.includes('!= 0') || pNorm.includes('!=0') || pNorm.includes('<> 0') || pNorm.includes('<>0') || pNorm.includes('not equal to 0') || pNorm.includes('not 0') || pNorm.includes('non-zero') || pNorm.includes('nonzero')) {
      whereClauses.push('i.amountdue != 0');
      whereClauses.push('i.amountdue IS NOT NULL');
    } else if (pNorm.includes('less than 0') || pNorm.includes('below 0') || pNorm.includes('< 0') || pNorm.includes('<0')) {
      whereClauses.push('i.amountdue < 0');
    } else if ((pNorm.includes('equal to 0') || pNorm.includes('equals 0') || pNorm.includes('= 0') || pNorm.includes('=0')) && !pNorm.includes('!=') && !pNorm.includes('not equal')) {
      whereClauses.push('i.amountdue = 0');
    }

    const dateCol = pNorm.includes('bill') && !pNorm.includes('due tomorrow') && !pNorm.includes('due today') && !pNorm.includes('due yesterday') ? 'i.eventdate' : 'i.paymentduedate';
    if (pNorm.includes('tomorrow')) {
      whereClauses.push(`CAST(${dateCol} AS DATE) = CAST(CURRENT_DATE + INTERVAL '1' DAY AS DATE)`);
    } else if (pNorm.includes('today')) {
      whereClauses.push(`CAST(${dateCol} AS DATE) = CURRENT_DATE`);
    } else if (pNorm.includes('yesterday')) {
      whereClauses.push(`CAST(${dateCol} AS DATE) = CAST(CURRENT_DATE - INTERVAL '1' DAY AS DATE)`);
    }

    const accMatch = pNorm.match(/\b(bc-[a-z0-9-]+|acc-[a-z0-9-]+|\d{6,12})\b/i);
    const accPartialMatch = pNorm.match(/\baccount\s+(?:number\s+|#\s*|id\s+)?([a-z0-9-]+)\b/i);
    if (accMatch) {
      whereClauses.push(`UPPER(a.accountnumber) = '${accMatch[1].toUpperCase()}'`);
    } else if (accPartialMatch && !['status', 'with', 'that', 'which', 'has', 'have', 'in', 'for', 'and', 'or', 'the'].includes(accPartialMatch[1].toLowerCase())) {
      const token = accPartialMatch[1].toUpperCase();
      if (/^\d+$/.test(token) && token.length <= 4) {
        whereClauses.push(`(a.id = ${token} OR UPPER(a.accountnumber) LIKE '%${token}%')`);
      } else {
        whereClauses.push(`UPPER(a.accountnumber) LIKE '%${token}%'`);
      }
    } else if (pNorm.includes('account') && whereClauses.length === 0) {
      whereClauses.push('a.accountnumber IS NOT NULL');
    }

    const nPayMatch = pNorm.match(/\b(\d+)\s*[-]?\s*pay\b/i);
    const wantsFullPay = pNorm.includes('full pay') || pNorm.includes('full-pay') || pNorm.includes('single pay') || pNorm.includes('100%') || pNorm.includes('annual pay') || pNorm.includes('annual plan') || (nPayMatch && nPayMatch[1] === '1');
    const wantsQuarterly = pNorm.includes('quarterly') || pNorm.includes('quarter pay') || (nPayMatch && nPayMatch[1] === '4');
    const wantsSemiannual = pNorm.includes('semi-annual') || pNorm.includes('semiannual') || pNorm.includes('semi annual') || pNorm.includes('half pay') || pNorm.includes('50/50') || (nPayMatch && nPayMatch[1] === '2');
    const wantsMonthly = pNorm.includes('monthly') || (nPayMatch && (nPayMatch[1] === '10' || nPayMatch[1] === '12'));
    const wantsPaymentPlan = pNorm.includes('payment plan') || Boolean(nPayMatch) || wantsFullPay || wantsQuarterly || wantsSemiannual || wantsMonthly;

    if (wantsQuarterly) {
      whereClauses.push("(LOWER(pln.name) LIKE '4-pay%' OR LOWER(pln.name) LIKE '4 pay%' OR LOWER(pln.name) LIKE '% 4-pay%' OR LOWER(pln.name) LIKE '% 4 pay%' OR LOWER(pln.name) LIKE '%quarter%')");
    } else if (wantsSemiannual) {
      whereClauses.push("(LOWER(pln.name) LIKE '2-pay%' OR LOWER(pln.name) LIKE '2 pay%' OR LOWER(pln.name) LIKE '% 2-pay%' OR LOWER(pln.name) LIKE '% 2 pay%' OR LOWER(pln.name) LIKE '%semi%' OR LOWER(pln.name) LIKE '%50/50%')");
    } else if (wantsMonthly) {
      const nVal = nPayMatch ? nPayMatch[1] : '10';
      whereClauses.push(`(LOWER(pln.name) LIKE '${nVal}-pay%' OR LOWER(pln.name) LIKE '${nVal} pay%' OR LOWER(pln.name) LIKE '% ${nVal}-pay%' OR LOWER(pln.name) LIKE '% ${nVal} pay%' OR LOWER(pln.name) LIKE '%month%')`);
    } else if (wantsFullPay) {
      whereClauses.push("(LOWER(pln.name) LIKE '%full%' OR LOWER(pln.name) LIKE '1-pay%' OR LOWER(pln.name) LIKE '% 1-pay%' OR (LOWER(pln.name) LIKE '%annual%' AND LOWER(pln.name) NOT LIKE '%semi%'))");
    } else if (nPayMatch) {
      whereClauses.push(`(LOWER(pln.name) LIKE '${nPayMatch[1]}-pay%' OR LOWER(pln.name) LIKE '${nPayMatch[1]} pay%' OR LOWER(pln.name) LIKE '% ${nPayMatch[1]}-pay%' OR LOWER(pln.name) LIKE '% ${nPayMatch[1]} pay%')`);
    }

    const planSelect = wantsPaymentPlan ? ',\n  pln.name AS payment_plan' : '';
    const planJoin = wantsPaymentPlan ? '\nLEFT JOIN bc_plan pln ON pp.paymentplanid = pln.id' : '';
    const whereStr = whereClauses.length > 0 ? whereClauses.join('\n  AND ') : 'i.amountdue >= 0';

    return {
      sql: `SELECT DISTINCT
  pp.policynumber,
  i.invoicenumber,
  a.accountnumber,
  a.accountname${planSelect},
  i.eventdate AS bill_date,
  i.paymentduedate AS duedate,
  i.amount AS billed_amount,
  i.amountdue AS past_due_balance,
  ist.name AS status
FROM bc_invoice i
JOIN bctl_invoicestatus ist ON ist.id = i.status
JOIN bc_account a ON i.accountid = a.id
JOIN bc_policy bp ON bp.accountid = a.id
JOIN bc_policyperiod pp ON pp.policyid = bp.id${planJoin}
WHERE ${whereStr}
ORDER BY past_due_balance DESC
LIMIT ${limit};`,
      explanation: `Retrieves policy numbers and invoices (${statusLabel}) from bc_invoice joined with bctl_invoicestatus, bc_account, bc_policy, and bc_policyperiod.`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  if (p.includes('invoice') && p.includes('paid')) {
    return {
      sql: `SELECT DISTINCT
  pp.policynumber,
  i.invoicenumber,
  a.accountnumber,
  a.accountname,
  i.eventdate AS bill_date,
  i.paymentduedate AS duedate,
  i.amount AS billed_amount,
  i.netamountpaid,
  ist.name AS status
FROM bc_invoice i
JOIN bctl_invoicestatus ist ON ist.id = i.status
JOIN bc_account a ON i.accountid = a.id
JOIN bc_policy bp ON bp.accountid = a.id
JOIN bc_policyperiod pp ON pp.policyid = bp.id
WHERE i.amountdue = 0
ORDER BY i.paymentduedate DESC
LIMIT ${limit};`,
      explanation: `Retrieves paid invoices (where amountdue = 0) joined with bctl_invoicestatus, bc_account, bc_policy, and bc_policyperiod.`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  // 0.25 History & Audit Event Queries (e.g. "latest added history event", "history events", "show history", "recent history events", "audit events")
  const isHistoryQuery = (
    p.includes('history') ||
    p.includes('audit trail') ||
    p.includes('audit log') ||
    (p.includes('event') && (p.includes('latest') || p.includes('recent') || p.includes('added') || p.includes('last') || p.includes('history') || p.includes('log')))
  ) && !p.includes('lockbox') && !p.includes('appeventsgraph');

  if (isHistoryQuery) {
    let histLimit = limit;
    if (!limitMatch && (p.includes('latest') || p.includes('last') || p.includes('most recent') || p.includes('latest added') || p.includes('newest'))) {
      histLimit = 1;
    }

    const isImported = schema?.mode === 'imported';
    if (isImported) {
      return {
        sql: `SELECT 
  h.id,
  h.publicid,
  h.eventtimestamp,
  h.eventdate,
  het.name AS event_type,
  h.description,
  a.accountnumber,
  a.accountname,
  h.refnumber,
  h.amountext
FROM bc_history h
LEFT JOIN bctl_historyeventtype het ON h.eventtype = het.id
LEFT JOIN bc_account a ON h.accountid = a.id
ORDER BY h.eventtimestamp DESC
LIMIT ${histLimit};`,
        explanation: `Retrieves the ${histLimit === 1 ? 'latest added history event' : 'history events'} from Guidewire BillingCenter history table (bc_history) joined with event type from bctl_historyeventtype and account details from bc_account, ordered chronologically by event timestamp.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    } else {
      return {
        sql: `SELECT 
  h.id,
  h.publicid,
  h.eventtimestamp,
  h.eventdate,
  h.eventtype,
  h.description,
  a.accountnumber,
  a.accountname,
  h.refnumber
FROM bc_history h
LEFT JOIN bc_account a ON h.accountid = a.id
ORDER BY h.eventtimestamp DESC
LIMIT ${histLimit};`,
        explanation: `Retrieves the ${histLimit === 1 ? 'latest added history event' : 'history events'} from Guidewire BillingCenter history table (bc_history) joined with account details from bc_account, ordered chronologically by event timestamp.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }
  }

  // 0.28 Direct Table Dump / Select All queries (e.g. "show all records from bcx_lockboxlineitem", "select * from bc_account", "all columns from ...")
  const isDirectSelectAll = (
    p.includes('all records') ||
    p.includes('all columns') ||
    p.includes('all data') ||
    p.includes('select *') ||
    p.includes('every column') ||
    p.includes('full table') ||
    p.includes('show table') ||
    (p.includes('from') && (p.includes('bc_') || p.includes('bcst_') || p.includes('bctl_') || p.includes('bcx_') || p.includes('pc_') || p.includes('cc_') || p.includes('lockboxlineitem')))
  );

  if (isDirectSelectAll) {
    // 1. Lockbox line item variations (bcx_lockboxlineitem_ext / bc_lockboxlineitem_ext)
    if (p.includes('lockboxlineitem') || p.includes('lockbox_lineitem') || p.includes('bcx_lockboxlineitem') || p.includes('bc_lockboxlineitem')) {
      const targetTable = (schema?.mode === 'imported' || !schema) ? 'bcx_lockboxlineitem_ext' : 'bc_lockboxlineitem_ext';
      return {
        sql: `SELECT * FROM ${targetTable} LIMIT ${limit};`,
        explanation: `Retrieves all records and columns directly from the ${targetTable} table. Protected NPI columns are automatically sanitized.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }

    // 2. Generic table matching for any table in schema
    const tablesList = schema?.tables || [];
    for (const t of tablesList) {
      const tName = t.name.toLowerCase();
      if (p.includes(tName)) {
        return {
          sql: `SELECT * FROM ${t.name} LIMIT ${limit};`,
          explanation: `Retrieves all records and columns directly from the ${t.name} table.`,
          confidence: 'high',
          insufficientInfo: null,
          suggestedChartType: 'table'
        };
      }
    }
  }

  // 0.285 Guest Pay is ACI (bcx_lockboxlineitem_ext with bc_paymentinstrument token)
  const isGuestPayQuery = (
    p.includes('guest pay') ||
    p.includes('guuest pay') ||
    (p.includes('token') && (p.includes('lockbox') || p.includes('bankaccount') || p.includes('maskedcc') || p.includes('aci') || p.includes('paymentinstrument'))) ||
    (p.includes('token') && p.includes('paymentmethod') && (p.includes('amount') || p.includes('createtime') || p.includes('create time')))
  );

  if (isGuestPayQuery) {
    const srcMatch = p.match(/(?:sourcesystem|source system)\s*(?:=|is)?\s*['"]?(\d+)['"]?/i) || p.match(/\b(1000\d)\b/);
    const srcId = srcMatch ? srcMatch[1] : '10003';

    const dateMatch = p.match(/['"]?(\d{4}[-\/]\d{1,2}[-\/]\d{1,2}(?:\s+\d{1,2}:\d{2}:\d{2}(?:\.\d+)?)?)['"]?/);
    const dateCondition = dateMatch ? `li.createtime > '${dateMatch[1]}'` : `li.createtime > '2025-11-29 11:05:24.248'`;

    return {
      sql: `SELECT 
  pi.detail,
  pi.token,
  pi.createtime AS pi_createtime,
  pmtl.name AS paymentmethod,
  acipmtl.name AS acipaymentmethod,
  li.bankaccountnumber,
  li.maskedccnumber,
  li.createtime,
  psrc.name AS sourcename,
  li.paymentinstrument,
  li.amountdue,
  li.amountpaid
FROM bcx_lockboxlineitem_ext li
LEFT JOIN bctl_acipaymentmethod_sp acipmtl ON acipmtl.id = li.acipaymentmethod
LEFT JOIN bctl_paymentmethod pmtl ON pmtl.id = li.paymentmethod
LEFT JOIN bctl_paymentsource_ext psrc ON psrc.id = li.sourcesystem
LEFT JOIN bc_paymentinstrument pi ON pi.id = li.paymentinstrument
WHERE ${dateCondition}
  AND li.sourcesystem = ${srcId}
ORDER BY li.createtime DESC
LIMIT ${limit};`,
      explanation: `Retrieves Guest Pay payments processed via ACI Speedpay (sourcesystem = ${srcId}) from bcx_lockboxlineitem_ext joined with bc_paymentinstrument (for token and instrument details), bctl_acipaymentmethod_sp, bctl_paymentmethod, and bctl_paymentsource_ext.`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  // 0.29 Lockbox Payment with Funding Account, Funding Subtype, & Source System
  const isFundingSourceQuery = (
    p.includes('funding account') ||
    p.includes('funding type') ||
    p.includes('funding subtype') ||
    p.includes('fundingaccount') ||
    p.includes('fundingsubtype') ||
    p.includes('acipaymentmethod') ||
    (p.includes('source system') && (p.includes('funding') || p.includes('offer') || p.includes('policy number') || p.includes('policynumber')))
  );

  if (isFundingSourceQuery) {
    const srcMatch = p.match(/(?:sourcesystem|source system)\s*(?:=|is)?\s*['"]?(\d+)['"]?/i) || p.match(/\b(1000\d)\b/);
    const srcId = srcMatch ? srcMatch[1] : '10003';

    const dateMatch = p.match(/['"]?(\d{4}[-\/]\d{1,2}[-\/]\d{1,2})['"]?/);
    const dateVal = dateMatch ? dateMatch[1] : '2026-10-05';

    return {
      sql: `SELECT 
  le.createtime,
  le.initiationdate,
  le.amountdue,
  le.amountpaid,
  le.acifeeamount,
  bp.description AS fundingAccount,
  ap.typecode AS fundingSubtype,
  le.refnumberinternal,
  le.policyoffernumberinternal,
  le.payeremailaddress
FROM bcx_lockboxlineitem_ext le
JOIN bctl_paymentmethod bp ON le.paymentmethod = bp.id
JOIN bctl_acipaymentmethod_sp ap ON ap.id = le.acipaymentmethod
WHERE le.createtime > '${dateVal}'
  AND le.sourcesystem = '${srcId}'
ORDER BY le.createtime DESC
LIMIT ${limit};`,
      explanation: `Retrieves lockbox payment line items for source system '${srcId}' created after '${dateVal}' joined with bctl_paymentmethod (fundingAccount) and bctl_acipaymentmethod_sp (fundingSubtype).`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  // 0.3 Lockbox & Remittance Batch Process Queries (bcx_lockboxlineitem_ext / bc_lockboxlineitem_ext)
  const isLockboxQuery = (
    !isDirectSelectAll && (
      p.includes('lockbox') || p.includes('remittance') || p.includes('lockboxlineitem') ||
      (p.includes('batch') && (p.includes('payment') || p.includes('remit') || p.includes('money') || p.includes('received')))
    )
  );

  if (isLockboxQuery) {
    const isSourceSystemQuery = p.includes('source') || p.includes('sourcesystem') || p.includes('paymentsource') || p.includes('payment_source');
    if (isSourceSystemQuery) {
      const dateMatch = p.match(/['"]?(\d{4}[-\/]\d{1,2}[-\/]\d{1,2})['"]?/);
      let dateCondition = "ll.createtime > '2026-10-06'";
      let dateDesc = "created after 2026-10-06";
      if (dateMatch) {
        const d = dateMatch[1];
        dateCondition = `ll.createtime > '${d}'`;
        dateDesc = `created after ${d}`;
      }

      return {
        sql: `SELECT 
  ll.refnumberinternal,
  ps.name AS payment_source_name,
  ll.accountnumber,
  ll.createtime,
  ll.refnumberoverride
FROM bcx_lockboxlineitem_ext ll
INNER JOIN bctl_paymentsource_ext ps
  ON ps.id = ll.sourcesystem
WHERE ${dateCondition}
ORDER BY ll.createtime DESC
LIMIT ${limit};`,
        explanation: `Retrieves lockbox payments ${dateDesc} from bcx_lockboxlineitem_ext joined with bctl_paymentsource_ext on sourcesystem, displaying internal reference numbers, payment source names, account numbers, and creation timestamps.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }

    const isImported = schema?.mode === 'imported';
    const targetLockboxTable = isImported ? 'bcx_lockboxlineitem_ext' : 'bc_lockboxlineitem_ext';
    const wantsPolicy = p.includes('policy') || p.includes('policynumber');
    const wantsInvoice = p.includes('invoice');

    let selectCols = [
      'l.externalpaymentreference',
      'l.controlcode',
      'l.sequencenumber',
      'l.boacoupontype',
      'l.amountpaid',
      'l.amountdue'
    ];

    let joins = [
      `FROM ${targetLockboxTable} l`,
      `LEFT JOIN bc_basemoneyreceived b ON l.moneyreceived = b.id`
    ];

    if (wantsPolicy) {
      selectCols.push('pp.policynumber');
      joins.push('LEFT JOIN bc_policyperiod pp ON b.policyperiodid = pp.id');
    }

    if (wantsInvoice) {
      selectCols.push('i.invoicenumber');
      joins.push('LEFT JOIN bc_invoice i ON b.invoiceid = i.id');
    }

    selectCols.push(
      'a.accountname',
      'a.accountnumber',
      'b.refnumber AS payment_ref',
      'l.refnumberinternal',
      'l.createtime AS batch_processed_time'
    );
    joins.push('LEFT JOIN bc_account a ON b.accountid = a.id');

    const formattedSelect = selectCols.map(c => `  ${c}`).join(',\n');
    const formattedJoins = joins.join('\n');

    let explanation = `Retrieves payments received from the remittance lockbox batch process using custom table ${targetLockboxTable} joined with bc_basemoneyreceived and bc_account.`;
    if (wantsPolicy && wantsInvoice) {
      explanation = `Retrieves lockbox remittance batch payments from ${targetLockboxTable} joined with bc_basemoneyreceived, bc_policyperiod (showing policy number), bc_invoice (showing invoice number), and bc_account.`;
    } else if (wantsPolicy) {
      explanation = `Retrieves lockbox remittance batch payments from ${targetLockboxTable} joined with bc_basemoneyreceived, bc_policyperiod (showing policy number), and bc_account.`;
    } else if (wantsInvoice) {
      explanation = `Retrieves lockbox remittance batch payments from ${targetLockboxTable} joined with bc_basemoneyreceived, bc_invoice (showing invoice number), and bc_account.`;
    }

    return {
      sql: `SELECT \n${formattedSelect}\n${formattedJoins}\nORDER BY l.createtime DESC\nLIMIT ${limit};`,
      explanation,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  // Direct Table Queries (e.g. "top 10 from pc_policy", "show cc_claim table", etc.)
  const tableMap = [
    { table: 'bc_account', triggers: ['bc_account', 'bc account', 'billing account', 'account', 'accounts'] },
    { table: 'bc_invoice', triggers: ['bc_invoice', 'bc invoice', 'invoice', 'invoices'] },
    { table: 'bc_contact', triggers: ['bc_contact', 'bc contact', 'billing contact', 'contact', 'contacts'] },
    { table: 'bc_paymentinstrument', triggers: ['bc_paymentinstrument', 'bc paymentinstrument', 'payment instrument', 'bank account', 'ach'] },
    { table: 'bc_basemoneyreceived', triggers: ['bc_basemoneyreceived', 'bc money received', 'money received', 'payment', 'payments', 'received payment'] },
    { table: 'bc_producer', triggers: ['bc_producer', 'bc producer', 'producer', 'producers', 'agency', 'broker'] },
    { table: 'bc_accountpaymentplan', triggers: ['bc_accountpaymentplan', 'account payment plan', 'payment plan', 'payment plans'] },
    { table: 'bc_charge', triggers: ['bc_charge', 'bc charge', 'charge', 'charges'] },
    { table: 'bcx_lockboxlineitem_ext', triggers: ['bcx_lockboxlineitem_ext', 'bc_lockboxlineitem_ext', 'lockboxlineitem_ext', 'bcx_lockboxlineitem', 'bc_lockboxlineitem', 'lockboxlineitem', 'lockbox table'] },
    { table: 'bc_history', triggers: ['bc_history', 'history table', 'history events', 'audit history', 'history event', 'history'] },
    { table: 'pc_policyperiod', triggers: ['pc_policyperiod', 'policyperiod', 'policy period'] },
    { table: 'pc_policy', triggers: ['pc_policy', 'pc policy', 'policies', 'policy'] },
    { table: 'pc_coverage', triggers: ['pc_coverage', 'pc coverage', 'coverage'] },
    { table: 'cc_claimant', triggers: ['cc_claimant', 'cc claimant', 'claimant'] },
    { table: 'cc_exposure', triggers: ['cc_exposure', 'cc exposure', 'exposure'] },
    { table: 'cc_financials', triggers: ['cc_financials', 'cc financials', 'financial'] },
    { table: 'cc_claim', triggers: ['cc_claim', 'cc claim', 'claim'] }
  ];

  // Only use generic table dump if prompt does NOT contain specific filter conditions
  const hasFilterCondition = /\b(start|starts|starting|where|like|contain|contains|named|called|greater|less|above|below|status|past due|paid|due|lockbox|remittance|batch|history|event)\b/i.test(p);
  if (!hasFilterCondition) {
    for (const item of tableMap) {
      for (const trig of item.triggers) {
        if (p.includes(trig) && (p.includes('table') || p.includes('from') || p.includes('select') || p.includes('top') || p.includes('show') || p.includes('list'))) {
          return {
            sql: `SELECT * FROM ${item.table} LIMIT ${limit};`,
            explanation: `Retrieves top ${limit} records directly from Guidewire ${item.table} table. Protected NPI columns are dynamically sanitized.`,
            confidence: 'high',
            insufficientInfo: null,
            suggestedChartType: 'table'
          };
        }
      }
    }
  }

  // 1. Loss Ratio (PolicyCenter + ClaimCenter)
  if (p.includes('loss ratio') || (p.includes('residential') && p.includes('commercial') && p.includes('loss'))) {
    return {
      sql: `SELECT 
  p.productcode AS product_line,
  SUM(pp.totalpremium) AS total_written_premium,
  COALESCE(SUM(f.netincurred), 0) AS total_incurred_loss,
  ROUND(CAST(COALESCE(SUM(f.netincurred), 0) AS NUMERIC) / NULLIF(SUM(pp.totalpremium), 0) * 100, 2) AS loss_ratio_pct
FROM pc_policy p
JOIN pc_policyperiod pp ON p.id = pp.policy_id
LEFT JOIN cc_claim c ON p.id = c.policy_id
LEFT JOIN cc_financials f ON c.id = f.claim_id
GROUP BY p.productcode;`,
      explanation: 'Calculates Total Written Premium from pc_policyperiod, Total Incurred Losses from cc_financials, and the resulting Loss Ratio percentage grouped by Residential and Commercial product lines.',
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'bar'
    };
  }

  // 2. High-Value Open Claims / Reserves
  if (p.includes('open') && (p.includes('claim') || p.includes('50000') || p.includes('reserves'))) {
    return {
      sql: `SELECT 
  c.claimnumber,
  p.productcode,
  c.losscause,
  c.lossdate,
  f.totalreserves,
  f.totalpaid,
  f.netincurred
FROM cc_claim c
JOIN pc_policy p ON c.policy_id = p.id
JOIN cc_financials f ON c.id = f.claim_id
WHERE c.status = 'Open' AND f.totalreserves >= 50000
ORDER BY f.totalreserves DESC
LIMIT 10;`,
      explanation: 'Retrieves top open claims from cc_claim joined with cc_financials and pc_policy where total reserves equal or exceed $50,000, sorted descending by reserve size.',
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'bar'
    };
  }

  // 3. Claims by Loss Cause
  if ((p.includes('loss cause') || p.includes('cause of loss') || p.includes('causes')) && p.includes('claim')) {
    return {
      sql: `SELECT 
  c.losscause,
  COUNT(c.id) AS total_claims,
  SUM(f.totalpaid) AS total_paid_amount,
  SUM(f.netincurred) AS total_incurred_amount
FROM cc_claim c
JOIN cc_financials f ON c.id = f.claim_id
GROUP BY c.losscause
ORDER BY total_incurred_amount DESC;`,
      explanation: 'Groups claims by loss cause (e.g. Water Damage, Wind/Hail, Fire, Theft) showing total count and incurred financial losses.',
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'pie'
    };
  }

  // 4. Claim Exposures by Type
  if (p.includes('exposure') || p.includes('bodily injury') || p.includes('property damage')) {
    return {
      sql: `SELECT 
  e.exposuretype,
  e.status,
  COUNT(e.id) AS exposure_count,
  SUM(e.claimorder) AS exposure_volume
FROM cc_exposure e
JOIN cc_claim c ON e.claim_id = c.id
GROUP BY e.exposuretype, e.status;`,
      explanation: 'Summarizes claim exposures grouped by exposure type (Bodily Injury, Property Damage, Structure Damage) and operational status.',
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'bar'
    };
  }

  // 5. General Claim Listing / Incurred Loss Thresholds
  if (p.includes('claim') && (p.includes('list') || p.includes('incurred') || p.includes('greater') || p.includes('10000') || p.includes('status'))) {
    return {
      sql: `SELECT 
  c.claimnumber,
  p.productcode,
  c.status,
  c.losscause,
  c.lossdate,
  f.netincurred,
  f.totalpaid
FROM cc_claim c
JOIN pc_policy p ON c.policy_id = p.id
JOIN cc_financials f ON c.id = f.claim_id
ORDER BY f.netincurred DESC
LIMIT 15;`,
      explanation: 'Lists recent insurance claims from cc_claim joined with policy details and financial incurred loss totals.',
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  // 6. Past Due Invoices
  if (p.includes('past due') || (p.includes('invoice') && p.includes('due')) || (p.includes('billing') && p.includes('overdue'))) {
    const isImported = schema?.mode === 'imported';
    if (isImported) {
      return {
        sql: `SELECT DISTINCT
  pp.policynumber,
  i.invoicenumber,
  a.accountnumber,
  a.accountname,
  i.eventdate AS bill_date,
  i.paymentduedate AS duedate,
  i.amount AS billed_amount,
  i.amountdue AS past_due_balance,
  ist.name AS status
FROM bc_invoice i
JOIN bctl_invoicestatus ist ON ist.id = i.status
JOIN bc_account a ON i.accountid = a.id
JOIN bc_policy bp ON bp.accountid = a.id
JOIN bc_policyperiod pp ON pp.policyid = bp.id
WHERE LOWER(ist.name) = 'due'
ORDER BY past_due_balance DESC
LIMIT ${limit};`,
        explanation: 'Lists due and past-due invoices from bc_invoice joined with bctl_invoicestatus, bc_account, bc_policy, and bc_policyperiod, showing policy numbers and outstanding balances.',
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    } else {
      return {
        sql: `SELECT 
  i.invoicenumber,
  a.accountnumber,
  p.policynumber,
  p.productcode,
  i.duedate,
  i.amount AS billed_amount,
  (i.amount - i.paidamount) AS past_due_balance,
  i.status
FROM bc_invoice i
JOIN bc_account a ON i.account_id = a.id
JOIN pc_policy p ON a.policy_id = p.id
WHERE i.status = 'Past Due'
ORDER BY past_due_balance DESC
LIMIT ${limit};`,
        explanation: 'Lists all past-due invoices from bc_invoice joined with bc_account and pc_policy, calculating outstanding balances.',
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }
  }

  // 6.45 Payment Instrument Queries (e.g. "show payment instrument with ID = 1672051")
  const isPaymentInstrumentQuery = (
    p.includes('payment instrument') || p.includes('paymentinstrument') || p.includes('bc_paymentinstrument') ||
    (p.includes('instrument') && ['payment', 'id', 'account', 'autopay', 'token'].some(k => p.includes(k)))
  );

  if (isPaymentInstrumentQuery) {
    const piConds = [];
    const descParts = [];
    const idMatch = p.match(/\b(?:id|instrument\s+id)?\s*(?:is|=|as)?\s*(\d{5,})\b/i);
    if (idMatch) {
      const piId = idMatch[1];
      piConds.push(`pi.id = ${piId}`);
      descParts.push(`with ID ${piId}`);
    }

    const accMatch = p.match(/\b(?:account|acc|acct)?\s*(?:number|num|#)?\s*(?:as|is|for|=)?\s*['"]?(BC-[A-Za-z0-9-]+|[0-9]{5,})['"]?/i);
    if (accMatch && !idMatch) {
      const accVal = accMatch[1].trim();
      piConds.push(`(UPPER(a.accountnumber) = '${accVal.toUpperCase()}' OR a.accountnumber LIKE '%${accVal}%')`);
      descParts.push(`for account ${accVal}`);
    }

    const whereStr = piConds.length > 0 ? `\nWHERE ${piConds.join('\n  AND ')}` : '';
    const descStr = descParts.length > 0 ? ` (${descParts.join(', ')})` : '';

    return {
      sql: `SELECT DISTINCT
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
LEFT JOIN bc_policyperiod pp ON pp.policyid = bp.id${whereStr}
ORDER BY pi.id DESC
LIMIT ${limit};`,
      explanation: `Retrieves payment instrument details${descStr} from bc_paymentinstrument joined with bctl_paymentmethod, bc_account, and bc_invoicestream.`,
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  // 6.5 Latest / Last Payment Received with Policy / Invoice / Account Details
  const isLatestPaymentQuery = (
    (p.includes('payment') || p.includes('paid') || p.includes('money')) &&
    (p.includes('last') || p.includes('latest') || p.includes('recent') || p.includes('recently') || p.includes('yesterday'))
  );

  if (isLatestPaymentQuery) {
    const isImported = schema?.mode === 'imported';
    if (isImported) {
      return {
        sql: `SELECT 
  pp.policynumber,
  i.invoicenumber,
  a.accountname,
  a.accountnumber,
  b.amount AS payment_amount,
  b.receiveddate AS received_date,
  b.refnumber
FROM bc_basemoneyreceived b
JOIN bc_invoice i ON b.invoiceid = i.id
JOIN bc_policyperiod pp ON b.policyperiodid = pp.id
JOIN bc_account a ON b.accountid = a.id
ORDER BY b.receiveddate DESC
LIMIT ${limit};`,
        explanation: `Retrieves the latest payment received joined with the invoice, policy number from bc_policyperiod, and account name. Protected NPI columns are automatically sanitized.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    } else {
      return {
        sql: `SELECT 
  p.policynumber,
  i.invoicenumber,
  a.accountnumber,
  pay.amount AS payment_amount,
  pay.paymentdate,
  pay.paymentmethod
FROM bc_payment pay
JOIN bc_invoice i ON (pay.invoice_id = i.id OR pay.invoiceid = i.id)
JOIN bc_account a ON (i.account_id = a.id OR i.accountid = a.id)
JOIN pc_policy p ON (a.policy_id = p.id OR a.id = p.id)
ORDER BY pay.paymentdate DESC
LIMIT ${limit};`,
        explanation: `Retrieves the latest payment received from bc_payment joined with invoice, account, and policy details. Protected NPI columns are automatically sanitized.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }
  }

  // 6.6 Account and Invoice Join queries
  const isAccountInvoiceJoin = (
    (p.includes('account') || p.includes('bc_account')) &&
    (p.includes('invoice') || p.includes('bc_invoice')) &&
    (p.includes('join') || p.includes('with') || p.includes('and') || p.includes('for') || p.includes('show') || p.includes('list'))
  );

  if (isAccountInvoiceJoin && !p.includes('past due') && !p.includes('paid')) {
    const isImported = schema?.mode === 'imported';
    if (isImported) {
      return {
        sql: `SELECT 
  a.accountnumber,
  a.accountname,
  a.accounttype,
  i.invoicenumber,
  i.amount,
  i.status,
  i.paymentduedate
FROM bc_account a
JOIN bc_invoice i ON a.id = i.accountid
LIMIT ${limit};`,
        explanation: `Retrieves billing accounts joined with their corresponding invoices from bc_account and bc_invoice.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    } else {
      return {
        sql: `SELECT 
  a.accountnumber,
  p.policynumber,
  i.invoicenumber,
  i.amount,
  i.status,
  i.duedate
FROM bc_account a
JOIN bc_invoice i ON a.id = i.account_id
LEFT JOIN pc_policy p ON a.policy_id = p.id
LIMIT ${limit};`,
        explanation: `Retrieves accounts joined with invoices and policy numbers from bc_account, bc_invoice, and pc_policy.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }
  }

  // 6.7 Payment Plans query
  if (p.includes('payment plan') || p.includes('payment plans') || p.includes('bc_accountpaymentplan')) {
    const isImported = schema?.mode === 'imported';
    if (isImported) {
      return {
        sql: `SELECT * FROM bc_accountpaymentplan LIMIT ${limit};`,
        explanation: `Retrieves payment plans configured for BillingCenter accounts from bc_accountpaymentplan.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    } else {
      return {
        sql: `SELECT DISTINCT paymentplan, billingmethod FROM bc_account;`,
        explanation: `Lists distinct payment plans and billing methods available across Guidewire accounts.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }
  }

  // 7. Payments and Collections Summary by Settlement Method
  const isPaymentMethodAggregation = (
    p.includes('payment method') ||
    p.includes('settled amount') ||
    p.includes('by method') ||
    (p.includes('payment') && (p.includes('ach') || p.includes('credit card') || p.includes('methods') || p.includes('breakdown') || p.includes('distribution') || p.includes('summary')))
  );

  if (isPaymentMethodAggregation) {
    return {
      sql: `SELECT 
  p.paymentmethod,
  COUNT(p.id) AS transaction_count,
  SUM(p.amount) AS total_settled_amount
FROM bc_payment p
GROUP BY p.paymentmethod;`,
      explanation: 'Summarizes BillingCenter payments aggregated by settlement method (ACH, Credit Card, Lockbox Check). Masked NPI protects bank account details.',
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'pie'
    };
  }

  // 8. Billing Accounts & Policies Overview
  const isAccountOverview = (
    (p.includes('billing account') || p.includes('account overview') || (p.includes('account') && (p.includes('list') || p.includes('show all') || p.includes('accounts')))) &&
    !p.includes('invoice') && !p.includes('contact') && !p.includes('payment') && !p.includes('producer') && !p.includes('join')
  );

  if (isAccountOverview) {
    const isImported = schema?.mode === 'imported';
    if (isImported) {
      return {
        sql: `SELECT 
  a.accountnumber,
  a.accountname,
  a.accounttype,
  a.delinquencystatus,
  a.servicetier
FROM bc_account a
LIMIT ${limit};`,
        explanation: 'Retrieves TWIA BillingCenter accounts with account names, types, and delinquency status.',
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    } else {
      return {
        sql: `SELECT 
  a.accountnumber,
  a.paymentplan,
  p.policynumber,
  p.productcode,
  p.status AS policy_status
FROM bc_account a
JOIN pc_policy p ON a.policy_id = p.id
LIMIT 15;`,
        explanation: 'Retrieves BillingCenter accounts joined with corresponding PolicyCenter policies and payment plans (Annual, Quarterly, Monthly 10-Pay).',
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    }
  }

  // 9. Policyholders & Insureds (NPI Protected)
  if (p.includes('policyholder') || p.includes('customer') || p.includes('ssn') || p.includes('insured') || p.includes('phone') || p.includes('email')) {
    return {
      sql: `SELECT 
  p.policynumber,
  p.productcode,
  ph.firstname,
  ph.lastname,
  ph.ssn,
  ph.phone,
  ph.email,
  ph.city,
  ph.state
FROM pc_policyholder ph
JOIN pc_policyperiod pp ON ph.policyperiod_id = pp.id
JOIN pc_policy p ON pp.policy_id = p.id
LIMIT 10;`,
      explanation: 'Fetches policyholders from pc_policyholder joined with policy details. Note: All sensitive NPI fields (SSN, Phone, Email) will be automatically masked by the Dynamic Data Masking engine.',
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'table'
    };
  }

  // 10. Policy Coverage Breakdown
  if (p.includes('coverage') || p.includes('dwelling') || p.includes('personal property') || p.includes('deductible')) {
    return {
      sql: `SELECT 
  c.coveragetype,
  p.productcode,
  COUNT(c.id) AS coverage_count,
  AVG(c.limitamount) AS avg_limit_amount,
  AVG(c.deductible) AS avg_deductible
FROM pc_coverage c
JOIN pc_policyperiod pp ON c.policyperiod_id = pp.id
JOIN pc_policy p ON pp.policy_id = p.id
GROUP BY c.coveragetype, p.productcode;`,
      explanation: 'Analyzes coverage limits and average deductibles across Dwelling, Personal Property, Commercial Building, and Business Interruption.',
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'bar'
    };
  }

  // 11. Written Premium & Policies Summary
  if (p.includes('premium') || p.includes('written') || p.includes('revenue') || p.includes('policies')) {
    return {
      sql: `SELECT 
  p.productcode,
  p.status,
  COUNT(p.id) AS total_policies,
  SUM(pp.totalpremium) AS total_premium,
  ROUND(AVG(pp.totalpremium), 2) AS average_premium
FROM pc_policy p
JOIN pc_policyperiod pp ON p.id = pp.policy_id
GROUP BY p.productcode, p.status;`,
      explanation: 'Summarizes written premium and policy counts for Residential and Commercial policies from pc_policy and pc_policyperiod grouped by status.',
      confidence: 'high',
      insufficientInfo: null,
      suggestedChartType: 'bar'
    };
  }

  return null;
}

/**
 * Generate SQL from natural language prompt using Ollama with anti-hallucination verification
 */
async function generateSql(prompt, schema, suite = null) {
  // Step 1 & 2: Anti-Hallucination Gap Analysis
  const sufficiency = checkInformationSufficiency(prompt, schema);
  if (!sufficiency.isSufficient) {
    return {
      sql: null,
      explanation: sufficiency.message,
      confidence: 'low',
      insufficientInfo: sufficiency.message,
      suggestedChartType: 'table'
    };
  }

  // Quick check for deterministic match to guarantee zero-latency accuracy on standard queries
  const deterministic = getDeterministicGuidewireQuery(prompt, schema, suite);
  if (deterministic) {
    return deterministic;
  }

  // Calculate optimal CPU threads: use total logical cores minus 2 for system responsiveness (min 4)
  const totalCores = (os.cpus() && os.cpus().length) || 4;
  const optimalThreads = Math.max(4, totalCores - 2);

  const isSqlcoder = (selectedModel || '').toLowerCase().includes('sqlcoder');

  // Specialized execution path for Defog SQLCoder models
  if (isSqlcoder) {
    const sqlcoderPrompt = buildDefogSqlcoderPrompt(schema, prompt, suite);
    const requestPayload = {
      model: selectedModel,
      prompt: sqlcoderPrompt,
      stream: false,
      keep_alive: '24h',
      options: {
        temperature: 0.1,
        num_predict: 300,
        num_thread: optimalThreads,
        stop: ['```', ';']
      }
    };

    try {
      const res = await callOllamaApi('/api/generate', 'POST', requestPayload);
      let rawSql = (typeof res.response === 'string' ? res.response : (res.response?.sql || '')).trim();
      let cleanSql = rawSql.replace(/^```(?:sql)?\s*/i, '').replace(/```$/g, '').trim();
      if (cleanSql && !cleanSql.endsWith(';')) cleanSql += ';';

      // Anti-Hallucination Pre-flight Catalog Verification
      if (cleanSql) {
        const verification = verifySqlAgainstCatalog(cleanSql, schema);
        if (!verification.isValid) {
          return {
            sql: null,
            explanation: verification.error,
            confidence: 'Inference (low confidence)',
            insufficientInfo: verification.error,
            suggestedChartType: 'table'
          };
        }
      }

      return {
        sql: cleanSql || null,
        explanation: `Generated by Defog SQLCoder (${selectedModel}) grounded in verified Guidewire schema.`,
        confidence: 'high',
        insufficientInfo: null,
        suggestedChartType: 'table'
      };
    } catch (err) {
      console.error(`[OLLAMA SQLCODER ERROR]`, err.message);
      const isTimeout = err.message.toLowerCase().includes('timed out');
      const msg = isTimeout
        ? `Defog SQLCoder (${selectedModel}) timed out after ${Math.round(OLLAMA_TIMEOUT_MS / 1000)}s.`
        : `Failed to generate SQL via Defog SQLCoder (${err.message}).`;
      const customErr = new Error(msg);
      customErr.canRetry = true;
      customErr.isOllamaError = true;
      throw customErr;
    }
  }

  // Standard execution path for JSON-capable instruct models (Qwen, Llama, Mistral)
  const systemPrompt = buildAntiHallucinationSystemPrompt(schema, prompt, suite);
  const requestPayload = {
    model: selectedModel,
    prompt: `${systemPrompt}\n\nUSER QUESTION: "${prompt}"\n\nGenerate the JSON response:`,
    format: 'json',
    stream: false,
    keep_alive: '24h', // Keep model pinned in 64GB RAM for 24 hours
    options: {
      temperature: 0.1, // Low temperature for deterministic, accurate SQL
      num_predict: 250,  // Limit token output to speed up decoding
      num_thread: optimalThreads // Maximize CPU multi-core performance
    }
  };

  try {
    const res = await callOllamaApi('/api/generate', 'POST', requestPayload);
    let parsed;
    try {
      parsed = typeof res.response === 'string' ? JSON.parse(res.response) : res.response;
    } catch (e) {
      // Extract JSON if wrapped in markdown
      const match = res.response.match(/\{[\s\S]*\}/);
      if (match) {
        parsed = JSON.parse(match[0]);
      } else {
        throw new Error('Failed to parse structured JSON from Ollama response.');
      }
    }

    // Step 4: Anti-Hallucination Pre-flight Catalog Verification
    if (parsed.sql) {
      const verification = verifySqlAgainstCatalog(parsed.sql, schema);
      if (!verification.isValid) {
        return {
          sql: null,
          explanation: verification.error,
          confidence: 'Inference (low confidence)',
          insufficientInfo: verification.error,
          suggestedChartType: 'table'
        };
      }
    }

    let insufficient = parsed.insufficientInfo || null;
    if (insufficient && insufficient.includes('[missing attribute]')) {
      insufficient = 'Insufficient information to determine: Requested attribute was not found in the verified Guidewire catalog.';
    }

    return {
      sql: parsed.sql || null,
      explanation: parsed.explanation || 'SQL generated from Guidewire schema.',
      confidence: parsed.confidence || 'high',
      insufficientInfo: insufficient,
      suggestedChartType: parsed.suggestedChartType || 'table'
    };
  } catch (err) {
    console.error(`[OLLAMA ERROR]`, err.message);

    const isTimeout = err.message.toLowerCase().includes('timed out');
    const msg = isTimeout
      ? `Local AI model (${selectedModel}) timed out after ${Math.round(OLLAMA_TIMEOUT_MS / 1000)}s. The local LLM is running on CPU/hardware and was busy. Please try again or switch to a faster model (e.g. qwen3:4b).`
      : `Failed to generate SQL via local Ollama (${err.message}). Please verify Ollama is running and try again.`;
    
    const customErr = new Error(msg);
    customErr.canRetry = true;
    customErr.isOllamaError = true;
    throw customErr;
  }
}

module.exports = {
  getAvailableModels,
  setModel,
  generateSql,
  getDeterministicGuidewireQuery
};
