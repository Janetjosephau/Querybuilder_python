# Guidewire AI Query Studio (PolicyCenter • BillingCenter • ClaimCenter)

An enterprise-grade, conversational query builder for PostgreSQL databases storing **Guidewire Insurance Suite** data. Features 100% offline, air-gapped local AI inference via **Ollama**, in-flight **Dynamic Data Masking (DDM)** to protect customer NPI/PII, and strict **Anti-Hallucination Guardrails**.

---

## 🚀 Quick Start

### 1. Prerequisites
* **Python** 3.10+ (tested on Python 3.13) & **Node.js** v18+ (for frontend)
* **Ollama** running locally on `http://127.0.0.1:11434` with model `pxlksr/defog_sqlcoder-7b-2:Q4_K_S` or `qwen2.5-coder:7b`

### 2. Launch the Application (Python FastAPI Backend)
Run the automated PowerShell launch script:
```powershell
.\start-studio-py.ps1
```
Or the Windows Batch file:
```cmd
start-studio-py.bat
```

Or start manually in two terminals:
```bash
# Terminal 1: Python FastAPI Backend (Port 5000)
cd backend
python -m pip install -r requirements.txt
python main.py

# Terminal 2: React Frontend Client (Port 3000)
cd client
npm install
npm run dev
```

Navigate to: `http://localhost:3000` (interactive API documentation available at `http://localhost:5000/docs`)

---

## 🛡️ Enterprise Security & Privacy Controls

### 1. 100% Air-Gapped / Zero Cloud Egress
* Runs solely on local **Ollama (`127.0.0.1:11434`)**.
* Zero prompts, database schemas, or customer records ever leave your workstation or enterprise network.

### 2. Zero-Data Prompt Isolation
* The LLM prompt receives **only structural metadata** (table definitions, column names, column data types, foreign keys).
* **Zero policyholder rows, claim records, or invoice values are ever sent to the AI.**

### 3. In-Flight Dynamic Data Masking (DDM)
All query results are automatically sanitized before delivery to the browser or export:
* **SSN / Tax ID**: `***-**-1234`
* **Bank / Credit Card Numbers**: `****-****-****-5678`
* **Email Addresses**: `j***@domain.com`
* **Phone Numbers**: `(***) ***-1234`
* **Date of Birth**: `****-**-**`

### 4. Strict Read-Only Guardrail
* AST parser rejects `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `TRUNCATE`, `GRANT`, `REVOKE`.
* Live PostgreSQL connections execute within `SET TRANSACTION READ ONLY;` with a 10-second hard statement timeout.

### 5. Anti-Hallucination 4-Step Verification
Enforces `Anti-HalluconationRule - Querybuilder.md`:
* **Step 1 (Fact Extraction)**: Queries are grounded solely in verified catalog facts.
* **Step 2 (Gap Analysis)**: Prompts requesting missing attributes (e.g. credit score) immediately return:  
  `"Insufficient information to determine."` without hallucinating SQL.
* **Step 3 (Grounded Generation)**: Assumptions are labeled `"Inference (low confidence)"`.
* **Step 4 (Pre-Flight Catalog Check)**: SQL AST cross-references all tables against the live catalog before execution.

---

## 📊 Guidewire Data Model (Residential & Commercial)

The included preloaded demo database contains 11 relational tables:

| Suite | Table | Purpose |
| :--- | :--- | :--- |
| **PolicyCenter** | `pc_policy` | Residential & Commercial policies, terms, and status |
| **PolicyCenter** | `pc_policyperiod` | Premium amounts, effective dates, underwriting entities |
| **PolicyCenter** | `pc_coverage` | Dwelling, Personal Property, Commercial Building, Business Interruption |
| **PolicyCenter** | `pc_policyholder` | Customer records *(NPI Protected)* |
| **BillingCenter** | `bc_account` | Billing accounts, payment plans (Annual, Quarterly, Monthly 10-Pay) |
| **BillingCenter** | `bc_invoice` | Invoices, amounts, due dates, past-due statuses |
| **BillingCenter** | `bc_payment` | Payments, ACH / Card / Lockbox settlements *(NPI Protected)* |
| **ClaimCenter** | `cc_claim` | Claims across Residential & Commercial, loss causes |
| **ClaimCenter** | `cc_claimant` | Claimants and relationships *(NPI Protected)* |
| **ClaimCenter** | `cc_exposure` | Bodily Injury, Property Damage, Structure Damage |
| **ClaimCenter** | `cc_financials` | Incurred loss, open reserves, paid loss, recoveries |

---

## 🧪 Automated Testing
Run the Python test suite verifying safety, anti-hallucination rules, and dynamic data masking:
```bash
python backend/tests/test_safety.py
```
*(9/9 deterministic tests covering positive, negative, boundary, edge, and anti-hallucination cases in < 5ms).*
