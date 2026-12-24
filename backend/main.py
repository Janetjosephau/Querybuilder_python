"""
FastAPI Backend Entry Point
Guidewire Insurance AI Query Studio
"""

import os
import importlib
import uvicorn
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import db
import ollama_service
import audit
import learning_agent as learning_agent_mod
from learning_agent import agent as learning_agent

_OLLAMA_SERVICE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ollama_service.py")
_OLLAMA_SERVICE_MTIME = os.path.getmtime(_OLLAMA_SERVICE_PATH) if os.path.exists(_OLLAMA_SERVICE_PATH) else 0
_LEARNING_AGENT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "learning_agent.py")
_LEARNING_AGENT_MTIME = os.path.getmtime(_LEARNING_AGENT_PATH) if os.path.exists(_LEARNING_AGENT_PATH) else 0
_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "db.py")
_DB_MTIME = os.path.getmtime(_DB_PATH) if os.path.exists(_DB_PATH) else 0


def _ensure_fresh_ollama_service():
    """Safely hot-reload ollama_service.py, learning_agent.py, and db.py in-process if modified on disk."""
    global _OLLAMA_SERVICE_MTIME, _LEARNING_AGENT_MTIME, _DB_MTIME, learning_agent
    try:
        if os.path.exists(_DB_PATH):
            db_mtime = os.path.getmtime(_DB_PATH)
            if db_mtime != _DB_MTIME:
                importlib.reload(db)
                _DB_MTIME = db_mtime
        la_reloaded = False
        if os.path.exists(_LEARNING_AGENT_PATH):
            la_mtime = os.path.getmtime(_LEARNING_AGENT_PATH)
            if la_mtime != _LEARNING_AGENT_MTIME:
                importlib.reload(learning_agent_mod)
                learning_agent = learning_agent_mod.agent
                _LEARNING_AGENT_MTIME = la_mtime
                la_reloaded = True
        if os.path.exists(_OLLAMA_SERVICE_PATH):
            mtime = os.path.getmtime(_OLLAMA_SERVICE_PATH)
            if mtime != _OLLAMA_SERVICE_MTIME or la_reloaded:
                importlib.reload(ollama_service)
                _OLLAMA_SERVICE_MTIME = mtime
    except Exception:
        pass

app = FastAPI(
    title="Guidewire AI Query Studio Backend",
    description="Offline Air-Gapped Conversational Text-to-SQL for Guidewire Insurance Suite",
    version="2.0.0"
)

# Enable CORS for Vite frontend (port 3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request Pydantic Schemas
class ChatRequest(BaseModel):
    prompt: str
    sessionId: Optional[str] = None
    suite: Optional[str] = None


class ExecuteRequest(BaseModel):
    sql: str
    sessionId: Optional[str] = None


class ConnectRequest(BaseModel):
    mode: str
    config: Optional[Dict[str, Any]] = None


class SelectModelRequest(BaseModel):
    model: str


# 1. Health check & System status
@app.get("/api/health")
async def health_check():
    models_info = await ollama_service.get_available_models()
    return {
        "status": "ONLINE",
        "dbMode": db.get_mode(),
        "activeModel": models_info.get("current"),
        "ollamaStatus": "CONNECTED" if models_info.get("success") else "DISCONNECTED",
        "learningAgent": learning_agent.get_stats(),
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.get("/api/learning/stats")
async def get_learning_stats():
    return {"success": True, "stats": learning_agent.get_stats()}


# 2. Schema Introspection
@app.get("/api/schema")
async def get_schema():
    try:
        schema = db.get_schema()
        return {"success": True, "schema": schema}
    except Exception as e:
        raise HTTPException(status_code=500, detail={"success": False, "error": str(e)})


# 3. Conversational Text-to-SQL Chat endpoint
@app.post("/api/chat")
async def chat_text_to_sql(req: ChatRequest):
    if not req.prompt or not req.prompt.strip():
        return JSONResponse(status_code=400, content={"success": False, "error": "A valid text prompt is required."})

    try:
        _ensure_fresh_ollama_service()
        schema = db.get_schema()

        # Step 0: Deterministic Compositional Guidewire Query Builder first, then Autonomous Semantic Memory Recall
        det_match = ollama_service.get_deterministic_guidewire_query(req.prompt, schema, req.suite)
        if det_match:
            ai_result = det_match
        else:
            learned_match = learning_agent.find_learned_match(req.prompt, schema, req.suite)
            if learned_match:
                ai_result = learned_match
            else:
                ai_result = await ollama_service.generate_sql(req.prompt, schema, req.suite)

        # Insufficient info or unsupported concept: return early without execution
        if ai_result.get("insufficientInfo") or not ai_result.get("sql"):
            audit.log_audit_record({
                "sessionId": req.sessionId,
                "prompt": req.prompt,
                "sql": None,
                "mode": db.get_mode(),
                "status": "INSUFFICIENT_INFO",
                "error": ai_result.get("insufficientInfo")
            })

            return {
                "success": True,
                "prompt": req.prompt,
                "sql": None,
                "explanation": ai_result.get("explanation"),
                "confidence": ai_result.get("confidence", "low"),
                "insufficientInfo": ai_result.get("insufficientInfo"),
                "rows": [],
                "rowCount": 0,
                "maskedCount": 0,
                "maskedFields": [],
                "suggestedChartType": "table"
            }

        # Execute query with Read-Only Safety, Dynamic Data Masking, and Self-Healing Loop
        auto_healed = False
        try:
            query_result = db.execute_query(ai_result["sql"])
        except Exception as exec_err:
            # Agentic Self-Healing Reflexion Loop
            healed_sql = learning_agent.self_heal_sql(ai_result["sql"], str(exec_err), schema, req.prompt)
            if healed_sql and healed_sql != ai_result["sql"]:
                query_result = db.execute_query(healed_sql)
                ai_result["sql"] = healed_sql
                short_err = str(exec_err).splitlines()[0] if str(exec_err) else "schema mismatch"
                ai_result["explanation"] = (ai_result.get("explanation") or "") + f" [Autonomously Repaired: {short_err}]"
                auto_healed = True
            else:
                raise exec_err

        # Autonomous Auto-Learning (Zero-Click Ingestion into Semantic Memory)
        learning_agent.auto_learn_query(
            prompt=req.prompt,
            sql=query_result["executedSql"],
            explanation=ai_result.get("explanation", ""),
            suite=req.suite,
            auto_healed=auto_healed
        )

        # Audit log
        audit.log_audit_record({
            "sessionId": req.sessionId,
            "prompt": req.prompt,
            "sql": query_result["executedSql"],
            "mode": query_result["mode"],
            "maskedCount": query_result["maskedCount"],
            "maskedFields": query_result["maskedFields"],
            "rowCount": query_result["rowCount"],
            "executionTimeMs": query_result["executionTimeMs"],
            "status": "SUCCESS",
            "autoHealed": auto_healed
        })

        return {
            "success": True,
            "prompt": req.prompt,
            "sql": query_result["executedSql"],
            "explanation": ai_result.get("explanation"),
            "confidence": ai_result.get("confidence", "high"),
            "rows": query_result["rows"],
            "rowCount": query_result["rowCount"],
            "executionTimeMs": query_result["executionTimeMs"],
            "maskedCount": query_result["maskedCount"],
            "maskedFields": query_result["maskedFields"],
            "suggestedChartType": ai_result.get("suggestedChartType", "table"),
            "mode": query_result["mode"],
            "autoHealed": auto_healed
        }

    except Exception as e:
        audit.log_audit_record({
            "sessionId": req.sessionId,
            "prompt": req.prompt,
            "sql": None,
            "mode": db.get_mode(),
            "status": "ERROR",
            "error": str(e)
        })

        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": str(e),
                "canRetry": True
            }
        )


# 4. Raw SQL Execution (Studio mode)
@app.post("/api/execute")
async def execute_raw_sql(req: ExecuteRequest):
    if not req.sql or not req.sql.strip():
        return JSONResponse(status_code=400, content={"success": False, "error": "SQL query is required."})

    try:
        _ensure_fresh_ollama_service()
        result = db.execute_query(req.sql)

        audit.log_audit_record({
            "sessionId": req.sessionId,
            "prompt": "[MANUAL_SQL_EXECUTION]",
            "sql": result["executedSql"],
            "mode": result["mode"],
            "maskedCount": result["maskedCount"],
            "maskedFields": result["maskedFields"],
            "rowCount": result["rowCount"],
            "executionTimeMs": result["executionTimeMs"],
            "status": "SUCCESS"
        })

        return {"success": True, **result}

    except Exception as e:
        audit.log_audit_record({
            "sessionId": req.sessionId,
            "prompt": "[MANUAL_SQL_EXECUTION]",
            "sql": req.sql,
            "mode": db.get_mode(),
            "status": "ERROR",
            "error": str(e)
        })

        return JSONResponse(status_code=400, content={"success": False, "error": str(e)})


# 5. Connect to PostgreSQL or switch to Demo/Imported DB
@app.post("/api/connect")
async def connect_database(req: ConnectRequest):
    if req.mode == "demo":
        res = db.switch_to_demo()
        return {"success": True, "mode": "demo", "message": "Switched to Guidewire Demo Database."}

    if req.mode in ("imported", "twia_bc"):
        res = db.switch_to_imported()
        return {
            "success": True,
            "mode": "imported",
            "message": f"Switched to TWIA BillingCenter QA02 Imported Schema ({res.get('tablesCount', 0)} tables)."
        }

    try:
        res = db.connect_postgres(req.config or {})
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail={"success": False, "error": f"Failed to connect to PostgreSQL: {e}"})


# 6. Models endpoint
@app.get("/api/models")
async def get_models():
    return await ollama_service.get_available_models()


@app.post("/api/models/select")
async def select_model(req: SelectModelRequest):
    if not req.model:
        raise HTTPException(status_code=400, detail={"success": False, "error": "Model name is required."})
    return ollama_service.set_model(req.model)


# 7. Audit logs endpoint (for Security Officer review)
@app.get("/api/audit")
async def get_audit_logs():
    logs = audit.get_recent_audit_logs(50)
    return {"success": True, "logs": logs}


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    print("====================================================")
    print(f"[SERVER] Guidewire AI Query Studio (Python FastAPI) on port {port}")
    print("[SECURITY] NPI / PII Dynamic Data Masking: ACTIVE")
    print("[AI] Local Ollama Endpoint: http://127.0.0.1:11434")
    print("[DATA] Ready for queries on Residential & Commercial lines")
    print("====================================================")
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
