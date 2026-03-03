"""
TexTractor — Truck Ticket Extraction API
Azure AI Foundry Agent backend
"""

import os
import json
import csv
import io
import asyncio
import logging
from typing import AsyncGenerator

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from dotenv import load_dotenv

from agent_service import TexTractorAgent
from agent_service_vs import TexTractorAgentVS
from agent_service_vs2 import TexTractorAgentVS2

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="TexTractor API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize agent (singleton)
_agent: TexTractorAgent | None = None
_agent_vs: TexTractorAgent | None = None
_agent_vs2: TexTractorAgent | None = None


def get_agent() -> TexTractorAgent:
    global _agent
    if _agent is None:
        _agent = TexTractorAgent()
    return _agent

def get_agent_vs() -> TexTractorAgentVS:
    global _agent_vs
    if _agent_vs is None:
        _agent_vs = TexTractorAgentVS()
    return _agent_vs

def get_agent_vs2() -> TexTractorAgentVS2:
    global _agent_vs2
    if _agent_vs is None:
        _agent_vs2 = TexTractorAgentVS2()
    return _agent_vs2


@app.get("/health")
async def health():
    return {"status": "ok", "service": "TexTractor"}


@app.post("/api/chat")
async def chat(
    message: str = Form(default="Please extract the ticket information."),
    files: list[UploadFile] = File(default=[]),
    session_id: str = Form(default=""),
):

    """
    Main chat endpoint. Accepts a message and optional file attachments.
    Streams SSE events back to the client.
    """
    
    # ✅ Read ALL file bytes EAGERLY, before the streaming generator starts
    file_data = []
    for f in files:
        content = await f.read()
        file_data.append({
            "name": f.filename,
            "content": content,
            "content_type": f.content_type or "application/octet-stream",
        })

    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            agent = get_agent()
            # file_data is captured by closure — already read, safe to use
            async for event in agent.run(
                user_message=message,
                files=file_data,
                session_id=session_id,
            ):
                yield f"data: {json.dumps(event)}\n\n"

        except Exception as e:
            logger.exception("Error in chat stream")
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

@app.post("/api/chat/vs")
async def chat(
    message: str = Form(default="Please extract the ticket information."),
    files: list[UploadFile] = File(default=[]),
    session_id: str = Form(default=""),
):

    """
    Main chat endpoint. Accepts a message and optional file attachments.
    Streams SSE events back to the client.
    """
    
    # ✅ Read ALL file bytes EAGERLY, before the streaming generator starts
    file_data = []
    for f in files:
        content = await f.read()
        file_data.append({
            "name": f.filename,
            "content": content,
            "content_type": f.content_type or "application/octet-stream",
        })

    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            agent = get_agent_vs()
            # file_data is captured by closure — already read, safe to use
            async for event in agent.run(
                user_message=message,
                files=file_data,
                session_id=session_id,
            ):
                yield f"data: {json.dumps(event)}\n\n"

        except Exception as e:
            logger.exception("Error in chat stream")
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

@app.post("/api/chat/vs2")
async def chat(
    message: str = Form(default="Please extract the ticket information."),
    files: list[UploadFile] = File(default=[]),
    session_id: str = Form(default=""),
):

    """
    Main chat endpoint. Accepts a message and optional file attachments.
    Streams SSE events back to the client.
    """
    
    # ✅ Read ALL file bytes EAGERLY, before the streaming generator starts
    file_data = []
    for f in files:
        content = await f.read()
        file_data.append({
            "name": f.filename,
            "content": content,
            "content_type": f.content_type or "application/octet-stream",
        })

    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            agent = get_agent_vs()
            # file_data is captured by closure — already read, safe to use
            async for event in agent.run(
                user_message=message,
                files=file_data,
                session_id=session_id,
            ):
                yield f"data: {json.dumps(event)}\n\n"

        except Exception as e:
            logger.exception("Error in chat stream")
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

@app.post("/api/export/csv")
async def export_csv(payload: dict):
    """Convert extracted tickets JSON to CSV download."""
    tickets = payload.get("tickets", [])
    if not tickets:
        raise HTTPException(status_code=400, detail="No ticket data provided")

    output = io.StringIO()
    if tickets:
        writer = csv.DictWriter(output, fieldnames=tickets[0].keys())
        writer.writeheader()
        writer.writerows(tickets)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=tickets.csv"},
    )


# Serve frontend static files
frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "dist")
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="localhost", port=8000, reload=True)