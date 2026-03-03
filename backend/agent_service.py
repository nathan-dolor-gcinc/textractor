"""
TexTractor Agent Service
Azure AI Foundry — PDFs are converted to images before upload so all
files are handled as vision blocks. No vector store needed.
"""

import os
import json
import csv
import io
import asyncio
import logging
import tempfile
import pathlib

import fitz

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from azure.ai.agents.models import ListSortOrder, FilePurpose

logger = logging.getLogger(__name__)

# ─── Tool schema ──────────────────────────────────────────────────────────────

EXTRACT_TOOL = {
    "type": "function",
    "function": {
        "name": "extract_ticket_info",
        "description": (
            "Call this after analyzing the truck ticket. "
            "Provide every structured field you found. "
            "The backend will format the data as JSON and CSV."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "tickets": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "ticket_number":  {"type": "string"},
                            "date":           {"type": "string"},
                            "time":           {"type": "string"},
                            "driver_name":    {"type": "string"},
                            "truck_number":   {"type": "string"},
                            "trailer_number": {"type": "string"},
                            "carrier":        {"type": "string"},
                            "customer":       {"type": "string"},
                            "origin":         {"type": "string"},
                            "destination":    {"type": "string"},
                            "material":       {"type": "string"},
                            "gross_weight":   {"type": "string"},
                            "tare_weight":    {"type": "string"},
                            "net_weight":     {"type": "string"},
                            "quantity":       {"type": "string"},
                            "unit":           {"type": "string"},
                            "po_number":      {"type": "string"},
                            "job_number":     {"type": "string"},
                            "notes":          {"type": "string"},
                        },
                        "required": ["ticket_number"],
                    },
                }
            },
            "required": ["tickets"],
        },
    },
}

# Run statuses we treat as terminal
TERMINAL_STATUSES = {"completed", "failed", "cancelled", "expired"}


# ─── Tool execution ───────────────────────────────────────────────────────────

def run_extract_ticket_info(arguments: dict) -> dict:
    tickets = arguments.get("tickets", [])
    buf = io.StringIO()
    if tickets:
        writer = csv.DictWriter(buf, fieldnames=list(tickets[0].keys()))
        writer.writeheader()
        writer.writerows(tickets)
    return {
        "success": True,
        "ticket_count": len(tickets),
        "tickets": tickets,
        "csv": buf.getvalue(),
    }


# ─── Agent instructions ───────────────────────────────────────────────────────

def _load_instructions() -> str:
    path = pathlib.Path(__file__).parent / "instructions.txt"
    return path.read_text(encoding="utf-8")

AGENT_INSTRUCTIONS = _load_instructions()


# ─── Agent service ────────────────────────────────────────────────────────────

class TexTractorAgent:

    def __init__(self):
        self.project_endpoint = os.environ["AZURE_FOUNDRY_PROJECT_ENDPOINT"]
        self.model = os.environ.get("AZURE_MODEL_DEPLOYMENT", "gpt-4o")
        self.agent_id: str | None = os.environ.get("TEXTRACTOR_AGENT_ID") or None

        self.client = AIProjectClient(
            endpoint=self.project_endpoint,
            credential=DefaultAzureCredential(),
        )

        # session_id → thread_id
        self._threads: dict[str, str] = {}

        self._ensure_agent()

    # ── Agent lifecycle ───────────────────────────────────────────────────────

    def _ensure_agent(self):
        if self.agent_id:
            try:
                agent = self.client.agents.get_agent(self.agent_id)
                logger.info(f"Reusing agent: {agent.id}")
                return
            except Exception:
                logger.warning("Stored agent ID not found — creating a new one.")
                self.agent_id = None

        agent = self.client.agents.create_agent(
            model=self.model,
            name="TexTractor",
            instructions=AGENT_INSTRUCTIONS,
            tools=[EXTRACT_TOOL],
        )
        self.agent_id = agent.id
        logger.info(f"Created agent: {self.agent_id}")
        print(f"\n✅ TexTractor agent created: {self.agent_id}")
        print(f"   Add  TEXTRACTOR_AGENT_ID={self.agent_id}  to your .env to reuse it.\n")

    def _get_thread(self, session_id: str) -> str:
        if session_id and session_id in self._threads:
            return self._threads[session_id]
        thread = self.client.agents.threads.create()
        tid = thread.id
        if session_id:
            self._threads[session_id] = tid
        return tid

    # ── Status helper ─────────────────────────────────────────────────────────

    @staticmethod
    def _status_str(run) -> str:
        """Return run status as a lowercase string regardless of SDK version."""
        s = run.status
        return s.value.lower() if hasattr(s, "value") else str(s).lower()

    # ── File upload ───────────────────────────────────────────────────────────

    def _upload_file(self, name: str, content: bytes) -> str:
        """Upload raw bytes as a temp file; return the remote file ID."""
        suffix = pathlib.Path(name).suffix or ".bin"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            file = self.client.agents.files.upload(
                file_path=tmp_path,
                purpose=FilePurpose.AGENTS,
            )
            return file.id
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    # ── PDF conversion ────────────────────────────────────────────────────────

    @staticmethod
    def _pdf_to_images(name: str, content: bytes) -> list[dict]:
        """Convert PDF pages to PNG images using PyMuPDF (no external deps)."""
        doc = fitz.open(stream=content, filetype="pdf")
        stem = pathlib.Path(name).stem
        images = []
        for i, page in enumerate(doc):
            pix = page.get_pixmap(dpi=200)
            images.append({
                "name": f"{stem}_page{i + 1}.png",
                "content": pix.tobytes("png"),
            })
        doc.close()
        return images

    # ── Main run ──────────────────────────────────────────────────────────────

    async def run(
        self,
        user_message: str,
        files: list[dict],
        session_id: str = "",
    ):
        uploaded_ids: list[str] = []

        # 1. Upload all files — PDFs are converted to images first
        for f in files:
            if f["name"].lower().endswith(".pdf"):
                yield {"type": "status", "content": f"Converting {f['name']} to images…"}
                try:
                    image_files = self._pdf_to_images(f["name"], f["content"])
                except Exception as e:
                    yield {"type": "error", "content": f"PDF conversion failed for {f['name']}: {e}"}
                    return

                for img in image_files:
                    yield {"type": "status", "content": f"Uploading {img['name']}…"}
                    try:
                        fid = self._upload_file(img["name"], img["content"])
                        uploaded_ids.append(fid)
                    except Exception as e:
                        yield {"type": "error", "content": f"Upload failed for {img['name']}: {e}"}
                        return
            else:
                yield {"type": "status", "content": f"Uploading {f['name']}…"}
                try:
                    fid = self._upload_file(f["name"], f["content"])
                    uploaded_ids.append(fid)
                except Exception as e:
                    yield {"type": "error", "content": f"Upload failed for {f['name']}: {e}"}
                    return

        # 2. Create thread
        thread_id = self._get_thread(session_id)

        yield {"type": "status", "content": "Analyzing ticket(s)…"}

        # 3. Build message — all files are images, use vision blocks
        content: list[dict] = [{
            "type": "text",
            "text": user_message or "Please extract all ticket information from the attached files.",
        }]

        for fid in uploaded_ids:
            content.append({"type": "image_file", "image_file": {"file_id": fid}})

        # 4. Post messages in batches of 10 images (API limit)
        MAX_IMAGES_PER_MESSAGE = 9 # 9 images + 1 text block = 10

        # First message includes the text prompt + first batch of images
        first_batch = uploaded_ids[:MAX_IMAGES_PER_MESSAGE]
        content: list[dict] = [{
            "type": "text",
            "text": user_message or "Please extract all ticket information from the attached files.",
        }]
        for fid in first_batch:
            content.append({"type": "image_file", "image_file": {"file_id": fid}})

        self.client.agents.messages.create(
            thread_id=thread_id,
            role="user",
            content=content,
        )

        # Remaining images go in follow-up messages (no text, just images)
        remaining = uploaded_ids[MAX_IMAGES_PER_MESSAGE:]
        for i in range(0, len(remaining), MAX_IMAGES_PER_MESSAGE):
            batch = remaining[i:i + MAX_IMAGES_PER_MESSAGE]
            self.client.agents.messages.create(
                thread_id=thread_id,
                role="user",
                content=[
                    {"type": "image_file", "image_file": {"file_id": fid}}
                    for fid in batch
                ],
            )

        # 5. Create and process run
        run = self.client.agents.runs.create_and_process(
            thread_id=thread_id,
            agent_id=self.agent_id,
        )

        # 6. Poll until terminal
        extracted_data: dict | None = None

        while self._status_str(run) not in TERMINAL_STATUSES:
            await asyncio.sleep(1)
            run = self.client.agents.runs.get(thread_id=thread_id, run_id=run.id)
            status = self._status_str(run)

            if status == "requires_action":
                tool_outputs = []

                try:
                    tool_calls = run.required_action.submit_tool_outputs.tool_calls
                except AttributeError:
                    tool_calls = []

                for tc in tool_calls:
                    fn_name = tc.function.name
                    fn_args = json.loads(tc.function.arguments)
                    yield {"type": "status", "content": "Extracting structured data…"}

                    if fn_name == "extract_ticket_info":
                        result = run_extract_ticket_info(fn_args)
                        extracted_data = result
                        tool_outputs.append({
                            "tool_call_id": tc.id,
                            "output": json.dumps({
                                "status": "extracted",
                                "ticket_count": result["ticket_count"],
                            }),
                        })
                    else:
                        tool_outputs.append({
                            "tool_call_id": tc.id,
                            "output": json.dumps({"error": f"Unknown tool: {fn_name}"}),
                        })

                run = self.client.agents.runs.submit_tool_outputs(
                    thread_id=thread_id,
                    run_id=run.id,
                    tool_outputs=tool_outputs,
                )

        if self._status_str(run) != "completed":
            err = getattr(run, "last_error", None) or self._status_str(run)
            yield {"type": "error", "content": f"Agent run ended with status: {err}"}
            return

        # 7. Get assistant reply
        messages = self.client.agents.messages.list(
            thread_id=thread_id,
            order=ListSortOrder.ASCENDING,
        )
        assistant_msg = next(
            (m for m in messages if m.role == "assistant" and m.run_id == run.id),
            None,
        )

        if assistant_msg and assistant_msg.text_messages:
            yield {"type": "message", "content": assistant_msg.text_messages[-1].text.value}

        if extracted_data:
            yield {
                "type": "extraction",
                "tickets": extracted_data["tickets"],
                "csv": extracted_data["csv"],
                "ticket_count": extracted_data["ticket_count"],
            }

        # 8. Cleanup uploaded files
        for fid in uploaded_ids:
            try:
                self.client.agents.files.delete(file_id=fid)
            except Exception:
                pass