"""
TexTractor Agent Service — VS variant
PDFs and images are converted to base64 PNGs and passed inline.
No file uploads, no vector store.
"""
"""
import os
import json
import csv
import io
import base64
import asyncio
import logging
import pathlib

import fitz  # pymupdf

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from azure.ai.agents.models import ListSortOrder

logger = logging.getLogger(__name__)

TERMINAL_STATUSES = {"completed", "failed", "cancelled", "expired"}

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


# ─── Helpers ──────────────────────────────────────────────────────────────────

def file_to_base64_images(name: str, content: bytes) -> list[str]:
    
    Convert any supported file to a list of base64 PNG strings.
    PDFs: each page becomes one PNG.
    Images: returned as-is in base64.
    
    if name.lower().endswith(".pdf"):
        doc = fitz.open(stream=content, filetype="pdf")
        pages = []
        for page in doc:
            pix = page.get_pixmap(dpi=200)
            pages.append(base64.b64encode(pix.tobytes("png")).decode())
        doc.close()
        return pages
    else:
        # Already an image — just base64 encode it
        return [base64.b64encode(content).decode()]


def make_image_url_block(b64: str) -> dict:
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/png;base64,{b64}"
        }
    }


# ─── Agent service ────────────────────────────────────────────────────────────

class TexTractorAgentVS:

    def __init__(self):
        self.project_endpoint = os.environ["AZURE_FOUNDRY_PROJECT_ENDPOINT"]
        self.model = os.environ.get("AZURE_MODEL_DEPLOYMENT", "gpt-4o")

        self.client = AIProjectClient(
            endpoint=self.project_endpoint,
            credential=DefaultAzureCredential(),
        )

    @staticmethod
    def _status_str(run) -> str:
        s = run.status
        return s.value.lower() if hasattr(s, "value") else str(s).lower()

    # ── Main run ──────────────────────────────────────────────────────────────

    async def run(
        self,
        user_message: str,
        files: list[dict],
        session_id: str = "",
    ):
        # 1. Convert all files to base64 PNG pages — no uploads at all
        all_image_b64: list[str] = []

        for f in files:
            yield {"type": "status", "content": f"Converting {f['name']}…"}
            try:
                pages = file_to_base64_images(f["name"], f["content"])
                all_image_b64.extend(pages)
                logger.info(f"Converted {f['name']} → {len(pages)} page(s)")
            except Exception as e:
                yield {"type": "error", "content": f"Conversion failed for {f['name']}: {e}"}
                return

        yield {"type": "status", "content": "Analyzing ticket(s)…"}

        # 2. Create agent
        agent = self.client.agents.create_agent(
            model=self.model,
            name="TexTractor-VS",
            instructions=AGENT_INSTRUCTIONS,
            tools=[EXTRACT_TOOL],
        )

        # 3. Create thread
        thread = self.client.agents.threads.create()

        # 4. Build messages — base64 image_url blocks, 9 per message
        MAX_PER_MESSAGE = 9  # 9 images + 1 text block = 10 total (API limit)

        first_batch = all_image_b64[:MAX_PER_MESSAGE]
        content: list[dict] = [{
            "type": "text",
            "text": user_message or "Please extract all ticket information from the attached files.",
        }]
        for b64 in first_batch:
            content.append(make_image_url_block(b64))

        self.client.agents.messages.create(
            thread_id=thread.id,
            role="user",
            content=content,
            
        )

        # Remaining pages in follow-up messages
        remaining = all_image_b64[MAX_PER_MESSAGE:]
        for i in range(0, len(remaining), 10):
            batch = remaining[i:i + 10]
            self.client.agents.messages.create(
                thread_id=thread.id,
                role="user",
                content=[make_image_url_block(b64) for b64 in batch],
            )

        # 5. Create and process run
        run = self.client.agents.runs.create_and_process(
            thread_id=thread.id,
            agent_id=agent.id,
        )

        # 6. Poll until terminal
        extracted_data: dict | None = None

        while self._status_str(run) not in TERMINAL_STATUSES:
            await asyncio.sleep(1)
            run = self.client.agents.runs.get(thread_id=thread.id, run_id=run.id)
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
                    thread_id=thread.id,
                    run_id=run.id,
                    tool_outputs=tool_outputs,
                )

        if self._status_str(run) != "completed":
            err = getattr(run, "last_error", None) or self._status_str(run)
            yield {"type": "error", "content": f"Agent run ended with status: {err}"}
            self.client.agents.delete_agent(agent.id)
            return

        # 7. Get assistant reply
        messages = self.client.agents.messages.list(
            thread_id=thread.id,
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

        # 8. Cleanup — just the agent, no files to delete
        self.client.agents.delete_agent(agent.id)
"""
"""
TexTractor Agent Service — VS variant
PDFs and images are converted to base64 PNGs and passed inline.
No file uploads, no vector store.
"""

import os
import json
import csv
import io
import base64
import asyncio
import logging
import pathlib

import fitz  # pymupdf

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from azure.ai.agents.models import ListSortOrder

logger = logging.getLogger(__name__)

TERMINAL_STATUSES = {"completed", "failed", "cancelled", "expired"}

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


# ─── Helpers ──────────────────────────────────────────────────────────────────

def file_to_base64_images(name: str, content: bytes) -> list[str]:
    """
    Convert any supported file to a list of base64 PNG strings.
    PDFs: each page becomes one PNG.
    Images: returned as-is in base64.
    """
    if name.lower().endswith(".pdf"):
        doc = fitz.open(stream=content, filetype="pdf")
        pages = []
        for page in doc:
            pix = page.get_pixmap(dpi=150)  # lowered from 200 — faster, still readable
            pages.append(base64.b64encode(pix.tobytes("png")).decode())
        doc.close()
        return pages
    else:
        return [base64.b64encode(content).decode()]


def make_image_url_block(b64: str) -> dict:
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/png;base64,{b64}"
        }
    }


# ─── Agent service ────────────────────────────────────────────────────────────

class TexTractorAgentVS:

    def __init__(self):
        self.project_endpoint = os.environ["AZURE_FOUNDRY_PROJECT_ENDPOINT"]
        self.model = os.environ.get("AZURE_MODEL_DEPLOYMENT", "gpt-4o")

        self.client = AIProjectClient(
            endpoint=self.project_endpoint,
            credential=DefaultAzureCredential(),
        )

    @staticmethod
    def _status_str(run) -> str:
        s = run.status
        return s.value.lower() if hasattr(s, "value") else str(s).lower()

    # ── Main run ──────────────────────────────────────────────────────────────

    async def run(
        self,
        user_message: str,
        files: list[dict],
        session_id: str = "",
    ):
        loop = asyncio.get_event_loop()

        # 1. Convert all files to base64 PNG pages in a thread pool
        #    so the event loop isn't blocked during CPU-heavy conversion
        all_image_b64: list[str] = []

        for f in files:
            yield {"type": "status", "content": f"Converting {f['name']}…"}
            try:
                pages = await loop.run_in_executor(
                    None, file_to_base64_images, f["name"], f["content"]
                )
                all_image_b64.extend(pages)
                logger.info(f"Converted {f['name']} → {len(pages)} page(s)")
            except Exception as e:
                yield {"type": "error", "content": f"Conversion failed for {f['name']}: {e}"}
                return

        yield {"type": "status", "content": "Analyzing ticket(s)…"}

        # 2. Create agent
        agent = self.client.agents.create_agent(
            model=self.model,
            name="TexTractor-VS",
            instructions=AGENT_INSTRUCTIONS,
            tools=[EXTRACT_TOOL],
        )

        # 3. Create thread
        thread = self.client.agents.threads.create()

        # 4. Build messages — base64 image_url blocks, 9 per message
        MAX_PER_MESSAGE = 9  # 9 images + 1 text block = 10 total (API limit)

        first_batch = all_image_b64[:MAX_PER_MESSAGE]
        content: list[dict] = [{
            "type": "text",
            "text": user_message or "Please extract all ticket information from the attached files.",
        }]
        for b64 in first_batch:
            content.append(make_image_url_block(b64))

        self.client.agents.messages.create(
            thread_id=thread.id,
            role="user",
            content=content,
        )

        # Remaining pages in follow-up messages
        remaining = all_image_b64[MAX_PER_MESSAGE:]
        for i in range(0, len(remaining), 10):
            batch = remaining[i:i + 10]
            self.client.agents.messages.create(
                thread_id=thread.id,
                role="user",
                content=[make_image_url_block(b64) for b64 in batch],
            )

        # 5. Create run — non-blocking, let the poll loop do the work
        run = self.client.agents.runs.create(
            thread_id=thread.id,
            agent_id=agent.id,
        )

        # 6. Poll until terminal
        extracted_data: dict | None = None

        while self._status_str(run) not in TERMINAL_STATUSES:
            await asyncio.sleep(0.5)  # tighter poll interval
            run = self.client.agents.runs.get(thread_id=thread.id, run_id=run.id)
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
                    thread_id=thread.id,
                    run_id=run.id,
                    tool_outputs=tool_outputs,
                )

        if self._status_str(run) != "completed":
            err = getattr(run, "last_error", None) or self._status_str(run)
            yield {"type": "error", "content": f"Agent run ended with status: {err}"}
            self.client.agents.delete_agent(agent.id)
            return

        # 7. Get assistant reply
        messages = self.client.agents.messages.list(
            thread_id=thread.id,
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

        # 8. Get tokens
        if self._status_str(run) != "completed":
            err = getattr(run, "last_error", None) or self._status_str(run)
            yield {"type": "error", "content": f"Agent run ended with status: {err}"}
            self.client.agents.delete_agent(agent.id)
            return

        # ── Token usage ───────────────────────────────────────────────────────
        usage = getattr(run, "usage", None)
        if usage:
            prompt_tokens     = getattr(usage, "prompt_tokens", "?")
            completion_tokens = getattr(usage, "completion_tokens", "?")
            total_tokens      = getattr(usage, "total_tokens", "?")
            logger.info(
                f"[tokens] prompt={prompt_tokens} "
                f"completion={completion_tokens} "
                f"total={total_tokens}"
            )
            print(
                f"\n📊 Token usage — "
                f"prompt: {prompt_tokens} | "
                f"completion: {completion_tokens} | "
                f"total: {total_tokens}\n"
            )
        else:
            logger.warning("[tokens] No usage data on run object")
        # 9. Cleanup
        self.client.agents.delete_agent(agent.id)