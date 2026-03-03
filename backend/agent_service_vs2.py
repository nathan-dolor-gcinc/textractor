"""
TexTractor Agent Service — VS2 variant
- One persistent consolidator agent per session for chat + cross-ticket context
- Parallel chunk agents for fast image processing
- Consolidator reconciles all chunk results and answers user questions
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
CHUNK_SIZE = 5  # pages per chunk agent — tune this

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
    Convert any supported file to a list of base64 JPEG strings.
    PDFs: each page becomes one JPEG.
    Images: returned as-is in base64.
    """
    if name.lower().endswith(".pdf"):
        doc = fitz.open(stream=content, filetype="pdf")
        pages = []
        for page in doc:
            pix = page.get_pixmap(dpi=150)
            pages.append(base64.b64encode(pix.tobytes("jpeg", jpg_quality=85)).decode())
        doc.close()
        return pages
    else:
        return [base64.b64encode(content).decode()]


def make_image_url_block(b64: str) -> dict:
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/jpeg;base64,{b64}"
        }
    }


def build_csv(tickets: list[dict]) -> str:
    if not tickets:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(tickets[0].keys()))
    writer.writeheader()
    writer.writerows(tickets)
    return buf.getvalue()


# ─── Agent service ────────────────────────────────────────────────────────────

class TexTractorAgentVS2:

    def __init__(self):
        self.project_endpoint = os.environ["AZURE_FOUNDRY_PROJECT_ENDPOINT"]
        self.model = os.environ.get("AZURE_MODEL_DEPLOYMENT", "gpt-4o")

        self.client = AIProjectClient(
            endpoint=self.project_endpoint,
            credential=DefaultAzureCredential(),
        )

        # session_id → { agent_id, thread_id, tickets: [...] }
        self._sessions: dict[str, dict] = {}

    # ── Session management ────────────────────────────────────────────────────

    def _get_or_create_session(self, session_id: str) -> dict:
        """Get existing session or create a new consolidator agent + thread."""
        if session_id and session_id in self._sessions:
            logger.info(f"[session] Reusing session {session_id}")
            return self._sessions[session_id]

        agent = self.client.agents.create_agent(
            model=self.model,
            name="TexTractor-Consolidator",
            instructions="you are a ticket consolidator, you will consolidate tickets for user",
            tools=[EXTRACT_TOOL],
        )
        thread = self.client.agents.threads.create()

        session = {
            "agent_id":  agent.id,
            "thread_id": thread.id,
            "tickets":   [],          # accumulates across messages
        }

        if session_id:
            self._sessions[session_id] = session

        logger.info(f"[session] Created consolidator agent {agent.id} thread {thread.id}")
        return session

    # ── Status helper ─────────────────────────────────────────────────────────

    @staticmethod
    def _status_str(run) -> str:
        s = run.status
        return s.value.lower() if hasattr(s, "value") else str(s).lower()

    # ── Poll loop ─────────────────────────────────────────────────────────────

    async def _poll_run(self, thread_id: str, run) -> tuple:
        """
        Poll a run until terminal.
        Returns (run, extracted_data | None).
        """
        extracted_data: dict | None = None

        while self._status_str(run) not in TERMINAL_STATUSES:
            await asyncio.sleep(0.5)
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

        return run, extracted_data

    # ── Chunk agent ───────────────────────────────────────────────────────────

    async def _run_page_chunk(
        self,
        pages: list[str],
        user_message: str,
        chunk_label: str,
    ) -> dict:
        """Dedicated short-lived agent for a page chunk."""

        agent = self.client.agents.create_agent(
            model=self.model,
            name=f"TexTractor-{chunk_label}",
            instructions=AGENT_INSTRUCTIONS,
            tools=[EXTRACT_TOOL],
        )
        thread = self.client.agents.threads.create()

        MAX_PER_MESSAGE = 9
        first_batch = pages[:MAX_PER_MESSAGE]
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

        remaining = pages[MAX_PER_MESSAGE:]
        for i in range(0, len(remaining), 10):
            batch = remaining[i:i + 10]
            self.client.agents.messages.create(
                thread_id=thread.id,
                role="user",
                content=[make_image_url_block(b64) for b64 in batch],
            )

        run = self.client.agents.runs.create(
            thread_id=thread.id,
            agent_id=agent.id,
        )

        run, extracted_data = await self._poll_run(thread.id, run)

        # Log chunk token usage
        usage = getattr(run, "usage", None)
        if usage:
            logger.info(
                f"[{chunk_label}] tokens — "
                f"prompt: {getattr(usage, 'prompt_tokens', '?')} | "
                f"completion: {getattr(usage, 'completion_tokens', '?')} | "
                f"total: {getattr(usage, 'total_tokens', '?')}"
            )

        self.client.agents.delete_agent(agent.id)
        logger.info(f"[{chunk_label}] done — {extracted_data['ticket_count'] if extracted_data else 0} tickets")

        result = extracted_data or {"tickets": [], "csv": "", "ticket_count": 0}
        result["prompt_tokens"]     = getattr(usage, "prompt_tokens", 0) if usage else 0
        result["completion_tokens"] = getattr(usage, "completion_tokens", 0) if usage else 0
        result["total_tokens"]      = getattr(usage, "total_tokens", 0) if usage else 0
        return result

    # ── Consolidation pass ────────────────────────────────────────────────────

    async def _consolidate(
        self,
        session: dict,
        chunk_results: list[dict],
        user_message: str,
    ) -> dict:
        """
        Send all chunk-extracted tickets to the session's consolidator agent.
        It reconciles cross-ticket context and returns the final ticket list.
        The thread is persistent — prior conversation history is available.
        """
        all_raw_tickets = [t for r in chunk_results for t in r.get("tickets", [])]

        # Append prior session tickets as extra context if any
        prior = session.get("tickets", [])
        context_note = ""
        if prior:
            context_note = (
                f"\n\nNote: This session has previously extracted {len(prior)} ticket(s). "
                f"Use that context when reconciling job numbers, carriers, and other shared fields."
            )

        consolidation_prompt = (
            f"The following tickets were extracted independently from separate page chunks. "
            f"Please review them together, reconcile any inconsistencies "
            f"(missing job numbers that appear on other tickets, carrier name variations, "
            f"date ambiguities, etc.), fill in fields that can be inferred from cross-ticket "
            f"context, remove duplicates, and call extract_ticket_info with the final "
            f"corrected complete list.\n\n"
            f"Raw extracted tickets:\n{json.dumps(all_raw_tickets, indent=2)}"
            f"{context_note}\n\n"
            f"Original user request: {user_message}"
        )

        self.client.agents.messages.create(
            thread_id=session["thread_id"],
            role="user",
            content=consolidation_prompt,
        )

        run = self.client.agents.runs.create(
            thread_id=session["thread_id"],
            agent_id=session["agent_id"],
        )

        run, extracted_data = await self._poll_run(session["thread_id"], run)

        # Log consolidator token usage
        usage = getattr(run, "usage", None)
        if usage:
            print(
                f"\n📊 Consolidator token usage — "
                f"prompt: {getattr(usage, 'prompt_tokens', '?')} | "
                f"completion: {getattr(usage, 'completion_tokens', '?')} | "
                f"total: {getattr(usage, 'total_tokens', '?')}\n"
            )
            logger.info(
                f"[consolidator] tokens — "
                f"prompt={getattr(usage, 'prompt_tokens', '?')} "
                f"completion={getattr(usage, 'completion_tokens', '?')} "
                f"total={getattr(usage, 'total_tokens', '?')}"
            )

        # Get assistant reply text
        messages = self.client.agents.messages.list(
            thread_id=session["thread_id"],
            order=ListSortOrder.ASCENDING,
        )
        assistant_msg = next(
            (m for m in messages if m.role == "assistant" and m.run_id == run.id),
            None,
        )
        reply_text = ""
        if assistant_msg and assistant_msg.text_messages:
            reply_text = assistant_msg.text_messages[-1].text.value

        return {
            **(extracted_data or {"tickets": [], "csv": "", "ticket_count": 0}),
            "reply": reply_text,
        }

    # ── Text-only chat via consolidator ───────────────────────────────────────

    async def _chat(self, session: dict, user_message: str) -> str:
        """Send a plain text question to the consolidator agent."""

        # Give it context about previously extracted tickets if any
        prior = session.get("tickets", [])
        context = ""
        if prior:
            context = (
                f"\n\nContext: You have previously extracted {len(prior)} ticket(s) "
                f"in this session. Their data is:\n{json.dumps(prior, indent=2)}"
            )

        self.client.agents.messages.create(
            thread_id=session["thread_id"],
            role="user",
            content=f"{user_message}{context}",
        )

        run = self.client.agents.runs.create(
            thread_id=session["thread_id"],
            agent_id=session["agent_id"],
        )

        run, _ = await self._poll_run(session["thread_id"], run)

        messages = self.client.agents.messages.list(
            thread_id=session["thread_id"],
            order=ListSortOrder.ASCENDING,
        )
        assistant_msg = next(
            (m for m in messages if m.role == "assistant" and m.run_id == run.id),
            None,
        )

        if assistant_msg and assistant_msg.text_messages:
            return assistant_msg.text_messages[-1].text.value
        return "I'm sorry, I didn't get a response."

    # ── Main run ──────────────────────────────────────────────────────────────

    async def run(
        self,
        user_message: str,
        files: list[dict],
        session_id: str = "",
    ):
        loop = asyncio.get_event_loop()

        # Get or create the session's consolidator agent
        session = self._get_or_create_session(session_id)

        # ── Text-only path ────────────────────────────────────────────────────
        if not files:
            yield {"type": "status", "content": "Thinking…"}
            reply = await self._chat(session, user_message)
            yield {"type": "message", "content": reply}
            return

        # ── File processing path ──────────────────────────────────────────────

        # 1. Convert all files to base64 pages in parallel
        yield {"type": "status", "content": f"Converting {len(files)} file(s)…"}
        conversion_tasks = [
            loop.run_in_executor(None, file_to_base64_images, f["name"], f["content"])
            for f in files
        ]
        try:
            conversion_results = await asyncio.gather(*conversion_tasks)
        except Exception as e:
            yield {"type": "error", "content": f"Conversion failed: {e}"}
            return

        all_pages: list[str] = []
        for pages in conversion_results:
            all_pages.extend(pages)

        total_pages = len(all_pages)
        logger.info(f"Total pages: {total_pages}")

        # 2. Split into chunks
        chunks = [
            all_pages[i:i + CHUNK_SIZE]
            for i in range(0, total_pages, CHUNK_SIZE)
        ]
        num_chunks = len(chunks)
        yield {
            "type": "status",
            "content": f"Processing {total_pages} page(s) across {num_chunks} parallel agent(s)…",
        }

        # 3. Run chunk agents in parallel
        chunk_tasks = [
            self._run_page_chunk(chunk, user_message, f"chunk {i + 1}/{num_chunks}")
            for i, chunk in enumerate(chunks)
        ]
        chunk_results = await asyncio.gather(*chunk_tasks)

        # Log aggregate chunk token usage
        total_prompt     = sum(r.get("prompt_tokens", 0) for r in chunk_results)
        total_completion = sum(r.get("completion_tokens", 0) for r in chunk_results)
        total_tokens     = sum(r.get("total_tokens", 0) for r in chunk_results)
        print(
            f"\n📊 Chunk agents total — "
            f"prompt: {total_prompt} | "
            f"completion: {total_completion} | "
            f"total: {total_tokens}\n"
        )

        # 4. Consolidation pass via session agent
        yield {"type": "status", "content": "Reconciling across all pages…"}
        final = await self._consolidate(session, chunk_results, user_message)

        # 5. Store tickets in session for future queries
        session["tickets"] = final.get("tickets", [])

        # 6. Build merged CSV
        merged_csv = build_csv(final.get("tickets", []))

        # 7. Yield assistant reply from consolidator
        if final.get("reply"):
            yield {"type": "message", "content": final["reply"]}

        # 8. Yield extraction
        yield {
            "type": "extraction",
            "tickets": final.get("tickets", []),
            "csv": merged_csv,
            "ticket_count": final.get("ticket_count", 0),
        }