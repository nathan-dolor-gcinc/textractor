# TexTractor 🚛

AI-powered truck ticket extraction agent.
**Python (FastAPI) backend + Next.js frontend**, powered by **Azure AI Foundry (Azure OpenAI)**.

---

## Architecture

```
textractor/
├── backend/                        ← Python FastAPI backend
│   ├── main.py                     ← FastAPI app, CORS, router registration
│   ├── requirements.txt
│   ├── .env.example                ← Copy to .env and fill in Azure credentials
│   │
│   ├── agent/                      ← Agent layer (mirrors your agent.py / tools.py)
│   │   ├── agent.py                ← agent.py   — agentic loop, tool dispatch, Azure calls
│   │   ├── tools.py                ← tools.py   — tool definitions + implementations
│   │   ├── instructions.py         ← instructions.txt — agent system prompt / persona
│   │   ├── models.py               ← Pydantic models: Ticket, ChatRequest, etc.
│   │   └── __init__.py
│   │
│   └── routers/
│       ├── chat.py                 ← POST /api/chat
│       └── extract.py              ← POST /api/extract  |  POST /api/extract/batch
│
└── src/                            ← Next.js frontend
    ├── app/
    │   ├── page.tsx                ← 💬 Chat — drop files, agent conversation
    │   ├── results/page.tsx        ← 📋 Results — sortable/editable ticket table
    │   ├── analysis/page.tsx       ← 📊 Analysis — AI summary & anomaly report
    │   ├── prompt/page.tsx         ← ✏️  Prompt — edit the extraction system prompt
    │   ├── settings/page.tsx       ← ⚙️  Settings — backend URL + setup guide
    │   └── layout.tsx
    ├── lib/
    │   ├── api.ts                  ← Frontend API client (calls Python backend)
    │   ├── azure.ts                ← File utils + client-side export helpers
    │   ├── context.tsx             ← Global state: tickets, messages, prompt
    │   └── types.ts
    └── components/
        ├── Sidebar.tsx
        ├── TicketTable.tsx
        └── AnalysisCard.tsx
```

---

## How It Maps to agent.py / tools.py

| Your Python file     | Equivalent in this project          | Purpose |
|----------------------|-------------------------------------|---------|
| `agent.py`           | `backend/agent/agent.py`            | Agentic loop — builds thread, calls Azure, dispatches tool calls, loops |
| `tools.py`           | `backend/agent/tools.py`            | `TOOL_DEFINITIONS` (Azure schema) + `TOOL_IMPLEMENTATIONS` (local functions) |
| `instructions.txt`   | `backend/agent/instructions.py`     | `AGENT_INSTRUCTIONS` — the system prompt string |
| `FunctionTool`       | `TOOL_DEFINITIONS` list             | JSON schema array sent as `tools` to Azure |
| `MyRunHandler`       | `call_tool()` dispatch in agent.py  | Receives tool call → runs implementation → returns result |
| `create_and_process` | `run_agent()` while loop            | Loops until `finish_reason != "tool_calls"` |

---

## Quick Start

### 1. Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env — add AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT
python main.py
# → http://localhost:8000
# → http://localhost:8000/docs  (Swagger UI)
```

### 2. Frontend

```bash
# from repo root
npm install
cp .env.local.example .env.local   # set NEXT_PUBLIC_BACKEND_URL if not localhost:8000
npm run dev
# → http://localhost:3000
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET  | `/health` | Health check |
| POST | `/api/extract` | Extract tickets from a single base64 file |
| POST | `/api/extract/batch` | Extract from multiple uploaded files (multipart) |
| POST | `/api/chat` | Run one agent turn — returns reply + updated history |

Full interactive docs at **http://localhost:8000/docs** when the backend is running.

---

## Adding a New Tool

Only edit **`backend/agent/tools.py`**:

```python
# 1. Add schema to TOOL_DEFINITIONS
{
    "type": "function",
    "function": {
        "name": "my_tool",
        "description": "What it does",
        "parameters": {
            "type": "object",
            "properties": {
                "my_param": {"type": "string", "description": "..."}
            },
            "required": ["my_param"],
        },
    },
}

# 2. Add implementation to TOOL_IMPLEMENTATIONS
def _my_tool(args: dict, ctx: ToolContext) -> str:
    return f"Result for {args['my_param']}"

TOOL_IMPLEMENTATIONS["my_tool"] = _my_tool
```

That's it — the agent picks it up automatically on the next request.

---

## Azure Credentials

Credentials live **only in `backend/.env`** — never in the frontend or committed to git.

```env
AZURE_OPENAI_ENDPOINT=https://YOUR-RESOURCE.openai.azure.com
AZURE_OPENAI_API_KEY=your-api-key-here
AZURE_OPENAI_DEPLOYMENT=gpt-4o          # must support vision
AZURE_OPENAI_API_VERSION=2024-02-15-preview
```
