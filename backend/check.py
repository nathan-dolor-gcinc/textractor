"""
Simple agent test - create, chat, delete.
Uses the exact create_agent syntax from Azure docs.
"""

import os
import time
from dotenv import load_dotenv
from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential

load_dotenv()

# Try both common env var names for the connection string
conn_str = (
    os.environ.get("AZURE_FOUNDRY_PROJECT_ENDPOINT") or
    os.environ.get("PROJECT_CONNECTION_STRING") or
    os.environ.get("AIPROJECT_CONNECTION_STRING")
)

if not conn_str:
    raise ValueError("No connection string found. Set AZURE_FOUNDRY_PROJECT_ENDPOINT in your .env")

model_deployment_name = os.environ.get("AZURE_AI_MODEL", "gpt-4o")

project_client = AIProjectClient(
    credential=DefaultAzureCredential(),
    endpoint=conn_str,
)

# ── Create agent ──────────────────────────────────────────────────────────────
agent = project_client.agents.create_agent(
    model=model_deployment_name,
    name="my-agent",
    instructions="You are a helpful agent.",
)
print(f"Created agent, agent ID: {agent.id}")

# ── Create thread ─────────────────────────────────────────────────────────────
thread = project_client.agents.threads.create()
print(f"Created thread, thread ID: {thread.id}")

# ── Send message ──────────────────────────────────────────────────────────────
message = project_client.agents.messages.create(
    thread_id=thread.id,
    role="user",
    content="Say hello in exactly 5 words.",
)
print(f"Sent message, message ID: {message.id}")

# ── Run ───────────────────────────────────────────────────────────────────────
run = project_client.agents.runs.create_and_process(thread_id=thread.id, agent_id=agent.id)
print(f"Run finished with status: {run.status}")

# ── Get reply ─────────────────────────────────────────────────────────────────
messages = project_client.agents.messages.list(thread_id=thread.id)
for msg in messages:
    print(f"Agent reply: {msg}")
    break

# ── Delete everything ─────────────────────────────────────────────────────────
project_client.agents.threads.delete(thread.id)
print(f"Deleted thread: {thread.id}")

project_client.agents.delete_agent(agent.id)
print(f"Deleted agent: {agent.id}")