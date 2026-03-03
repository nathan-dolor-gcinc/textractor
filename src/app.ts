// TexTractor — ChatGPT-style chat interface

interface TicketRecord {
  ticket_number?: string;
  date?: string;
  time?: string;
  driver_name?: string;
  truck_number?: string;
  trailer_number?: string;
  carrier?: string;
  customer?: string;
  origin?: string;
  destination?: string;
  material?: string;
  gross_weight?: string;
  tare_weight?: string;
  net_weight?: string;
  quantity?: string;
  unit?: string;
  po_number?: string;
  job_number?: string;
  notes?: string;
  [key: string]: string | undefined;
}

interface SSEEvent {
  type: "message" | "status" | "extraction" | "error";
  content?: string;
  tickets?: TicketRecord[];
  csv?: string;
  ticket_count?: number;
}

// ─── State ────────────────────────────────────────────────────────────────────

const state = {
  sessionId: `session_${Date.now()}`,
  pendingFiles: [] as File[],
  isProcessing: false,
  lastExtractionData: null as { tickets: TicketRecord[]; csv: string } | null,
};

// ─── DOM ──────────────────────────────────────────────────────────────────────

const messagesEl   = document.getElementById("messages")!     as HTMLDivElement;
const welcomeEl    = document.getElementById("welcome")!      as HTMLDivElement;
const chatScroller = document.getElementById("chat-scroller")! as HTMLDivElement;
const chatInput    = document.getElementById("chat-input")!   as HTMLTextAreaElement;
const sendBtn      = document.getElementById("send-btn")!     as HTMLButtonElement;
const attachBtn    = document.getElementById("attach-btn")!   as HTMLButtonElement;
const fileInput    = document.getElementById("file-input")!   as HTMLInputElement;
const attachRow    = document.getElementById("attach-row")!   as HTMLDivElement;

// ─── Init ─────────────────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
  setupEvents();
});

function setupEvents() {
  // Send
  sendBtn.addEventListener("click", handleSend);
  chatInput.addEventListener("keydown", (e: KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  });

  // Auto-grow textarea & toggle send button
  chatInput.addEventListener("input", () => {
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 160) + "px";
    toggleSendBtn();
  });

  // Attach
  attachBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    const files = Array.from((e.target as HTMLInputElement).files || []);
    addFiles(files);
    fileInput.value = "";
  });

  // Prompt pills
  document.querySelectorAll<HTMLButtonElement>(".pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      chatInput.value = pill.dataset.prompt || "";
      chatInput.dispatchEvent(new Event("input"));
      chatInput.focus();
    });
  });

  // Global drag-and-drop onto window
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e: DragEvent) => {
    e.preventDefault();
    const files = Array.from(e.dataTransfer?.files || []).filter(validFile);
    if (files.length) addFiles(files);
  });
}

function toggleSendBtn() {
  const hasText  = chatInput.value.trim().length > 0;
  const hasFiles = state.pendingFiles.length > 0;
  sendBtn.disabled = (!hasText && !hasFiles) || state.isProcessing;
}

// ─── File handling ────────────────────────────────────────────────────────────

function validFile(f: File): boolean {
  return /pdf|png|jpeg|jpg/.test(f.type);
}

function addFiles(files: File[]) {
  state.pendingFiles.push(...files.filter(validFile));
  renderAttachRow();
  toggleSendBtn();
}

function renderAttachRow() {
  attachRow.innerHTML = "";
  state.pendingFiles.forEach((file, idx) => {
    const chip = document.createElement("div");
    chip.className = "attach-chip";
    chip.innerHTML = `
      <span class="attach-chip__icon">${file.name.endsWith(".pdf") ? "📄" : "🖼"}</span>
      <span class="attach-chip__name">${file.name}</span>
      <span class="attach-chip__size">${fmt(file.size)}</span>
      <button class="attach-chip__remove" data-idx="${idx}">×</button>
    `;
    attachRow.appendChild(chip);
  });

  attachRow.querySelectorAll<HTMLButtonElement>(".attach-chip__remove").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.pendingFiles.splice(parseInt(btn.dataset.idx!), 1);
      renderAttachRow();
      toggleSendBtn();
    });
  });
}

function fmt(bytes: number): string {
  if (bytes < 1024) return `${bytes}B`;
  if (bytes < 1048576) return `${(bytes / 1024).toFixed(1)}KB`;
  return `${(bytes / 1048576).toFixed(1)}MB`;
}

// ─── Chat ─────────────────────────────────────────────────────────────────────

async function handleSend() {
  if (state.isProcessing) return;
  const text = chatInput.value.trim();
  const hasFiles = state.pendingFiles.length > 0;
  if (!text && !hasFiles) return;

  // Hide welcome screen once conversation starts
  welcomeEl.style.display = "none";

  // User message
  appendUserMsg(text, [...state.pendingFiles]);

  const filesToSend = [...state.pendingFiles];
  state.pendingFiles = [];
  renderAttachRow();
  chatInput.value = "";
  chatInput.style.height = "auto";
  toggleSendBtn();

  state.isProcessing = true;
  sendBtn.disabled = true;

  // ── Timer ──────────────────────────────────────────────────────────────────
  const startTime = Date.now();
  let timerInterval: ReturnType<typeof setInterval> | null = null;

  // Agent thinking indicator
  const thinkingRow = appendThinking();

  // Tick the timer in the thinking label every 100ms
  timerInterval = setInterval(() => {
    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
    updateThinkingTimer(thinkingRow, elapsed);
  }, 100);

  // Build form data
  const fd = new FormData();
  fd.append("message", text || "Please extract the ticket information from the attached files.");
  fd.append("session_id", state.sessionId);
  filesToSend.forEach((f) => fd.append("files", f));

  let agentRow: HTMLDivElement | null = null;
  let agentBubble: HTMLDivElement | null = null;
  let extractionBlock: HTMLDivElement | null = null;
  let messageText = "";

  try {
    const res = await fetch("/api/chat/vs", { method: "POST", body: fd });
    if (!res.ok) throw new Error(`Server error ${res.status}`);

    const reader = res.body!.getReader();
    const dec = new TextDecoder();
    let buf = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buf += dec.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() || "";

      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const raw = line.slice(5).trim();
        if (raw === "[DONE]") break;

        let ev: SSEEvent;
        try { ev = JSON.parse(raw); } catch { continue; }

        switch (ev.type) {
          case "status":
            updateThinking(thinkingRow, ev.content || "");
            break;

          case "message":
            thinkingRow.remove();
            if (!agentRow) {
              ({ row: agentRow, bubble: agentBubble } = appendAgentRow(Date.now() - startTime));
            }
            messageText = ev.content || "";
            agentBubble!.innerHTML = formatText(messageText);
            scrollBottom();
            break;

          case "extraction":
            if (!agentRow) {
              ({ row: agentRow, bubble: agentBubble } = appendAgentRow(Date.now() - startTime));
              thinkingRow.remove();
            }
            state.lastExtractionData = { tickets: ev.tickets || [], csv: ev.csv || "" };
            if (!extractionBlock) {
              extractionBlock = document.createElement("div");
              agentRow.appendChild(extractionBlock);
            }
            renderExtraction(extractionBlock, ev.tickets || [], ev.csv || "", ev.ticket_count || 0);
            scrollBottom();
            break;

          case "error":
            thinkingRow.remove();
            if (!agentRow) {
              ({ row: agentRow, bubble: agentBubble } = appendAgentRow(Date.now() - startTime));
            }
            agentBubble!.innerHTML = `<span class="error-text">⚠ ${ev.content}</span>`;
            scrollBottom();
            break;
        }
      }
    }
  } catch (err) {
    thinkingRow.remove();
    const { bubble } = appendAgentRow(Date.now() - startTime);
    bubble.innerHTML = `<span class="error-text">⚠ ${(err as Error).message}</span>`;
    scrollBottom();
  } finally {
    if (timerInterval) clearInterval(timerInterval);
    state.isProcessing = false;
    toggleSendBtn();
  }
}

function appendUserMsg(text: string, files: File[]) {
  const row = document.createElement("div");
  row.className = "message-row message-row--user";

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (text) {
    const p = document.createElement("div");
    p.textContent = text;
    bubble.appendChild(p);
  }

  if (files.length) {
    const refs = document.createElement("div");
    refs.className = "attach-refs";
    files.forEach((f) => {
      const chip = document.createElement("span");
      chip.className = "attach-ref-chip";
      chip.innerHTML = `${f.name.endsWith(".pdf") ? "📄" : "🖼"} ${f.name}`;
      refs.appendChild(chip);
    });
    bubble.appendChild(refs);
  }

  row.appendChild(bubble);
  messagesEl.appendChild(row);
  scrollBottom();
}

function appendThinking(): HTMLDivElement {
  const row = document.createElement("div");
  row.className = "message-row message-row--status";
  row.innerHTML = `
    <div class="agent-header">
      <div class="agent-avatar">🚛</div>
      <span class="agent-name">TexTractor</span>
    </div>
    <div class="status-bubble">
      <div class="typing-dots"><span></span><span></span><span></span></div>
      <span class="thinking-label">Thinking…</span>
      <span class="thinking-timer">0.0s</span>
    </div>
  `;
  messagesEl.appendChild(row);
  scrollBottom();
  return row;
}

function updateThinking(row: HTMLDivElement, text: string) {
  const label = row.querySelector(".thinking-label");
  if (label) label.textContent = text;
}

function updateThinkingTimer(row: HTMLDivElement, elapsed: string) {
  const timer = row.querySelector(".thinking-timer");
  if (timer) timer.textContent = `${elapsed}s`;
}

function appendAgentRow(elapsedMs?: number): { row: HTMLDivElement; bubble: HTMLDivElement } {
  const elapsed = elapsedMs != null
    ? `<span class="agent-timer">${(elapsedMs / 1000).toFixed(1)}s</span>`
    : "";

  const row = document.createElement("div");
  row.className = "message-row message-row--agent";
  row.innerHTML = `
    <div class="agent-header">
      <div class="agent-avatar">🚛</div>
      <span class="agent-name">TexTractor</span>
      ${elapsed}
    </div>
  `;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  row.appendChild(bubble);
  messagesEl.appendChild(row);
  return { row, bubble };
}

function formatText(text: string): string {
  return text
    .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*(.*?)\*/g, "<em>$1</em>")
    .replace(/\n/g, "<br>");
}

function scrollBottom() {
  requestAnimationFrame(() => {
    chatScroller.scrollTop = chatScroller.scrollHeight;
  });
}

// ─── Extraction card ──────────────────────────────────────────────────────────

const FIELD_MAP: [string, string, boolean][] = [
  ["driver_name",    "Driver",      false],
  ["truck_number",   "Truck #",     false],
  ["trailer_number", "Trailer #",   false],
  ["carrier",        "Carrier",     false],
  ["customer",       "Customer",    false],
  ["origin",         "Origin",      false],
  ["destination",    "Destination", false],
  ["material",       "Material",    false],
  ["gross_weight",   "Gross",       true],
  ["tare_weight",    "Tare",        true],
  ["net_weight",     "Net",         true],
  ["quantity",       "Quantity",    false],
  ["unit",           "Unit",        false],
  ["po_number",      "PO #",        false],
  ["job_number",     "Job #",       false],
  ["notes",          "Notes",       false],
];

function renderExtraction(block: HTMLDivElement, tickets: TicketRecord[], csv: string, count: number) {
  block.className = "extraction-block";
  block.innerHTML = "";

  // Header row
  const hdr = document.createElement("div");
  hdr.className = "extraction-header";
  hdr.innerHTML = `
    <span class="extraction-label">${count} Ticket${count !== 1 ? "s" : ""} Extracted</span>
    <div class="extraction-exports">
      <button class="btn-export" id="exp-json">↓ JSON</button>
      <button class="btn-export" id="exp-csv">↓ CSV</button>
    </div>
  `;
  block.appendChild(hdr);

  hdr.querySelector("#exp-json")!.addEventListener("click", () => {
    if (state.lastExtractionData) exportJson(state.lastExtractionData.tickets);
  });
  hdr.querySelector("#exp-csv")!.addEventListener("click", () => {
    if (state.lastExtractionData) exportCsv(state.lastExtractionData.csv);
  });

  // Cards
  tickets.forEach((ticket) => {
    const card = document.createElement("div");
    card.className = "ticket-card";

    const head = document.createElement("div");
    head.className = "ticket-card__head";
    head.innerHTML = `
      <span class="ticket-card__num">Ticket #${ticket.ticket_number || "—"}</span>
      <span class="ticket-card__date">${[ticket.date, ticket.time].filter(Boolean).join("  ") || ""}</span>
    `;
    card.appendChild(head);

    const fields = document.createElement("div");
    fields.className = "ticket-card__fields";

    FIELD_MAP.forEach(([key, label, isWeight]) => {
      const val = ticket[key];
      if (!val) return;
      const f = document.createElement("div");
      f.className = `ticket-field${key === "notes" ? " ticket-field--full" : ""}${isWeight ? " ticket-field--weight" : ""}`;
      f.innerHTML = `
        <span class="ticket-field__label">${label}</span>
        <span class="ticket-field__value">${val}</span>
      `;
      fields.appendChild(f);
    });

    card.appendChild(fields);
    block.appendChild(card);
  });
}

// ─── Export ───────────────────────────────────────────────────────────────────

function exportJson(tickets: TicketRecord[]) {
  dl(new Blob([JSON.stringify(tickets, null, 2)], { type: "application/json" }), "tickets.json");
}

function exportCsv(csv: string) {
  dl(new Blob([csv], { type: "text/csv" }), "tickets.csv");
}

function dl(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = name; a.click();
  URL.revokeObjectURL(url);
}