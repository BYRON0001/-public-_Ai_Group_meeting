const form = document.getElementById("discussion-form");
const statusEl = document.getElementById("status");
const fileStatusEl = document.getElementById("file-status");
const chatListEl = document.getElementById("chat-list");
const traceListEl = document.getElementById("trace-list");
const turnCountEl = document.getElementById("turn-count");
const conversationMetaEl = document.getElementById("conversation-meta");
const startBtn = document.getElementById("start-btn");
const resetBtn = document.getElementById("reset-btn");
const conciseDownloadBtn = document.getElementById("concise-download-btn");
const detailedDownloadBtn = document.getElementById("detailed-download-btn");
const exportOutputEl = document.getElementById("export-output");

const API_BASE_URL = window.AI_MEETING_API_BASE_URL || "http://localhost:8000";
const CHAT_ENDPOINT = `${API_BASE_URL}/api/chat/message`;
const CHAT_EXPORT_ENDPOINT = `${API_BASE_URL}/api/chat/export`;

let conversationId = null;
let conversationRounds = [];
let qaHistory = [];
let latestMarkdown = "";

renderConversation();
renderTrace([]);
updateDownloadButtons();

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const payload = buildChatPayload();
  if (!payload.question) {
    setStatus("Enter a question first.", "warn");
    return;
  }
  if (!payload.selected_roles || payload.selected_roles.length === 0) {
    setStatus("Select at least one discussion role.", "warn");
    return;
  }

  setLoading(true);
  setStatus("Sending question. Roles are discussing, then the synthesizer will answer...", "warn");
  setFileStatus("");

  try {
    const response = await fetch(CHAT_ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const message = await readErrorMessage(response);
      throw new Error(message || `Chat failed (${response.status})`);
    }

    const data = validateChatResponse(await response.json());
    conversationId = data.conversation_id;
    qaHistory = data.qa_history;
    conversationRounds.push({
      round: data.round,
      question: data.question,
      answer: data.answer,
      discussion_trace: data.discussion_trace,
      provider_type: data.provider_type,
      model: data.model,
    });

    form.elements.question.value = "";
    latestMarkdown = "";
    exportOutputEl.value = "";
    renderConversation();
    renderTrace(data.discussion_trace);
    updateDownloadButtons();
    setStatus(`Answer ready. Conversation now has ${qaHistory.length} Q&A round${qaHistory.length === 1 ? "" : "s"}.`, "ok");
  } catch (error) {
    setStatus(`Chat error: ${error.message}`, "error");
  } finally {
    setLoading(false);
  }
});

resetBtn.addEventListener("click", () => {
  conversationId = null;
  conversationRounds = [];
  qaHistory = [];
  latestMarkdown = "";
  exportOutputEl.value = "";
  form.elements.question.value = "";
  renderConversation();
  renderTrace([]);
  updateDownloadButtons();
  setStatus("Started a new local conversation.", "ok");
  setFileStatus("");
});

conciseDownloadBtn.addEventListener("click", () => exportConversation("concise"));
detailedDownloadBtn.addEventListener("click", () => exportConversation("detailed"));

function buildChatPayload() {
  const formData = new FormData(form);
  const question = `${formData.get("question") || ""}`.trim();
  const rounds = Number(formData.get("rounds"));
  const selectedRoles = formData
    .getAll("selected_roles")
    .map((value) => `${value}`.trim())
    .filter(Boolean);

  const providerType = `${formData.get("provider_type") || ""}`.trim();
  const model = `${formData.get("model") || ""}`.trim();

  const payload = {
    question,
    rounds: Number.isFinite(rounds) ? rounds : 1,
    selected_roles: selectedRoles,
  };

  if (conversationId) {
    payload.conversation_id = conversationId;
  }
  if (providerType || model) {
    payload.provider = {
      ...(providerType ? { provider_type: providerType } : {}),
      ...(model ? { model } : {}),
    };
  }
  return payload;
}

async function exportConversation(format) {
  if (!qaHistory.length) {
    setStatus("Ask at least one question before downloading.", "warn");
    return;
  }

  setStatus(format === "detailed" ? "Preparing detailed discussion download..." : "Preparing Q&A download...", "warn");
  setFileStatus("");

  try {
    const payload = {
      conversation_id: conversationId,
      format,
      qa_history: qaHistory,
      rounds: format === "detailed" ? conversationRounds : [],
    };
    const response = await fetch(CHAT_EXPORT_ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const message = await readErrorMessage(response);
      throw new Error(message || `Export failed (${response.status})`);
    }

    const data = await response.json();
    if (!data || typeof data.markdown !== "string" || !data.markdown.trim()) {
      throw new Error("Export response missing markdown.");
    }

    latestMarkdown = data.markdown;
    exportOutputEl.value = latestMarkdown;
    downloadMarkdown(latestMarkdown, buildDownloadName(format));
    setStatus(format === "detailed" ? "Detailed discussion downloaded." : "Q&A summary downloaded.", "ok");
  } catch (error) {
    setStatus(`Download error: ${error.message}`, "error");
  }
}

function validateChatResponse(data) {
  if (!data || typeof data !== "object") {
    throw new Error("Chat response is empty.");
  }
  const conversation_id = `${data.conversation_id || ""}`.trim();
  const round = Number(data.round);
  const question = `${data.question || ""}`.trim();
  const answer = `${data.answer || ""}`.trim();
  if (!conversation_id || !Number.isFinite(round) || round < 1 || !question || !answer) {
    throw new Error("Chat response missing conversation, question, or answer fields.");
  }

  const discussion_trace = Array.isArray(data.discussion_trace)
    ? data.discussion_trace.map(normalizeTraceTurn)
    : [];
  const history = Array.isArray(data.qa_history)
    ? data.qa_history.map((item) => ({
        round: Number(item.round),
        question: `${item.question || ""}`.trim(),
        answer: `${item.answer || ""}`.trim(),
      })).filter((item) => Number.isFinite(item.round) && item.question && item.answer)
    : [];

  return {
    conversation_id,
    round,
    question,
    answer,
    discussion_trace,
    qa_history: history,
    provider_type: `${data.provider_type || ""}`,
    model: `${data.model || ""}`,
  };
}

function normalizeTraceTurn(item, index) {
  const round = Number(item?.round);
  const speakerKey = `${item?.speaker_key || ""}`.trim();
  const speakerName = `${item?.speaker_name || ""}`.trim();
  const content = `${item?.content || ""}`.trim();
  if (!Number.isFinite(round) || round < 1 || !speakerKey || !speakerName || !content) {
    throw new Error(`Invalid discussion trace item at index ${index}.`);
  }
  return {
    round,
    speaker_key: speakerKey,
    speaker_name: speakerName,
    content,
    turn_index: index + 1,
  };
}

function renderConversation() {
  chatListEl.innerHTML = "";
  conversationMetaEl.textContent = conversationId
    ? `${qaHistory.length} Q&A rounds • ${conversationId}`
    : "No conversation yet";

  if (!conversationRounds.length) {
    const empty = document.createElement("p");
    empty.className = "status";
    empty.textContent = "Ask a question to start the multi-role meeting.";
    chatListEl.appendChild(empty);
    return;
  }

  const fragment = document.createDocumentFragment();
  for (const item of conversationRounds) {
    fragment.appendChild(createMessageBubble("user", `Q${item.round}`, item.question));
    fragment.appendChild(createMessageBubble("assistant", `AI answer ${item.round}`, item.answer));
  }
  chatListEl.appendChild(fragment);
  chatListEl.scrollTop = chatListEl.scrollHeight;
}

function createMessageBubble(kind, label, text) {
  const article = document.createElement("article");
  article.className = `message ${kind}`;

  const header = document.createElement("div");
  header.className = "message-header";
  header.textContent = label;

  const content = document.createElement("p");
  content.className = "message-content";
  content.textContent = text;

  article.appendChild(header);
  article.appendChild(content);
  return article;
}

function renderTrace(items) {
  traceListEl.innerHTML = "";
  turnCountEl.textContent = `${items.length} internal turn${items.length === 1 ? "" : "s"}`;

  if (!items.length) {
    const empty = document.createElement("p");
    empty.className = "status";
    empty.textContent = "No internal role discussion for the current answer yet.";
    traceListEl.appendChild(empty);
    return;
  }

  const fragment = document.createDocumentFragment();
  for (const item of items) {
    const card = document.createElement("article");
    card.className = `trace-card ${roleToClass(item.speaker_key)}`;

    const header = document.createElement("div");
    header.className = "trace-header";
    header.textContent = `${item.speaker_name} (${item.speaker_key}) • round ${item.round} • turn ${item.turn_index}`;

    const content = document.createElement("p");
    content.className = "trace-content";
    content.textContent = item.content;

    card.appendChild(header);
    card.appendChild(content);
    fragment.appendChild(card);
  }
  traceListEl.appendChild(fragment);
  traceListEl.scrollTop = traceListEl.scrollHeight;
}

function roleToClass(speakerKey) {
  if (["host", "challenger", "provoker", "analyst", "summarizer"].includes(speakerKey)) {
    return speakerKey;
  }
  return "analyst";
}

function setLoading(isLoading) {
  startBtn.disabled = isLoading;
  resetBtn.disabled = isLoading;
  conciseDownloadBtn.disabled = isLoading || !qaHistory.length;
  detailedDownloadBtn.disabled = isLoading || !qaHistory.length;
  startBtn.textContent = isLoading ? "Discussing..." : "Send Question";
}

function updateDownloadButtons() {
  conciseDownloadBtn.disabled = !qaHistory.length;
  detailedDownloadBtn.disabled = !qaHistory.length;
}

function setStatus(text, tone = "") {
  statusEl.textContent = text;
  statusEl.className = `status ${tone}`.trim();
}

function setFileStatus(text) {
  if (fileStatusEl) {
    fileStatusEl.textContent = text;
  }
}

function buildDownloadName(format) {
  const prefix = format === "detailed" ? "ai-meeting-detailed" : "ai-meeting-qa";
  const suffix = conversationId ? sanitizeFileSegment(conversationId) : "conversation";
  return `${prefix}-${suffix}.md`;
}

function downloadMarkdown(markdown, fileName) {
  const blob = new Blob([markdown], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = fileName;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

function sanitizeFileSegment(text) {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/(^-|-$)/g, "")
    .slice(0, 60) || "conversation";
}

async function readErrorMessage(response) {
  try {
    const payload = await response.json();
    if (typeof payload?.detail === "string") {
      return payload.detail;
    }
    if (typeof payload?.message === "string") {
      return payload.message;
    }
  } catch {
    // ignore
  }
  try {
    return await response.text();
  } catch {
    return "";
  }
}
