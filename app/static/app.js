"use strict";

const state = {
  docs: {},
  docSummaries: [],
  parentsById: {},
  activeDocId: null,
  focusedQuestionDocId: null,
  activeCitations: [],
  selectedCitation: null,
  viewerMode: "full", // "full" | "parent"
  suggestedQuestions: [],
  promptPageOffset: 0,
};

const healthPill = document.getElementById("health-pill");
const toastBanner = document.getElementById("toast-banner");
const docSelect = document.getElementById("doc-select");
const docCountBadge = document.getElementById("doc-count-badge");
const docFilterInput = document.getElementById("doc-filter-input");
const clearDocsBtn = document.getElementById("clear-docs-btn");
const docListEl = document.getElementById("doc-list");
const docViewer = document.getElementById("doc-viewer");
const highlightInfo = document.getElementById("highlight-info");
const messagesEl = document.getElementById("messages");
const qaForm = document.getElementById("qa-form");
const questionInput = document.getElementById("question-input");
const modeSelect = document.getElementById("mode-select");
const submitBtn = document.getElementById("submit-btn");

const promptsTitleEl = document.getElementById("prompts-title");
const quickPromptsEl = document.getElementById("quick-prompts");
const shufflePromptsBtn = document.getElementById("shuffle-prompts-btn");

const viewFullBtn = document.getElementById("view-full-btn");
const viewParentBtn = document.getElementById("view-parent-btn");

const uploadFileInput = document.getElementById("upload-file-input");
const uploadFileBtn = document.getElementById("upload-file-btn");

const openDatasetsBtn = document.getElementById("open-datasets-btn");
const datasetsModal = document.getElementById("datasets-modal");
const closeDatasetsBtn = document.getElementById("close-datasets-btn");
const cancelDatasetsBtn = document.getElementById("cancel-datasets-btn");
const datasetsListEl = document.getElementById("datasets-list");
const replaceExistingCheckbox = document.getElementById("replace-existing-checkbox");

const ingestModal = document.getElementById("ingest-modal");
const openIngestBtn = document.getElementById("open-ingest-btn");
const closeIngestBtn = document.getElementById("close-ingest-btn");
const cancelIngestBtn = document.getElementById("cancel-ingest-btn");
const ingestForm = document.getElementById("ingest-form");

function showToast(message, isError = false) {
  if (!toastBanner) return;
  toastBanner.textContent = message;
  toastBanner.className = isError ? "toast-banner error" : "toast-banner";
  toastBanner.hidden = false;
  window.clearTimeout(showToast._timer);
  showToast._timer = window.setTimeout(() => {
    toastBanner.hidden = true;
  }, 6000);
}

// Bẫy lỗi JavaScript & Promise tức thì ngay trên giao diện (không để lỗi âm thầm trong F12)
window.addEventListener("error", (ev) => {
  const msg = ev?.error?.message || ev?.message || "Lỗi không xác định";
  const loc = ev?.lineno ? ` (dòng ${ev.lineno})` : "";
  showToast(`⚠️ Phát hiện lỗi giao diện JS${loc}: ${msg}`, true);
});

window.addEventListener("unhandledrejection", (ev) => {
  const reason = ev?.reason;
  const msg =
    reason instanceof Error ? reason.message : String(reason || "Promise bị từ chối");
  showToast(`⚠️ Phát hiện lỗi bất đồng bộ JS: ${msg}`, true);
});

function setViewerMode(mode) {
  state.viewerMode = mode === "parent" ? "parent" : "full";
  viewFullBtn.classList.toggle("active", state.viewerMode === "full");
  viewParentBtn.classList.toggle("active", state.viewerMode === "parent");
}

function formatRouteBadge(route, totalMs = null) {
  const msLabel = typeof totalMs === "number" ? ` ~${Math.round(totalMs)}ms` : "";
  if (route === "extractive") {
    return `⚡ Extractive${msLabel}`;
  }
  if (route === "rag") {
    return `🤖 RAG + LLM${msLabel}`;
  }
  return `🛡️ Abstained${msLabel}`;
}

function setRouteBadge(badgeEl, route, totalMs = null) {
  const normalized = route === "extractive" || route === "rag" ? route : "abstain";
  badgeEl.className = `route-badge route-${normalized}`;
  badgeEl.textContent = formatRouteBadge(normalized, totalMs);
}

async function fetchHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    const lfMode = data.langfuse?.mode || "noop";
    healthPill.textContent =
      `Sẵn sàng · ${data.num_documents} tài liệu · ` +
      `${data.num_parents} parents · ${data.num_children} chunks · Langfuse:${lfMode}`;
    healthPill.classList.add("ok");
  } catch {
    healthPill.textContent = "Mất kết nối API";
    healthPill.classList.remove("ok");
  }
}

function renderSuggestedQuestions() {
  if (!quickPromptsEl) return;
  const list = state.suggestedQuestions || [];
  quickPromptsEl.innerHTML = "";
  if (!list.length) {
    if (promptsTitleEl) {
      promptsTitleEl.textContent = "Chưa có câu hỏi gợi ý — hãy nạp tài liệu hoặc nhập câu hỏi bên dưới";
    }
    return;
  }

  const pageSize = 4;
  const start = state.promptPageOffset % list.length;
  const visible = [];
  for (let i = 0; i < Math.min(pageSize, list.length); i++) {
    visible.push(list[(start + i) % list.length]);
  }

  if (promptsTitleEl) {
    const focusedSummary = state.focusedQuestionDocId
      ? state.docSummaries.find((d) => d.doc_id === state.focusedQuestionDocId)
      : null;
    if (focusedSummary) {
      const shortFocus =
        focusedSummary.title.length > 34
          ? `${focusedSummary.title.slice(0, 32)}…`
          : focusedSummary.title;
      promptsTitleEl.textContent = `Câu hỏi gợi ý ưu tiên cho "${shortFocus}" (${list.length} câu)`;
    } else {
      promptsTitleEl.textContent = `Câu hỏi gợi ý (${list.length} câu sẵn có theo dữ liệu đang nạp)`;
    }
  }

  for (const item of visible) {
    const btn = document.createElement("button");
    btn.type = "button";
    const catClass =
      item.category === "factoid"
        ? "chip-ext"
        : item.category === "multi-hop"
          ? "chip-rag"
          : item.category === "unanswerable"
            ? "chip-abs"
            : "";
    btn.className = `chip ${catClass}`.trim();
    btn.dataset.question = item.question;
    btn.title = item.question;

    const labelSpan = document.createElement("span");
    labelSpan.className = "chip-tag";
    labelSpan.textContent = item.label || "💬";

    const textSpan = document.createElement("span");
    textSpan.className = "chip-text";
    textSpan.textContent =
      item.question.length > 74 ? `${item.question.slice(0, 72)}…` : item.question;

    btn.appendChild(labelSpan);
    btn.appendChild(textSpan);
    btn.addEventListener("click", () => {
      if (submitBtn.disabled) return;
      askStreaming(item.question);
    });
    quickPromptsEl.appendChild(btn);
  }
}

async function fetchSuggestedQuestions(docId = null) {
  try {
    const qs = new URLSearchParams({ limit: "30" });
    if (docId) qs.set("doc_id", docId);
    const res = await fetch(`/api/v1/suggested-questions?${qs.toString()}`);
    if (!res.ok) return;
    const data = await res.json().catch(() => null);
    if (Array.isArray(data)) {
      state.focusedQuestionDocId = docId || null;
      state.suggestedQuestions = data;
      state.promptPageOffset = 0;
      renderSuggestedQuestions();
    }
  } catch {
    // Giữ nguyên danh sách hiện tại nếu gặp lỗi mạng tạm thời
  }
}

function renderDocumentList() {
  if (!docListEl) return;
  const query = (docFilterInput?.value || "").trim().toLowerCase();
  const filtered = state.docSummaries.filter((d) => {
    if (!query) return true;
    return (
      (d.title || "").toLowerCase().includes(query) ||
      (d.doc_id || "").toLowerCase().includes(query)
    );
  });

  if (docCountBadge) {
    docCountBadge.textContent = String(state.docSummaries.length);
  }

  docListEl.innerHTML = "";
  if (!filtered.length) {
    const empty = document.createElement("div");
    empty.className = "doc-list-empty";
    empty.textContent = state.docSummaries.length
      ? "Không có tài liệu nào khớp bộ lọc."
      : "Chưa có tài liệu nào — nhấn 📚 Nạp Data có sẵn hoặc Upload để thêm.";
    docListEl.appendChild(empty);
    return;
  }

  for (const d of filtered) {
    const pill = document.createElement("div");
    pill.className = d.doc_id === state.activeDocId ? "doc-item active" : "doc-item";

    const selectBtn = document.createElement("button");
    selectBtn.type = "button";
    selectBtn.className = "doc-item-btn";
    selectBtn.title = `${d.title} (${d.doc_id}) · ${d.num_parents} parents · ${d.num_children} chunks`;
    const shortTitle = d.title.length > 36 ? `${d.title.slice(0, 34)}…` : d.title;
    selectBtn.textContent =
      `${d.has_tables ? "📊 " : "📄 "}${shortTitle} (${d.num_children}c)`;
    selectBtn.addEventListener("click", async () => {
      state.selectedCitation = null;
      setViewerMode("full");
      await loadDocument(d.doc_id, false, true);
      await fetchSuggestedQuestions(d.doc_id);
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "doc-item-del";
    delBtn.title = `Xóa tài liệu "${d.title}"`;
    delBtn.textContent = "×";
    delBtn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      await deleteDocumentById(d.doc_id, d.title);
    });

    pill.appendChild(selectBtn);
    pill.appendChild(delBtn);
    docListEl.appendChild(pill);
  }
}

async function deleteDocumentById(docId, title) {
  try {
    const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, {
      method: "DELETE",
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    delete state.docs[docId];
    if (state.activeDocId === docId) {
      state.activeDocId = null;
      state.activeCitations = [];
      state.selectedCitation = null;
    }
    showToast(`Đã xóa tài liệu "${title}".`);
    await fetchHealth();
    await fetchDocuments();
    await fetchSuggestedQuestions(state.activeDocId);
  } catch (err) {
    showToast(`Không xóa được tài liệu: ${err.message}`, true);
  }
}

async function clearAllDocuments() {
  if (!state.docSummaries.length) {
    showToast("Kho dữ liệu hiện đã trống.");
    return;
  }
  try {
    const res = await fetch("/api/documents", { method: "DELETE" });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    state.docs = {};
    state.docSummaries = [];
    state.parentsById = {};
    state.activeDocId = null;
    state.focusedQuestionDocId = null;
    state.activeCitations = [];
    state.selectedCitation = null;
    state.suggestedQuestions = [];
    renderSuggestedQuestions();
    await fetchHealth();
    await fetchDocuments();
    showToast("Đã xóa sạch toàn bộ tài liệu trong kho. Hãy nạp bộ dữ liệu hoặc tệp mới!");
  } catch (err) {
    showToast(`Không thể xóa kho dữ liệu: ${err.message}`, true);
  }
}

async function fetchDocuments(selectDocId = null, resetViewer = false) {
  try {
    const res = await fetch("/api/documents");
    const docs = await res.json().catch(() => null);
    if (!res.ok || !Array.isArray(docs)) {
      const detail = docs && typeof docs.detail === "string" ? docs.detail : `HTTP ${res.status}`;
      throw new Error(detail);
    }
    state.docSummaries = docs;
    docSelect.innerHTML = "";
    for (const d of docs) {
      const opt = document.createElement("option");
      opt.value = d.doc_id;
      opt.textContent = `${d.title} (${d.doc_id})`;
      docSelect.appendChild(opt);
    }

    const targetId =
      (selectDocId && docs.some((d) => d.doc_id === selectDocId) ? selectDocId : null) ||
      (state.activeDocId && docs.some((d) => d.doc_id === state.activeDocId)
        ? state.activeDocId
        : null) ||
      (docs[0] ? docs[0].doc_id : null);

    if (resetViewer) {
      state.activeCitations = [];
      state.selectedCitation = null;
      setViewerMode("full");
    }

    if (targetId) {
      docSelect.value = targetId;
      await loadDocument(targetId, true, resetViewer);
    } else {
      state.activeDocId = null;
      renderDocumentList();
      docViewer.textContent =
        "Chưa có tài liệu nào được lập chỉ mục. Nhấn 📚 Nạp Data có sẵn hoặc Upload để bắt đầu.";
      highlightInfo.textContent = "Chưa có tài liệu nào";
    }
  } catch (err) {
    docViewer.textContent = `Không tải được danh sách tài liệu: ${err.message}`;
    showToast(`Không tải được danh sách tài liệu: ${err.message}`, true);
  }
}

async function loadDocument(docId, forceReload = false, scrollTop = false) {
  if (!state.docs[docId] || forceReload) {
    const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`);
    if (!res.ok) return;
    const detail = await res.json();
    state.docs[docId] = detail;
    for (const p of detail.parents || []) {
      state.parentsById[p.parent_id] = {
        ...p,
        raw_text: p.text,
      };
    }
  }
  state.activeDocId = docId;
  docSelect.value = docId;
  renderDocumentList();
  renderSourceViewer();
  if (scrollTop) {
    docViewer.scrollTop = 0;
  }
}

async function ensureParentLoaded(parentId) {
  if (state.parentsById[parentId]?.raw_text) {
    return state.parentsById[parentId];
  }
  const res = await fetch(`/api/v1/parents/${encodeURIComponent(parentId)}`);
  if (!res.ok) return null;
  const parent = await res.json();
  state.parentsById[parentId] = { ...parent, raw_text: parent.text };
  return state.parentsById[parentId];
}

function renderTextWithYellowSpans(rawText, spans) {
  docViewer.innerHTML = "";
  const sorted = [...spans].sort((a, b) => a.start - b.start || b.end - a.end);

  const nonOverlapping = [];
  let cursor = 0;
  for (const sp of sorted) {
    const clampedStart = Math.max(sp.start, cursor);
    if (sp.end > clampedStart) {
      nonOverlapping.push({ ...sp, start: clampedStart });
      cursor = sp.end;
    }
  }

  // Tách mảng code point chuẩn Unicode NFC khớp 1-1 với chỉ số Python
  const codePoints = Array.from(rawText);
  const frag = document.createDocumentFragment();
  let pos = 0;
  let firstActiveMark = null;

  for (const sp of nonOverlapping) {
    if (sp.start > pos) {
      frag.appendChild(document.createTextNode(codePoints.slice(pos, sp.start).join("")));
    }
    const mark = document.createElement("mark");
    mark.className = sp.active ? "citation-mark active" : "citation-mark";
    mark.dataset.citationId = String(sp.citationId);
    mark.appendChild(document.createTextNode(codePoints.slice(sp.start, sp.end).join("")));

    const tag = document.createElement("span");
    tag.className = "mark-tag";
    tag.textContent = `[${sp.citationId}]`;
    mark.appendChild(tag);

    frag.appendChild(mark);
    if (sp.active && !firstActiveMark) {
      firstActiveMark = { mark, sp };
    }
    pos = sp.end;
  }

  if (pos < codePoints.length) {
    frag.appendChild(document.createTextNode(codePoints.slice(pos).join("")));
  }
  docViewer.appendChild(frag);
  return { firstActiveMark, totalChars: codePoints.length };
}

function renderSourceViewer() {
  const selected = state.selectedCitation;

  // Chỉ hiển thị Parent Chunk nếu trích dẫn đang chọn thuộc đúng tài liệu hiện tại
  if (
    state.viewerMode === "parent" &&
    selected &&
    (!state.activeDocId || selected.doc_id === state.activeDocId)
  ) {
    const parent = state.parentsById[selected.parent_id];
    if (parent && parent.raw_text) {
      const spans = state.activeCitations
        .filter((c) => c.parent_id === selected.parent_id)
        .map((c) => ({
          start: c.start_char,
          end: c.end_char,
          citationId: c.citation_id,
          active: c.citation_id === selected.citation_id,
        }));
      const { firstActiveMark } = renderTextWithYellowSpans(parent.raw_text, spans);
      highlightInfo.textContent =
        `Parent Chunk [${selected.citation_id}] · ` +
        `Tọa độ (${selected.start_char}, ${selected.end_char}) · ` +
        `Trang ${selected.page_no || 1}` +
        (selected.hierarchy_path ? ` · ${selected.hierarchy_path}` : "");
      if (firstActiveMark) {
        firstActiveMark.mark.scrollIntoView({ behavior: "smooth", block: "center" });
      }
      return;
    }
  }

  const doc = state.docs[state.activeDocId];
  if (!doc) {
    docViewer.textContent = "Chưa có tài liệu nào được chọn.";
    highlightInfo.textContent = "Chưa có trích dẫn đang chọn";
    return;
  }

  const spans = [];
  for (const cit of state.activeCitations) {
    if (cit.doc_id !== doc.doc_id) continue;
    const start =
      typeof cit.global_start_char === "number" ? cit.global_start_char : cit.start_char;
    const end = typeof cit.global_end_char === "number" ? cit.global_end_char : cit.end_char;
    if (typeof start === "number" && typeof end === "number" && end > start) {
      spans.push({
        start,
        end,
        citationId: cit.citation_id,
        parentStart: cit.start_char,
        parentEnd: cit.end_char,
        hierarchyPath: cit.hierarchy_path || "",
        pageNo: cit.page_no || 1,
        active: !selected || selected.citation_id === cit.citation_id,
      });
    }
  }

  const { firstActiveMark, totalChars } = renderTextWithYellowSpans(doc.content, spans);
  if (firstActiveMark) {
    const { mark, sp } = firstActiveMark;
    highlightInfo.textContent =
      `Đang tô sáng [${sp.citationId}] · ` +
      `Parent (${sp.parentStart}, ${sp.parentEnd}) · ` +
      `Toàn văn (${sp.start}, ${sp.end}) · Trang ${sp.pageNo}` +
      (sp.hierarchyPath ? ` · ${sp.hierarchyPath}` : "");
    mark.scrollIntoView({ behavior: "smooth", block: "center" });
  } else {
    highlightInfo.textContent = `${doc.title} (${doc.doc_id}) · ${totalChars} ký tự`;
  }
}

async function focusCitation(citation) {
  state.selectedCitation = citation;
  await ensureParentLoaded(citation.parent_id);
  await loadDocument(citation.doc_id);
  document.querySelectorAll(".citation-card").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.citationId) === citation.citation_id);
  });
}

function renderAnswerWithClickableCitations(container, text, citations) {
  container.innerHTML = "";
  const byId = new Map(citations.map((c) => [c.citation_id, c]));
  const regex = /\[(\d+)\]/g;
  let lastIndex = 0;
  let match;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      container.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
    }
    const cid = Number(match[1]);
    const cit = byId.get(cid);
    if (cit) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "inline-cit";
      btn.textContent = `[${cid}]`;
      btn.title = `${cit.hierarchy_path || cit.doc_id} (${cit.start_char}–${cit.end_char})`;
      btn.addEventListener("click", () => focusCitation(cit));
      container.appendChild(btn);
    } else {
      container.appendChild(document.createTextNode(match[0]));
    }
    lastIndex = match.index + match[0].length;
  }
  if (lastIndex < text.length) {
    container.appendChild(document.createTextNode(text.slice(lastIndex)));
  }
}

function clearEmptyState() {
  const empty = messagesEl.querySelector(".empty-state");
  if (empty) empty.remove();
}

function appendUserMessage(question) {
  clearEmptyState();
  const div = document.createElement("div");
  div.className = "msg msg-user";
  div.textContent = question;
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function createAssistantMessageCard() {
  const card = document.createElement("div");
  card.className = "msg msg-assistant";

  const meta = document.createElement("div");
  meta.className = "msg-meta";

  const badge = document.createElement("span");
  badge.className = "route-badge route-rag";
  badge.textContent = "Đang truy hồi...";

  const telemetry = document.createElement("span");
  telemetry.className = "telemetry";

  meta.appendChild(badge);
  meta.appendChild(telemetry);

  const body = document.createElement("div");
  body.className = "answer-body";

  const citContainer = document.createElement("div");
  citContainer.className = "citation-cards";

  const feedbackBar = document.createElement("div");
  feedbackBar.className = "feedback-bar";
  feedbackBar.hidden = true;

  card.appendChild(meta);
  card.appendChild(body);
  card.appendChild(citContainer);
  card.appendChild(feedbackBar);
  messagesEl.appendChild(card);
  messagesEl.scrollTop = messagesEl.scrollHeight;

  return { card, badge, telemetry, body, citContainer, feedbackBar };
}

function mountFeedbackControls(container, traceId) {
  container.innerHTML = "";
  container.hidden = false;

  const actions = document.createElement("div");
  actions.className = "feedback-actions";

  const upBtn = document.createElement("button");
  upBtn.type = "button";
  upBtn.className = "fb-btn";
  upBtn.textContent = "👍 Hữu ích";

  const downBtn = document.createElement("button");
  downBtn.type = "button";
  downBtn.className = "fb-btn";
  downBtn.textContent = "👎 Chưa tốt";

  const statusText = document.createElement("span");
  statusText.className = "telemetry";

  async function sendFeedback(helpful) {
    upBtn.disabled = true;
    downBtn.disabled = true;
    try {
      const res = await fetch("/api/v1/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ trace_id: traceId, helpful }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      if (helpful) {
        upBtn.classList.add("selected-up");
        statusText.textContent = "Đã ghi nhận phản hồi 👍";
      } else {
        downBtn.classList.add("selected-down");
        statusText.textContent = "Đã ghi nhận phản hồi 👎";
      }
    } catch (err) {
      upBtn.disabled = false;
      downBtn.disabled = false;
      statusText.textContent = `Lỗi gửi phản hồi: ${err.message}`;
    }
  }

  upBtn.addEventListener("click", () => sendFeedback(true));
  downBtn.addEventListener("click", () => sendFeedback(false));

  actions.appendChild(upBtn);
  actions.appendChild(downBtn);
  actions.appendChild(statusText);

  const traceTag = document.createElement("span");
  traceTag.className = "trace-tag";
  traceTag.textContent = `trace:${traceId.slice(0, 10)}`;

  container.appendChild(actions);
  container.appendChild(traceTag);
}

async function askStreaming(question) {
  appendUserMessage(question);
  const ui = createAssistantMessageCard();
  submitBtn.disabled = true;

  let streamedText = "";
  let citations = [];
  const mode = modeSelect.value || "auto_router";

  try {
    const res = await fetch("/api/v1/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, mode }),
    });
    if (!res.ok || !res.body) {
      const errData = await res.json().catch(() => ({}));
      const detail = errData?.detail ? `: ${errData.detail}` : "";
      throw new Error(`Lỗi máy chủ (${res.status})${detail}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const handleBlock = async (block) => {
      let eventName = "message";
      const dataLines = [];
      for (const rawLine of block.split(/\r?\n/)) {
        if (rawLine.startsWith("event:")) {
          eventName = rawLine.slice(6).trim();
        } else if (rawLine.startsWith("data:")) {
          dataLines.push(rawLine.slice(5).trim());
        }
      }
      if (!dataLines.length) return;
      let payload;
      try {
        payload = JSON.parse(dataLines.join("\n"));
      } catch {
        return;
      }

      if (eventName === "status") {
        if (payload.route) {
          setRouteBadge(ui.badge, payload.route);
        }
        ui.telemetry.textContent = `Trạng thái: ${payload.stage} · ${payload.reason}`;
      } else if (eventName === "sources") {
        for (const src of payload.sources || []) {
          state.parentsById[src.parent_id] = src;
        }
        ui.telemetry.textContent =
          `Tìm thấy ${(payload.sources || []).length} nguồn · ` +
          `max_rerank=${Number(payload.max_rerank_score || 0).toFixed(2)}`;
      } else if (eventName === "token") {
        streamedText += payload.delta;
        ui.body.textContent = streamedText;
        messagesEl.scrollTop = messagesEl.scrollHeight;
      } else if (eventName === "citations") {
        citations = payload.citations || [];
        state.activeCitations = citations;
        state.selectedCitation = citations[0] || null;
      } else if (eventName === "done") {
        const lat = payload.latency_ms || {};
        setRouteBadge(ui.badge, payload.route_used, lat.total_ms);
        const confPct = Math.round((payload.confidence || 0) * 100);
        ui.telemetry.textContent =
          `Tin cậy: ${confPct}% · Retrieve ${lat.retrieve_ms ?? 0}ms · ` +
          `Rerank ${lat.rerank_ms ?? 0}ms · ` +
          (payload.route_used === "extractive"
            ? `Extractive ${lat.extractive_qa_ms ?? 0}ms`
            : `LLM ${lat.llm_generate_ms ?? 0}ms · Ground ${lat.span_grounding_ms ?? 0}ms`);

        renderAnswerWithClickableCitations(ui.body, payload.answer || streamedText, citations);
        ui.citContainer.innerHTML = "";
        for (const cit of citations) {
          const cardBtn = document.createElement("button");
          cardBtn.type = "button";
          cardBtn.className = "citation-card";
          cardBtn.dataset.citationId = String(cit.citation_id);
          cardBtn.textContent =
            `[${cit.citation_id}] ${cit.hierarchy_path || cit.doc_id} ` +
            `(Tr.${cit.page_no || 1} · ${cit.start_char}–${cit.end_char})`;
          cardBtn.addEventListener("click", () => focusCitation(cit));
          ui.citContainer.appendChild(cardBtn);
        }

        if (payload.trace_id) {
          mountFeedbackControls(ui.feedbackBar, payload.trace_id);
        }

        if (citations.length > 0) {
          await focusCitation(citations[0]);
        } else {
          state.activeCitations = [];
          state.selectedCitation = null;
          renderSourceViewer();
        }
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() || "";
      for (const part of parts) {
        if (part.trim()) {
          await handleBlock(part);
        }
      }
    }
    if (buffer.trim()) {
      await handleBlock(buffer);
    }
  } catch (err) {
    setRouteBadge(ui.badge, "abstain");
    ui.body.textContent = `Đã xảy ra lỗi khi gọi API: ${err.message}`;
    showToast(`⚠️ Lỗi truy vấn API: ${err.message}`, true);
  } finally {
    submitBtn.disabled = false;
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }
}

async function openDatasetsLibrary() {
  if (!datasetsModal || !datasetsListEl) return;
  datasetsListEl.textContent = "Đang kiểm tra các bộ dữ liệu trên máy...";
  datasetsModal.showModal();
  try {
    const res = await fetch("/api/v1/datasets");
    const items = await res.json();
    if (!res.ok || !Array.isArray(items)) {
      throw new Error(`HTTP ${res.status}`);
    }
    datasetsListEl.innerHTML = "";
    for (const ds of items) {
      const card = document.createElement("div");
      card.className = ds.available ? "dataset-card" : "dataset-card unavailable";

      const info = document.createElement("div");
      info.className = "dataset-info";

      const title = document.createElement("div");
      title.className = "dataset-name";
      title.textContent = ds.name;

      const meta = document.createElement("div");
      meta.className = "dataset-meta";
      meta.textContent = `${ds.num_items_hint} · Mặc định nạp ${ds.default_max_docs} mục`;

      const desc = document.createElement("div");
      desc.className = "dataset-desc";
      desc.textContent = ds.description;

      info.appendChild(title);
      info.appendChild(meta);
      info.appendChild(desc);

      const loadBtn = document.createElement("button");
      loadBtn.type = "button";
      loadBtn.className = ds.available ? "btn-primary btn-compact" : "btn-secondary btn-compact";
      loadBtn.disabled = !ds.available;
      loadBtn.textContent = ds.available ? "Nạp ngay" : "Chưa tải";
      loadBtn.addEventListener("click", async () => {
        loadBtn.disabled = true;
        loadBtn.textContent = "Đang nạp...";
        try {
          const loadRes = await fetch("/api/v1/datasets/load", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              dataset_id: ds.dataset_id,
              max_docs: ds.default_max_docs,
              replace_existing: Boolean(replaceExistingCheckbox?.checked),
            }),
          });
          const loaded = await loadRes.json().catch(() => ({}));
          if (!loadRes.ok) {
            throw new Error(loaded.detail || `HTTP ${loadRes.status}`);
          }
          datasetsModal.close();
          state.docs = {};
          state.parentsById = {};
          await fetchHealth();
          await fetchDocuments(loaded.first_doc_id, true);
          await fetchSuggestedQuestions();
          showToast(
            `Đã nạp "${ds.name}": ${loaded.documents_loaded} tài liệu · ` +
              `${loaded.sample_questions_added} câu hỏi mẫu mới đã hiển thị bên trái!`
          );
        } catch (err) {
          showToast(`Lỗi nạp bộ dữ liệu: ${err.message}`, true);
          loadBtn.disabled = false;
          loadBtn.textContent = "Nạp ngay";
        }
      });

      card.appendChild(info);
      card.appendChild(loadBtn);
      datasetsListEl.appendChild(card);
    }
  } catch (err) {
    datasetsListEl.textContent = `Không tải được danh sách bộ dữ liệu: ${err.message}`;
  }
}

qaForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = questionInput.value.trim();
  if (!q) return;
  questionInput.value = "";
  await askStreaming(q);
});

if (shufflePromptsBtn) {
  shufflePromptsBtn.addEventListener("click", () => {
    state.promptPageOffset += 4;
    renderSuggestedQuestions();
  });
}

if (docFilterInput) {
  docFilterInput.addEventListener("input", () => renderDocumentList());
}

if (clearDocsBtn) {
  clearDocsBtn.addEventListener("click", () => clearAllDocuments());
}

docSelect.addEventListener("change", async () => {
  state.selectedCitation = null;
  setViewerMode("full");
  const nextId = docSelect.value;
  await loadDocument(nextId, false, true);
  await fetchSuggestedQuestions(nextId);
});

viewFullBtn.addEventListener("click", () => {
  setViewerMode("full");
  renderSourceViewer();
});

viewParentBtn.addEventListener("click", () => {
  setViewerMode("parent");
  renderSourceViewer();
});

if (openDatasetsBtn) {
  openDatasetsBtn.addEventListener("click", () => openDatasetsLibrary());
}
if (closeDatasetsBtn) {
  closeDatasetsBtn.addEventListener("click", () => datasetsModal.close());
}
if (cancelDatasetsBtn) {
  cancelDatasetsBtn.addEventListener("click", () => datasetsModal.close());
}

uploadFileBtn.addEventListener("click", () => uploadFileInput.click());

uploadFileInput.addEventListener("change", async () => {
  const file = uploadFileInput.files?.[0];
  if (!file) return;
  uploadFileBtn.disabled = true;
  uploadFileBtn.textContent = "Đang lập chỉ mục...";
  try {
    const formData = new FormData();
    formData.append("file", file);
    const res = await fetch("/api/v1/ingest", { method: "POST", body: formData });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }
    await fetchHealth();
    await fetchDocuments(data.doc_id, true);
    await fetchSuggestedQuestions(data.doc_id);
    const batchCount = Number(data.batch_documents_loaded || 1);
    const addedQ = Number(data.sample_questions_added || 0);
    if (batchCount > 1) {
      showToast(
        `Đã nạp ${batchCount} tài liệu từ "${file.name}" và thêm ${addedQ} câu hỏi gợi ý bên trái!`
      );
    } else {
      showToast(
        `Đã nạp "${data.title}" (${data.num_parents} parents, ${data.num_children} chunks)` +
          (addedQ > 0 ? ` · +${addedQ} câu hỏi gợi ý mới bên trái!` : "!")
      );
    }
  } catch (err) {
    showToast(`Không thể nạp tệp "${file.name}": ${err.message}`, true);
  } finally {
    uploadFileInput.value = "";
    uploadFileBtn.disabled = false;
    uploadFileBtn.textContent = "↑ Upload PDF / DOCX / MD / JSONL";
  }
});

openIngestBtn.addEventListener("click", () => ingestModal.showModal());
closeIngestBtn.addEventListener("click", () => ingestModal.close());
cancelIngestBtn.addEventListener("click", () => ingestModal.close());

ingestForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const submitIngestBtn = ingestForm.querySelector('button[type="submit"]');
  if (submitIngestBtn) submitIngestBtn.disabled = true;
  try {
    const payload = {
      doc_id: document.getElementById("ingest-doc-id").value.trim(),
      title: document.getElementById("ingest-title").value.trim(),
      content: document.getElementById("ingest-content").value,
    };
    const res = await fetch("/api/documents/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      const created = await res.json();
      ingestModal.close();
      ingestForm.reset();
      await fetchHealth();
      await fetchDocuments(created.doc_id, true);
      await fetchSuggestedQuestions(created.doc_id);
      showToast(`Đã lập chỉ mục "${created.title}" và cập nhật câu hỏi gợi ý bên trái!`);
    } else {
      const err = await res.json().catch(() => ({}));
      showToast(`Lỗi lập chỉ mục: ${err.detail || res.status}`, true);
    }
  } catch (err) {
    showToast(`Lỗi kết nối khi lập chỉ mục: ${err.message}`, true);
  } finally {
    if (submitIngestBtn) submitIngestBtn.disabled = false;
  }
});

(async function init() {
  await fetchHealth();
  await fetchDocuments();
  await fetchSuggestedQuestions(state.activeDocId);
})();
