"use strict";

const state = {
  docs: {},
  parentsById: {},
  activeDocId: null,
  activeCitations: [],
  selectedCitation: null,
  viewerMode: "full", // "full" | "parent"
};

const healthPill = document.getElementById("health-pill");
const toastBanner = document.getElementById("toast-banner");
const docSelect = document.getElementById("doc-select");
const docViewer = document.getElementById("doc-viewer");
const highlightInfo = document.getElementById("highlight-info");
const messagesEl = document.getElementById("messages");
const qaForm = document.getElementById("qa-form");
const questionInput = document.getElementById("question-input");
const modeSelect = document.getElementById("mode-select");
const submitBtn = document.getElementById("submit-btn");

const viewFullBtn = document.getElementById("view-full-btn");
const viewParentBtn = document.getElementById("view-parent-btn");

const uploadFileInput = document.getElementById("upload-file-input");
const uploadFileBtn = document.getElementById("upload-file-btn");

const ingestModal = document.getElementById("ingest-modal");
const openIngestBtn = document.getElementById("open-ingest-btn");
const closeIngestBtn = document.getElementById("close-ingest-btn");
const cancelIngestBtn = document.getElementById("cancel-ingest-btn");
const ingestForm = document.getElementById("ingest-form");

function showToast(message, isError = false) {
  toastBanner.textContent = message;
  toastBanner.className = isError ? "toast-banner error" : "toast-banner";
  toastBanner.hidden = false;
  window.clearTimeout(showToast._timer);
  showToast._timer = window.setTimeout(() => {
    toastBanner.hidden = true;
  }, 5000);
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

async function fetchDocuments(selectDocId = null) {
  try {
    const res = await fetch("/api/documents");
    const docs = await res.json().catch(() => null);
    if (!res.ok || !Array.isArray(docs)) {
      const detail = docs && typeof docs.detail === "string" ? docs.detail : `HTTP ${res.status}`;
      throw new Error(detail);
    }
    docSelect.innerHTML = "";
    for (const d of docs) {
      const opt = document.createElement("option");
      opt.value = d.doc_id;
      opt.textContent = `${d.title} (${d.doc_id})`;
      docSelect.appendChild(opt);
    }
    const targetId = selectDocId || (docs[0] ? docs[0].doc_id : null);
    if (targetId) {
      docSelect.value = targetId;
      await loadDocument(targetId, true);
    } else {
      docViewer.textContent = "Chưa có tài liệu nào được lập chỉ mục.";
    }
  } catch (err) {
    docViewer.textContent = `Không tải được danh sách tài liệu: ${err.message}`;
    showToast(`Không tải được danh sách tài liệu: ${err.message}`, true);
  }
}

async function loadDocument(docId, forceReload = false) {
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
  renderSourceViewer();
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

  if (state.viewerMode === "parent" && selected) {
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
    highlightInfo.textContent = `${doc.title} · ${totalChars} ký tự`;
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
      throw new Error(`Lỗi máy chủ (${res.status})`);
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
  } finally {
    submitBtn.disabled = false;
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }
}

qaForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = questionInput.value.trim();
  if (!q) return;
  questionInput.value = "";
  await askStreaming(q);
});

document.querySelectorAll(".quick-prompts .chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (submitBtn.disabled) return;
    const q = btn.dataset.question;
    if (q) askStreaming(q);
  });
});

docSelect.addEventListener("change", () => {
  loadDocument(docSelect.value);
});

viewFullBtn.addEventListener("click", () => {
  state.viewerMode = "full";
  viewFullBtn.classList.add("active");
  viewParentBtn.classList.remove("active");
  renderSourceViewer();
});

viewParentBtn.addEventListener("click", () => {
  state.viewerMode = "parent";
  viewParentBtn.classList.add("active");
  viewFullBtn.classList.remove("active");
  renderSourceViewer();
});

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
    showToast(
      `Đã nạp "${data.title}" (${data.num_parents} parents, ${data.num_children} child chunks).`
    );
    await fetchHealth();
    await fetchDocuments(data.doc_id);
  } catch (err) {
    showToast(`Không thể nạp tệp "${file.name}": ${err.message}`, true);
  } finally {
    uploadFileInput.value = "";
    uploadFileBtn.disabled = false;
    uploadFileBtn.textContent = "↑ Upload PDF / DOCX / MD";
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
      showToast(`Đã lập chỉ mục tài liệu "${created.title}".`);
      await fetchHealth();
      await fetchDocuments(created.doc_id);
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
})();
