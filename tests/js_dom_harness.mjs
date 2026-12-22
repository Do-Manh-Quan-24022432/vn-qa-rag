// Bộ kiểm thử E2E thực thi trực tiếp app/static/app.js trên Node V8 nối tới Uvicorn thật.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const baseUrl = (process.argv[2] || "").replace(/\/+$/, "");
assert.ok(baseUrl.startsWith("http"), "Thiếu baseUrl Uvicorn (vd: http://127.0.0.1:18080)");

const rootDir = process.cwd();
const htmlSource = fs.readFileSync(path.join(rootDir, "app/static/index.html"), "utf8");
const jsSource = fs.readFileSync(path.join(rootDir, "app/static/app.js"), "utf8");

class MiniTextNode {
  constructor(text) {
    this.nodeType = 3;
    this._text = String(text ?? "");
    this.parentNode = null;
  }
  get textContent() {
    return this._text;
  }
  set textContent(v) {
    this._text = String(v ?? "");
  }
}

class MiniFragment {
  constructor() {
    this.nodeType = 11;
    this.children = [];
  }
  appendChild(node) {
    if (node instanceof MiniFragment) {
      for (const ch of [...node.children]) {
        this.appendChild(ch);
      }
      node.children = [];
      return node;
    }
    this.children.push(node);
    return node;
  }
}

function matchesSelector(el, selector) {
  if (!el || el.nodeType !== 1) return false;
  const s = selector.trim();
  if (s.startsWith("#")) {
    return el.id === s.slice(1);
  }
  if (s.startsWith(".")) {
    return s
      .slice(1)
      .split(".")
      .every((c) => el.classList.contains(c));
  }
  const attrMatch = /^([a-z0-9-]+)\[([a-z0-9-]+)="([^"]+)"\]$/i.exec(s);
  if (attrMatch) {
    const [, tag, attr, val] = attrMatch;
    return el.tagName === tag.toUpperCase() && String(el[attr] ?? "") === val;
  }
  if (s.includes(".")) {
    const [tag, ...classes] = s.split(".");
    return (
      el.tagName === tag.toUpperCase() &&
      classes.every((c) => el.classList.contains(c))
    );
  }
  return el.tagName === s.toUpperCase();
}

class MiniElement {
  constructor(tagName, attrs = {}, ownerDoc = null) {
    this.nodeType = 1;
    this.tagName = String(tagName || "div").toUpperCase();
    this.ownerDocument = ownerDoc;
    this.parentNode = null;
    this.children = [];
    this.dataset = {};
    this.style = {};
    this.listeners = new Map();
    this._classes = [];
    this.id = attrs.id || "";
    this.type = attrs.type || "";
    this.value = attrs.value || "";
    this.checked = Boolean(attrs.checked);
    this.disabled = Boolean(attrs.disabled);
    this.hidden = Boolean(attrs.hidden);
    this.open = false;
    this.files = [];
    this.scrollTop = 0;
    this.scrollHeight = 0;
    if (attrs.className) {
      this.className = attrs.className;
    }

    const self = this;
    this.classList = {
      add(...names) {
        for (const n of names) {
          if (n && !self._classes.includes(n)) self._classes.push(n);
        }
      },
      remove(...names) {
        self._classes = self._classes.filter((c) => !names.includes(c));
      },
      contains(name) {
        return self._classes.includes(name);
      },
      toggle(name, force) {
        const shouldAdd = force === undefined ? !self._classes.includes(name) : Boolean(force);
        if (shouldAdd) {
          if (!self._classes.includes(name)) self._classes.push(name);
          return true;
        }
        self._classes = self._classes.filter((c) => c !== name);
        return false;
      },
    };
  }

  get className() {
    return this._classes.join(" ");
  }

  set className(v) {
    this._classes = String(v || "")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
  }

  get textContent() {
    return this.children.map((c) => c.textContent).join("");
  }

  set textContent(v) {
    const str = String(v ?? "");
    this.children = str ? [new MiniTextNode(str)] : [];
  }

  get innerHTML() {
    return this.textContent;
  }

  set innerHTML(v) {
    const str = String(v ?? "");
    this.children = str ? [new MiniTextNode(str)] : [];
  }

  appendChild(node) {
    if (node instanceof MiniFragment) {
      for (const ch of [...node.children]) {
        this.appendChild(ch);
      }
      node.children = [];
      return node;
    }
    if (node.parentNode && Array.isArray(node.parentNode.children)) {
      node.parentNode.children = node.parentNode.children.filter((x) => x !== node);
    }
    node.parentNode = this;
    this.children.push(node);
    if (node.id && this.ownerDocument) {
      this.ownerDocument.elementsById.set(node.id, node);
    }
    return node;
  }

  remove() {
    if (this.parentNode) {
      this.parentNode.children = this.parentNode.children.filter((x) => x !== this);
      this.parentNode = null;
    }
  }

  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }

  async dispatchAsync(type, extra = {}) {
    const handlers = this.listeners.get(type) || [];
    const ev = {
      type,
      target: this,
      currentTarget: this,
      defaultPrevented: false,
      preventDefault() {
        this.defaultPrevented = true;
      },
      stopPropagation() {},
      ...extra,
    };
    for (const fn of handlers) {
      await fn(ev);
    }
    return ev;
  }

  click() {
    return this.dispatchAsync("click");
  }

  showModal() {
    this.open = true;
  }

  close() {
    this.open = false;
  }

  reset() {
    for (const el of this.querySelectorAll("input")) el.value = "";
    for (const el of this.querySelectorAll("textarea")) el.value = "";
  }

  scrollIntoView() {}

  querySelectorAll(selector) {
    const found = [];
    const visit = (node) => {
      for (const ch of node.children || []) {
        if (ch.nodeType === 1) {
          if (matchesSelector(ch, selector)) found.push(ch);
          visit(ch);
        }
      }
    };
    visit(this);
    return found;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
}

class MiniDocument {
  constructor(html) {
    this.elementsById = new Map();
    this.body = new MiniElement("body", {}, this);
    const tagRe = /<([a-z0-9-]+)\b([^>]*)>/gi;
    let m;
    while ((m = tagRe.exec(html)) !== null) {
      const [, tag, rawAttrs] = m;
      const idMatch = /\bid="([^"]+)"/i.exec(rawAttrs);
      if (!idMatch) continue;
      const classMatch = /\bclass="([^"]+)"/i.exec(rawAttrs);
      const typeMatch = /\btype="([^"]+)"/i.exec(rawAttrs);
      const el = new MiniElement(
        tag,
        {
          id: idMatch[1],
          className: classMatch ? classMatch[1] : "",
          type: typeMatch ? typeMatch[1] : "",
          checked: /\bchecked\b/i.test(rawAttrs),
          hidden: /\bhidden\b/i.test(rawAttrs),
        },
        this
      );
      if (tag.toLowerCase() === "form") {
        const btn = new MiniElement("button", { type: "submit" }, this);
        el.appendChild(btn);
      }
      this.body.appendChild(el);
      this.elementsById.set(el.id, el);
    }
  }

  getElementById(id) {
    return this.elementsById.get(id) || null;
  }

  createElement(tag) {
    return new MiniElement(tag, {}, this);
  }

  createDocumentFragment() {
    return new MiniFragment();
  }

  createTextNode(text) {
    return new MiniTextNode(text);
  }

  querySelectorAll(selector) {
    return this.body.querySelectorAll(selector);
  }

  querySelector(selector) {
    return this.body.querySelector(selector);
  }
}

const doc = new MiniDocument(htmlSource);
const windowListeners = new Map();
let pendingTasks = [];

const fakeWindow = {
  setTimeout: (fn, ms) => setTimeout(fn, Math.min(ms || 0, 20)),
  clearTimeout: (id) => clearTimeout(id),
  addEventListener(type, fn) {
    if (!windowListeners.has(type)) windowListeners.set(type, []);
    windowListeners.get(type).push(fn);
  },
  async dispatchWindowEvent(type, payload) {
    for (const fn of windowListeners.get(type) || []) {
      await fn(payload);
    }
  },
};

async function wrappedFetch(input, init) {
  const url = typeof input === "string" && input.startsWith("/") ? `${baseUrl}${input}` : input;
  const p = fetch(url, init);
  pendingTasks.push(p);
  return p;
}

async function flushNetwork(rounds = 6) {
  for (let i = 0; i < rounds; i++) {
    const batch = pendingTasks;
    pendingTasks = [];
    if (batch.length) {
      await Promise.allSettled(batch);
    }
    await new Promise((r) => setTimeout(r, 15));
  }
}

const sandbox = {
  window: fakeWindow,
  document: doc,
  fetch: wrappedFetch,
  FormData,
  Blob,
  File,
  URLSearchParams,
  TextDecoder,
  console,
  setTimeout: fakeWindow.setTimeout,
  clearTimeout: fakeWindow.clearTimeout,
};

// Thực thi nguyên bản app/static/app.js
vm.runInNewContext(jsSource, sandbox, { filename: "app/static/app.js" });
await flushNetwork(10);

// 1. Khởi tạo ban đầu phải có Quy chế mẫu & câu hỏi gợi ý
const healthPill = doc.getElementById("health-pill");
const docCountBadge = doc.getElementById("doc-count-badge");
const docListEl = doc.getElementById("doc-list");
const docViewer = doc.getElementById("doc-viewer");
const quickPromptsEl = doc.getElementById("quick-prompts");
const toastBanner = doc.getElementById("toast-banner");

assert.equal(healthPill.classList.contains("ok"), true, "Health pill chưa chuyển sang trạng thái OK");
assert.equal(docCountBadge.textContent, "1", "Số tài liệu khởi tạo phải bằng 1");
assert.ok(docViewer.textContent.includes("QUY CHẾ"), "DocViewer chưa hiển thị quy chế mẫu");
assert.ok(quickPromptsEl.children.length >= 3, "Thiếu chip câu hỏi gợi ý ban đầu");

// 2. Dán văn xuôi tự do qua form #ingest-form -> phải xuất hiện tài liệu mới & đổi ngay câu hỏi gợi ý
doc.getElementById("ingest-doc-id").value = "thong_bao_hoc_phi";
doc.getElementById("ingest-title").value = "Thông báo Học phí 2026";
doc.getElementById("ingest-content").value =
  "Học phí học kỳ hè năm 2026 là 620.000 đồng một tín chỉ đối với hệ chuẩn.";
await doc.getElementById("ingest-form").dispatchAsync("submit");
await flushNetwork(8);

assert.equal(docCountBadge.textContent, "2", "Nạp Markdown xong phải có 2 tài liệu");
assert.ok(
  docViewer.textContent.includes("620.000 đồng"),
  "DocViewer chưa chuyển sang tài liệu vừa nạp"
);
const firstPromptAfterIngest = quickPromptsEl.children[0]?.dataset?.question || "";
assert.ok(
  firstPromptAfterIngest.toLowerCase().includes("học phí học kỳ hè"),
  `Câu hỏi gợi ý đầu tiên chưa đồng bộ theo tài liệu mới: ${firstPromptAfterIngest}`
);

// 3. Click đổi qua lại giữa các tài liệu ở Kho dữ liệu -> câu hỏi gợi ý bên trái phải đổi theo
const docItems = docListEl.querySelectorAll(".doc-item-btn");
assert.equal(docItems.length, 2);
const tinyDocBtn = docItems.find((b) => b.title.includes("quy_che_dao_tao_mau"));
const proseDocBtn = docItems.find((b) => b.title.includes("thong_bao_hoc_phi"));
assert.ok(tinyDocBtn && proseDocBtn, "Không tìm thấy nút chọn từng tài liệu trong doc-list");

await tinyDocBtn.click();
await flushNetwork(6);
assert.ok(
  (quickPromptsEl.children[0]?.dataset?.question || "").includes("phúc khảo"),
  "Khi chọn lại Quy chế mẫu, câu hỏi gợi ý chưa quay về Quy chế mẫu"
);

await proseDocBtn.click();
await flushNetwork(6);
assert.ok(
  (quickPromptsEl.children[0]?.dataset?.question || "").toLowerCase().includes("học phí học kỳ hè"),
  "Khi chọn lại Thông báo Học phí, câu hỏi gợi ý chưa đồng bộ theo"
);

// 4. Bấm trực tiếp vào chip câu hỏi gợi ý -> chạy SSE 5 event & tô sáng <mark> vàng đúng con số
await quickPromptsEl.children[0].click();
await flushNetwork(12);

const assistantCards = doc.getElementById("messages").querySelectorAll(".msg-assistant");
assert.equal(assistantCards.length, 1, "Chưa render thẻ trả lời của Assistant");
assert.ok(
  assistantCards[0].textContent.includes("620.000 đồng"),
  `Câu trả lời SSE không chứa đáp án mong đợi: ${assistantCards[0].textContent}`
);
const activeMarks = docViewer.querySelectorAll("mark.active");
assert.ok(activeMarks.length >= 1, "DocViewer chưa tô sáng thẻ <mark class='citation-mark active'>");
assert.ok(
  activeMarks[0].textContent.includes("620.000 đồng"),
  `Đoạn tô sáng vàng bị lệch span: ${activeMarks[0].textContent}`
);

// 5. Upload tệp .jsonl nhiều bản ghi qua #upload-file-input
const jsonlContent =
  JSON.stringify({
    sample_id: "e2e_1",
    question: "Thời hạn nộp báo cáo kiểm toán là bao nhiêu ngày?",
    ground_truth_contexts: ["Thời hạn nộp báo cáo kiểm toán là 90 ngày kể từ ngày kết thúc năm."],
    ground_truth_answer: "90 ngày",
    question_type: "factoid",
    is_unanswerable: false,
  }) +
  "\n" +
  JSON.stringify({
    sample_id: "e2e_2",
    question: "Thời hạn lưu trữ chứng từ kế toán tối thiểu bao nhiêu năm?",
    ground_truth_contexts: ["Chứng từ kế toán phải lưu trữ tối thiểu 10 năm theo quy định."],
    ground_truth_answer: "10 năm",
    question_type: "factoid",
    is_unanswerable: false,
  }) +
  "\n";
const uploadInput = doc.getElementById("upload-file-input");
uploadInput.files = [new File([jsonlContent], "batch_e2e.jsonl", { type: "application/jsonl" })];
await uploadInput.dispatchAsync("change");
await flushNetwork(8);
assert.equal(docCountBadge.textContent, "4", "Upload JSONL 2 mẫu xong phải có tổng 4 tài liệu");
assert.ok(
  toastBanner.textContent.includes("2 tài liệu"),
  `Toast chưa báo tổng số tài liệu nạp theo lô: ${toastBanner.textContent}`
);

// 6. Kiểm chứng bẫy lỗi JS runtime hiển thị banner đỏ ngay trên màn hình
await fakeWindow.dispatchWindowEvent("error", {
  message: "SimulatedNullReference",
  lineno: 99,
});
assert.equal(toastBanner.hidden, false);
assert.equal(toastBanner.classList.contains("error"), true);
assert.ok(toastBanner.textContent.includes("SimulatedNullReference"));

// 7. Bấm nút Xóa hết (#clear-docs-btn) -> kho về 0 tài liệu và xóa sạch câu hỏi gợi ý cũ
await doc.getElementById("clear-docs-btn").click();
await flushNetwork(6);
assert.equal(docCountBadge.textContent, "0", "Xóa hết xong số tài liệu phải về 0");
assert.equal(quickPromptsEl.children.length, 0, "Xóa hết xong danh sách chip gợi ý phải trống");

console.log("FRONTEND_E2E_OK");
