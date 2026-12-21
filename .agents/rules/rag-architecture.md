---
trigger: glob
globs: "src/ingestion/**, src/retrieval/**, src/generation/**, src/observability/**, app/**, configs/**"
description: Khóa cứng kiến trúc Combo 1 Production và các bất biến an toàn sản xuất (Docling + SQLite Parent-Child nguyên tử, Retrieval 3 tầng Qdrant/BM25/RRF/Sigmoid-Reranker, Cascade Smart Router + Span Grounding chống trích dẫn ma, FastAPI SSE 5 event, UI Proxy & Langfuse).
---

# Luật Chuyên biệt: Kiến trúc Combo 1 Production & An toàn Vận hành

Áp dụng tự động cho toàn bộ mã nguồn trong `src/ingestion/`, `src/retrieval/`, `src/generation/`, `src/observability/`, `app/` và `configs/`.

## 1. Tầng Ingestion & SQLite Parent Docstore (`src/ingestion/`)

- Tách biệt hoàn toàn với vector database và LLM; chuẩn hóa Unicode NFC ngay tại biên đầu vào.
- **Docling & Bảo toàn Bảng biểu tuyệt đối**:
  - Bảo toàn nguyên vẹn bảng Markdown (header, dòng phân cách `|---|`, toàn bộ hàng dữ liệu) và giữ chú thích bảng (`table_caption`, ví dụ `Bảng 1: ...`) đi kèm bảng trong cùng `ParentChunk`.
  - **Tuyệt đối không** cắt ngang bảng trong `ParentChunk`. Nếu bảng lớn hơn `child_chunk_size`, chỉ tách `ChildChunk` theo ranh giới hàng kèm lặp lại `table_caption` + header bảng.
  - Phải xử lý an toàn bảng 0 dòng dữ liệu (chỉ có header + separator) và hàng bảng có ô trống `| | |` (không văng `IndexError`, không chọn ô rỗng làm bằng chứng trích dẫn).
- **Phân cấp Pháp luật Việt Nam & Metadata bắt buộc**:
  - Phân tích đủ 7 tầng pháp điển `Phần > Chương > Mục > Tiểu mục > Điều > Khoản > Điểm` (kèm `Phụ lục`) thành `hierarchy_path`.
  - Mọi `Combo1ParentChunk` và `Combo1ChildChunk` BẮT BUỘC lưu đủ: `parent_id`, `doc_id`, `hierarchy_path`, `page_no` (1-indexed), `has_table`, và tọa độ chính xác `(start_char, end_char)` khớp 100% `document.markdown_content[start_char:end_char]`.
- **SQLite Parent Docstore bền vững & Nguyên tử (`data/processed/docstore.db`)**:
  - Bật `PRAGMA journal_mode=WAL`, `PRAGMA busy_timeout=5000` và khóa `threading.RLock`.
  - Lưu cả bảng `documents` và `parent_chunks`; cập nhật tài liệu qua `replace_document(doc, parents)` trong **đúng 1 transaction nguyên tử** để tự động hydrate lại toàn bộ trạng thái khi máy chủ khởi động lại.

## 2. Tầng Retrieval 3 Tầng & Hiệu chuẩn Reranker (`src/retrieval/`)

Mọi siêu tham số nạp từ `configs/rag.yaml` và `configs/retrieval.yaml` (đồng bộ nhất quán giữa hai tệp):

1. **Tầng 1 — Hybrid Candidate Retrieval (Song song Dense + Lexical)**:
   - **Qdrant Dense (`BAAI/bge-m3`)**: Upsert theo lô (`upsert_batch_size`), hỗ trợ `local` / `server`, đóng client an toàn qua `close()` tôn trọng quyền sở hữu (`_owns_client`). Khi nạp lại tài liệu trùng `doc_id`, BẮT BUỘC tính xong vector mới rồi mới gọi `delete_by_doc_id(doc_id)` trước khi upsert để triệt tiêu ghost vectors mà không mất dữ liệu nếu embedder lỗi.
   - **BM25 Tiếng Việt**: Dùng chung bộ tách từ `src/ingestion/text_norm.py`, tráo `_snapshot` nguyên tử dưới `RLock` cho phép đọc đồng thời lock-free, lưu chỉ mục dạng compact JSON.
2. **Tầng 2 — Reciprocal Rank Fusion (RRF)**:
   - Hợp nhất kết quả Dense và BM25 với `rrf_k` từ cấu hình (`k=60`).
3. **Tầng 3 — Cross-Encoder Reranker (`BAAI/bge-reranker-v2-m3`) & Parent Expansion**:
   - **Hiệu chuẩn Sigmoid bắt buộc**: Truyền `nn.Identity()` vào `CrossEncoder` để tắt activation ngầm định (chống double-sigmoid), sau đó chuẩn hóa raw logits qua `_stable_sigmoid` (chống tràn số ở `±1000` và trả `0.0` cho `NaN`/`-inf`) để điểm rerank luôn nằm chuẩn trong `[0.0, 1.0]` khớp với ngưỡng `min_rerank_score`.
   - **Parent Chunk Expansion**: Ánh xạ child hits vượt ngưỡng về `ParentChunk` qua SQLite Docstore, khử trùng lặp theo điểm rerank cao nhất và không trả về nguồn rác dưới ngưỡng lọc.

## 3. Tầng Routing, Generation & Span Grounding (`src/generation/`)

Thực thi **Cascade Smart Router 3 chốt** đọc ngưỡng thống nhất `cfg.early_abstention_threshold` (`generation.router.min_rerank_score`):

1. **Chốt 1 — Early Abstention**: Khi không có `ParentChunk` hoặc `max_rerank_score < min_rerank_score`, từ chối trả lời ngay lập tức (`route="abstain"`).
2. **Chốt 2 — Fast Path PhoBERT Extractive QA**: Áp dụng cho câu hỏi tra cứu đơn (không chứa từ khóa tổng hợp/so sánh và không ở chế độ `rag_only`). Nếu `not is_unanswerable`, `confidence >= extractive_min_confidence` và `0 <= char_start < char_end <= len(parent.text)`, trả ngay đoạn trích nguyên văn kèm `[1]` và tọa độ gốc.
3. **Chốt 3 — Fallback Verifiable LLM + Span Grounding**:
   - LLM client bất đồng bộ (`OpenAICompatibleAsyncLLMClient`) bắt buộc dùng connection pool có timeout, retry/exponential backoff cho lỗi mạng tạm thời (`429`, `5xx`), và bỏ qua an toàn dòng SSE JSON lỗi định dạng.
   - **Span Grounding & Chống Ảo giác nghiêm ngặt (`src/generation/span_grounder.py`, `citation_verifier.py`)**:
     - Phát hiện mọi **trích dẫn ma** (`[0]`, `[99]` vượt ngoài `1..len(parents)`), câu trả lời thiếu trích dẫn nội tuyến, câu hỏi tiền tệ/lệ phí nhưng ngữ cảnh không có đơn vị tiền, hoặc số liệu không xuất hiện trong nguồn được trích dẫn.
     - Khi `abstain_on_invalid_grounding: true` và kết quả kiểm chứng không hợp lệ (`not grounding.is_valid`), BẮT BUỘC chặn câu trả lời ảo giác và chuyển về thông điệp từ chối an toàn (`routing_reason="grounding_verification_failed"`).
   - Cả hai đường `aanswer()` (đồng bộ JSON) và `astream_events()` (SSE) đều phải tôn trọng `mode` (`auto_router` / `extractive_only` / `rag_only`) và bắt ngoại lệ LLM để phục hồi về `abstain` (`routing_reason="llm_stream_error"`) thay vì văng lỗi HTTP 500.

## 4. Tầng Serving, UI Proxy & Observability (`app/`, `src/observability/`)

- **Non-blocking & Bounded Upload**: Mọi endpoint `async def` gọi tác vụ CPU/SQLite/Qdrant/Model phải qua `asyncio.to_thread`; upload tệp đọc theo chunk giới hạn bởi `server.max_upload_size_mb` (vượt ngưỡng trả `413`, sai định dạng/UTF-8 trả `400`, văn bản rỗng/khoảng trắng trả `422`).
- **Chuẩn 5 Event SSE (`/api/v1/query/stream`)**: Luôn phát đúng thứ tự `status` → `sources` → `token` → `citations` → `done` (kể cả khi dừng sớm hoặc gặp lỗi mạng LLM vẫn phải chốt sự kiện `done` kèm `latency_ms` và `trace_id`).
- **UI Proxy (`app/ui.py`)**: Dùng chung `httpx.AsyncClient` khởi tạo trong `lifespan`, dọn dẹp luồng SSE đúng 1 lần (`BackgroundTask` + cờ idempotent) và chuyển mọi `httpx.HTTPError` khi mất kết nối backend thành HTTP `502 Bad Gateway`.
- **Langfuse Observability (`src/observability/tracing.py`)**: Bọc đủ 6 span (`retrieve`, `rerank`, `router`, `extractive_qa`, `llm_generate`, `span_grounding`); dùng bộ nhớ đệm giới hạn kích thước (`OrderedDict`/`deque`) không rò rỉ RAM; tự động no-op tuyệt đối khi `LANGFUSE_ENABLED=false`.
