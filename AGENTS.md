# AGENTS.md — Verifiable & Adaptive Vietnamese QA (Combo 1 Production)

Tệp luật lõi luôn bật cho dự án **Hệ thống Hỏi đáp Tiếng Việt: Extractive QA tích hợp Hybrid RAG có kiểm chứng (Verifiable & Adaptive QA)**.

## 1. Kiến trúc hệ thống, Bộ dữ liệu & Ranh giới thư mục

Dự án tách bạch rõ ràng giữa **phát triển/kiểm thử/demo cục bộ (Windows/Docker)** và **huấn luyện/lập chỉ mục mô hình nặng trên Google Colab GPU**:

- `configs/`: Toàn bộ cấu hình hệ thống định dạng YAML (`base.yaml`, `extractive.yaml`, `retrieval.yaml`, `rag.yaml`, `generation.yaml`), hỗ trợ 4 profile `local_smoke`, `local_demo`, `colab_t4`, `colab_a100`.
- `data/`:
  - `data/raw/` & `data/processed/`: Dữ liệu thô, SQLite Parent Docstore (`docstore.db`), BM25 JSON, Qdrant local (bị ignore bởi Git).
  - `data/tiny/`: Tập mẫu siêu nhỏ được commit trong Git (`viquad_tiny.json` + `quy_che_dao_tao_mau.md`) phục vụ Unit, Overfit-1-Batch & Smoke Test.
  - **Bộ dữ liệu chuẩn trên Hugging Face Hub** (khai báo trong `configs/base.yaml`, mặc định **Combo Public không cần `HF_TOKEN`**, vẫn tương thích ngược VLSP 2025):
    1. `taidng/UIT-ViQuAD2.0` (Milestone 2 Extractive QA, public).
    2. `thangvip/vietnamese-legal-qa` (Milestone 3–5 Legal Corpus 9.715 điều luật + ~29k cặp QA, public; tương thích ngược `longstnguyen/vlsp2025-*`).
    3. `NamSyntax/Vietnamese-Legal-QA-RAG` (Milestone 3–4 Benchmark 420 mẫu 3 nhánh `factoid`/`multi-hop`/`unanswerable`, public).
- `src/`: Mã nguồn lõi thuần Python dùng chung cho Local, Docker và Colab:
  - `src/config.py`: Nạp cấu hình hợp nhất từ `configs/*.yaml` + `.env` qua `pydantic-settings`, xuất `config_hash` SHA-256.
  - `src/ingestion/`: Chuẩn hóa Unicode NFC, tách từ thống nhất (`text_norm.py`), Docling parser giữ nguyên bảng biểu, phân cấp pháp luật Việt Nam 7 tầng (`Phần > Chương > Mục > Tiểu mục > Điều > Khoản > Điểm` + `Phụ lục`), Parent-Child chunking + SQLite Parent Docstore, và HF dataset adapters (`hf_datasets.py`, `build_vlsp_index.py`).
  - `src/extractive/`: Pipeline Extractive QA (PhoBERT-v2 / XLM-R, `doc_stride`, lookahead `<unk>`, lọc `NaN` logits, tối ưu `no_answer_threshold` lưu `threshold.json`).
  - `src/retrieval/`: Hybrid Retrieval 3 tầng (Qdrant Dense `BAAI/bge-m3` + BM25 tiếng Việt → RRF `k=60` → Cross-Encoder Reranker `BAAI/bge-reranker-v2-m3` chuẩn hóa `_stable_sigmoid` → Parent Chunk Expansion).
  - `src/generation/`: Cascade Smart Router 3 chốt (Early Abstention → Fast Path PhoBERT → Fallback LLM Streaming + Span Grounding `(start_char, end_char)`), Citation Verifier chống trích dẫn ma/số liệu ảo giác, và QLoRA 4-bit script.
  - `src/observability/`: Langfuse tracing 6 span + feedback API, tự động chuyển sang no-op an toàn khi `LANGFUSE_ENABLED=false`.
  - `src/evaluation/`: EM/F1 tiếng Việt (`Overall`/`HasAns`/`NoAns`), `Recall@k`/`MRR@k`/`NDCG@k` đối khớp biên từ & tổ hợp `Số_hiệu::Điều_X`, RAGAS/Hallucination/Latency P50-P95 và Regression JSONL Logger (`outputs/eval_logs/`).
- `app/`: FastAPI backend (`app/api.py`, `app/service.py`) phát SSE 5 event (`status`, `sources`, `token`, `citations`, `done`), máy chủ UI proxy độc lập (`app/ui.py`) và giao diện Demo 2 cột highlight trích dẫn trực tiếp (`app/static/`).
- `notebooks/`: Thin Colab launchers (`00`–`03`) chỉ mount Drive, nạp Secrets và gọi CLI từ `src/` — **cấm** viết trùng logic mô hình/tiền xử lý và **cấm** commit `outputs` / `execution_count` bẩn.
- `scripts/`, `tests/`, `.github/workflows/`: Script `smoke_test.sh`, bộ kiểm thử `pytest` 4 lớp + AST rule compliance, và pipeline GitHub Actions CI.

## 2. Tiêu chuẩn mã nguồn Python & An toàn Sản xuất (Production Hardening)

- **Phiên bản & Công cụ**: Python `>= 3.12`, quản lý gói bằng `uv`, kiểm tra lint & format bằng `ruff`, kiểm thử bằng `pytest`.
- **Cấm Hardcode tuyệt đối**: Mọi đường dẫn, tên mô hình, `max_length`, `doc_stride`, `chunk_size`, `top_k`, `rrf_k`, ngưỡng router/`no_answer_threshold`, URL provider, timeout, prompt và siêu tham số huấn luyện PHẢI nạp từ `configs/*.yaml` + `.env` qua `src/config.py`. Cấm hardcode hằng số mô hình hoặc khóa bí mật trong mã nguồn.
- **Đa nền tảng & Mã hóa UTF-8**: Luôn dùng `pathlib.Path`; BẮT BUỘC chỉ định rõ `encoding="utf-8"` trong mọi lời gọi `open()`, `.read_text()`, `.write_text()` ở chế độ văn bản.
- **Type Hints, Hợp đồng dữ liệu & NFC tại biên**: Mọi hàm/phương thức công khai có đầy đủ type annotations; dữ liệu trao đổi dùng `pydantic.BaseModel` (`extra="forbid"`) hoặc `dataclass(slots=True)` kèm validator ép chuẩn Unicode NFC và kiểm tra biên chỉ số ký tự `0 <= start < end <= len(text)`.
- **Dependency Injection (Offline-First)**: Mọi thành phần nặng (Docling converter, embedder, Qdrant client, reranker, Extractive reader, LLM client, Langfuse) thiết kế qua `Protocol` để kiểm thử cục bộ chạy hoàn toàn offline, xác định và nhanh.
- **An toàn đồng thời & Non-blocking Async**:
  - Tuyệt đối không chạy tác vụ đồng bộ nặng/I-O (SQLite, Qdrant sync, BM25, Pyvi, Docling, suy luận mô hình) trực tiếp trên event loop `async def`; bắt buộc bọc qua `asyncio.to_thread(...)`.
  - Dùng `threading.RLock`, SQLite `WAL` + `busy_timeout`, tráo snapshot nguyên tử cho BM25/InMemory store, và **tính xong embedding trước khi xóa bản cũ** (`delete_by_doc_id` + `replace_document` nguyên tử) để lỗi mạng không làm mất dữ liệu đang phục vụ.
  - Mọi client giữ kết nối (`httpx.AsyncClient`, `QdrantClient`, `SQLiteParentDocstore`, `Langfuse`) phải quản lý vòng đời qua `lifespan` / `aclose()`.

## 3. Quy tắc quản lý Task & Cổng chất lượng 4 Lệnh (Hard Gate)

1. **Cập nhật tiến độ liên tục**: Sau mỗi bước hoàn thành, cập nhật `task.md` kèm số liệu kiểm chứng thực tế.
2. **Cổng chất lượng bắt buộc (4 lệnh Exit Code 0)**: **KHÔNG** chốt Milestone hoặc push code nếu chưa vượt qua đủ 4 lệnh:
   - `uv run ruff check .`
   - `uv run ruff format --check .`
   - `uv run pytest -v`
   - `bash scripts/smoke_test.sh --mode testclient`
3. **Xác nhận trước khi cài đặt hoặc tải nặng**: **LUÔN hỏi xác nhận người dùng** trước khi chạy lệnh cài gói nặng (`torch`, `transformers`, `sentence-transformers`, `peft`, `trl`, `bitsandbytes`, `ragas`, `docling`, ...) hoặc tải trọng số mô hình / bộ dữ liệu lớn về máy cục bộ.
4. **Chống Data Leakage & Cấm phá luật**: Tuyệt đối không dùng tập `test` để quét `no_answer_threshold` hay tinh chỉnh siêu tham số; không bỏ qua test lỗi, không tắt rule `ruff` tùy tiện, không viết "test hình thức" chỉ kiểm tra `is not None`.

## 4. Bộ luật chuyên biệt phẳng trong `.agents/rules/`

- `.agents/rules/vietnamese-nlp.md` — Chuẩn Unicode NFC, tách từ thống nhất, offset `doc_stride`, UIT-ViQuAD 2.0 `No-Answer` không rò rỉ nhãn `test`, và phân cấp + số hiệu **Văn bản Quy phạm Pháp luật Việt Nam (VLSP 2025)**.
- `.agents/rules/rag-architecture.md` — Kiến trúc Combo 1 Production (Docling + SQLite Parent-Child, Hybrid Retrieval 3 tầng + Sigmoid Reranker, Cascade Smart Router + Span Grounding chống trích dẫn ma, FastAPI SSE 5 event, UI Proxy & Langfuse).
- `.agents/rules/testing-and-eval.md` — Kiểm thử 4 lớp, danh mục Adversarial Edge Cases bắt buộc, cấm test hình thức, kiểm thử AST thực thi luật kiến trúc và chuẩn log Regression JSONL.
- `.agents/rules/colab-and-deployment.md` — Quy chuẩn Thin Colab Notebooks (`nbformat 4.5`, không lưu output bẩn, bảo vệ GPU/Drive/uvicorn), Docker 2-stage `uv sync --frozen`, `.dockerignore` và GitHub Actions CI.
