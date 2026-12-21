# Verifiable & Adaptive Vietnamese QA (`vn-qa-rag` — Combo 1 Production)

Hệ thống Hỏi đáp Tiếng Việt nâng cao kết hợp **Extractive QA** (PhoBERT-v2 / XLM-R có xử lý No-Answer chuẩn UIT-ViQuAD 2.0) và **Hybrid RAG 3 tầng có kiểm chứng** theo kiến trúc **Combo 1 Production**:

- **Ingestion**: Docling (`PDF`/`DOCX`/`Markdown`, giữ nguyên bảng Markdown) + Parent-Child Chunking theo phân cấp pháp luật Việt Nam 7 tầng (`Phần > Chương > Mục > Tiểu mục > Điều > Khoản > Điểm` + `Phụ lục`) lưu Parent Docstore nguyên tử bằng SQLite (`data/processed/docstore.db`).
- **Retrieval 3 tầng**: Qdrant Dense (`BAAI/bge-m3`) + BM25 tiếng Việt (đồng nhất `pyvi` từ `src/ingestion/text_norm.py`) → RRF (`k=60`) → Cross-Encoder Reranker (`BAAI/bge-reranker-v2-m3`) → Parent Chunk Expansion.
- **Cascade Smart Router & Span Grounding**: Early Abstention theo ngưỡng Reranker → Fast Path PhoBERT Extractive QA → Fallback LLM streaming (`Groq`/`Gemini`/`OpenAI`/`Ollama`) kèm `SpanGrounder` định vị tọa độ `(start_char, end_char)` trên `raw_text` của Parent Chunk.
- **Serving & Observability**: FastAPI SSE Streaming 5 event (`status`, `sources`, `token`, `citations`, `done`), Langfuse Tracing bọc 6 bước (`retrieve`, `rerank`, `router`, `extractive_qa`, `llm_generate`, `span_grounding`) tự động no-op khi `LANGFUSE_ENABLED=false`, UI 2 cột tô sáng vàng trích dẫn & Docker Compose trọn gói (`qdrant`, `postgres`, `langfuse`, `api`, `ui`).

## Kiến trúc & Phân tách Local / Google Colab

- **Cục bộ (Windows / CPU)**: Phát triển mã nguồn lõi `src/`, cấu hình YAML (`configs/*.yaml`), kiểm thử 4 lớp (`pytest` + `ruff`), Demo FastAPI SSE Streaming + UI highlight (`app/`).
- **Google Colab GPU (T4 / L4 / A100)**: Huấn luyện mô hình nặng qua thin launchers trong `notebooks/` gọi trực tiếp CLI từ `src/` (không lặp logic trong notebook).

```text
vn-qa-rag/
├── AGENTS.md                           # Luật lõi Antigravity luôn bật (< 12KB)
├── .agents/rules/                      # 4 luật chuyên biệt phẳng (vietnamese-nlp, rag-architecture, testing-and-eval, colab-and-deployment)
├── .github/workflows/ci.yml            # GitHub Actions CI tự động khóa 4 cổng chất lượng
├── configs/                            # base.yaml, extractive.yaml, retrieval.yaml, rag.yaml, generation.yaml
├── data/tiny/                          # 10 mẫu UIT-ViQuAD 2.0 + quy chế mẫu có 2 bảng Markdown
├── src/
│   ├── config.py                       # Nạp cấu hình hợp nhất pydantic-settings + YAML + config_hash
│   ├── extractive/                     # dataset (doc_stride + align `_`), model, predictor, threshold, trainer
│   ├── ingestion/                      # text_norm (NFC + pyvi/vncorenlp), docling_parser, parser 7 tầng pháp luật, parent_child_chunker (SQLite)
│   ├── retrieval/                      # bm25_retriever, qdrant_store (bge-m3), hybrid_retriever (RRF + Sigmoid Reranker)
│   ├── generation/                     # llm_client (async), prompt_builder, span_grounder, smart_router, qlora_train
│   ├── observability/                  # tracing.py (Langfuse 6 span + feedback, tự động no-op khi tắt)
│   └── evaluation/                     # EM/F1 (HasAns/NoAns), retrieval_eval, rag_eval (RAGAS), JSONL logger
├── notebooks/
│   ├── 00_run_all_colab.ipynb          # Thin Colab launcher 1 chạm: chạy trọn bộ M2–M5 + mở Web Demo
│   ├── 01_train_extractive_colab.ipynb # Thin Colab launcher: Overfit-1-Batch + Train PhoBERT-v2 / XLM-R
│   ├── 02_train_qlora_colab.ipynb      # Thin Colab launcher: Overfit-1-Batch + QLoRA 4-bit LLM 7B
│   └── 03_build_vlsp_rag_eval_colab.ipynb # Thin Colab launcher: Index BGE-M3 + Benchmark 4 cấu hình VLSP 2025
├── app/                                # FastAPI backend (api.py, service.py), standalone UI (ui.py), static UI
├── scripts/smoke_test.sh               # Kiểm thử end-to-end API (hỗ trợ cả TestClient và curl)
├── tests/                              # Unit tests, Adversarial Edge Cases, AST Rule Compliance & API SSE tests
├── Dockerfile                          # Image Python 3.12 + uv 2-stage cache dùng chung cho api & ui
├── .dockerignore                       # Cô lập Docker build context (loại trừ .env, .venv, dữ liệu nặng)
└── docker-compose.yml                  # Trọn gói: qdrant, postgres, langfuse, api, ui
```

## Khởi chạy cục bộ (nhanh, không cần tải trọng số nặng)

Yêu cầu: Python `>= 3.12` và `uv`.

```powershell
# 1. Cài môi trường phát triển + ứng dụng Demo nhẹ
uv sync --extra dev --extra app

# 2. Chạy cổng chất lượng (Unit + Overfit offline + End-to-End Smoke + API SSE tests)
uv run pytest -v
uv run ruff check .
uv run ruff format --check .

# 3. Khởi chạy FastAPI + Web UI Demo (mặc định nạp sẵn data/tiny/quy_che_dao_tao_mau.md;
#    nếu đặt EXTRACTIVE_CHECKPOINT=<thư_mục_phobert_đã_train> sẽ tự nạp PhoBERT + threshold.json)
uv run uvicorn app.api:app --reload

# 4. Chạy CLI đánh giá nhanh Milestone 3 (Retrieval 4 cấu hình) & Milestone 4 (RAG / Hallucination)
uv run python -m src.evaluation.retrieval_eval --source rag_benchmark
uv run python -m src.evaluation.rag_eval --source rag_benchmark

# 5. Chạy tổng hợp trọn bộ thực nghiệm M2–M4 xuất báo cáo Markdown (outputs/reports/local_baseline_report.md)
uv run python scripts/run_full_local_benchmark.py
```

Mở trình duyệt tại `http://127.0.0.1:8000` (hoặc chạy riêng dịch vụ UI qua `uv run python -m app.ui` trên cổng `8501`) để:
- Chọn chế độ `auto_router` / `extractive_only` / `rag_only`.
- Upload tệp mới (`PDF`/`DOCX`/`MD`) qua `POST /api/v1/ingest`.
- Theo dõi luồng SSE 5 event từ `POST /api/v1/query/stream`, xem badge tuyến (`⚡ Extractive ~Xms`, `🤖 RAG + LLM`, `🛡️ Abstained`), nhấn `[1][2]` để tự động cuộn và **tô sáng vàng đúng đoạn `(start_char, end_char)`**, và gửi đánh giá 👍/👎 qua `POST /api/v1/feedback`.

## Khởi chạy trọn gói bằng Docker Compose & Smoke Test

```bash
# Sao chép cấu hình mẫu và điền API key nếu muốn dùng LLM ngoài / Langfuse
cp .env.example .env

# Chạy trọn gói qdrant + postgres + langfuse + api + ui
docker compose up -d --build

# Chạy Smoke Test bằng FastAPI TestClient (offline) hoặc curl vào server thật
bash scripts/smoke_test.sh --mode testclient
bash scripts/smoke_test.sh --mode curl --base-url http://localhost:8000
```

## Bộ dữ liệu chính thức (khai báo tập trung trong `configs/base.yaml` — Public 100%, không cần `HF_TOKEN`)

| Milestone | Bộ dữ liệu Hugging Face | Quy mô & định dạng | Ghi chú |
| :--- | :--- | :--- | :--- |
| **Milestone 2** (Extractive QA) | `taidng/UIT-ViQuAD2.0` | `train` 28.454 · `validation` 3.814 · `test` 7.301 (có `is_impossible` + `plausible_answers`) | Công khai, nạp trực tiếp bằng `--use-hf-dataset` |
| **Milestone 3–5** (Legal Corpus & QLoRA QA) | `thangvip/vietnamese-legal-qa` | `9.715` điều luật có số hiệu (`54/2024/QH15`, ...) + `~29.000` cặp QA gắn trực tiếp điều luật (`20.5 MB`) | Công khai (`gated: false`), tự gom văn bản & tách xác định `train`/`val`/`test` *(vẫn tương thích ngược với `longstnguyen/vlsp2025-*` khi bật trong `base.yaml`)* |
| **Milestone 3–4** (3-Branch Smart Router Benchmark) | `NamSyntax/Vietnamese-Legal-QA-RAG` | `420` mẫu pháp luật chia sẵn 3 nhánh **`factoid` / `multi-hop` / `unanswerable`** (`0.12 MB`) | Công khai (`gated: false`), chạy ngay bằng `python -m src.evaluation.rag_eval --source rag_benchmark` |

Tải trọn bộ dữ liệu về máy cục bộ (`data/raw/`, được `.gitignore` cách ly khỏi Git):

```powershell
uv run python scripts/download_datasets.py --datasets all
```

## Huấn luyện & Lập chỉ mục trên Google Colab GPU (chạy 1 chạm `Run All`)

Mọi notebook đều tích hợp sẵn bảng chọn tham số `#@param`, cơ chế tự đồng bộ mã nguồn từ **GitHub hoặc Google Drive** (`SOURCE_MODE="auto"`), kiểm tra `HF_TOKEN` (Colab Secrets hoặc nhập trực tiếp) và chạy **fail-fast** dừng ngay nếu bước kiểm thử/Overfit thất bại:

0. **Chạy trọn bộ 1 chạm (`notebooks/00_run_all_colab.ipynb`)**: Chỉ việc mở trên Colab GPU → tích chọn bước muốn chạy ở Cell 1 → nhấn `Runtime → Run all` để chạy lần lượt Cổng chất lượng (`pytest` + `ruff` + `smoke_test.sh`), Milestone 2–4 và mở thẳng Web UI Demo Highlight Trích dẫn ngay trên Colab.
1. **Milestone 2 — Extractive QA (`notebooks/01_train_extractive_colab.ipynb`)**: Overfit-1-Batch → huấn luyện `taidng/UIT-ViQuAD2.0` (`python -m src.extractive.trainer --mode train --use-hf-dataset --device cuda`) → chấm tập `test` và lưu checkpoint + `threshold.json` + JSONL logs về Google Drive.
2. **Milestone 3–5 — Indexing, Retrieval Benchmark & RAG Eval (`notebooks/03_build_vlsp_rag_eval_colab.ipynb`)**: Tải `longstnguyen/vlsp2025-legal-corpus` + `vlsp2025-qa-non-reasoning` → tạo SQLite `docstore.db`, BM25 index, Qdrant `BAAI/bge-m3`, `vlsp_legal_docs.jsonl`, chạy benchmark Retrieval 4 cấu hình + chấm Milestone 4 (`python -m src.evaluation.rag_eval --source vlsp_qa_hf`), hiển thị bảng Markdown và tùy chọn mở ngay Web UI Demo (tự động nạp `EXTRACTIVE_CHECKPOINT` nếu đã train ở M2).
3. **Milestone 4 — QLoRA 4-bit (`notebooks/02_train_qlora_colab.ipynb`)**: Xem trước SFT ChatML NFC → Overfit-1-Batch → huấn luyện `python -m src.generation.qlora_train --mode train --dataset-source vlsp_qa_hf` (hoặc `--dataset-source vlsp_qa_jsonl --dataset-path data/raw/thangvip_legal_qa/train.jsonl --no-resplit`) và lưu LoRA adapter về Google Drive.

## Kết quả Thực nghiệm Baseline Cục bộ (CPU Offline — `NamSyntax/Vietnamese-Legal-QA-RAG`, 420 mẫu)

Tái lập 1 chạm bằng `uv run python scripts/run_full_local_benchmark.py` (xuất báo cáo tại `outputs/reports/local_baseline_report.md`):

- **Milestone 2 (Overfit-1-Batch)**: `passed=True`, Loss `4.8903 → 0.058225`, `Overall / HasAns / NoAns EM = 1.0000`.
- **Milestone 3 (Ablation 4 cấu hình trên 245 câu hỏi pháp luật trả lời được)**:
  - `bm25`: `Recall@1 = 0.7599` · `Recall@3 = 0.9068` · **`Recall@5 = 0.9415`** · `MRR@5 = 0.9078` · `NDCG@5 = 0.8980`
  - `hybrid_rrf`: `Recall@1 = 0.7415` · `Recall@3 = 0.8986` · **`Recall@5 = 0.9293`** · `MRR@5 = 0.8923` · `NDCG@5 = 0.8830`
- **Milestone 4 (Cascade Smart Router trên trọn bộ 420 mẫu 3 nhánh, Latency P50 = `51.38 ms`, P95 = `98.94 ms`)**:

| Loại câu hỏi | Số mẫu | Faithfulness | Context Recall | Abstention Acc | Hallucination | Route (Extractive / RAG / Abstain) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `factoid` | 142 | `1.0000` | `0.9380` | `0.9859` | **`0.0000`** | `118 / 22 / 2` |
| `multi-hop` | 103 | `1.0000` | `0.8766` | `1.0000` | **`0.0000`** | `78 / 25 / 0` |
| `unanswerable` | 175 | `1.0000` | `1.0000` | `0.5486` | `0.4514` | `26 / 53 / 96` |
| **Tổng cộng** | **420** | **`1.0000`** | **`0.9488`** | **`0.8071`** | **`0.1881`** | **`222 / 100 / 98`** |

> Error Analysis trên 175 mẫu Hard Negative `unanswerable` là đường cơ sở (baseline) rõ ràng để đối chiếu mức cải thiện khi bật **PhoBERT-v2 fine-tuned No-Answer threshold + BGE-M3 + BGE-Reranker-v2-m3 + LLM** trên Google Colab GPU.
