# AGENTS.md — Verifiable & Adaptive Vietnamese QA

Tệp luật lõi luôn bật cho dự án **Hệ thống Hỏi đáp Tiếng Việt: Extractive QA tích hợp Hybrid RAG có kiểm chứng (Verifiable & Adaptive QA)**.

## 1. Kiến trúc hệ thống & Ranh giới thư mục

Dự án tách bạch rõ ràng giữa **phát triển/kiểm thử/demo cục bộ (Windows)** và **huấn luyện mô hình nặng trên Google Colab GPU**:

- `configs/`: Toàn bộ cấu hình hệ thống định dạng YAML (`base.yaml`, `extractive.yaml`, `retrieval.yaml`, `generation.yaml`), hỗ trợ tách profile `local_smoke` và `colab_t4` / `colab_a100`.
- `data/`:
  - `data/raw/`: Dữ liệu thô tải về (UIT-ViQuAD 2.0, tài liệu gốc — bị ignore bởi Git).
  - `data/processed/`: Dữ liệu đã tiền xử lý, chỉ mục cục bộ (bị ignore bởi Git).
  - `data/tiny/`: Tập mẫu siêu nhỏ (được commit trong Git) dành cho Smoke Test & Overfit-1-Batch.
- `src/`: Mã nguồn lõi thuần Python (dùng chung cho cả Local và Colab):
  - `src/config.py`: Nạp cấu hình hợp nhất từ `configs/*.yaml` + `.env` qua `pydantic-settings`.
  - `src/extractive/`: Pipeline Extractive QA (PhoBERT-v2 / XLM-R, `doc_stride`, No-Answer threshold).
  - `src/ingestion/`: Tiền xử lý Unicode NFC, tách từ tiếng Việt, parser bảng biểu + `Chương/Điều/Khoản`, Parent-Child chunking.
  - `src/retrieval/`: BM25 tiếng Việt, Dense Embedding (`BAAI/bge-m3` + Qdrant), RRF fusion và Cross-Encoder Reranker.
  - `src/generation/`: Verifiable RAG Generator gắn trích dẫn `[1][2]`, Citation Verifier, QLoRA training script, và Smart Router.
  - `src/evaluation/`: EM/F1 tiếng Việt (`HasAns`/`NoAns`), `Recall@k`/`MRR@k`, Hallucination/RAGAS và Regression JSONL Logger.
- `notebooks/`: Thin Colab launchers chỉ làm nhiệm vụ mount Drive / gọi CLI từ `src/` — **không** viết trùng logic mô hình hay tiền xử lý trong notebook.
- `tests/`: Bộ kiểm thử `pytest` (Unit tests, Overfit-1-Batch, End-to-End Smoke tests).
- `app/`: FastAPI SSE Streaming backend và giao diện Demo highlight trích dẫn trên tài liệu gốc.

## 2. Tiêu chuẩn mã nguồn Python

- **Phiên bản & Công cụ**: Python `>= 3.12`, quản lý môi trường và gói bằng `uv`, kiểm tra lint/format bằng `ruff`, kiểm thử bằng `pytest`.
- **Cấu hình không hardcode**: Mọi đường dẫn, tên mô hình, `max_length`, `doc_stride`, `chunk_size`, `top_k`, `rrf_k`, `no_answer_threshold`, prompt và thông số huấn luyện PHẢI đọc từ `configs/*.yaml` và `.env` thông qua `pydantic-settings`. Cấm hardcode hằng số mô hình hoặc khóa bí mật trong code.
- **Đa nền tảng (Windows Local + Linux Colab)**: Luôn dùng `pathlib.Path`, chỉ định rõ `encoding="utf-8"` khi đọc/ghi tệp văn bản/JSON/YAML.
- **Type Hints & Hợp đồng dữ liệu**: Mọi hàm/phương thức công khai phải có đầy đủ type annotations; dữ liệu trao đổi giữa các tầng (Document, Chunk, RetrievedChunk, CitationSpan, QAResponse) dùng `pydantic.BaseModel` hoặc `dataclass(slots=True)`.
- **Nguyên tắc phụ thuộc (Dependency Injection)**: Các thành phần nặng (embedder, reranker, LLM, Qdrant client) phải thiết kế qua `Protocol`/interface để test cục bộ có thể tiêm fake/mock chạy nhanh, offline và xác định.

## 3. Quy tắc quản lý Task & Cổng Milestone (Bắt buộc)

1. **Cập nhật tiến độ liên tục**: Sau mỗi bước hoàn thành, luôn cập nhật danh sách tác vụ (`task.md`) và ghi rõ kết quả kiểm chứng.
2. **Cổng chất lượng Milestone (Hard Gate)**: **KHÔNG** chuyển sang Milestone mới nếu Milestone hiện tại chưa vượt qua cả hai lệnh:
   - `uv run pytest`
   - `uv run ruff check .`
3. **Xác nhận trước khi cài đặt hoặc tải nặng**: **LUÔN hỏi xác nhận người dùng** trước khi chạy bất kỳ lệnh terminal nào cài gói nặng (`torch`, `transformers`, `sentence-transformers`, `peft`, `bitsandbytes`, `ragas`, ...) hoặc tải trọng số mô hình / bộ dữ liệu lớn.
4. **Cấm phá luật để vượt test**: Không bỏ qua test thất bại, không tắt rule `ruff` tùy tiện, không giả mạo chỉ số đánh giá.

## 4. Quy trình kiểm thử & Xử lý lỗi từ đầu (Error-First)

- **Fail-Fast & Kiểm chứng đầu vào**: Kiểm tra schema dữ liệu, chuẩn hóa Unicode NFC, và xác thực chỉ số ký tự (`answer_start`, `char_start`, `char_end`) ngay tại biên đầu vào; ném lỗi rõ ngữ cảnh thay vì âm thầm bỏ qua.
- **Kiểm thử 4 lớp**: Mọi tính năng mới đều gắn với Unit Test ngay từ đầu; trước khi huấn luyện thật trên Colab bắt buộc vượt qua **Overfit-1-Batch Test**; mọi thay đổi pipeline phải vượt qua **Smoke Test** trên `data/tiny/` và ghi log **Regression JSONL** khi đánh giá.
- **Tái lập (Reproducibility)**: Cố định random seed từ `configs/base.yaml` và lưu `config_hash` trong mọi kết quả đánh giá.

## 5. Bộ luật chuyên biệt trong `.agents/rules/`

Các quy tắc chi tiết theo miền được quản lý tự động tại `.agents/rules/`:

- `.agents/rules/vietnamese-nlp.md` — Quy chuẩn Unicode NFC, đồng nhất tách từ tiếng Việt, offset mapping `doc_stride`, xử lý `unanswerable` (UIT-ViQuAD 2.0).
- `.agents/rules/rag-architecture.md` — Quy chuẩn tầng Ingestion (bảng Markdown + Chương/Điều/Khoản), Hybrid Retrieval (BM25 + Dense + RRF + Reranker), trích dẫn `[1][2]` và cấu hình YAML.
- `.agents/rules/testing-and-eval.md` — Quy chuẩn kiểm thử 4 lớp và định dạng log Regression Evaluation JSONL.
