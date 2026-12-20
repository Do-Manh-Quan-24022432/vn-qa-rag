---
trigger: glob
globs: "src/ingestion/**, src/retrieval/**, src/generation/**, app/**"
description: Khóa cứng kiến trúc Combo 1 Production cho Verifiable & Adaptive Vietnamese QA (Docling Ingestion + Parent-Child, Retrieval 3 tầng Qdrant/BM25/RRF/Reranker, Cascade Smart Router + Span Grounding, FastAPI SSE 5 event và Langfuse tracing).
---

# Luật Chuyên biệt: Kiến trúc Combo 1 Production (Verifiable & Adaptive RAG)

Áp dụng tự động cho toàn bộ mã nguồn trong `src/ingestion/`, `src/retrieval/`, `src/generation/` và `app/`.

## 1. Tầng Ingestion (`src/ingestion/`) — Bắt buộc Docling & Parent-Child

- Tầng Ingestion phải tách biệt hoàn toàn với vector database và LLM, chuẩn hóa Unicode NFC ngay tại biên đầu vào.
- **Bắt buộc dùng Docling** cho phân tích tài liệu nguồn (PDF/DOCX/Markdown có bảng biểu và cấu trúc phức tạp):
  - Bảo toàn nguyên vẹn bảng Markdown (tiêu đề cột, dòng phân cách `|---|`, toàn bộ hàng dữ liệu); **tuyệt đối không** cắt ngang giữa bảng hoặc giữa một hàng bảng.
  - Nếu bảng vượt quá ngưỡng kích thước child chunk, chỉ chia theo ranh giới hàng và lặp lại đầy đủ header bảng, trong khi parent chunk giữ trọn vẹn bảng gốc.
- **Bảo toàn cấu trúc văn bản Việt Nam & Parent-Child Chunking**:
  - Phân cấp đầy đủ `Chương / Điều / Khoản / Điểm` thành đường dẫn `hierarchy_path` (ví dụ: `"Chương II > Điều 4 > Khoản 2"`).
  - Mọi `ChildChunk` và `ParentChunk` BẮT BUỘC lưu đủ metadata chuẩn:
    - `parent_id`: Khóa liên kết từ child chunk tới parent chunk gốc.
    - `hierarchy_path`: Đường dẫn phân cấp mục/điều.
    - `page_no`: Số trang gốc của tài liệu (1-indexed; `1` với văn bản phẳng không phân trang).
    - `has_table`: Cờ boolean đánh dấu chunk có chứa bảng biểu Markdown.
  - Đồng thời lưu chính xác tọa độ ký tự `(start_char, end_char)` trên văn bản nguồn NFC để phục vụ Span Grounding và highlight trực tiếp trên UI.

## 2. Tầng Retrieval (`src/retrieval/`) — Bắt buộc chuẩn 3 tầng + Parent Expansion

Mọi truy vấn bắt buộc đi qua đúng pipeline 3 tầng sau (mọi siêu tham số đọc từ `configs/retrieval.yaml`):

1. **Tầng 1 — Hybrid Candidate Retrieval (Dense + Lexical)**:
   - **Qdrant Dense Search**: Dùng `BAAI/bge-m3` lưu trên Qdrant (hỗ trợ chuyển đổi `local` / `server` qua config).
   - **BM25 Tiếng Việt**: Dùng chung bộ chuẩn hóa Unicode NFC và tách từ `pyvi` thống nhất từ `src/ingestion/text_norm.py` (đồng nhất 100% giữa Extractive QA và BM25).
2. **Tầng 2 — Reciprocal Rank Fusion (RRF)**:
   - Gộp danh sách ứng viên từ Qdrant Dense và BM25 bằng công thức RRF chuẩn với `k=60` (nạp từ `configs/retrieval.yaml`, không hardcode).
3. **Tầng 3 — Cross-Encoder Reranker & Parent Chunk Expansion**:
   - Chấm lại top-N ứng viên sau RRF bằng Cross-Encoder Reranker (`BAAI/bge-reranker-v2-m3`).
   - Thực hiện **Parent Chunk Expansion**: ánh xạ các child chunk vượt ngưỡng về `ParentChunk` tương ứng qua `parent_id`, khử trùng lặp và giữ nguyên thứ tự điểm Reranker cao nhất trước khi đưa sang tầng Routing.

Mọi thành phần nặng (embedder, Qdrant client, reranker) phải khai báo qua `Protocol` để kiểm thử cục bộ chạy được offline và xác định.

## 3. Tầng Routing & Generation (`src/generation/`) — Cascade Smart Router & Span Grounding

Áp dụng kiến trúc **Cascade Smart Router** tuần tự 3 chốt kiểm soát:

1. **Chốt 1 — Early Abstention theo ngưỡng Reranker**:
   - Nếu không có kết quả hoặc điểm cao nhất từ Cross-Encoder Reranker nhỏ hơn ngưỡng cấu hình trong `configs/retrieval.yaml` / `configs/generation.yaml`, dừng sớm ngay lập tức và trả về thông điệp từ chối (Abstention) để triệt tiêu ảo giác và tiết kiệm chi phí LLM.
2. **Chốt 2 — Nhánh nhanh PhoBERT Extractive QA**:
   - Với câu hỏi tra cứu sự kiện đơn (không thuộc nhóm tổng hợp/so sánh/suy luận đa nguồn), chạy PhoBERT-v2 Extractive QA trên parent chunk đứng đầu.
   - Nếu vượt ngưỡng `no_answer_threshold` và ngưỡng tin cậy router, trả ngay span trích xuất kèm trích dẫn `[1]` và tọa độ chính xác `(start_char, end_char)` trên tài liệu gốc.
3. **Chốt 3 — Fallback Verifiable LLM + Span Grounding**:
   - Khi câu hỏi yêu cầu tổng hợp/so sánh/đọc bảng hoặc nhánh Extractive trả No-Answer / độ tin cậy thấp, chuyển sang LLM sinh câu trả lời bắt buộc gắn trích dẫn nội tuyến `[1][2]`.
   - Chạy bước kiểm chứng & **Span Grounding** sau sinh để đối chiếu từng trích dẫn `[i]` với nguồn gốc, loại bỏ chỉ số không hợp lệ và trả về tọa độ chuẩn `(start_char, end_char)` (kèm `parent_id`, `page_no`, `hierarchy_path`) cho UI highlight trực tiếp.
- Script huấn luyện QLoRA (`src/generation/qlora_train.py`) giữ tách biệt cho Google Colab GPU và đọc toàn bộ hyperparameter từ `configs/generation.yaml`.

## 4. Tầng Serving & Observability (`app/`) — FastAPI SSE 5 Event & Langfuse

- **FastAPI SSE Streaming chuẩn 5 event** theo đúng thứ tự vòng đời xử lý:
  1. `status`: Trạng thái tiến trình xử lý và quyết định của Cascade Smart Router (truy hồi, rerank, early abstention, extractive hoặc LLM fallback).
  2. `sources`: Danh sách nguồn `ParentChunk` sau Parent Chunk Expansion kèm metadata (`parent_id`, `hierarchy_path`, `page_no`, `has_table`, điểm rerank).
  3. `token`: Luồng từng mảnh văn bản câu trả lời sinh/trích xuất trực tiếp.
  4. `citations`: Danh sách trích dẫn `[1][2]` đã kiểm chứng kèm kết quả Span Grounding `(start_char, end_char)` để giao diện highlight ngay lập tức.
  5. `done`: Kết thúc luồng kèm toàn văn câu trả lời cuối cùng, cờ abstention và chi tiết độ trễ (`latency_ms`).
- **Observability với Langfuse (Toggleable)**:
  - Tích hợp tracing Langfuse bao phủ toàn bộ trace (Retrieval, Rerank, Router, Extractive/LLM, Span Grounding).
  - Bắt buộc cho phép bật/tắt an toàn qua biến môi trường `.env` (`LANGFUSE_ENABLED=true|false`); khi `LANGFUSE_ENABLED=false` (mặc định trong test/CI offline), dùng no-op tracer và **không** phát sinh kết nối mạng hay lỗi thiếu khóa API.

## 5. Cấm Hardcode tham số & Bí mật

- **Nghiêm cấm** hardcode tên mô hình (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, PhoBERT, LLM), `rrf_k`, kích thước chunk, ngưỡng Early Abstention / `no_answer_threshold` / router, prompt hệ thống, địa chỉ Qdrant hay khóa Langfuse trong mã Python.
- Toàn bộ tham số phải nạp thông qua `src/config.py` (`pydantic-settings`) từ `configs/*.yaml` và `.env`.
