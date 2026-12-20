---
trigger: model_decision
description: Quy định kiểm thử 4 lớp bắt buộc (Unit test pytest, Overfit-1-Batch test trước khi huấn luyện thật, End-to-End Smoke test trên data/tiny/, và Regression Eval xuất log JSONL đầy đủ).
---

# Luật Chuyên biệt: Kiểm thử 4 Lớp & Đánh giá Hồi quy

Áp dụng khi viết bài test, thiết kế vòng lặp huấn luyện (Extractive QA / QLoRA), đánh giá chất lượng truy hồi/sinh câu trả lời, hoặc kiểm duyệt trước khi đóng Milestone.

## 1. Lớp 1 — Unit Tests (`pytest`)

- Toàn bộ logic thuần Python phải có unit test chạy nhanh (< 5 giây), hoàn toàn **offline**, **không cần GPU** và **không tải mô hình từ mạng**.
- Phạm vi bao phủ tối thiểu theo từng giai đoạn:
  - Milestone 1: Nạp cấu hình YAML + `.env`, chuẩn hóa Unicode NFC, đồng nhất tách từ, hàm EM/F1 tiếng Việt (`HasAns`/`NoAns`/`Overall`), tính toàn vẹn dữ liệu `data/tiny/` (`answer_start` khớp 100% chuỗi NFC).
  - Milestone 2: Ánh xạ ngược offset mapping qua `doc_stride`, xử lý dấu `_` của PhoBERT, tính `score_diff` và tối ưu `no_answer_threshold`.
  - Milestone 3: Parser bảng biểu Markdown không vỡ hàng/mất header, nhận diện `Chương/Điều/Khoản`, tọa độ Parent-Child chunk, công thức RRF, chỉ số `Recall@k`/`MRR@k`.
  - Milestone 4: Trích xuất & kiểm chứng trích dẫn `[1][2]`, logic abstention, quyết định của Smart Router.
  - Milestone 5: FastAPI endpoints, SSE streaming events và payload tọa độ highlight.

## 2. Lớp 2 — Overfit-1-Batch Test (Bắt buộc trước mọi lượt Train thật)

- Trước khi chạy huấn luyện chính thức trên Google Colab (cho cả **Extractive QA** ở Milestone 2 và **QLoRA** ở Milestone 4), BẮT BUỘC chạy bài kiểm tra **Overfit-1-Batch** trên đúng 1 batch siêu nhỏ từ `data/tiny/`.
- Điều kiện đạt:
  - Training loss giảm rõ rệt về sát 0 (theo ngưỡng cấu hình trong `configs/*.yaml`).
  - Với Extractive QA: train EM/F1 trên batch đó tiến gần `1.0` (kiểm chứng nhãn start/end, masking, loss và optimizer đều chính xác).
  - Với QLoRA: loss giảm ổn định và mô hình tái tạo đúng định dạng câu trả lời kèm trích dẫn `[1][2]`.
- Nếu Overfit-1-Batch thất bại: DỪNG ngay, tìm lỗi nhãn/loss/tokenizer trước khi tiêu tốn GPU Colab.

## 3. Lớp 3 — End-to-End Smoke Test trên `data/tiny/`

- Kiểm chứng toàn tuyến hệ thống trên bộ dữ liệu `data/tiny/viquad_tiny.json` và `data/tiny/quy_che_dao_tao_mau.md`:
  `Ingest -> Index (BM25 + Qdrant local) -> Hybrid Retrieve (RRF + Rerank) -> Smart Router -> Extractive / RAG Answer -> Citation Verification`.
- Chế độ mặc định trong `pytest` sử dụng test doubles (mock embedder/reranker/LLM) để chạy nhanh trên CPU cục bộ.
- Các bài test cần tải trọng số thật hoặc GPU phải gắn marker `@pytest.mark.slow` / `@pytest.mark.colab` để không làm gãy `uv run pytest` cục bộ.

## 4. Lớp 4 — Regression Evaluation & Log JSONL bắt buộc

- Mọi lần chạy đánh giá (Extractive QA, Retrieval, RAG, Smart Router) PHẢI xuất log định dạng **JSONL** (mỗi dòng là một JSON object chuẩn UTF-8, `ensure_ascii=False`) vào thư mục `outputs/eval_logs/`.
- Schema tối thiểu cho mỗi bản ghi JSONL:
  - `run_id`: Mã lần chạy duy nhất.
  - `timestamp`: Thời gian ISO-8601.
  - `milestone`: Tên Milestone / tên thử nghiệm.
  - `config_hash`: Mã băm SHA-256 của cấu hình YAML đã dùng.
  - `sample_id`: Mã câu hỏi.
  - `question`: Câu hỏi đầu vào (đã chuẩn hóa NFC).
  - `retrieved_chunks`: Danh sách chunk truy hồi gồm `chunk_id`, `parent_id`, `doc_id`, `rank`, `score`, `text`.
  - `route`: Tuyến thực thi (`extractive`, `hybrid_rag`, hoặc `abstain`).
  - `prompt`: Toàn văn prompt gửi tới Generator (`null` nếu đi nhánh thuần Extractive).
  - `answer`: Câu trả lời cuối cùng của hệ thống.
  - `citations`: Danh sách trích dẫn đã xác thực kèm tọa độ `(doc_id, char_start, char_end)`.
  - `latency_ms`: Đối tượng đo độ trễ chi tiết (`retrieval_ms`, `rerank_ms`, `routing_ms`, `inference_ms`, `total_ms`).
  - `metrics`: Các chỉ số định lượng (`em`, `f1`, `recall_at_k`, `mrr_at_k`, `faithfulness`, `hallucination_flag`, ...).
- Luôn so sánh log JSONL mới với bản baseline trước đó để phát hiện hồi quy chất lượng hoặc tăng độ trễ bất thường.

## 5. Cổng nghiệm thu trước khi chuyển Milestone

- Chạy `uv run pytest` (0 failed) và `uv run ruff check .` (0 errors).
- Cập nhật kết quả chạy thực tế vào bảng tác vụ trước khi bắt đầu Milestone kế tiếp.
