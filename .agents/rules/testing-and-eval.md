---
trigger: model_decision
description: Quy định kiểm thử 4 lớp bắt buộc, cấm test hình thức hoặc mock quá sâu, danh mục Adversarial Edge Cases bắt buộc, kiểm thử AST thực thi luật kiến trúc và chuẩn log Regression JSONL.
---

# Luật Chuyên biệt: Kiểm thử 4 Lớp, Chống Test Hình Thức & Đánh giá Hồi quy

Áp dụng khi viết/sửa bài test trong `tests/`, thiết kế vòng lặp huấn luyện (Extractive QA / QLoRA), đánh giá chất lượng Retrieval/RAG, hoặc nghiệm thu trước khi chốt Milestone / push code.

## 1. Nguyên tắc Cốt lõi: Cấm "Test Hình Thức" & Cấm Mock Quá Sâu

- **Cấm test hình thức**: Không bao giờ viết bài test chỉ kiểm tra `assert result is not None`, `assert isinstance(result, dict)` hoặc `assert len(chunks) > 0` mà bỏ qua kiểm chứng kết quả nghiệp vụ thực sự.
  - Mọi bài test chunking/grounding PHẢI đối chiếu khớp từng ký tự: `doc.content[start_char:end_char] == chunk.text` và `parent.text[span.start_char:span.end_char] == span.quote`.
  - Mọi bài test router/API PHẢI kiểm tra chính xác `route` / `route_used`, `routing_reason`, `is_abstained`, mã HTTP (`200`, `201`, `400`, `413`, `422`, `502`), thứ tự 5 event SSE và nội dung đáp án.
- **Cấm mock che khuất lỗi thật**: Không mock chính hàm/lớp đang cần kiểm thử; khi kiểm thử `QAService`, `QdrantChildStore`, `SQLiteParentDocstore`, `FastAPI lifespan` hoặc `UI Proxy`, phải đi qua luồng thực thi thật với in-memory/SQLite tạm và ASGI transport thật.

## 2. Kiểm thử 4 Lớp Bắt buộc

1. **Lớp 1 — Unit & Adversarial Edge-Case Tests (`pytest`)**:
   - Chạy hoàn toàn offline, không cần GPU, không tải mô hình từ Internet.
   - **Danh mục Edge Cases bắt buộc phải luôn xanh**:
     - Tiếng Việt tổ hợp **NFD vs NFC** xuyên suốt từ upload/JSON → chunking → BM25/Dense → highlight offset.
     - Văn bản pháp luật 7 tầng (`Phần > Chương > Mục > Tiểu mục > Điều 64a > Khoản 1. > Điểm đ)`) và số hiệu đa dạng (`NĐ-CP`, `TT-BGDĐT`, `VBHN-VPQH`, `QĐ-TTg`), đối khớp biên từ `Điều 1` không khớp nhầm `Điều 10` / `Điều 1a`.
     - Bảng Markdown 0 dòng dữ liệu và bảng có ô trống `| | |` + giữ `table_caption` đi kèm bảng.
     - Trích dẫn ma (`[99]`, `[0]`), số liệu bịa đặt ngoài nguồn, và Hard Negative trùng từ khóa điều khoản nhưng hỏi tiền/lệ phí (phải từ chối trả lời, không bịa số ngày thành số tiền).
     - Cực trị logits Reranker/Extractive (`-1000`, `+1000`, `NaN`, `±inf`, toàn điểm âm) và phục hồi lỗi LLM (`llm_stream_error`) / mất kết nối backend (`502`).
     - Đọc/ghi đồng thời đa luồng trên `BM25Retriever`, `InMemoryQdrantChildStore`, `SQLiteParentDocstore` và khôi phục trạng thái sau khi khởi động lại `QAService`.
   - **Kiểm thử Tự động Thực thi Luật Kiến trúc (AST & Repo Hygiene)**:
     - Quét AST toàn bộ `src/` và `app/` đảm bảo không thiếu `encoding="utf-8"`, không hardcode tên mô hình/khóa bí mật, `AGENTS.md` `< 12 KB`, `.agents/rules/*.md` phẳng & đúng YAML frontmatter, và toàn bộ `notebooks/*.ipynb` sạch `outputs: []` / `execution_count: null`.
2. **Lớp 2 — Overfit-1-Batch Test (Bắt buộc trước mọi lượt Train thật trên Colab)**:
   - Chạy trên đúng 1 batch cân bằng `HasAns`/`NoAns` từ `data/tiny/` cho cả Extractive QA (`src/extractive/trainer.py --mode overfit`) và QLoRA (`src/generation/qlora_train.py --mode overfit`).
   - Nếu loss không giảm dưới `target_max_loss` hoặc EM không đạt ngưỡng cấu hình: DỪNG ngay, cấm chạy huấn luyện toàn tập.
3. **Lớp 3 — End-to-End Smoke Test (`data/tiny/` & `scripts/smoke_test.sh`)**:
   - Kiểm chứng toàn tuyến `Ingest -> Index -> Hybrid Retrieve -> Smart Router -> SSE 5 Events -> Feedback` qua cả `pytest` và `bash scripts/smoke_test.sh --mode testclient`.
   - Bài test cần tải trọng số thật hoặc GPU bắt buộc gắn `@pytest.mark.slow` hoặc `@pytest.mark.colab`.
4. **Lớp 4 — Regression Evaluation & Log JSONL (`outputs/eval_logs/`)**:
   - Mọi lượt đánh giá (Extractive QA, Retrieval 4 cấu hình, RAGAS/Hallucination) PHẢI ghi log JSONL UTF-8 (`ensure_ascii=False`) vào `outputs/eval_logs/` kèm đủ: `run_id`, `timestamp`, `milestone`, `config_hash`, `sample_id`, `question`, `retrieved_chunks`, `route`, `prompt`, `answer`, `citations`, `latency_ms`, `metrics`.
   - Tuyệt đối không dùng tập `test` để tối ưu `no_answer_threshold`; luôn tách riêng `run_id` và `milestone` theo từng split (`validation` vs `test`).

## 3. Cổng Nghiệm thu Bắt buộc (4 Lệnh Hard Gate)

Trước khi chốt bất kỳ thay đổi nào hoặc push lên nhánh `main`, cả 4 lệnh sau PHẢI trả về exit code `0`:
1. `uv run ruff check .`
2. `uv run ruff format --check .`
3. `uv run pytest -v`
4. `bash scripts/smoke_test.sh --mode testclient`
