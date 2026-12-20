---
trigger: model_decision
description: Quy chuẩn xử lý ngôn ngữ tự nhiên tiếng Việt (Unicode NFC, đồng nhất tách từ pyvi/vncorenlp cho PhoBERT và BM25, ánh xạ offset doc_stride chính xác, và xử lý câu không trả lời được trên UIT-ViQuAD 2.0).
---

# Luật Chuyên biệt: Xử lý Ngôn ngữ Tự nhiên Tiếng Việt

Áp dụng khi làm việc với tiền xử lý văn bản tiếng Việt, tokenization, đánh giá EM/F1, Extractive QA (PhoBERT-v2 / XLM-R), BM25 hoặc bộ dữ liệu UIT-ViQuAD 2.0.

## 1. Bắt buộc chuẩn hóa Unicode NFC

- Mọi chuỗi văn bản tiếng Việt (tài liệu đầu vào, câu hỏi, ngữ cảnh, đáp án vàng và dự đoán mô hình) PHẢI đi qua `unicodedata.normalize("NFC", text)` trước khi tách từ, lập chỉ mục, cắt chunk, tìm offset hoặc tính chỉ số EM/F1.
- Mục đích: Loại bỏ sai lệch mã tổ hợp NFD vs dựng sẵn NFC (ví dụ các ký tự dấu thanh tiếng Việt) gây lệch vị trí ký tự `answer_start` và làm giảm Recall của BM25 cũng như điểm EM.
- Không sửa đổi nội dung văn bản gốc làm thay đổi độ dài ký tự trước khi tính tọa độ highlight; việc chuẩn hóa NFC được thực hiện một lần ngay khi nạp tài liệu gốc làm nguồn chuẩn duy nhất (Single Source of Truth).

## 2. Đồng nhất bộ tách từ tiếng Việt giữa PhoBERT và BM25

- Phải dùng **một bộ tách từ (word segmenter) thống nhất** qua interface chung (đọc `nlp.word_segmenter` từ `configs/base.yaml`, hỗ trợ `pyvi` mặc định trên Windows/CI và tùy chọn `vncorenlp` khi cần).
- Cả nhánh **PhoBERT-v2** (vốn được huấn luyện trên văn bản đã ghép âm tiết bằng dấu `_`, ví dụ `học_bổng`, `sinh_viên`) và nhánh **BM25** (truy hồi từ khóa tiếng Việt) PHẢI dùng chung cùng một hàm tách từ & chuẩn hóa để tránh lệch phân phối từ vựng giữa index và query.
- Đối với mô hình subword không yêu cầu tách từ trước như `xlm-roberta-base`, hành vi bật/tắt tách từ được điều khiển hoàn toàn bởi cờ `use_word_segmentation` trong `configs/extractive.yaml`, không hardcode theo chuỗi tên mô hình.

## 3. Bảo toàn Offset Mapping chính xác khi trượt cửa sổ (`doc_stride`)

- Khi văn bản vượt quá `max_length`, phải trượt cửa sổ bằng `doc_stride` (đọc từ `configs/extractive.yaml`) kèm đầy đủ ánh xạ chỉ số ký tự `(char_start, char_end)` về **ngữ cảnh gốc chưa tách từ (đã chuẩn hóa NFC)**.
- Với PhoBERT-v2 (văn bản đã chèn dấu `_` nối âm tiết trong từ ghép):
  - Phải xây dựng bảng ánh xạ tường minh giữa vị trí ký tự trong chuỗi đã tách từ và chuỗi gốc chưa tách từ trước khi tokenize BPE.
  - Phải xử lý an toàn trường hợp văn bản gốc vốn đã chứa dấu `_`, nhiều khoảng trắng liên tiếp, dấu câu dính liền hoặc cụm từ đáp án xuất hiện lặp lại nhiều lần trong cùng đoạn văn.
  - Đáp án trích xuất cuối cùng PHẢI cắt trực tiếp từ văn bản gốc theo `original_context[char_start:char_end]` để đảm bảo hiển thị tự nhiên (không dính `_`) và highlight chuẩn xác 100% trên giao diện.
- Bắt buộc có unit test cho các ca biên: đáp án nằm sát ranh giới cửa sổ `doc_stride`, đáp án xuất hiện 2 lần trong context, và văn bản chứa bảng/số liệu tiếng Việt.

## 4. Xử lý `unanswerable` (No-Answer) theo chuẩn UIT-ViQuAD 2.0

- Bảo toàn đầy đủ trường `is_impossible` và danh sách `answers` rỗng (cũng như `plausible_answers` để phân tích lỗi, nhưng tuyệt đối không dùng `plausible_answers` làm nhãn dương khi huấn luyện).
- Khi huấn luyện Extractive QA:
  - Mọi mẫu có `is_impossible == True`, hoặc mọi cửa sổ `doc_stride` không chứa trọn vẹn đáp án vàng, đều gán nhãn về vị trí token `CLS` (`start_position = cls_index`, `end_position = cls_index`).
- Khi suy luận & hậu xử lý:
  - Tính `null_score = start_logits[cls_index] + end_logits[cls_index]` (lấy giá trị nhỏ nhất qua các cửa sổ của cùng một mẫu theo chuẩn SQuAD v2.0).
  - Tính điểm chênh lệch `score_diff = null_score - best_non_null_score`. Nếu `score_diff > no_answer_threshold` thì trả về `""` (No-Answer / `is_unanswerable = True`).
  - Tham số `no_answer_threshold` phải được quét tối ưu trên tập validation bằng `src/extractive/threshold.py` và lưu vào `configs/extractive.yaml`.
- Khi đánh giá EM/F1 tiếng Việt:
  - Luôn báo cáo đầy đủ 3 nhóm: `Overall`, `HasAns` (câu trả lời được) và `NoAns` (câu không trả lời được), đồng thời chuẩn hóa dấu câu, chữ thường, khoảng trắng và Unicode NFC đồng nhất.
