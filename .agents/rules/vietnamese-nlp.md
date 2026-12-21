---
trigger: model_decision
description: Quy chuẩn xử lý ngôn ngữ tự nhiên & văn bản pháp luật tiếng Việt (Unicode NFC, đồng nhất tách từ pyvi/vncorenlp, offset doc_stride PhoBERT, chống rò rỉ ngưỡng No-Answer UIT-ViQuAD 2.0, phân cấp 7 tầng Phần/Chương/Mục/Tiểu mục/Điều/Khoản/Điểm và số hiệu pháp luật VLSP 2025).
---

# Luật Chuyên biệt: Xử lý Tiếng Việt & Văn bản Quy phạm Pháp luật

Áp dụng khi làm việc với tiền xử lý tiếng Việt, tokenization, phân tích văn bản pháp luật/quy chế, đánh giá EM/F1, Extractive QA (PhoBERT-v2 / XLM-R), BM25 hoặc các bộ dữ liệu `taidng/UIT-ViQuAD2.0` và `longstnguyen/vlsp2025-*`.

## 1. Bắt buộc chuẩn hóa Unicode NFC & Ánh xạ lại Offset NFD -> NFC

- Mọi chuỗi tiếng Việt (văn bản luật, tài liệu tải lên, câu hỏi, ngữ cảnh, đáp án vàng, dự đoán, metadata `hierarchy_path`, `doc_id`, `trace_id`) PHẢI đi qua `unicodedata.normalize("NFC", text)` ngay tại biên đầu vào.
- Khi nạp dữ liệu ngoài (như JSON/Hugging Face) có thể chứa ký tự tổ hợp NFD làm thay đổi độ dài chuỗi, BẮT BUỘC quy đổi chỉ số `answer_start` bằng `remap_char_offset_to_nfc(raw_text, raw_offset)` trước khi cắt chuỗi NFC; nếu chế độ `strict_offset=True` mà lệch biên hoặc lệch văn bản thì phải Fail-Fast ném `ValueError` rõ ngữ cảnh.
- Không sửa đổi nội dung văn bản gốc sau bước chuẩn hóa NFC để tài liệu NFC đóng vai trò **Single Source of Truth** cho mọi tọa độ `(start_char, end_char)`.

## 2. Đồng nhất bộ tách từ tiếng Việt giữa PhoBERT, BM25 và Span Grounding

- Phải dùng **một bộ tách từ (word segmenter) thống nhất** qua `Protocol` từ `src/ingestion/text_norm.py` (đọc `nlp.word_segmenter` từ `configs/base.yaml`, mặc định `pyvi` và hỗ trợ hook `vncorenlp`).
- Cả **PhoBERT-v2** (ghép âm tiết bằng dấu `_`, ví dụ `học_bổng`, `văn_bản_quy_phạm_pháp_luật`), **BM25** (`BM25Retriever.load` phải kiểm tra khớp loại segmenter khi nạp index, lệch phải Fail-Fast) và **Span Grounding / Verifier** PHẢI dùng chung bộ tách từ để không lệch phân phối từ vựng.
- Không tách đứt dấu chấm thập phân hoặc dấu phẩy số học tiếng Việt (`3.60`, `3,60`, `120%`, `450.000`).

## 3. Bảo toàn Offset Mapping chính xác qua `doc_stride` & BPE `<unk>`

- Khi ngữ cảnh vượt `max_length` (với PhoBERT-v2 bắt buộc `max_length <= 256`), trượt cửa sổ bằng `doc_stride` (đọc từ `configs/extractive.yaml`) kèm ánh xạ 2 chiều chính xác về chuỗi gốc NFC chưa tách từ.
- Phải xử lý an toàn:
  - Văn bản gốc vốn đã có dấu `_`, nhiều khoảng trắng liên tiếp, ký tự đặc biệt khiến BPE sinh `<unk>` (dùng cơ chế lookahead token kế tiếp để không nuốt nhầm phần còn lại của câu vào `<unk>`).
  - Đáp án xuất hiện lặp lại nhiều lần trong cùng đoạn văn hoặc nằm sát ranh giới cửa sổ `doc_stride`.
- Đáp án trích xuất cuối cùng PHẢI cắt trực tiếp từ `original_context[char_start:char_end]` (không bao giờ trả chuỗi còn dính dấu `_` ghép từ của PhoBERT).

## 4. Xử lý `unanswerable` (No-Answer) & Chống Rò rỉ Nhãn Tập `test`

- Bảo toàn `is_impossible` và `plausible_answers` (chỉ dùng phân tích lỗi, tuyệt đối không dùng `plausible_answers` làm nhãn dương khi train).
- Mọi mẫu `is_impossible == True` hoặc cửa sổ `doc_stride` không chứa trọn vẹn đáp án vàng đều gán `start_position = end_position = cls_index`.
- Khi hậu xử lý logits:
  - Bắt buộc lọc bỏ các vị trí logit không hữu hạn (`not math.isfinite(val)` như `NaN`, `±inf` do tràn FP16) trước khi xếp hạng ứng viên `start`/`end` và tính `null_score`.
  - Tính `score_diff = min_null_score - best_non_null_score`; nếu `score_diff > no_answer_threshold` thì trả `""` (`is_unanswerable = True`).
- **Luật Chống Data Leakage**:
  - `no_answer_threshold` CHỈ được quét tối ưu trên tập `validation` và xuất ra `{checkpoint_dir}/threshold.json`.
  - Khi chạy `--mode eval` trên tập `test`, BẮT BUỘC nạp ngưỡng cố định từ `threshold.json` (hoặc `configs/extractive.yaml`); nghiêm cấm tự động tối ưu lại ngưỡng trên nhãn tập `test`.
- Báo cáo đầy đủ 3 nhóm `Overall`, `HasAns`, `NoAns`.

## 5. Quy chuẩn Văn bản Quy phạm Pháp luật Việt Nam (Luật Ban hành VBQPPL & VLSP 2025)

- **Phân cấp pháp điển 7 tầng + Phụ lục**:
  - Tầng phân tích cấu trúc (`src/ingestion/parser.py`, `parent_child_chunker.py`, `hf_datasets.py`) phải nhận diện và bảo toàn đúng thứ tự phân cấp chuẩn pháp luật Việt Nam:
    `Phần` (*Phần thứ nhất*, *Phần I*) `>` `Chương` (*Chương I*, hoặc *Phụ lục I*) `>` `Mục` (*Mục 1*) `>` `Tiểu mục` (*Tiểu mục 1*) `>` `Điều` (*Điều 1*, *Điều 64a*) `>` `Khoản` (*Khoản 1*, hoặc dòng đánh số pháp quy `1. ...`, `2a. ...` nằm trong một `Điều`) `>` `Điểm` (*Điểm a*, *Điểm đ*, hoặc dòng `a) ...`, `đ) ...` nằm trong `Khoản`/`Điều`).
  - Khi bước sang cấp cao hơn (ví dụ sang `Chương` hoặc `Mục` mới), toàn bộ biến trạng thái của các cấp thấp hơn (`Tiểu mục`, `Điều`, `Khoản`, `Điểm`) phải được reset về `None` để không gán nhầm ngữ cảnh điều khoản cũ.
- **Nhận diện Số hiệu Văn bản Pháp luật (`DocIdentity`)**:
  - Phải nhận diện đầy đủ cả hai nhóm số hiệu thực tế trong hệ thống pháp luật Việt Nam:
    1. Số hiệu có năm ban hành: `61/2024/QH15`, `15/2024/NĐ-CP`, `01/2025/TT-BGDĐT`, `02/2024/TTLT-BCA-BQP`, `45/2024/NQ-UBTVQH15`, `01/2024/NQ-HĐTP`, `03/2023/PL-UBTVQH15` (hậu tố sau dấu `/` thứ hai phải bắt đầu bằng chữ cái `[A-ZĐ]` để không bắt nhầm ngày tháng hay phân số).
    2. Số hiệu không có năm ở giữa (Văn bản hợp nhất, Quyết định, Chỉ thị, Nghị quyết hành chính): `01/VBHN-VPQH`, `1234/QĐ-TTg`, `108/QĐ-ĐHCN`, `15/CT-TTg`, `88/NQ-CP`.
  - Khi chuyển `DocIdentity` sang `doc_id` / slug ASCII, bắt buộc chuyển tường minh `Đ -> D`, `đ -> d` trước khi tách dấu Unicode (`15/2024/NĐ-CP` -> `vlsp_15_2024_ND-CP`, không làm mất chữ `D`).
- **Đối khớp Đích Pháp luật Chống Dương tính Giả**:
  - Nghiêm cấm dùng phép `in` (substring thô) để chấm điểm truy hồi điều khoản pháp luật (vì `"Điều 1"` sẽ khớp nhầm `"Điều 10"`, `"Điều 15"`, `"Điều 1a"`). Bắt buộc dùng regex biên từ Unicode `(?<![^\W_])...(?![^\W_])`.
  - Khi câu hỏi/đáp án tham chiếu đúng **1** văn bản luật kèm các `Điều X`, phải ghép nhãn tổ hợp `DocIdentity::Điều X` để bắt buộc hệ thống truy hồi đúng cả văn bản luật lẫn điều khoản. Khi tham chiếu **>= 2** văn bản luật khác nhau trong cùng mẫu, giữ danh sách `DocIdentity` độc lập (không ghép chéo luật đầu cho điều khoản của luật thứ hai).
