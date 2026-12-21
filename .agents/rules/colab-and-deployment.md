---
trigger: glob
globs: "notebooks/**, Dockerfile, .dockerignore, docker-compose.yml, scripts/**, pyproject.toml, .github/**"
description: Quy chuẩn cho Google Colab Thin Launchers (nbformat 4.5, không lưu output bẩn, bảo vệ GPU/Drive/uvicorn), Docker 2-stage uv sync, .dockerignore và GitHub Actions CI.
---

# Luật Chuyên biệt: Google Colab Launchers, Docker & CI/CD

Áp dụng tự động khi chỉnh sửa `notebooks/*.ipynb`, `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `scripts/*`, `pyproject.toml` hoặc `.github/workflows/*`.

## 1. Quy chuẩn Thin Colab Launchers (`notebooks/*.ipynb`)

- **Kiến trúc Thin Launcher**: Notebook chỉ đảm nhiệm khai báo biểu mẫu `#@param`, kiểm tra GPU, mount Google Drive, nạp Secrets (`HF_TOKEN`, `LLM_API_KEY`) và gọi CLI từ `src/` qua hàm `run_step()` phát log thời gian thực & Fail-Fast khi `returncode != 0`. **Cấm** viết lặp lại logic mô hình, tiền xử lý hoặc đánh giá bên trong cell notebook.
- **Chuẩn định dạng & Vệ sinh Git bắt buộc**:
  - Định dạng `nbformat: 4`, `nbformat_minor: 5`; mọi cell phải có trường `id` duy nhất không rỗng; mã Python trong mọi code cell phải hợp lệ `ast.parse()` (tránh lồng dấu nháy cùng loại bên trong biểu thức f-string).
  - **Cấm commit trạng thái chạy bẩn**: Trước khi commit vào Git, TẤT CẢ code cell trong mọi tệp `notebooks/*.ipynb` BẮT BUỘC có `"outputs": []` và `"execution_count": null`.
- **Các chốt an toàn bắt buộc trên môi trường Colab thực tế**:
  1. **Kiểm tra GPU sớm**: Với tác vụ QLoRA 4-bit (`bitsandbytes`), bắt buộc `assert HAS_GPU` ngay từ bước kiểm tra môi trường trước khi tải gói/trọng số nặng.
  2. **Đồng nhất trình thông dịch Python cho Smoke Test**: Luôn truyền `extra_env={"SMOKE_PYTHON": sys.executable}` khi gọi `bash scripts/smoke_test.sh --mode testclient` để dùng đúng môi trường hệ thống của Colab (không tạo `.venv` rỗng).
  3. **Sao lưu Google Drive an toàn**: Đọc đường dẫn Qdrant từ `cfg.resolve_path(cfg.rag.qdrant.local_path)` (cấm hardcode `"qdrant_local"`) và LUÔN kiểm tra `src.resolve() != dst.resolve()` trước khi `shutil.rmtree` / `shutil.copytree` / `shutil.copy2` để tránh tự xóa dữ liệu hoặc văng `SameFileError` khi `WORKDIR` nằm ngay trên Drive.
  4. **Khởi chạy FastAPI Demo không Deadlock**: Khi mở `uvicorn` nền trên Colab, bắt buộc ghi `stdout`/`stderr` ra tệp log tạm bằng context manager (`with api_log_path.open("w", encoding="utf-8") as log_fh:`), tuyệt đối không dùng `stdout=subprocess.PIPE` mà không đọc; trong vòng lặp chờ `/health` phải kiểm tra `api_proc.poll() is not None` để dừng ngay nếu tiến trình sập sớm và dành đủ thời gian (tối thiểu 180 giây) cho lần đầu tải mô hình `BAAI/bge-m3`.
  5. **Tối ưu phần cứng A100**: Khi người dùng chọn `APP_ENV="colab_a100"`, hệ thống tự động chuyển sang `bf16=True` / `bfloat16`.

## 2. Quy chuẩn Packaging, Docker & `.dockerignore`

- **Phân tách phụ thuộc trong `pyproject.toml`**:
  - Giữ `[project].dependencies` gọn nhẹ (`pydantic`, `pydantic-settings`, `pyyaml`, `pyvi`, `numpy`, `httpx`) để môi trường phát triển/CI cài đặt trong vài giây.
  - Tách rõ các nhóm tùy chọn: `[dev]`, `[app]`, `[docker]`, `[ml]`, `[rag]`, `[qlora]`, `[eval]`.
- **Docker Build 2 Pha & Bảo mật Context**:
  - `Dockerfile` phải copy đủ `pyproject.toml`, `uv.lock`, `README.md` và chạy `uv sync --frozen --no-dev --no-install-project --extra app --extra docker` trước khi copy `src/` và `app/` để tối ưu Docker layer cache.
  - `.dockerignore` BẮT BUỘC loại trừ `.venv/`, `.git/`, `.env*`, `data/raw/`, `data/processed/`, `checkpoints/`, `outputs/`, `notebooks/`, `tests/`, `.pytest_cache/`, `.ruff_cache/` để không làm phình image và tuyệt đối không làm lộ bí mật `.env` vào container.

## 3. Quy chuẩn Pipeline CI (`.github/workflows/ci.yml`)

- Mọi lượt `push` và `pull_request` phải được kiểm chứng tự động bằng `uv sync --frozen --extra dev --extra app` và chạy đủ 4 cổng chất lượng:
  1. `uv run ruff check .`
  2. `uv run ruff format --check .`
  3. `uv run pytest -v`
  4. `bash scripts/smoke_test.sh --mode testclient`
