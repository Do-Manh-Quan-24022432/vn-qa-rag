"""Máy chủ giao diện Demo tách biệt (`app/ui.py`) phục vụ static UI và proxy SSE/Upload an toàn."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from src.config import AppConfig, load_config

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_ui_app(
    *,
    cfg: AppConfig | None = None,
    api_base_url: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Khởi tạo ứng dụng UI nhẹ đọc `api_base_url` và `timeout` từ `configs/base.yaml` + `.env`."""
    resolved_cfg = cfg or load_config()
    server_cfg = resolved_cfg.base.server
    upstream_base = (api_base_url or server_cfg.api_base_url).rstrip("/")
    proxy_timeout = server_cfg.proxy_timeout_seconds
    stream_timeout = httpx.Timeout(
        connect=min(10.0, proxy_timeout),
        read=proxy_timeout,
        write=proxy_timeout,
        pool=10.0,
    )

    shared_client_state: dict[str, httpx.AsyncClient | None] = {"client": None}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        client = httpx.AsyncClient(transport=transport, timeout=stream_timeout)
        shared_client_state["client"] = client
        try:
            yield
        finally:
            await client.aclose()
            shared_client_state["client"] = None

    ui_app = FastAPI(
        title="Verifiable & Adaptive Vietnamese QA — Demo UI",
        version="1.0.0",
        lifespan=lifespan,
    )
    ui_app.state.api_base_url = upstream_base
    ui_app.state.proxy_timeout_seconds = proxy_timeout

    if STATIC_DIR.is_dir():
        ui_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @ui_app.middleware("http")
    async def disable_static_browser_cache(request: Request, call_next: object) -> Response:
        response: Response = await call_next(request)  # type: ignore[operator]
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

    @ui_app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Không tìm thấy giao diện tại app/static/index.html.",
            )
        return FileResponse(
            index_file,
            headers={"Cache-Control": "no-cache, must-revalidate"},
        )

    async def _proxy_request(request: Request, target_path: str) -> Response:
        url = f"{upstream_base}/{target_path.lstrip('/')}"
        if request.url.query:
            url = f"{url}?{request.url.query}"

        forward_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in {"host", "content-length", "connection"}
        }

        # SSE streaming proxy: ưu tiên dùng shared pool trong lifespan & dọn dẹp kể cả khi ngắt sớm
        if target_path.rstrip("/").endswith("query/stream"):
            body = await request.body()
            pooled = shared_client_state["client"]
            use_pooled = pooled is not None and not pooled.is_closed
            client = (
                pooled
                if use_pooled
                else httpx.AsyncClient(transport=transport, timeout=stream_timeout)
            )
            try:
                req = client.build_request(
                    request.method,
                    url,
                    headers=forward_headers,
                    content=body,
                )
                upstream_resp = await client.send(req, stream=True)
            except Exception as exc:
                if not use_pooled:
                    await client.aclose()
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Không thể kết nối tới API backend: {exc}",
                ) from exc

            cleaned = False

            async def _cleanup_sse() -> None:
                nonlocal cleaned
                if cleaned:
                    return
                cleaned = True
                await upstream_resp.aclose()
                if not use_pooled:
                    await client.aclose()

            async def _stream_upstream() -> AsyncIterator[bytes]:
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        yield chunk
                finally:
                    await _cleanup_sse()

            media_type = upstream_resp.headers.get("content-type") or "text/event-stream"
            return StreamingResponse(
                _stream_upstream(),
                status_code=upstream_resp.status_code,
                media_type=media_type,
                background=BackgroundTask(_cleanup_sse),
            )

        # Streaming request body cho upload/JSON (dùng shared connection pool trong lifespan)
        pooled = shared_client_state["client"]
        try:
            if pooled is not None and not pooled.is_closed:
                upstream_resp = await pooled.request(
                    request.method,
                    url,
                    headers=forward_headers,
                    content=request.stream(),
                )
            else:
                async with httpx.AsyncClient(transport=transport, timeout=stream_timeout) as client:
                    upstream_resp = await client.request(
                        request.method,
                        url,
                        headers=forward_headers,
                        content=request.stream(),
                    )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Không thể kết nối tới API backend: {exc}",
            ) from exc
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type"),
        )

    @ui_app.api_route("/health", methods=["GET"])
    async def proxy_health(request: Request) -> Response:
        return await _proxy_request(request, "health")

    @ui_app.api_route(
        "/api/{rest_path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    )
    async def proxy_api(rest_path: str, request: Request) -> Response:
        return await _proxy_request(request, f"api/{rest_path}")

    return ui_app


app = create_ui_app()


def main() -> None:
    """Chạy máy chủ UI theo cấu hình `server.ui_host` / `server.ui_port` từ YAML + `.env`."""
    server_cfg = load_config().base.server
    uvicorn.run("app.ui:app", host=server_cfg.ui_host, port=server_cfg.ui_port, reload=False)


if __name__ == "__main__":
    main()
