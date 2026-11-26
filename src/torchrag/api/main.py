"""FastAPI application factory.

Run with ``uvicorn torchrag.api.main:create_app --factory``.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from starlette.responses import Response

from torchrag import __version__
from torchrag.api.routes import router
from torchrag.config import Settings, get_settings
from torchrag.container import Container, build_container
from torchrag.errors import (
    EmptyDocumentError,
    LLMError,
    LLMRefusalError,
    ObjectNotFoundError,
    UnsupportedFileTypeError,
)
from torchrag.logging_config import configure_logging, get_logger
from torchrag.observability import HTTP_LATENCY, HTTP_REQUESTS

log = get_logger(__name__)


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or (container.settings if container else get_settings())
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = container or build_container(settings)
        log.info(
            "api_started",
            env=settings.env,
            embedder=app.state.container.embedder.name,
            llm=app.state.container.llm.name,
            vector_backend=settings.vector_backend,
            queue_backend=settings.queue_backend,
        )
        yield
        log.info("api_stopped")

    app = FastAPI(
        title="torchrag",
        version=__version__,
        description="Cloud-native RAG platform on PyTorch",
        lifespan=lifespan,
    )
    app.include_router(router)

    @app.middleware("http")
    async def observability_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - start
        route = request.scope.get("route")
        route_path = getattr(route, "path", "unmatched")
        HTTP_REQUESTS.labels(request.method, route_path, response.status_code).inc()
        HTTP_LATENCY.labels(request.method, route_path).observe(elapsed)
        response.headers["x-request-id"] = request_id
        if route_path not in {"/healthz", "/readyz", "/metrics"}:
            log.info(
                "http_request",
                method=request.method,
                path=route_path,
                status=response.status_code,
                duration_ms=round(elapsed * 1000, 1),
            )
        return response

    def _error(code: int) -> Callable[[Request, Exception], Awaitable[JSONResponse]]:
        async def handler(_: Request, exc: Exception) -> JSONResponse:
            return JSONResponse({"detail": str(exc)}, status_code=code)

        return handler

    app.add_exception_handler(UnsupportedFileTypeError, _error(415))
    app.add_exception_handler(EmptyDocumentError, _error(422))
    app.add_exception_handler(ObjectNotFoundError, _error(status.HTTP_404_NOT_FOUND))
    app.add_exception_handler(LLMRefusalError, _error(422))
    app.add_exception_handler(LLMError, _error(status.HTTP_502_BAD_GATEWAY))
    return app
