import time
from contextlib import asynccontextmanager, contextmanager
from typing import Any

from fastapi import FastAPI

from app.config import settings

try:
    from opentelemetry import trace
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

    _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover - optional fallback for minimal local envs
    _OTEL_AVAILABLE = False


class _NoOpSpan:
    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def __enter__(self) -> "_NoOpSpan":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        pass


class _NoOpTracer:
    def start_as_current_span(self, name: str) -> _NoOpSpan:
        return _NoOpSpan()


_telemetry_configured = False


def setup_telemetry(app: FastAPI) -> None:
    """Configure OpenTelemetry request and per-stage span instrumentation."""
    global _telemetry_configured
    if not _OTEL_AVAILABLE:
        return

    if not _telemetry_configured:
        resource = Resource.create({"service.name": "production-rag-system"})
        provider = TracerProvider(resource=resource)
        if settings.otel_exporter.lower() == "console":
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        _telemetry_configured = True

    FastAPIInstrumentor.instrument_app(app)


def get_tracer(name: str = "rag-assistant"):
    if not _OTEL_AVAILABLE:
        return _NoOpTracer()
    return trace.get_tracer(name)


@contextmanager
def trace_stage(
    stage_name: str,
    timings: dict[str, float] | None = None,
    timing_key: str | None = None,
    attributes: dict[str, Any] | None = None,
):
    """Synchronous OpenTelemetry span + high-precision latency timer."""
    tracer = get_tracer()
    start = time.perf_counter()
    with tracer.start_as_current_span(stage_name) as span:
        if attributes:
            for k, v in attributes.items():
                span.set_attribute(k, v)
        try:
            yield span
        finally:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            span.set_attribute("latency_ms", elapsed_ms)
            if timings is not None:
                timings[timing_key or f"{stage_name}_ms"] = elapsed_ms


@asynccontextmanager
async def trace_stage_async(
    stage_name: str,
    timings: dict[str, float] | None = None,
    timing_key: str | None = None,
    attributes: dict[str, Any] | None = None,
):
    """Async OpenTelemetry span + high-precision latency timer."""
    tracer = get_tracer()
    start = time.perf_counter()
    with tracer.start_as_current_span(stage_name) as span:
        if attributes:
            for k, v in attributes.items():
                span.set_attribute(k, v)
        try:
            yield span
        finally:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            span.set_attribute("latency_ms", elapsed_ms)
            if timings is not None:
                timings[timing_key or f"{stage_name}_ms"] = elapsed_ms

