"""Transport-agnostic service layer. P1 wraps ``serve_generate`` in FastAPI routes."""

from llm_gateway.service.handler import serve_generate

__all__ = ["serve_generate"]
