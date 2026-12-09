"""Rate limiting básico en memoria para los endpoints de chat (Etapa 4).

Implementa una ventana deslizante por IP. No requiere dependencias externas.
Es adecuado para desarrollo y despliegues de instancia única; para producción
con múltiples workers se recomienda un rate limiter distribuido (Redis, etc.).
"""

from __future__ import annotations

import logging
import time
from collections import deque
from threading import Lock

from fastapi import Request
from fastapi.responses import JSONResponse

from spark_rag.config import get_settings

logger = logging.getLogger(__name__)


class RateLimiter:
    """Ventana deslizante simple: máximo *max_requests* por *window_seconds* por IP.

    Almacena timestamps en un ``deque`` por IP. En cada petición se purgan los
    timestamps fuera de la ventana antes de verificar el límite.
    """

    def __init__(self, max_requests: int = 30, window_seconds: float = 60.0) -> None:
        self._max = max_requests
        self._window = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = Lock()

    def check(self, request: Request) -> JSONResponse | None:
        """Verifica si la petición de *request* está dentro del límite.

        Returns:
            ``None`` si está permitida, o un ``JSONResponse`` 429 si excede el límite.
        """
        client_ip = self._get_ip(request)
        now = time.monotonic()
        cutoff = now - self._window

        with self._lock:
            hits = self._hits.get(client_ip)
            if hits is None:
                hits = deque()
                self._hits[client_ip] = hits

            # Purgar timestamps antiguos.
            while hits and hits[0] < cutoff:
                hits.popleft()

            if len(hits) >= self._max:
                retry_after = int(hits[0] - cutoff) + 1
                logger.warning(
                    "Rate limit: IP %s excedió %d req/min.",
                    client_ip,
                    self._max,
                )
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "rate_limit_exceeded",
                        "detail": (
                            f"Demasiadas peticiones. Reintenta en {retry_after} s."
                        ),
                    },
                    headers={"Retry-After": str(retry_after)},
                )

            hits.append(now)
            return None

    def reset(self) -> None:
        """Limpia todos los contadores (útil en tests)."""
        with self._lock:
            self._hits.clear()

    @staticmethod
    def _get_ip(request: Request) -> str:
        """Extrae la IP del cliente, respetando X-Forwarded-For."""
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
        if request.client:
            return request.client.host
        return "unknown"


# Singleton compartido. Se crea lazy para leer settings en el momento correcto.
_limiter: RateLimiter | None = None


def get_rate_limiter() -> RateLimiter:
    """Devuelve el rate limiter global, creándolo si no existe."""
    global _limiter  # noqa: PLW0603
    if _limiter is None:
        settings = get_settings()
        _limiter = RateLimiter(max_requests=settings.rate_limit_per_minute)
    return _limiter


def reset_rate_limiter() -> None:
    """Resetea el limiter global (útil en tests)."""
    global _limiter  # noqa: PLW0603
    if _limiter is not None:
        _limiter.reset()
    _limiter = None


class RateLimitExceeded(Exception):
    """Se lanza cuando una IP supera el límite de peticiones.

    Transporta la respuesta ya construida (429 + cuerpo controlado) para que
    el manejador de la API la devuelva tal cual, sin exponer detalles internos.
    """

    def __init__(self, response: JSONResponse) -> None:
        super().__init__("rate limit exceeded")
        self.response = response


async def check_rate_limit(request: Request) -> None:
    """Dependencia FastAPI: verifica el rate limit y aborta con 429 si excede.

    Uso::

        @router.post("/chat", dependencies=[Depends(check_rate_limit)])
        def chat(...): ...
    """
    limiter = get_rate_limiter()
    result = limiter.check(request)
    if result is not None:
        raise RateLimitExceeded(result)
