"""Shared Redis connection pool and key helpers."""

import redis
from src.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

_redis_pool: redis.ConnectionPool | None = None


def get_redis_client() -> redis.Redis:
    """Return a Redis client backed by the shared connection pool."""
    global _redis_pool
    if _redis_pool is None:
        _redis_pool = redis.ConnectionPool(
            host=settings.redis_host,
            port=settings.redis_port,
            max_connections=50,
            decode_responses=True,
            socket_connect_timeout=1.0,
            socket_timeout=1.0,
        )
    return redis.Redis(connection_pool=_redis_pool)



def check_redis_health(client: redis.Redis | None = None) -> bool:
    """Check whether Redis responds to ping."""
    try:
        r = client or get_redis_client()
        return bool(r.ping())
    except (redis.RedisError, ConnectionError, OSError, Exception) as e:
        logger.warning(f"Redis healthcheck probe failed: {e}")
        return False


def format_card_stream_key(card_id: str | int) -> str:
    """Return the Redis hash key for a card's stream features."""
    return f"card:{card_id}:stream_features"


def format_card_window_key(card_id: str | int) -> str:
    """Return the Redis sorted set key for a card's sliding window events."""
    return f"card:{card_id}:events_window"
