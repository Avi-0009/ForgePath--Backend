"""Synchronous PostgreSQL connections for bounded storage operations."""
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url


def postgres_sync_engine(database_url: str):
    url = make_url(database_url)
    if url.get_backend_name() != "postgresql":
        raise ValueError("PostgreSQL storage requires PostgreSQL")
    query = dict(url.query)
    ssl = query.pop("ssl", None)
    if ssl is not None:
        if "sslmode" in query and query["sslmode"] != ssl:
            raise ValueError("Conflicting PostgreSQL SSL modes")
        query["sslmode"] = ssl
    return create_engine(
        url.set(drivername="postgresql+psycopg", query=query),
        hide_parameters=True, pool_size=2, max_overflow=0, pool_timeout=5,
        pool_pre_ping=True, connect_args={"connect_timeout": 5},
    )
