"""Database engine and session management."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.infrastructure.database.models import Base

__all__ = ["Database", "get_database", "session_scope"]


class Database:
    """Owns the SQLAlchemy engine and hands out sessions."""

    def __init__(self, url: str | None = None, *, echo: bool | None = None) -> None:
        settings: Settings = get_settings()
        self.url = url or settings.sqlalchemy_url()
        self.engine: Engine = create_engine(
            self.url,
            echo=settings.echo_sql if echo is None else echo,
            future=True,
            # SQLite refuses cross-thread use by default, which breaks Streamlit.
            connect_args={"check_same_thread": False} if self.url.startswith("sqlite") else {},
        )
        if self.url.startswith("sqlite"):
            _enable_sqlite_pragmas(self.engine)
        self._session_factory = sessionmaker(
            bind=self.engine, expire_on_commit=False, future=True
        )

    def create_schema(self) -> None:
        """Create any missing tables. Alembic owns migrations of existing ones."""
        Base.metadata.create_all(self.engine)

    def drop_schema(self) -> None:
        Base.metadata.drop_all(self.engine)

    def session(self) -> Session:
        return self._session_factory()

    @contextmanager
    def transaction(self) -> Iterator[Session]:
        """A session that commits on success and rolls back on failure."""
        session = self.session()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def dispose(self) -> None:
        self.engine.dispose()


def _enable_sqlite_pragmas(engine: Engine) -> None:
    """Turn on foreign keys and use WAL so reads do not block the writer."""

    @event.listens_for(engine, "connect")
    def _set_pragmas(dbapi_connection, _record):  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.close()


_database: Database | None = None


def get_database(url: str | None = None) -> Database:
    """The process-wide database, created on first use."""
    global _database
    if _database is None or (url is not None and url != _database.url):
        _database = Database(url)
        _database.create_schema()
    return _database


@contextmanager
def session_scope(url: str | None = None) -> Iterator[Session]:
    """Convenience wrapper around :meth:`Database.transaction`."""
    with get_database(url).transaction() as session:
        yield session
