import logging
import threading
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from config import CODE_EXTENSIONS, EXCLUDED_DIRS, EXCLUDED_FILES, TEXT_EXTENSIONS, WATCHER_DEBOUNCE_SECONDS

logger = logging.getLogger(__name__)


class _DebouncedHandler(FileSystemEventHandler):
    """Debounces file system events and calls a callback with the changed file path."""

    def __init__(self, on_change: callable, on_delete: callable) -> None:
        super().__init__()
        self._on_change = on_change
        self._on_delete = on_delete
        self._timers: dict[str, threading.Timer] = {}
        self._lock = threading.Lock()

    def _is_indexable(self, path: str) -> bool:
        p = Path(path)
        if p.name in EXCLUDED_FILES:
            return False
        for part in p.parts:
            if part in EXCLUDED_DIRS:
                return False
        suffix = p.suffix.lower()
        return suffix in CODE_EXTENSIONS or suffix in TEXT_EXTENSIONS

    def _debounce(self, path: str, callback: callable) -> None:
        with self._lock:
            existing = self._timers.pop(path, None)
            if existing is not None:
                existing.cancel()

            timer = threading.Timer(WATCHER_DEBOUNCE_SECONDS, callback, args=[path])
            self._timers[path] = timer
            timer.start()

    def on_modified(self, event: FileSystemEvent) -> None:
        if event.is_directory or not self._is_indexable(event.src_path):
            return
        self._debounce(event.src_path, self._on_change)

    def on_created(self, event: FileSystemEvent) -> None:
        if event.is_directory or not self._is_indexable(event.src_path):
            return
        self._debounce(event.src_path, self._on_change)

    def on_deleted(self, event: FileSystemEvent) -> None:
        if event.is_directory or not self._is_indexable(event.src_path):
            return
        self._debounce(event.src_path, self._on_delete)


class FileWatcher:
    """Watches a directory for file changes and triggers re-indexing callbacks."""

    def __init__(
        self,
        on_file_changed: callable,
        on_file_deleted: callable,
    ) -> None:
        self._on_file_changed = on_file_changed
        self._on_file_deleted = on_file_deleted
        self._observer: Observer | None = None
        self._watched_path: str | None = None

    @property
    def is_active(self) -> bool:
        return self._observer is not None and self._observer.is_alive()

    @property
    def watched_path(self) -> str | None:
        return self._watched_path

    def start(self, folder: Path) -> None:
        """Start watching a folder. Stops any existing watcher first."""
        self.stop()

        handler = _DebouncedHandler(
            on_change=self._handle_change,
            on_delete=self._handle_delete,
        )

        self._observer = Observer()
        self._observer.schedule(handler, str(folder), recursive=True)
        self._observer.daemon = True
        self._observer.start()
        self._watched_path = str(folder)
        logger.info("File watcher started on %s", folder)

    def stop(self) -> None:
        """Stop the current watcher if running."""
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=5)
            self._observer = None
            self._watched_path = None
            logger.info("File watcher stopped")

    def _handle_change(self, path: str) -> None:
        logger.info("File changed: %s", path)
        try:
            self._on_file_changed(path)
        except Exception:
            logger.exception("Error re-indexing changed file: %s", path)

    def _handle_delete(self, path: str) -> None:
        logger.info("File deleted: %s", path)
        try:
            self._on_file_deleted(path)
        except Exception:
            logger.exception("Error handling deleted file: %s", path)
