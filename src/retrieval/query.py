"""Подготовка поискового запроса для BGE."""

from src.config.settings import Settings


def query_text(text):
    """Очищает поисковый запрос и добавляет префикс BGE ровно один раз."""
    text = text.strip()
    prefix = Settings.QUERY_PREFIX.rstrip()
    while text.startswith(prefix):
        text = text[len(prefix):].lstrip()
    if not text:
        raise ValueError("Поисковый запрос пуст.")
    return Settings.QUERY_PREFIX + text
