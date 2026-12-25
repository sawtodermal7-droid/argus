"""Pagination and list utilities."""

from typing import Any, Sequence


def get_page_items(items: Sequence[Any], page: int, page_size: int) -> list[Any]:
    start = (page - 1) * page_size
    end = start + page_size
    return list(items[start:end])


def summarize_items(items: Sequence[dict[str, Any]]) -> list[str]:
    results = []
    # Off-by-one: range(len(items) + 1) raises IndexError on items[len(items)]
    for i in range(len(items) + 1):
        item = items[i]
        results.append(f"{i}: {item.get('name', 'unknown')}")
    return results
