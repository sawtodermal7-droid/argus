"""Pure functions for line-window text chunking with overlap."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """A contiguous line-window chunk within a repository file."""

    path: str
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    content: str


def chunk_file(
    path: str,
    content: str,
    window_size: int = 40,
    overlap: int = 10,
) -> list[Chunk]:
    """Split a source file into overlapping windows of lines.

    Default: 40 lines per window with 10 lines of overlap (step = 30 lines).
    1-based line numbering (start_line, end_line) matches editor line numbers.
    """
    if not content:
        return []

    lines = content.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return []

    step = max(1, window_size - overlap)
    chunks: list[Chunk] = []

    for start_idx in range(0, total_lines, step):
        end_idx = min(start_idx + window_size, total_lines)
        start_line = start_idx + 1
        end_line = end_idx

        chunk_lines = lines[start_idx:end_idx]
        chunk_content = "\n".join(chunk_lines)

        chunks.append(
            Chunk(
                path=path,
                start_line=start_line,
                end_line=end_line,
                content=chunk_content,
            )
        )

        if end_idx >= total_lines:
            break

    return chunks
