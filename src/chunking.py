"""Turn Sections into retrieval chunks. Never mixes two sections in one chunk."""
from dataclasses import dataclass, field
from typing import Dict, List

from ingestion import Section


@dataclass
class Chunk:
    chunk_id: str
    section_id: str
    section_title: str
    doc_title: str
    file_name: str
    text: str
    metadata: Dict[str, str] = field(default_factory=dict)

    @property
    def search_text(self) -> str:
        return f"{self.section_title}. {self.text}"


def _split_long_text(text: str, max_chars: int, overlap: int) -> List[str]:
    if len(text) <= max_chars:
        return [text]
    parts, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        parts.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return parts


def build_chunks(sections: List[Section], max_chunk_chars: int, chunk_overlap_chars: int) -> List[Chunk]:
    chunks = []
    for section in sections:
        pieces = _split_long_text(section.text, max_chunk_chars, chunk_overlap_chars)
        for i, piece in enumerate(pieces):
            suffix = f"-{i}" if len(pieces) > 1 else ""
            chunks.append(
                Chunk(
                    chunk_id=f"{section.section_id}{suffix}",
                    section_id=section.section_id,
                    section_title=section.section_title,
                    doc_title=section.doc_title,
                    file_name=section.file_name,
                    text=piece,
                    metadata=section.metadata,
                )
            )
    return chunks


if __name__ == "__main__":
    from config import CONFIG
    from ingestion import load_all_sections

    secs = load_all_sections(CONFIG.docs_dir, CONFIG.metadata_csv)
    chunks = build_chunks(secs, CONFIG.max_chunk_chars, CONFIG.chunk_overlap_chars)
    section_ids_per_chunk = {c.chunk_id: {c.section_id} for c in chunks}
    assert all(len(v) == 1 for v in section_ids_per_chunk.values()), "chunk mixes sections"
    assert len(chunks) >= len(secs)
    print(f"Built {len(chunks)} chunks from {len(secs)} sections")
