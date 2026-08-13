"""Parse section-structured markdown docs into Section records."""
import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

SECTION_RE = re.compile(r"^##\s+([A-Z]+-\d+):\s*(.+)$", re.MULTILINE)
DOC_ID_RE = re.compile(r"^Document ID:\s*(.+)$", re.MULTILINE)
TITLE_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


@dataclass
class Section:
    section_id: str          # e.g. "FLOOD-3"
    section_title: str
    text: str
    doc_title: str
    file_name: str
    metadata: Dict[str, str] = field(default_factory=dict)


def load_metadata(metadata_csv: Path) -> Dict[str, Dict[str, str]]:
    with open(metadata_csv, newline="", encoding="utf-8") as f:
        return {row["file_name"]: row for row in csv.DictReader(f)}


def parse_markdown(file_path: Path, meta: Dict[str, str]) -> List[Section]:
    text = file_path.read_text(encoding="utf-8")
    doc_title_match = TITLE_RE.search(text)
    doc_title = doc_title_match.group(1).strip() if doc_title_match else file_path.stem

    matches = list(SECTION_RE.finditer(text))
    sections = []
    for i, m in enumerate(matches):
        section_id, section_title = m.group(1), m.group(2).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        sections.append(
            Section(
                section_id=section_id,
                section_title=section_title,
                text=body,
                doc_title=doc_title,
                file_name=file_path.name,
                metadata=meta,
            )
        )
    return sections


def load_all_sections(docs_dir: Path, metadata_csv: Path) -> List[Section]:
    metadata = load_metadata(metadata_csv)
    sections = []
    for md_file in sorted(docs_dir.glob("*.md")):
        meta = metadata.get(md_file.name, {})
        sections.extend(parse_markdown(md_file, meta))
    return sections


if __name__ == "__main__":
    from config import CONFIG

    secs = load_all_sections(CONFIG.docs_dir, CONFIG.metadata_csv)
    assert len(secs) > 0
    ids = [s.section_id for s in secs]
    assert len(ids) == len(set(ids)), "duplicate section ids found"
    assert any(s.section_id == "FLOOD-3" for s in secs)
    print(f"Parsed {len(secs)} sections from {CONFIG.docs_dir}")
    for s in secs[:3]:
        print(s.section_id, "-", s.section_title, "|", s.file_name)
