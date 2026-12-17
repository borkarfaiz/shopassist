"""Read the store's policy documents and split them into chunks for search.

Why chunk at all? A whole document is too broad to match a specific question ("can I return opened
headphones?" would match "Returns" but bring 6 topics along), and single sentences lose their
context. Our documents are short and well structured, so one chunk = one `##` section.
(Long, messy documents such as PDFs are usually cut into fixed-size pieces that overlap a little.)
"""

import re
from dataclasses import dataclass
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parents[2] / "docs" / "policies"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<file name>#<section slug>", stable while the heading stays the same
    document: str  # the document's "# " title
    section: str  # the "## " heading
    text: str

    @property
    def embed_text(self) -> str:
        """What we embed: the titles give a short section like "Within 30 days." its context."""
        return f"{self.document}\n{self.section}\n{self.text}"


def chunk_markdown(doc_id: str, markdown: str) -> list[Chunk]:
    """One chunk per `## ` section. Text before the first section becomes an "Overview" chunk."""
    title = doc_id
    sections: list[tuple[str, list[str]]] = [("Overview", [])]
    for line in markdown.splitlines():
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif line.startswith("# "):
            title = line[2:].strip()
        else:
            sections[-1][1].append(line)

    chunks = []
    for heading, lines in sections:
        text = "\n".join(lines).strip()
        if text:
            chunks.append(Chunk(f"{doc_id}#{_slug(heading)}", title, heading, text))
    return chunks


def load_chunks(directory: Path = POLICY_DIR) -> list[Chunk]:
    return [
        chunk
        for path in sorted(directory.glob("*.md"))
        for chunk in chunk_markdown(path.stem, path.read_text(encoding="utf-8"))
    ]


def _slug(heading: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
