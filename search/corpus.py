"""Loading the toy corpus of plain-text documents."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

# data/corpus lives one level above the package directory.
DEFAULT_CORPUS_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "corpus"


@dataclass(frozen=True)
class Document:
    """One corpus document. ``doc_id`` is the filename stem (e.g. ``bm25``)."""

    doc_id: str
    title: str
    text: str

    @property
    def body(self) -> str:
        """The document text with the title line removed."""
        lines = self.text.splitlines()
        return "\n".join(lines[1:]).strip() if len(lines) > 1 else self.text


def load_corpus(corpus_dir: str | pathlib.Path = DEFAULT_CORPUS_DIR) -> list[Document]:
    """Load every ``*.txt`` file in ``corpus_dir`` as a :class:`Document`.

    The first line of each file is used as the document title; documents are
    returned sorted by ``doc_id`` so indexing order is deterministic.
    """
    corpus_dir = pathlib.Path(corpus_dir)
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {corpus_dir}")

    documents: list[Document] = []
    for path in sorted(corpus_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        title = text.splitlines()[0].strip() if text else path.stem
        documents.append(Document(doc_id=path.stem, title=title, text=text))

    if not documents:
        raise FileNotFoundError(f"no .txt documents found in {corpus_dir}")
    return documents
