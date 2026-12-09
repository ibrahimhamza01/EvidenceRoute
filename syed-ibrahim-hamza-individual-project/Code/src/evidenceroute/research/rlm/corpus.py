"""Read-only view of a SEC filing snapshot.

The view loads filings, sections, and chunks. It has no methods that write the
corpus, the manifest, or a vector index.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from evidenceroute.retrieval import ChunkFilter
from evidenceroute.retrieval.corpus import ChunkCorpus, CorpusError
from evidenceroute.schemas import Chunk, Filing, Section


class CorpusView:
    """Canonical metadata and chunk lookup for one research run."""

    def __init__(
        self,
        filings: Sequence[Filing],
        chunks: ChunkCorpus | Sequence[Chunk],
        *,
        sections: Sequence[Section] | None = None,
        retriever=None,
    ):
        ordered = tuple(sorted(filings, key=lambda filing: (filing.ticker, filing.fiscal_year, filing.document_id)))
        by_document: dict[str, Filing] = {}
        for filing in ordered:
            if filing.document_id in by_document:
                raise CorpusError(f"Duplicate document id {filing.document_id}")
            by_document[filing.document_id] = filing
        stored = chunks if isinstance(chunks, ChunkCorpus) else ChunkCorpus(chunks)
        section_index: dict[tuple[str, str], Section] = {}
        for section in sections or ():
            key = (section.document_id, section.section_id)
            if key in section_index:
                raise CorpusError(f"Duplicate section {section.document_id}/{section.section_id}")
            filing = by_document.get(section.document_id)
            if filing is None or section.source_url != filing.source_url:
                raise CorpusError(f"Section provenance conflicts with the manifest: {section.document_id}")
            section_index[key] = section
        for chunk in stored:
            self._check_chunk(chunk, by_document, section_index if sections is not None else None)
        self._filings = ordered
        self._by_document = by_document
        self._stored = stored
        self._chunks = stored.chunks
        self._by_chunk = {chunk.chunk_id: chunk for chunk in self._chunks}
        self._chunks_by_document: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in self._chunks:
            self._chunks_by_document[chunk.document_id].append(chunk)
        self._by_position = {
            (chunk.document_id, chunk.section_id, chunk.chunk_index): chunk for chunk in self._chunks
        }
        self._sections = section_index
        self._section_ids = tuple(sorted({section_id for _, section_id in self._sections}
                                         or {chunk.section_id for chunk in self._chunks}))
        self._retriever = retriever
        self._lexical = None

    @staticmethod
    def _check_chunk(chunk: Chunk, filings: dict[str, Filing], sections: dict[tuple[str, str], Section] | None) -> None:
        filing = filings.get(chunk.document_id)
        if filing is None:
            raise CorpusError(f"Chunk has no filing: {chunk.chunk_id}")
        if (chunk.ticker, chunk.fiscal_year, chunk.company_name, chunk.source_url) != (
            filing.ticker, filing.fiscal_year, filing.company_name, filing.source_url,
        ):
            raise CorpusError(f"Chunk metadata conflicts with the filing: {chunk.chunk_id}")
        if sections is None:
            return
        section = sections.get((chunk.document_id, chunk.section_id))
        if section is None or chunk.section_name != section.section_name:
            raise CorpusError(f"Chunk section conflicts with the section table: {chunk.chunk_id}")
        if chunk.char_end > len(section.text) or section.text[chunk.char_start:chunk.char_end] != chunk.text:
            raise CorpusError(f"Chunk text conflicts with section offsets: {chunk.chunk_id}")

    @classmethod
    def from_files(
        cls,
        manifest_path: Path | str,
        chunks_path: Path | str,
        sections_path: Path | str | None = None,
        *,
        retriever=None,
    ) -> CorpusView:
        from evidenceroute.ingestion.downloader import load_manifest
        from evidenceroute.retrieval import load_chunks

        filings = load_manifest(Path(manifest_path))
        sections = _load_sections(sections_path) if sections_path else None
        return cls(filings, load_chunks(chunks_path), sections=sections, retriever=retriever)

    @classmethod
    def from_canonical(cls, *, retriever=None, manifest_path: Path | str | None = None,
                       processed_dir: Path | str | None = None) -> CorpusView:
        from evidenceroute.ingestion.downloader import DATA_DIR, load_canonical_manifest, load_manifest
        from evidenceroute.retrieval import load_chunks

        if manifest_path is None and processed_dir is None:
            filings = load_canonical_manifest()
            processed = DATA_DIR / "processed" / "full-v1"
        else:
            filings = load_manifest(Path(manifest_path or DATA_DIR / "filings_manifest.csv"))
            processed = Path(processed_dir or DATA_DIR / "processed" / "full-v1")
        sections = _load_sections(processed / "sections.parquet")
        return cls(filings, load_chunks(processed / "chunks.parquet"), sections=sections, retriever=retriever)

    @property
    def filings(self) -> tuple[Filing, ...]:
        return self._filings

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return self._chunks

    @property
    def section_ids(self) -> tuple[str, ...]:
        return self._section_ids

    def companies(self) -> tuple[tuple[str, str], ...]:
        names: dict[str, str] = {}
        for filing in self._filings:
            names.setdefault(filing.ticker, filing.company_name)
        return tuple((ticker, names[ticker]) for ticker in sorted(names))

    def filing(self, document_id: str) -> Filing | None:
        return self._by_document.get(document_id)

    def section(self, document_id: str, section_id: str) -> Section | None:
        return self._sections.get((document_id, section_id.lower()))

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self._by_chunk.get(chunk_id)

    def exact_line(self, query: str, document_id: str, section_ids: Sequence[str]) -> tuple[Chunk, bool] | None:
        """Find an unambiguous heading or row label, and indicate whether it is a table row."""

        key = " ".join(query.split()).casefold()
        if not key:
            return None
        sections = {section_id.lower() for section_id in section_ids}
        hit = None
        for chunk in self._chunks_by_document.get(document_id, ()):
            if sections and chunk.section_id.lower() not in sections:
                continue
            for line in chunk.text.splitlines():
                label, separator, cells = line.partition("|")
                if " ".join(label.split()).casefold() != key:
                    continue
                if hit is not None:
                    return None
                hit = (chunk, bool(separator and cells.strip(" |\t")))
        return hit

    def neighbor(self, chunk: Chunk, direction: str) -> Chunk | None:
        """Read one immediate neighbor inside the same filing section."""

        offset = {"before": -1, "after": 1}.get(direction)
        if offset is None:
            return None
        return self._by_position.get((chunk.document_id, chunk.section_id, chunk.chunk_index + offset))

    def catalog(self) -> str:
        """Metadata only: one line per company, then the section ids."""

        lines = []
        grouped: dict[str, list[Filing]] = {}
        for filing in self._filings:
            grouped.setdefault(filing.ticker, []).append(filing)
        for ticker in sorted(grouped):
            group = grouped[ticker]
            years = ",".join(str(filing.fiscal_year) for filing in group)
            documents = ",".join(filing.document_id for filing in group)
            lines.append(f"{ticker} | {group[0].company_name} | {years} | {documents}")
        if self._section_ids:
            shown = self._section_ids[:40]
            extra = f" (+{len(self._section_ids) - 40} more)" if len(self._section_ids) > 40 else ""
            lines.append("Section ids: " + ", ".join(shown) + extra)
        return "\n".join(lines)

    def search(self, query: str, document_ids: Sequence[str], section_ids: Sequence[str], top_k: int):
        if self._retriever is None:
            from evidenceroute.retrieval import BM25Retriever

            self._retriever = BM25Retriever(self._stored)
        filters = None
        if document_ids or section_ids:
            filters = ChunkFilter(
                document_ids=tuple(document_ids) or None,
                section_ids=tuple(section_ids) or None,
            )
        return list(self._retriever.search(query, top_k=top_k, filters=filters))

    def lexical_search(self, query: str, document_ids: Sequence[str], top_k: int):
        """BM25 over the same chunks, whatever retriever the run uses for its main searches."""

        if self._lexical is None:
            from evidenceroute.retrieval import BM25Retriever

            self._lexical = BM25Retriever(self._stored)
        return list(self._lexical.search(query, top_k=top_k, filters=ChunkFilter(document_ids=tuple(document_ids))))

    def document_chunks(self, document_id: str) -> tuple[Chunk, ...]:
        return tuple(self._chunks_by_document.get(document_id, ()))


def _load_sections(path: Path | str) -> list[Section]:
    import pyarrow.parquet as pq

    return [Section.model_validate(row) for row in pq.read_table(Path(path)).to_pylist()]
