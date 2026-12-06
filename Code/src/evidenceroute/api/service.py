"""Shared application services."""

from evidenceroute.api.schemas import CorpusSummary
from evidenceroute.api.settings import AppSettings
from evidenceroute.retrieval import load_chunks


class CorpusService:
    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.chunks = load_chunks(settings.chunks)

        if not self.chunks:
            raise ValueError("Corpus is empty.")

        self.by_id = {
            chunk.chunk_id: chunk for chunk in self.chunks
        }

    def summary(self) -> CorpusSummary:
        return CorpusSummary(
            mode=self.settings.corpus_mode,
            companies=len({c.ticker for c in self.chunks}),
            filings=len({c.document_id for c in self.chunks}),
            sections=len({
                (c.document_id, c.section_id)
                for c in self.chunks
            }),
            chunks=len(self.chunks),
            fiscal_years=sorted({
                c.fiscal_year for c in self.chunks
            }),
        )

    def evidence(self, chunk_id: str):
        return self.by_id.get(chunk_id)
