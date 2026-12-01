"""Pack resolved filings into deterministic, comparable research tasks.

Filings from the same company stay in one group so years can be compared.
Groups are dealt round-robin into ``max_partitions`` buckets. Every filing is
placed in some bucket; the partition cap never discards a source.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from evidenceroute.schemas import Filing


@dataclass(frozen=True)
class Partition:
    partition_id: str
    document_ids: tuple[str, ...]
    tickers: tuple[str, ...]
    fiscal_years: tuple[int, ...]
    objective: str
    queries: tuple[str, ...]


def partition_filings(
    filings: Sequence[Filing],
    *,
    max_partitions: int,
    objective: str,
    queries: Sequence[str],
) -> list[Partition]:
    grouped: dict[str, list[Filing]] = defaultdict(list)
    for filing in filings:
        grouped[filing.ticker].append(filing)
    groups = []
    for ticker in sorted(grouped):
        groups.append(tuple(sorted(grouped[ticker], key=lambda filing: (filing.fiscal_year, filing.document_id))))
    if not groups or max_partitions < 1:
        return []
    bucket_count = min(max_partitions, len(groups))
    buckets: list[list[Filing]] = [[] for _ in range(bucket_count)]
    for index, group in enumerate(groups):
        buckets[index % bucket_count].extend(group)
    partitions = []
    query_tuple = tuple(queries)
    for index, documents in enumerate(buckets, start=1):
        ordered = tuple(sorted(documents, key=lambda filing: (filing.ticker, filing.fiscal_year, filing.document_id)))
        partitions.append(Partition(
            partition_id=f"p{index}",
            document_ids=tuple(filing.document_id for filing in ordered),
            tickers=tuple(sorted({filing.ticker for filing in ordered})),
            fiscal_years=tuple(sorted({filing.fiscal_year for filing in ordered})),
            objective=objective,
            queries=query_tuple,
        ))
    return partitions
