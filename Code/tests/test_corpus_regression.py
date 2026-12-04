"""Integration coverage of the canonical 75-filing corpus and production processor.

Two kinds of validation (see Code/docs/ingestion.md):
- canonical: the saved full-v1 artifacts must match all three validated SHA-256 hashes;
- regenerated: output rebuilt from raw HTML must match the two Parquet hashes. Its manifest
  may differ, because SEC adds a changing script tag to every download, so its recorded raw
  input hashes are checked against the local HTML files instead.
"""
import importlib.util
import json
import os
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest

from evidenceroute.ingestion.downloader import load_canonical_manifest, relative_filing_path, sha256_file
from evidenceroute.ingestion.parser import extract_sections
from evidenceroute.schemas import Filing

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data/raw"
OUTPUT = ROOT / "data/processed/full-v1"
HASHES = {
    "sections.parquet": "4a703731cb31a4c3a7bb4f4113b7fcd0203119fc9fd5fed072b8f6d920350b7d",
    "chunks.parquet": "edc98caf9600da7bebc457cbcd35f64b172027f1af0729e141b5d491b75279fc",
    "dataset_manifest.json": "2f8e5f3bccd1eb679446e712668d80b8f84ddad49861b3ce0c8c09d3c5199e39",
}
PARQUET_FILES = {"sections.parquet": "sections", "chunks.parquet": "chunks"}
CANONICAL_COUNTS = {"filings": 75, "sections": 416, "chunks": 24766, "item_1c": 41}
MANIFEST_SETTINGS = {
    "dataset_name": "full",
    "dataset_type": "full",
    "storage_prefix": "processed/full-v1/",
    "production_storage_prefix": "processed/",
    "extracted_items": ["1", "1A", "1C", "7", "8", "15"],
    "chunking": {"max_chars": 1800, "overlap_chars": 200},
}
MANIFEST_KEYS = set(MANIFEST_SETTINGS) | {"filing_count", "section_count", "chunk_count", "inputs", "files"}
REQUIRED_SECTIONS = {"item_1", "item_1a", "item_7", "item_8", "item_15"}


def file_sha256(path):
    return sha256_file(path)[0]


def load_process_module():
    spec = importlib.util.spec_from_file_location("process_filings", ROOT / "Code/scripts/process_filings.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_file_hashes(output, hashes, names):
    for name in names:
        actual = file_sha256(output / name)
        assert actual == hashes[name], f"{name} sha256 {actual} does not match expected {hashes[name]}"


def assert_manifest_metadata(output, filings, counts):
    """Structure, settings, counts, filing IDs and recorded Parquet hashes of dataset_manifest.json."""
    metadata = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert set(metadata) == MANIFEST_KEYS, f"manifest keys differ: {sorted(set(metadata) ^ MANIFEST_KEYS)}"
    for key, expected in MANIFEST_SETTINGS.items():
        assert metadata[key] == expected, f"manifest {key} is {metadata[key]!r}, expected {expected!r}"
    for kind in ("filing", "section", "chunk"):
        actual, expected = metadata[f"{kind}_count"], counts[f"{kind}s"]
        assert actual == expected, f"manifest {kind}_count is {actual}, expected {expected}"
    assert set(metadata["files"]) == set(PARQUET_FILES), "manifest files differ"
    for name, kind in PARQUET_FILES.items():
        record = metadata["files"][name]
        assert set(record) == {"records", "sha256"}, f"manifest fields for {name} differ"
        assert record["records"] == counts[kind], f"manifest record count for {name} is {record['records']}"
        assert record["sha256"] == file_sha256(output / name), f"manifest sha256 for {name} does not match the file"
    expected_filings = {f.document_id: f for f in filings}
    ids = [record["document_id"] for record in metadata["inputs"]]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    assert not duplicates, f"duplicate filings in manifest: {duplicates}"
    missing = sorted(set(expected_filings) - set(ids))
    assert not missing, f"missing filings in manifest: {missing}"
    extra = sorted(set(ids) - set(expected_filings))
    assert not extra, f"unexpected filings in manifest: {extra}"
    for record in metadata["inputs"]:
        assert set(record) == {"document_id", "relative_path", "sha256"}, "manifest input fields differ"
        expected_path = relative_filing_path(expected_filings[record["document_id"]]).as_posix()
        assert record["relative_path"] == expected_path, f"relative_path for {record['document_id']} is wrong"


def assert_raw_inputs_match(output, raw_dir):
    """Every recorded raw input hash must describe the local HTML file actually processed."""
    metadata = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    for record in metadata["inputs"]:
        path = raw_dir / record["relative_path"]
        assert path.is_file(), f"raw input missing: {path}"
        assert file_sha256(path) == record["sha256"], f"raw input sha256 mismatch for {record['document_id']}"


def assert_corpus_content(output, filings, counts):
    """Section and chunk integrity: unique IDs, exact offsets and filing metadata."""
    filings = {f.document_id: f for f in filings}
    sections = pq.read_table(output / "sections.parquet").to_pylist()
    chunks = pq.read_table(output / "chunks.parquet").to_pylist()
    lookup = {(s["document_id"], s["section_id"]): s["text"] for s in sections}
    assert len(lookup) == len(sections) == counts["sections"]
    assert len({c["chunk_id"] for c in chunks}) == len(chunks) == counts["chunks"]
    assert {c["document_id"] for c in chunks} == set(filings)
    assert sum(s["section_id"] == "item_1c" for s in sections) == counts["item_1c"]
    for doc in filings:
        assert REQUIRED_SECTIONS <= {sid for did, sid in lookup if did == doc}
    for chunk in chunks:
        text = lookup[chunk["document_id"], chunk["section_id"]]
        assert text[chunk["char_start"]:chunk["char_end"]] == chunk["text"]
        filing = filings[chunk["document_id"]]
        assert chunk["source_url"] == filing.source_url
        assert chunk["ticker"] == filing.ticker
        assert chunk["fiscal_year"] == filing.fiscal_year


def assert_canonical_corpus(output, filings=None, hashes=HASHES, counts=CANONICAL_COUNTS):
    """Saved artifacts: all three files must match their validated hashes exactly."""
    filings = filings or load_canonical_manifest()
    assert_file_hashes(output, hashes, ("sections.parquet", "chunks.parquet", "dataset_manifest.json"))
    assert_manifest_metadata(output, filings, counts)
    assert_corpus_content(output, filings, counts)


def assert_regenerated_corpus(output, raw_dir, filings=None, hashes=HASHES, counts=CANONICAL_COUNTS):
    """Output rebuilt from raw HTML: Parquet hashes exact, manifest checked field by field."""
    filings = filings or load_canonical_manifest()
    assert_file_hashes(output, hashes, PARQUET_FILES)
    assert_manifest_metadata(output, filings, counts)
    assert_raw_inputs_match(output, raw_dir)
    assert_corpus_content(output, filings, counts)


def test_exported_canonical_corpus_integrity():
    if not all((OUTPUT / name).is_file() for name in HASHES):
        pytest.skip("Canonical processed corpus unavailable")
    assert_canonical_corpus(OUTPUT)


def test_regenerated_corpus_matches_canonical_processed_data(tmp_path):
    filings = load_canonical_manifest()
    override = os.environ.get("EVIDENCEROUTE_RAW_DIR")
    raw_dir = Path(override) if override else RAW_DIR
    missing = [raw_dir / relative_filing_path(f) for f in filings]
    missing = [path for path in missing if not path.is_file()]
    if missing:
        if override:
            pytest.fail(f"EVIDENCEROUTE_RAW_DIR={raw_dir} is missing {len(missing)} of {len(filings)} "
                        f"filings, for example {missing[0]}")
        pytest.skip("Original SEC HTML unavailable")
    output = tmp_path / "full-v1"
    load_process_module().process(raw_dir=raw_dir, output_dir=output)
    assert_regenerated_corpus(output, raw_dir, filings)


# Offline fixtures: two small synthetic filings run through the real processor.

def fixture_filing(number, ticker):
    cik = f"{number:010d}"
    accession = f"{cik}-24-{number:06d}"
    document = f"{ticker.lower()}-20241231.htm"
    return Filing(
        document_id=f"{cik}_{accession}", company_name=f"{ticker} Corp", ticker=ticker, cik=cik,
        accession_number=accession, form_type="10-K", fiscal_year=2024,
        report_period_end=date(2024, 12, 31), filing_date=date(2025, 2, 1), primary_document=document,
        source_url=f"https://www.sec.gov/Archives/edgar/data/{number}/{accession.replace('-', '')}/{document}",
    )


FIXTURE_FILINGS = [fixture_filing(1, "AAA"), fixture_filing(2, "BBB")]
FIXTURE_HEADINGS = [
    ("1", "Business"), ("1A", "Risk Factors"), ("1C", "Cybersecurity"), ("2", "Properties"),
    ("7", "Management's Discussion and Analysis of Financial Condition"),
    ("7A", "Quantitative and Qualitative Disclosures About Market Risk"),
    ("8", "Financial Statements and Supplementary Data"), ("9A", "Controls and Procedures"),
    ("15", "Exhibits and Financial Statement Schedules"),
]


def fixture_html(filing, sec_script=None):
    """Minimal 10-K body; only AAA has Item 1C. sec_script mimics the tag SEC appends to each download."""
    parts = []
    for item, title in FIXTURE_HEADINGS:
        if item == "1C" and filing.ticker != "AAA":
            continue
        parts.append(f"<p>Item {item}. {title}</p>")
        parts += [f"<p>{filing.ticker} Item {item} paragraph {i} in plain words.</p>" for i in range(30)]
    html = f"<!DOCTYPE html><html><body>{''.join(parts)}<p>SIGNATURES</p><p>Signed.</p></body></html>"
    if sec_script:
        html += f'<script src="/{sec_script}/{filing.ticker}.js"></script>'
    return html


def build_fixture_corpus(base, monkeypatch, sec_script=None):
    module = load_process_module()
    monkeypatch.setattr(module, "load_canonical_manifest", lambda: FIXTURE_FILINGS)
    raw_dir, output = base / "raw", base / "full-v1"
    for filing in FIXTURE_FILINGS:
        path = raw_dir / relative_filing_path(filing)
        path.parent.mkdir(parents=True)
        path.write_text(fixture_html(filing, sec_script), encoding="utf-8")
    module.process(raw_dir=raw_dir, output_dir=output)
    return raw_dir, output


@pytest.fixture
def corpora(tmp_path, monkeypatch):
    """A 'frozen' corpus (baseline hashes) and a 'fresh' re-download with SEC script tags appended."""
    frozen_raw, frozen = build_fixture_corpus(tmp_path / "frozen", monkeypatch)
    fresh_raw, fresh = build_fixture_corpus(tmp_path / "fresh", monkeypatch, sec_script="include/9f8e7d")
    return SimpleNamespace(
        frozen=frozen, frozen_raw=frozen_raw, fresh=fresh, fresh_raw=fresh_raw,
        hashes={name: file_sha256(frozen / name) for name in HASHES},
        counts={"filings": 2, "sections": 11, "item_1c": 1,
                "chunks": pq.read_metadata(frozen / "chunks.parquet").num_rows},
    )


def check_fresh(c, hashes=None):
    assert_regenerated_corpus(c.fresh, c.fresh_raw, FIXTURE_FILINGS, hashes or c.hashes, c.counts)


def test_different_raw_hashes_pass_when_processed_output_is_identical(corpora):
    c = corpora
    frozen_inputs = json.loads((c.frozen / "dataset_manifest.json").read_text())["inputs"]
    fresh_inputs = json.loads((c.fresh / "dataset_manifest.json").read_text())["inputs"]
    assert all(a["sha256"] != b["sha256"] for a, b in zip(frozen_inputs, fresh_inputs))
    assert file_sha256(c.fresh / "dataset_manifest.json") != c.hashes["dataset_manifest.json"]
    assert_canonical_corpus(c.frozen, FIXTURE_FILINGS, c.hashes, c.counts)
    assert_regenerated_corpus(c.frozen, c.frozen_raw, FIXTURE_FILINGS, c.hashes, c.counts)
    check_fresh(c)


def test_appended_sec_script_tag_does_not_change_sections(corpora):
    filing = FIXTURE_FILINGS[0]
    frozen_path = corpora.frozen_raw / relative_filing_path(filing)
    fresh_path = corpora.fresh_raw / relative_filing_path(filing)
    assert frozen_path.read_bytes() != fresh_path.read_bytes()
    assert (extract_sections(frozen_path, filing.document_id, filing.source_url)
            == extract_sections(fresh_path, filing.document_id, filing.source_url))


def test_canonical_validation_rejects_changed_manifest(corpora):
    with pytest.raises(AssertionError, match=r"dataset_manifest\.json sha256 .* does not match expected"):
        assert_canonical_corpus(corpora.fresh, FIXTURE_FILINGS, corpora.hashes, corpora.counts)


def test_wrong_processed_parquet_hash_is_rejected(corpora):
    with pytest.raises(AssertionError, match=r"chunks\.parquet sha256 .* does not match expected"):
        check_fresh(corpora, {**corpora.hashes, "chunks.parquet": "0" * 64})
    (corpora.fresh / "sections.parquet").write_bytes(b"corrupted")
    with pytest.raises(AssertionError, match=r"sections\.parquet sha256 .* does not match expected"):
        check_fresh(corpora)


def test_wrong_raw_input_hash_is_rejected(corpora):
    path = corpora.fresh_raw / relative_filing_path(FIXTURE_FILINGS[1])
    path.write_bytes(path.read_bytes() + b"<!-- changed after processing -->")
    with pytest.raises(AssertionError, match=f"raw input sha256 mismatch for {FIXTURE_FILINGS[1].document_id}"):
        check_fresh(corpora)
    path.unlink()
    with pytest.raises(AssertionError, match="raw input missing"):
        check_fresh(corpora)


MANIFEST_MUTATIONS = {
    "missing_filing": (lambda m: m["inputs"].pop(), "missing filings in manifest"),
    "duplicate_filing": (lambda m: m["inputs"].append(dict(m["inputs"][0])), "duplicate filings in manifest"),
    "unknown_filing": (lambda m: m["inputs"].append({**m["inputs"][0], "document_id": "0000000009_x"}),
                       "unexpected filings in manifest"),
    "filing_count": (lambda m: m.update(filing_count=3), "manifest filing_count is 3"),
    "section_count": (lambda m: m.update(section_count=12), "manifest section_count is 12"),
    "dataset_name": (lambda m: m.update(dataset_name="pilot"), "manifest dataset_name is 'pilot'"),
    "dataset_type": (lambda m: m.update(dataset_type="pilot"), "manifest dataset_type is 'pilot'"),
    "storage_prefix": (lambda m: m.update(storage_prefix="processed/full-v2/"), "manifest storage_prefix"),
    "extracted_items": (lambda m: m["extracted_items"].remove("1C"), "manifest extracted_items"),
    "chunking": (lambda m: m["chunking"].update(max_chars=1000), "manifest chunking"),
    "extra_key": (lambda m: m.update(note="x"), r"manifest keys differ: \['note'\]"),
    "parquet_records": (lambda m: m["files"]["chunks.parquet"].update(records=1),
                        r"manifest record count for chunks\.parquet"),
    "parquet_sha256": (lambda m: m["files"]["sections.parquet"].update(sha256="0" * 64),
                       r"manifest sha256 for sections\.parquet does not match the file"),
    "relative_path": (lambda m: m["inputs"][0].update(relative_path="sec-filings/other.htm"),
                      "relative_path for .* is wrong"),
    "input_sha256": (lambda m: m["inputs"][0].update(sha256="0" * 64), "raw input sha256 mismatch"),
}


@pytest.mark.parametrize("mutation", MANIFEST_MUTATIONS)
def test_inconsistent_regenerated_manifest_is_rejected(corpora, mutation):
    mutate, message = MANIFEST_MUTATIONS[mutation]
    path = corpora.fresh / "dataset_manifest.json"
    metadata = json.loads(path.read_text())
    mutate(metadata)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    with pytest.raises(AssertionError, match=message):
        check_fresh(corpora)


def test_s3_publish_is_idempotent_and_rejects_conflicts(
    tmp_path, monkeypatch
):
    import importlib.util
    import io
    import sys
    import types

    script = ROOT / "Code/scripts/process_filings.py"
    spec = importlib.util.spec_from_file_location(
        "process_filings_s3_test", script
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    output = tmp_path / "full-v1"
    # Exercise publication independently of downloaded SEC HTML or AWS access.
    import hashlib
    import json

    output.mkdir()
    files = {}
    for name in ("sections.parquet", "chunks.parquet"):
        content = f"integrity-test bytes for {name}".encode()
        (output / name).write_bytes(content)
        files[name] = {"sha256": hashlib.sha256(content).hexdigest()}
    (output / "dataset_manifest.json").write_text(json.dumps({
        "dataset_type": "full", "storage_prefix": "processed/full-v1/", "files": files,
    }))

    objects = {}

    class FakeClientError(Exception):
        def __init__(self, code):
            self.response = {"Error": {"Code": code}}

    class FakeStreamingBody(io.BytesIO):
        def iter_chunks(self, chunk_size=1024 * 1024):
            while chunk := self.read(chunk_size):
                yield chunk

    class FakeS3:
        def get_object(self, *, Bucket, Key):
            key = (Bucket, Key)
            if key not in objects:
                raise FakeClientError("NoSuchKey")
            return {"Body": FakeStreamingBody(objects[key])}

        def put_object(
            self, *, Bucket, Key, Body, IfNoneMatch, Metadata
        ):
            assert IfNoneMatch == "*"
            key = (Bucket, Key)
            if key in objects:
                raise FakeClientError("PreconditionFailed")
            objects[key] = Body.read()
            assert Metadata["sha256"] == hashlib.sha256(objects[key]).hexdigest()

    fake_boto3 = types.SimpleNamespace(
        client=lambda service: FakeS3()
    )
    fake_exceptions = types.SimpleNamespace(
        ClientError=FakeClientError
    )

    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
    monkeypatch.setitem(
        sys.modules, "botocore",
        types.ModuleType("botocore")
    )
    monkeypatch.setitem(
        sys.modules, "botocore.exceptions",
        fake_exceptions
    )

    kwargs = {
        "output_dir": output,
    }

    first = module.publish_to_s3(**kwargs)
    assert first == [
        f"s3://dats-nlp/syedibrahim.hamza@gwu.edu/EvidenceRoute/processed/full-v1/{name}"
        for name in ("sections.parquet", "chunks.parquet", "dataset_manifest.json")
    ]
    assert len(objects) == 3

    second = module.publish_to_s3(**kwargs)
    assert first == second
    assert len(objects) == 3

    key = (
        "dats-nlp",
        "syedibrahim.hamza@gwu.edu/EvidenceRoute/processed/full-v1/chunks.parquet",
    )
    objects[key] = b"corrupted"

    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        module.publish_to_s3(**kwargs)

    # Local corruption must be rejected before any network mutation.
    (output / "chunks.parquet").write_bytes(b"local corruption")
    with pytest.raises(ValueError, match="Local checksum mismatch"):
        module.publish_to_s3(**kwargs)
