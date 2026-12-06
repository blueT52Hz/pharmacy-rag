"""Tái tạo nội dung Qdrant ở một phiên bản: bản đầy đủ gần nhất trước đó, rồi áp lần lượt các diff.

python -m rag.tools.rebuild_snapshot --version 20261205-020000 --out snapshot.jsonl.gz
"""
import argparse
import gzip
import json
import sys
import tempfile
from pathlib import Path

from rag.corpus.corpus_export_file import iter_documents
from rag.corpus.corpus_object_store import CorpusObjectStore, export_key

_TYPE_ORDER = (
    "drug_overview", "drug_section", "ddinter_pair", "ddinter_unknown", "ddinter_disease", "ddinter_food",
)


def rebuild(store: CorpusObjectStore, target: str, work: Path) -> dict[str, dict]:
    """docId -> tài liệu như Qdrant đã chứa sau lần index phiên bản `target`."""
    manifests = {
        version: store.get_json(export_key(version, "manifest.json"))
        for version in store.list_versions()
        if version <= target
    }
    bases = [
        version
        for version, manifest in manifests.items()
        if manifest
        and manifest["status"] == "succeeded"
        and store.exists(export_key(version, "documents.jsonl.gz"))
    ]
    if not bases:
        raise LookupError(f"Không còn bản đầy đủ nào đã index thành công trước hoặc bằng {target}")
    base = max(bases)
    gz_path = work / "base.jsonl.gz"
    store.download(export_key(base, "documents.jsonl.gz"), gz_path)
    documents = {doc["docId"]: doc for doc in iter_documents(gz_path)}

    for version in sorted(v for v in manifests if v > base):
        key = export_key(version, "diff.jsonl.gz")
        if not manifests[version] or not store.exists(key):
            continue
        diff_path = work / f"diff-{version}.jsonl.gz"
        store.download(key, diff_path)
        for row in iter_documents(diff_path):
            if row["op"] == "delete":
                documents.pop(row["docId"], None)
            else:
                documents[row["doc"]["docId"]] = row["doc"]
    return documents


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tái tạo corpus ở một phiên bản")
    parser.add_argument("--version", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as work:
        try:
            documents = rebuild(CorpusObjectStore(), args.version, Path(work))
        except LookupError as error:
            print(error, file=sys.stderr)
            return 1
    ordered = sorted(documents.values(), key=lambda doc: (_TYPE_ORDER.index(doc["docType"]), doc["docId"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as out:
        for doc in ordered:
            out.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"{len(ordered)} tài liệu -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
