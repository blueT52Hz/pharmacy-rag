"""`vectors-<V>.tar.gz`: kết quả build trên Colab, gồm build.json, chunks.jsonl và dense.npy (cùng thứ tự)."""
import json
import shutil
import tarfile
from pathlib import Path
from typing import Iterator

import numpy as np

from rag.retrieval.bm25_sparse_encoder import SparseVec
from rag.corpus.chunk_encoder import EncodedChunk
from rag.config import EMBEDDING_DIM

_MEMBERS = ("build.json", "chunks.jsonl", "dense.npy")
_COPY_ROWS = 10_000


class BundleWriter:
    def __init__(self, work_dir: Path):
        work_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir = work_dir
        self.rows = 0
        self._dense = open(work_dir / "dense.f32", "wb")
        self._chunks = open(work_dir / "chunks.jsonl", "w", encoding="utf-8")

    def add(self, chunks: list[EncodedChunk]) -> None:
        for chunk in chunks:
            self._dense.write(np.asarray(chunk.dense, dtype=np.float32).tobytes())
            row = {
                "chunkId": chunk.chunk_id,
                "pointId": chunk.point_id,
                "sparse": {"indices": chunk.sparse.indices, "values": chunk.sparse.values},
                "payload": chunk.payload,
            }
            self._chunks.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.rows += len(chunks)

    def finish(self, build: dict, out: Path) -> None:
        self._dense.close()
        self._chunks.close()
        if not self.rows:
            raise ValueError("Không có chunk nào để đóng gói")
        shape = (self.rows, EMBEDDING_DIM)
        raw = np.memmap(self.work_dir / "dense.f32", dtype=np.float32, mode="r", shape=shape)
        dense = np.lib.format.open_memmap(self.work_dir / "dense.npy", mode="w+", dtype=np.float32, shape=shape)
        for start in range(0, self.rows, _COPY_ROWS):
            dense[start : start + _COPY_ROWS] = raw[start : start + _COPY_ROWS]
        dense.flush()
        del raw, dense
        (self.work_dir / "build.json").write_text(json.dumps(build, ensure_ascii=False, indent=2), encoding="utf-8")
        out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out, "w:gz") as archive:
            for name in _MEMBERS:
                archive.add(self.work_dir / name, arcname=name)


def _extract(path: Path, work_dir: Path) -> None:
    """Chỉ lấy đúng ba file theo tên, không dùng đường dẫn trong archive."""
    work_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r:gz") as archive:
        for name in _MEMBERS:
            source = archive.extractfile(name)
            if source is None:
                raise ValueError(f"Thiếu {name} trong {path.name}")
            with source, open(work_dir / name, "wb") as target:
                shutil.copyfileobj(source, target)


def iter_bundle(path: Path, work_dir: Path, batch: int = 256) -> tuple[dict, Iterator[list[EncodedChunk]]]:
    _extract(path, work_dir)
    build = json.loads((work_dir / "build.json").read_text(encoding="utf-8"))

    def batches() -> Iterator[list[EncodedChunk]]:
        dense = np.load(work_dir / "dense.npy", mmap_mode="r")
        current: list[EncodedChunk] = []
        rows = 0
        with open(work_dir / "chunks.jsonl", encoding="utf-8") as lines:
            for line in lines:
                row = json.loads(line)
                sparse = SparseVec(row["sparse"]["indices"], row["sparse"]["values"])
                vector = np.array(dense[rows])
                current.append(EncodedChunk(row["chunkId"], row["pointId"], vector, sparse, row["payload"]))
                rows += 1
                if len(current) >= batch:
                    yield current
                    current = []
        if rows != len(dense):
            raise ValueError(f"chunks.jsonl có {rows} dòng, dense.npy có {len(dense)} vector")
        if current:
            yield current

    return build, batches()
