/**
 * Dựng corpus của fixture-v1 từ DB eval, KHÔNG cần MinIO/S3 (PHA-80).
 *
 * Chạy trong container backend (mount tại /app/eval/build_fixture_corpus.ts), dùng đúng code xây
 * corpus của backend để tài liệu giống production:
 *   npx ts-node -T -r tsconfig-paths/register eval/build_fixture_corpus.ts
 *
 * Ghi vào /app/eval-out (mount của evaluation/stack/fixture-v1/corpus):
 *   - documents.jsonl.gz
 *   - export.json  (cùng định dạng ExportManifest mà `rag.reindex.offline_build` đọc)
 *
 * Giao dịch RepeatableRead + READ ONLY như luồng export thật
 * (feature-assistant/corpus/rag-corpus-export.service.ts). Thoát mã 1 nếu số tài liệu ghi
 * lệch số tài liệu đếm bằng câu SQL riêng.
 */
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Prisma, PrismaClient } from '@prisma/client';
import { CorpusJsonlGzipWriter } from '../src/modules/feature-assistant/corpus/corpus-jsonl-gzip-writer';
import { countExpectedDocuments } from '../src/modules/feature-assistant/corpus/corpus-expected-counts.query';
import { streamCorpusDocuments } from '../src/modules/feature-assistant/corpus/rag-corpus-document-stream';

// Gạch dưới (không phải gạch ngang) để tên collection RAG ra `drug_corpus_fixture_v1`.
const CORPUS_VERSION = 'fixture_v1';
const OUT_DIR = '/app/eval-out';

async function main(): Promise<void> {
  const prisma = new PrismaClient();
  const startedAt = Date.now();
  const writer = new CorpusJsonlGzipWriter(join(OUT_DIR, 'documents.jsonl.gz'));
  try {
    const expected = await prisma.$transaction(
      async (tx) => {
        await tx.$executeRaw`SET TRANSACTION READ ONLY`;
        const counts = await countExpectedDocuments(tx);
        for await (const doc of streamCorpusDocuments(tx)) await writer.write(doc);
        return counts;
      },
      { isolationLevel: Prisma.TransactionIsolationLevel.RepeatableRead, timeout: 600_000, maxWait: 10_000 },
    );
    const written = await writer.finish();

    const wrong = Object.keys(expected).filter(
      (type) => (written.counts as Record<string, number>)[type] !== (expected as Record<string, number>)[type],
    );
    if (wrong.length) {
      throw new Error(`Số tài liệu lệch ở: ${wrong.join(', ')}`);
    }

    const manifest = {
      format: 1,
      version: CORPUS_VERSION,
      reasons: ['manual'],
      full: true,
      createdAt: new Date(startedAt).toISOString(),
      durationMs: Date.now() - startedAt,
      expectedCounts: expected,
      writtenCounts: written.counts,
      documentCount: written.documentCount,
      sha256: written.sha256,
    };
    writeFileSync(join(OUT_DIR, 'export.json'), `${JSON.stringify(manifest, null, 2)}\n`, 'utf8');
    console.log(`Corpus ${CORPUS_VERSION}: ${written.documentCount} tài liệu, sha256 ${written.sha256}`);
  } catch (error) {
    await writer.abort().catch(() => {});
    console.error(`Dựng corpus lỗi: ${String(error instanceof Error ? error.message : error)}`);
    process.exitCode = 1;
  } finally {
    await prisma.$disconnect();
  }
}

void main();
