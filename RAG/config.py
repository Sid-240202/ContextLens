"""Shared defaults for document indexing, chat and evaluation."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX_DIR = PROJECT_ROOT / "rag_index"
DEFAULT_EMBEDDING = "BAAI/bge-small-en-v1.5"
TOP_K_OPTIONS = [5, 10, 15, 20]

# PyLate ColBERTv2 on six NIST questions using the previous 256-token leaves with 80% semantic search and 20% BM25.
# Up to two passages per page. Timings use precomputed vectors and a local answer stub.
# top_k | MRR@3  | nDCG@3 | Median warm query time
#     5 | 66.67% | 60.22% | 21.45 ms
#    10 | 91.67% | 87.40% | 21.21 ms  <-- Highest MRR and nDCG on this set
#    15 | 83.33% | 83.63% | 21.64 ms
#    20 | 83.33% | 83.63% | 21.34 ms
DEFAULT_TOP_K = 10
DEFAULT_TOKEN_BUDGET = 20_000

DEFAULT_DOCUMENT = PROJECT_ROOT / "AI_Risk_Management.pdf"
DEFAULT_MODEL = "gemini-3.1-flash-lite"
COLBERT_MODEL = "colbert-ir/colbertv2.0"
DEFAULT_TOP_N_RERANK = 5
DEFAULT_PASSAGES_PER_PAGE = 2

# Change these two values to adjust chunking in both chat and evaluation.
CHUNK_SIZES = (512, 256, 128)
CHUNK_OVERLAP = 40

# Explicit evaluator presets retain the previous hierarchy options.
CHUNK_PRESETS = {
    256: (1024, 512, 256),
    512: (1024, 512),
    CHUNK_SIZES[-1]: CHUNK_SIZES,
}
