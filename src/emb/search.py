"""Search engine with dense + BM25 + RRF + reranking + freshness."""
import json
import math
import os
import sqlite3
import numpy as np
from pathlib import Path
from typing import List, Dict, Set, Optional, Tuple, Callable
from datetime import datetime
from dateutil import parser as date_parser
from emb.generation import LazyEntries
from emb.schema import Entry

RRF_K = 60  # Reciprocal Rank Fusion constant
# gte replaced Qwen3-Reranker-0.6B on 2026-06-11: it beat Qwen3 in every cell of the
# 2-lane × 3-pool sweep (evals/retrieval_backend_bakeoff/runs/2026-06-11/), at 1/4 the
# params, encoder-shaped (ONNX-able), 8192 ctx. NOTE rerank stayed NET-NEGATIVE vs
# hybrid-alone on that corpus even with gte — rerank=True is opt-in-after-eval, not
# free insurance (see emb docs/HANDOFF.md §3).
DEFAULT_RERANKER = 'Alibaba-NLP/gte-reranker-modernbert-base'

# Passage-windowed reranking (BERT-MaxP). The cross-encoder scores the query against
# OVERLAPPING windows of the FULL chunk and the doc takes its MAX window score — so
# relevant content anywhere in the chunk surfaces, not just the head. Replaces a fixed
# 500-char truncation that silently demoted needle-bearing docs (measured: needle
# recall@5 was 1/10 with the truncated reranker vs 5/10 without it, 2026-06-10).
RERANK_WINDOW_CHARS = 1200    # ~300 tokens — cross-encoder comfort zone
RERANK_WINDOW_STRIDE = 800    # 400-char overlap → a needle near a boundary stays whole in ≥1 window
RERANK_MAX_WINDOWS = 12       # per-doc bound (~10K chars covered); huge entries are sampled, not exploded


def passage_windows(text: str, size: int = RERANK_WINDOW_CHARS,
                    stride: int = RERANK_WINDOW_STRIDE, cap: int = RERANK_MAX_WINDOWS) -> List[str]:
    """Overlapping char windows over the full text. Text ≤ size → a single window (fast path)."""
    text = text or ''
    if len(text) <= size:
        return [text]
    windows, start = [], 0
    while start < len(text) and len(windows) < cap:
        windows.append(text[start:start + size])
        start += stride
    return windows


class _Rows:
    """Row membership by a boolean mask, for `_bm25_search`'s `valid_rowids`."""

    def __init__(self, mask: np.ndarray):
        self._mask = mask

    def __contains__(self, rowid: int) -> bool:
        return bool(self._mask[rowid])


def expand_sources(sources: Set[str], groups: Dict[str, Set[str]]) -> Set[str]:
    """Expand source group aliases. e.g. {'health'} + groups → {'research','docs','healthkit'}"""
    expanded = set()
    for s in sources:
        if s in groups:
            expanded.update(groups[s])
        else:
            expanded.add(s)
    return expanded


class NeighborIndex:
    """Generic spreading activation for structural neighbors.

    The mechanism is generic — callers provide a key_extractor function that maps
    entries to relation keys (e.g. 'chatgpt_conv:abc123', 'git_repo:myrepo').
    """

    def __init__(self, entries: List[Entry], key_extractor: Callable):
        """Build index. key_extractor(entry) -> List[str] of relation keys."""
        self._index: Dict[str, List[int]] = {}
        for i, entry in enumerate(entries):
            for key in key_extractor(entry):
                self._index.setdefault(key, []).append(i)
        self._key_extractor = key_extractor

    def expand(self, anchor_indices: List[int], entries: List[Entry],
               valid_indices: Set[int], max_neighbors: int = 30) -> Set[int]:
        """Find structural neighbors of anchors within valid_indices."""
        neighbor_set: Set[int] = set()
        anchor_set = set(anchor_indices)

        for idx in anchor_indices:
            entry = entries[idx]
            for key in self._key_extractor(entry):
                for n_idx in self._index.get(key, []):
                    if n_idx not in anchor_set and n_idx in valid_indices:
                        neighbor_set.add(n_idx)
            if len(neighbor_set) >= max_neighbors:
                break

        return neighbor_set

    def as_post_processor(self, entries: List[Entry], boost_weight: float = 0.3):
        """Return a post_processor callable for SearchEngine.search()."""
        def _spread(query: str, results: List[dict], valid_indices: Set[int]) -> List[dict]:
            anchor_count = min(10, len(results))
            anchor_indices = [r['idx'] for r in results[:anchor_count]]
            neighbor_indices = self.expand(anchor_indices, entries, valid_indices)

            if not neighbor_indices:
                return results

            anchor_avg_score = sum(
                r['score'] for r in results[:anchor_count]
            ) / max(anchor_count, 1)
            anchor_set = set(anchor_indices)

            for r in results:
                if r['idx'] in neighbor_indices and r['idx'] not in anchor_set:
                    old_score = r['score']
                    r['score'] = old_score * (1 - boost_weight) + anchor_avg_score * boost_weight
                    r['_expanded'] = True

            results.sort(key=lambda x: x['score'], reverse=True)
            return results

        return _spread


class SearchEngine:
    """Semantic search over an emb index."""

    def __init__(self, index_path: Path, source_half_lives: Optional[Dict[str, Optional[float]]] = None):
        index_path = Path(index_path)

        fts_path = None
        if index_path.is_dir():
            if (index_path / "current.json").exists():
                from emb.generation import open_generation
                entries, embeddings, metadata = open_generation(index_path)
                fts_path = index_path / "fts" / f"{metadata['generation_id']}.sqlite"
            else:
                # Pre-generation split format, retained for offline conversion.
                from emb.index import read_index
                entries, embeddings, metadata = read_index(index_path)
        else:
            # Legacy monolithic JSON
            with open(index_path, 'r') as f:
                data = json.load(f)
            entries = [Entry.from_dict(e) for e in data['entries']]
            embeddings = np.array(
                [e.embedding for e in entries], dtype=np.float32
            )
            metadata = data.get('metadata', {})

        self._init_common(entries, embeddings, metadata, source_half_lives)
        self._fts_path = fts_path

    @classmethod
    def from_data(cls, entries: List[Entry], embeddings: np.ndarray,
                  metadata: Optional[Dict] = None,
                  source_half_lives: Optional[Dict[str, Optional[float]]] = None) -> 'SearchEngine':
        """Create from pre-loaded data. entries: List[Entry], embeddings: np.ndarray."""
        engine = object.__new__(cls)
        engine._init_common(entries, embeddings, metadata or {}, source_half_lives)
        return engine

    def _init_common(self, entries: List[Entry], embeddings: np.ndarray,
                     metadata: Dict, source_half_lives: Optional[Dict[str, Optional[float]]] = None):
        self.entries = entries
        self.embeddings = embeddings
        self.metadata = metadata
        self._source_half_lives = source_half_lives

        self._dates = None  # lazy, see _parsed_dates

        # Model config from index metadata
        # A generation's manifest names its model under `embedding`; older indexes at the top.
        self._model_name = (self.metadata.get('embedding_model')
                            or (self.metadata.get('embedding') or {}).get('model')
                            or 'Alibaba-NLP/gte-modernbert-base')
        self._embedding_model = None  # lazy
        self._fts_db = None  # lazy
        self._fts_path = None  # set for a generation: where its FTS index is kept
        self._reranker = None  # lazy
        self._reranker_model = None  # set by _get_reranker; None when tests inject a mock
        self._dense_cache: Dict[str, np.ndarray] = {}
        self._dense_cache_key: Tuple[Optional[Callable], int] = (None, id(embeddings))

    @property
    def _parsed_dates(self) -> List[Optional[datetime]]:
        """Each entry's date, parsed on first use: only `since`, freshness and the date
        sort read it, and parsing 154,484 dates took 1.5 s of every search (2026-11-23)."""
        if self._dates is None:
            dates = []
            for entry in self.entries:
                parsed = None
                if entry.date:
                    try:
                        parsed = date_parser.parse(str(entry.date), fuzzy=True)
                        if parsed.tzinfo is not None:
                            parsed = parsed.replace(tzinfo=None)
                    except Exception:
                        pass
                dates.append(parsed)
            self._dates = dates
        return self._dates

    def _encode_query(self, query: str) -> np.ndarray:
        """Encode query string to embedding vector via the SAME backend that built
        the index (read from metadata['embedding_model']). A query encoded by a
        different model than the index lives in an incompatible space — so an
        unknown model is a hard error, never a silent SentenceTransformer default."""
        if self._embedding_model is None:
            from emb.embed import EmbeddingEngine, KNOWN_MODELS
            if self._model_name not in KNOWN_MODELS:
                raise ValueError(
                    f"Index was built with model {self._model_name!r}, which is not in "
                    f"KNOWN_MODELS ({sorted(KNOWN_MODELS)}). Refusing to encode the query "
                    f"with a default model — that would query the wrong embedding space. "
                    f"Register the model in emb.embed.KNOWN_MODELS first."
                )
            self._embedding_model = EmbeddingEngine(model=self._model_name)
        vec = self._embedding_model.embed_texts([query])[0]
        return np.array(vec, dtype=np.float32)

    def _ensure_fts_index(self):
        """Open the FTS5 index, building it on first use.

        A generation never changes, so its index is built once and kept beside it at
        `<lane>/fts/<generation id>.sqlite` (building took 4.7 s of every search on
        154,484 entries, 2026-11-23). Any other index is built in memory."""
        if self._fts_db is not None:
            return
        path = self._fts_path
        if path is not None and path.exists():
            db = sqlite3.connect(f'file:{path}?mode=ro', uri=True, check_same_thread=False)
            try:
                rows = db.execute('SELECT count(*) FROM fts_entries').fetchone()[0]
            except sqlite3.DatabaseError:
                rows = -1
            if rows == len(self.entries):
                self._fts_db = db
                return
            db.close()  # damaged, or not this generation's: rebuilt below
        building = None
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            # A lane that cannot be written (a read-only volume) keeps the index in memory.
            if os.access(path.parent, os.W_OK):
                building = path.with_name(f'.{path.stem}.{os.getpid()}.building')
                building.unlink(missing_ok=True)
        db = sqlite3.connect(':memory:' if building is None else str(building),
                             check_same_thread=False)
        cur = db.cursor()
        cur.execute('''
            CREATE VIRTUAL TABLE fts_entries USING fts5(
                title, text, source,
                content='',
                tokenize='porter unicode61'
            )
        ''')
        rows = self.entries.stream() if isinstance(self.entries, LazyEntries) else self.entries
        for i, entry in enumerate(rows):
            cur.execute(
                'INSERT INTO fts_entries(rowid, title, text, source) VALUES (?, ?, ?, ?)',
                (i, entry.title or '', entry.text or '', entry.source or '')
            )
        db.commit()
        if building is not None:
            # Whole or absent: a search running beside this one never opens half a file.
            db.close()
            os.replace(building, path)
            for other in path.parent.glob('*.sqlite'):
                if other != path:
                    other.unlink(missing_ok=True)  # an earlier generation's
            db = sqlite3.connect(f'file:{path}?mode=ro', uri=True, check_same_thread=False)
        self._fts_db = db

    @staticmethod
    def _fts5_safe_query(query: str, any_term: bool = False) -> str:
        """Make a query safe for FTS5 MATCH, preserving AND/OR/NOT operators.

        FTS5 joins bare terms with AND, so a sentence matches only a document holding every
        word of it. `any_term` joins them with OR instead (BM25 still ranks by the rare terms
        matched); a query that carries its own operators is left as written."""
        tokens = query.split()
        if not tokens:
            return ''
        FTS5_OPERATORS = {'AND', 'OR', 'NOT'}
        FTS5_SPECIAL = set('"*^:{}()[]')
        safe_tokens = []
        for t in tokens:
            if not t.strip():
                continue
            if t in FTS5_OPERATORS:
                safe_tokens.append(t)
            else:
                cleaned = ''.join(c for c in t if c not in FTS5_SPECIAL)
                if cleaned:
                    safe_tokens.append(f'"{cleaned}"')
        if any_term and not FTS5_OPERATORS.intersection(safe_tokens):
            return ' OR '.join(safe_tokens)
        return ' '.join(safe_tokens)

    def _dense_scores(self, query: str) -> np.ndarray:
        """Compute (or reuse) dense similarity scores across all entries for `query`.

        In multi-bucket `--batch` queries (e.g. searching main, bookmark, canon, and
        preprint buckets for the same query), this avoids re-encoding the same query
        and re-multiplying the full embedding matrix per bucket. Automatically
        invalidates if `_encode_query` or `embeddings` is replaced (e.g. in tests).
        """
        key = (self.__dict__.get('_encode_query'), id(self.embeddings))
        if key != self._dense_cache_key:
            self._dense_cache.clear()
            self._dense_cache_key = key
        cached = self._dense_cache.get(query)
        if cached is not None:
            return cached
        sims = np.asarray(self.embeddings @ self._encode_query(query))
        if len(self._dense_cache) >= 64:
            self._dense_cache.pop(next(iter(self._dense_cache)))
        self._dense_cache[query] = sims
        return sims

    def _bm25_search(self, query: str, limit: int = 200,
                     valid_rowids: Optional[Set[int]] = None,
                     any_term: bool = False,
                     sources: Optional[Set[str]] = None) -> List[Tuple[int, float]]:
        """BM25 search via FTS5. Returns (index, score) tuples.

        When `valid_rowids` is given, the limit counts only rows that survive the
        filter. Without this, a narrow source filter starves the BM25 leg — top-200
        corpus-wide hits might contain only a handful of matching rows, while the dense
        leg sees every matching row. This is the one real truncation surface in hybrid
        search (dense pre-filters exactly).

        When `sources` contains clean alphanumeric names, we also push a `source:`
        MATCH clause into FTS5 (column weight is 0.0, so BM25 scores are unchanged)
        while STILL enforcing exact `valid_rowids` membership in Python before counting
        toward `limit`. That avoids Porter-stemming collisions (e.g. `bookmark` vs
        `bookmarks`) while skipping non-matching sources inside the inverted index.

        Invariant (load-bearing for valid_rowids): FTS rowid == the entry's enumerate
        index in self.entries (see _ensure_fts_index, which inserts rowid=i), which is
        the SAME index space as `valid`.
        """
        self._ensure_fts_index()
        safe = self._fts5_safe_query(query, any_term=any_term)
        if not safe:
            return []
        match_expr = safe
        if (valid_rowids is not None and sources
                and all(isinstance(s, str) and s.isalnum() and s not in {'AND', 'OR', 'NOT'}
                        for s in sources)):
            src_clause = ' OR '.join(f'source:"{s}"' for s in sorted(sources))
            match_expr = f'({src_clause}) AND ({safe})'
        cur = self._fts_db.cursor()
        try:
            if valid_rowids is not None:
                rows = []
                for row in cur.execute('''
                    SELECT rowid, bm25(fts_entries, 10.0, 1.0, 0.0) as score
                    FROM fts_entries WHERE fts_entries MATCH ?
                    ORDER BY score
                ''', (match_expr,)):
                    if row[0] in valid_rowids:
                        rows.append(row)
                        if len(rows) >= limit:
                            break
            else:
                rows = cur.execute('''
                    SELECT rowid, bm25(fts_entries, 10.0, 1.0, 0.0) as score
                    FROM fts_entries WHERE fts_entries MATCH ?
                    ORDER BY score LIMIT ?
                ''', (match_expr, limit)).fetchall()
        except sqlite3.OperationalError as e:
            # A malformed FTS query degrades hybrid → dense-only. Surface it rather
            # than silently dropping the BM25 leg.
            import sys
            print(f"  Warning: BM25 query failed ({e}); hybrid degraded to dense-only", file=sys.stderr)
            return []
        return [(int(r[0]), -r[1]) for r in rows]

    def _get_reranker(self, model: str = DEFAULT_RERANKER):
        if self._reranker is None:
            from emb.embed import require_ram
            # The cross-encoder over a full index is THE workload that OOM-froze the
            # Mac (2026-06-10). Refuse to load when RAM is critically low. 1.5 GB covers
            # the 149M default with margin; bigger custom models still get the floor guard.
            require_ram(1.5, f"cross-encoder reranker {model}")
            from sentence_transformers import CrossEncoder
            # max_length caps each (query, window) pair at the token level; a 1200-char
            # window (~300 tok) fits comfortably so windows are never internally truncated.
            self._reranker = CrossEncoder(model, max_length=512)
            self._reranker_model = model
        return self._reranker

    def _rerank(self, query: str, candidates: List[dict], top_k: int,
                provenance: bool = False) -> List[dict]:
        """Rerank candidates with a passage-windowed max-pool cross-encoder (BERT-MaxP).

        Each candidate's FULL chunk is split into overlapping windows (title prepended to
        each for doc context); the query is scored against every window and the candidate
        takes its MAX window score. Relevant content anywhere in the chunk surfaces — the
        old `text[:500]` truncation silently demoted any doc whose match lay past char 500.
        """
        reranker = self._get_reranker()
        # Qwen rerankers are instruction-tuned and expect a prefixed query; standard
        # encoder cross-encoders (gte default) take the raw query.
        if 'Qwen' in (self._reranker_model or DEFAULT_RERANKER):
            instruction = 'Given a web search query, retrieve relevant passages that answer the query.'
            query = f'Instruct: {instruction}\nQuery: {query}'

        pairs: List[Tuple[str, str]] = []
        owners: List[int] = []  # pair index → candidate index
        for ci, c in enumerate(candidates):
            e = c['entry']
            title = (e.title or '').strip()
            for w in passage_windows(e.text or ''):
                pairs.append((query, f"{title}\n{w}" if title else w))
                owners.append(ci)

        scores = reranker.predict(pairs) if pairs else []
        best = [float('-inf')] * len(candidates)
        for s, ci in zip(scores, owners):
            s = float(s)
            if s > best[ci]:
                best[ci] = s

        for ci, c in enumerate(candidates):
            c['rerank_score'] = best[ci] if best[ci] != float('-inf') else 0.0
            if provenance and 'provenance' in c:
                c['provenance']['pre_rerank_rank'] = ci
                c['provenance']['rerank_score'] = round(c['rerank_score'], 4)
                c['provenance']['rerank_windows'] = sum(1 for o in owners if o == ci)
        candidates.sort(key=lambda x: x['rerank_score'], reverse=True)
        if provenance:
            for rank, c in enumerate(candidates[:top_k]):
                if 'provenance' in c:
                    pre = c['provenance'].get('pre_rerank_rank', rank)
                    c['provenance']['post_rerank_rank'] = rank
                    c['provenance']['rerank_delta'] = pre - rank
        return candidates[:top_k]

    def _compute_freshness(
        self, entry_date: Optional[datetime], source: str = None,
        half_life_days: float = 365, source_half_lives: Dict[str, Optional[float]] = None,
    ) -> float:
        """Exponential decay freshness weight."""
        if source_half_lives and source in source_half_lives:
            hl = source_half_lives[source]
            if hl is None:
                return 1.0
            half_life_days = hl
        if not entry_date:
            return 0.5
        age = (datetime.now() - entry_date).days
        if age <= 0:
            return 1.0
        return math.pow(0.5, age / half_life_days)

    def _deduplicate(self, results: List[dict], top_k: int,
                     dedup_key: Optional[Callable] = None) -> List[dict]:
        """Deduplicate results. Default: by parent_id. Custom: by dedup_key callable."""
        if dedup_key is None:
            dedup_key = lambda r: r['entry'].metadata.get('parent_id')

        deduped = []
        seen_keys = {}
        for r in results:
            key = dedup_key(r)
            if key is None:
                deduped.append(r)
            elif key not in seen_keys:
                seen_keys[key] = r
                deduped.append(r)
        return deduped[:top_k]

    def search(
        self,
        query: str,
        top_k: int = 20,
        sources: Optional[Set[str]] = None,
        min_similarity: float = 0.0,
        since: Optional[datetime] = None,
        sort_by: str = 'relevance',
        freshness_weight: float = 0.0,
        source_half_lives: Optional[Dict[str, Optional[float]]] = None,
        hybrid: bool = False,
        rerank: bool = False,
        fusion: str = 'rrf',
        convex_alpha: float = 0.5,
        any_term: bool = False,
        # Extension points
        entry_filter: Optional[Callable] = None,
        dedup_key: Optional[Callable] = None,
        post_processors: Optional[List[Callable]] = None,
        provenance: bool = False,
    ) -> List[dict]:
        """Search the index.

        Args:
            fusion: 'rrf' (default, rank-based Reciprocal Rank Fusion) or 'convex'
                (score-based: convex_alpha*dense + (1-alpha)*bm25, each min-max
                normalized over candidates). Only applies when hybrid=True.
            convex_alpha: weight on the dense leg for convex fusion (default 0.5).
            any_term: the BM25 leg matches a document holding any query term, not all
                of them. Use it for sentence or paragraph queries, whose BM25 leg is
                otherwise empty. Only applies when hybrid=True.
            entry_filter: Optional callable(entry) -> bool for custom filtering.
            dedup_key: Optional callable(result_dict) -> Optional[str] for dedup grouping.
            post_processors: List of callable(query, results, valid_indices) -> results.
            provenance: If True, attach per-result provenance dict with scoring details.

        Returns list of dicts with: id, source, title, date, text, similarity, metadata
        """
        # Merge constructor-level and call-level half-lives
        effective_half_lives = self._source_half_lives
        if source_half_lives is not None:
            if effective_half_lives:
                effective_half_lives = {**effective_half_lives, **source_half_lives}
            else:
                effective_half_lives = source_half_lives

        if (isinstance(self.entries, LazyEntries) and entry_filter is None and since is None
                and not post_processors and freshness_weight <= 0 and sort_by != 'date'):
            pool_size = max(top_k * 5, 100) if rerank else top_k
            results = self._ranked_pool(query, pool_size, sources, min_similarity, hybrid,
                                        fusion, convex_alpha, any_term, dedup_key, provenance)
            return self._finish(query, results, top_k, rerank, provenance)

        sims = self._dense_scores(query)

        # Filter
        valid = set()
        for i, entry in enumerate(self.entries):
            if sources and entry.source not in sources:
                continue
            if entry_filter and not entry_filter(entry):
                continue
            if min_similarity > 0 and float(sims[i]) < min_similarity:
                continue
            if since and (not self._parsed_dates[i] or self._parsed_dates[i] < since):
                continue
            valid.add(i)

        # BM25
        bm25_ranks = {}
        bm25_scores = {}
        if hybrid:
            # Push the active filter into BM25 so its LIMIT isn't consumed by rows that
            # would be filtered out (BM25 starvation). Dense already pre-filters exactly.
            is_filtered = bool(sources) or entry_filter is not None or since is not None or min_similarity > 0
            valid_rowids = valid if (is_filtered and len(valid) < len(self.entries)) else None
            bm25_results = self._bm25_search(query, limit=200, valid_rowids=valid_rowids,
                                             any_term=any_term, sources=sources)
            rank = 0
            for idx, score in bm25_results:
                if idx in valid:
                    bm25_ranks[idx] = rank
                    bm25_scores[idx] = score
                    rank += 1

        # Dense ranking
        dense_ranked = sorted(valid, key=lambda i: -sims[i])
        dense_ranks = {idx: rank for rank, idx in enumerate(dense_ranked)}

        # For convex fusion: min-max normalize each leg's raw scores over the candidate set.
        convex = hybrid and fusion == 'convex'
        convex_alpha = min(1.0, max(0.0, convex_alpha))  # clamp to [0,1]
        if convex:
            dense_vals = [float(sims[i]) for i in valid]
            d_lo, d_hi = (min(dense_vals), max(dense_vals)) if dense_vals else (0.0, 1.0)
            b_vals = list(bm25_scores.values())
            b_lo, b_hi = (min(b_vals), max(b_vals)) if b_vals else (0.0, 1.0)
            def _mm(v, lo, hi):
                return (v - lo) / (hi - lo) if hi > lo else 0.0

        # Score
        results = []
        for i in valid:
            entry = self.entries[i]
            sim = float(sims[i])

            if convex:
                d = _mm(sim, d_lo, d_hi)
                b = _mm(bm25_scores[i], b_lo, b_hi) if i in bm25_scores else 0.0
                base_score = convex_alpha * d + (1.0 - convex_alpha) * b
            elif hybrid:
                base_score = 1.0 / (RRF_K + dense_ranks[i])
                if i in bm25_ranks:
                    base_score += 1.0 / (RRF_K + bm25_ranks[i])
            else:
                base_score = sim

            freshness = None
            if freshness_weight > 0:
                freshness = self._compute_freshness(
                    self._parsed_dates[i], entry.source, source_half_lives=effective_half_lives
                )
                score = base_score * (1 - freshness_weight + freshness_weight * freshness)
            else:
                score = base_score

            r = {'idx': i, 'entry': entry, 'similarity': sim, 'score': score}

            if provenance:
                prov = {
                    'dense_sim': round(sim, 4),
                    'dense_rank': dense_ranks[i],
                }
                if hybrid:
                    prov['bm25_rank'] = bm25_ranks.get(i)
                    prov['rrf_dense'] = round(1.0 / (RRF_K + dense_ranks[i]), 6)
                    prov['rrf_bm25'] = round(
                        1.0 / (RRF_K + bm25_ranks[i]) if i in bm25_ranks else 0.0, 6
                    )
                    prov['rrf_total'] = round(base_score, 6)
                if freshness is not None:
                    prov['freshness_factor'] = round(freshness, 4)
                r['provenance'] = prov

            results.append(r)

        # Sort
        if sort_by == 'date':
            # Clamp future dates to today — recurring calendar events (2056+) must not
            # dominate date-sorted results over genuinely recent content.
            # Use date-only precision (midnight) so same-day entries tie fairly on score.
            _today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
            def _date_sort_key(x):
                d = self._parsed_dates[x['idx']] or datetime.min
                # Strip time for day-level comparison, clamp future to today
                d_day = d.replace(hour=0, minute=0, second=0, microsecond=0)
                return (min(d_day, _today), x['score'])
            results.sort(key=_date_sort_key, reverse=True)
        else:
            results.sort(key=lambda x: x['score'], reverse=True)

        # Post-processors (e.g. spreading activation)
        if post_processors:
            for proc in post_processors:
                results = proc(query, results, valid)

        # Dedup + rerank pool. The rerank candidate pool is deliberately generous
        # (max(top_k*5, 100)): a cross-encoder can only pull up a relevant doc that the
        # dense/RRF stage ranked low if that doc is IN the pool. This is the right place
        # to control rerank recall — callers must NOT inflate top_k to widen it (the old
        # phenome fetch_k=top_k*5 hack did that, coupling final-result count to pool size).
        pool_size = max(top_k * 5, 100) if rerank else top_k
        results = self._deduplicate(results, pool_size, dedup_key=dedup_key)
        return self._finish(query, results, top_k, rerank, provenance)

    def _ranked_pool(self, query: str, pool_size: int, sources: Optional[Set[str]],
                     min_similarity: float, hybrid: bool, fusion: str, convex_alpha: float,
                     any_term: bool, dedup_key: Optional[Callable],
                     provenance: bool) -> List[dict]:
        """The first `pool_size` results in score order, deduplicated: what `search`
        computes entry by entry, done on arrays, for a generation whose entries are read
        on demand. Only the rows it returns are read. The scores are the same float
        operations as in `search`; entries with equal scores come in index order.

        On 248,973 entries the per-entry loops took 1 to 2 s a query and built a dict for
        every entry (2026-11-25)."""
        sims = self._dense_scores(query)
        count = len(self.entries)
        mask = self.entries.source_mask(sources) if sources else np.ones(count, dtype=bool)
        if min_similarity > 0:
            mask &= sims.astype(np.float64) >= min_similarity
        valid = np.flatnonzero(mask)
        valid_sims = sims[valid]
        dense_rank = np.empty(len(valid), dtype=np.int64)
        dense_rank[np.argsort(-valid_sims, kind='stable')] = np.arange(len(valid))

        bm25_rank: Dict[int, int] = {}
        bm25_score: Dict[int, float] = {}
        if hybrid:
            narrowed = (bool(sources) or min_similarity > 0) and len(valid) < count
            for idx, score in self._bm25_search(
                    query, limit=200, valid_rowids=_Rows(mask) if narrowed else None,
                    any_term=any_term, sources=sources):
                if mask[idx]:
                    bm25_rank[idx] = len(bm25_rank)
                    bm25_score[idx] = score
        where = {idx: int(np.searchsorted(valid, idx)) for idx in bm25_rank}

        if hybrid and fusion == 'convex':
            alpha = min(1.0, max(0.0, convex_alpha))
            dense = valid_sims.astype(np.float64)
            low, high = (dense.min(), dense.max()) if len(dense) else (0.0, 1.0)
            d = (dense - low) / (high - low) if high > low else np.zeros(len(valid))
            b = np.zeros(len(valid))
            if bm25_score:
                b_low, b_high = min(bm25_score.values()), max(bm25_score.values())
                if b_high > b_low:
                    for idx, pos in where.items():
                        b[pos] = (bm25_score[idx] - b_low) / (b_high - b_low)
            score = alpha * d + (1.0 - alpha) * b
        elif hybrid:
            score = 1.0 / (RRF_K + dense_rank)
            for idx, pos in where.items():
                score[pos] += 1.0 / (RRF_K + bm25_rank[idx])
        else:
            score = valid_sims.astype(np.float64)

        if dedup_key is None:
            dedup_key = lambda r: r['entry'].metadata.get('parent_id')
        results: List[dict] = []
        seen = set()
        for pos in np.argsort(-score, kind='stable'):
            if len(results) >= pool_size:
                break
            i = int(valid[pos])
            sim = float(sims[i])
            r = {'idx': i, 'entry': self.entries[i], 'similarity': sim,
                 'score': float(score[pos])}
            if provenance:
                rank = int(dense_rank[pos])
                prov = {'dense_sim': round(sim, 4), 'dense_rank': rank}
                if hybrid:
                    prov['bm25_rank'] = bm25_rank.get(i)
                    prov['rrf_dense'] = round(1.0 / (RRF_K + rank), 6)
                    prov['rrf_bm25'] = round(
                        1.0 / (RRF_K + bm25_rank[i]) if i in bm25_rank else 0.0, 6
                    )
                    prov['rrf_total'] = round(float(score[pos]), 6)
                r['provenance'] = prov
            key = dedup_key(r)
            if key is not None:
                if key in seen:
                    continue
                seen.add(key)
            results.append(r)
        return results

    def _finish(self, query: str, results: List[dict], top_k: int, rerank: bool,
                provenance: bool) -> List[dict]:
        """Rerank the pool when asked, cut it to `top_k` and format it."""
        if rerank and results:
            results = self._rerank(query, results, top_k, provenance=provenance)

        results = results[:top_k]

        # Format output
        formatted = []
        for r in results:
            e = r['entry']
            out = {
                'id': e.id, 'source': e.source, 'title': e.title,
                'date': e.date, 'text': e.text[:300],
                'similarity': r['similarity'], 'metadata': e.metadata,
            }
            if provenance and 'provenance' in r:
                out['provenance'] = r['provenance']
            if 'rerank_score' in r:
                out['rerank_score'] = r['rerank_score']
            formatted.append(out)
        return formatted
