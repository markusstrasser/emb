"""Tests for search engine (dense + BM25 + RRF + reranking + freshness + chunk dedup)."""
import json
import numpy as np
import pytest
from pathlib import Path
from datetime import datetime, timedelta
from emb.search import SearchEngine


def _make_index(entries_data, tmp_path, model='test-model', dim=4):
    """Helper: create a minimal index file."""
    entries = []
    for e in entries_data:
        emb = e.get('embedding', np.random.randn(dim).tolist())
        # Normalize
        arr = np.array(emb, dtype=np.float32)
        arr = arr / np.linalg.norm(arr)
        entry = {
            'id': e['id'],
            'text': e.get('text', f"text for {e['id']}"),
            'embedding': arr.tolist(),
        }
        if 'source' in e:
            entry['source'] = e['source']
        if 'title' in e:
            entry['title'] = e['title']
        if 'date' in e:
            entry['date'] = e['date']
        if 'metadata' in e:
            entry['metadata'] = e['metadata']
        entries.append(entry)

    index = {
        'metadata': {'embedding_model': model, 'embedding_dim': dim},
        'entries': entries,
    }
    path = tmp_path / 'test_index.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(index, f)
    return path


def test_load_index(tmp_path):
    path = _make_index([
        {'id': 'a', 'text': 'hello world', 'source': 'test'},
        {'id': 'b', 'text': 'foo bar', 'source': 'test'},
    ], tmp_path)
    engine = SearchEngine(path)
    assert len(engine.entries) == 2
    assert engine.embeddings.shape == (2, 4)


def test_dense_search_returns_sorted(tmp_path):
    """Create entries with known embeddings, verify cosine ranking."""
    query_vec = [1, 0, 0, 0]
    path = _make_index([
        {'id': 'close', 'text': 'close match', 'embedding': [0.9, 0.1, 0, 0]},
        {'id': 'far', 'text': 'far match', 'embedding': [0, 0, 1, 0]},
        {'id': 'medium', 'text': 'medium match', 'embedding': [0.5, 0.5, 0, 0]},
    ], tmp_path)
    engine = SearchEngine(path)
    # Mock query encoding to return our known vector
    engine._encode_query = lambda q: np.array(query_vec, dtype=np.float32) / np.linalg.norm(query_vec)

    results = engine.search("test query", top_k=3)
    assert results[0]['id'] == 'close'
    assert results[-1]['id'] == 'far'
    assert results[0]['similarity'] > results[1]['similarity'] > results[2]['similarity']


def test_source_filtering(tmp_path):
    path = _make_index([
        {'id': 'a', 'text': 'hello', 'source': 'chatgpt'},
        {'id': 'b', 'text': 'world', 'source': 'git'},
        {'id': 'c', 'text': 'foo', 'source': 'chatgpt'},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.random.randn(4).astype(np.float32)

    results = engine.search("test", sources={'git'})
    assert len(results) == 1
    assert results[0]['source'] == 'git'


def test_source_filtering_multiple(tmp_path):
    """Filter to multiple sources."""
    path = _make_index([
        {'id': 'a', 'text': 'hello', 'source': 'chatgpt'},
        {'id': 'b', 'text': 'world', 'source': 'git'},
        {'id': 'c', 'text': 'foo', 'source': 'twitter'},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.random.randn(4).astype(np.float32)

    results = engine.search("test", sources={'chatgpt', 'twitter'})
    assert len(results) == 2
    sources = {r['source'] for r in results}
    assert sources == {'chatgpt', 'twitter'}


def test_min_similarity_filter(tmp_path):
    """Entries below min_similarity are excluded."""
    path = _make_index([
        {'id': 'close', 'text': 'close match', 'embedding': [1, 0, 0, 0]},
        {'id': 'far', 'text': 'far match', 'embedding': [0, 0, 0, 1]},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)

    results = engine.search("test", min_similarity=0.5)
    assert len(results) == 1
    assert results[0]['id'] == 'close'


def test_since_filter(tmp_path):
    """Only entries after since date are returned."""
    path = _make_index([
        {'id': 'new', 'text': 'recent entry', 'date': '2025-06-01'},
        {'id': 'old', 'text': 'old entry', 'date': '2020-01-01'},
        {'id': 'nodate', 'text': 'no date entry'},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.random.randn(4).astype(np.float32)

    results = engine.search("test", since=datetime(2024, 1, 1))
    assert len(results) == 1
    assert results[0]['id'] == 'new'


def test_bm25_hybrid_search(tmp_path):
    """Hybrid search should work and return results."""
    path = _make_index([
        {'id': 'a', 'text': 'python programming language', 'title': 'Python Guide'},
        {'id': 'b', 'text': 'rust systems programming', 'title': 'Rust Guide'},
        {'id': 'c', 'text': 'cooking recipes pasta', 'title': 'Cooking'},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.random.randn(4).astype(np.float32)

    # Hybrid search should at least not crash and return results
    results = engine.search("python programming", hybrid=True)
    assert len(results) > 0


def test_bm25_boosts_exact_match(tmp_path):
    """Hybrid should rank exact keyword match higher than dense-only."""
    # Give the keyword-match entry a worse dense embedding
    path = _make_index([
        {'id': 'keyword', 'text': 'quantum computing breakthrough', 'embedding': [0, 0, 0, 1]},
        {'id': 'dense', 'text': 'unrelated text about nothing', 'embedding': [1, 0, 0, 0]},
    ], tmp_path)
    engine = SearchEngine(path)
    # Query vec is close to 'dense' but far from 'keyword' in dense space
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)

    # Dense-only: 'dense' wins
    dense_results = engine.search("quantum computing", hybrid=False)
    assert dense_results[0]['id'] == 'dense'

    # Hybrid: BM25 should boost 'keyword' enough to win
    hybrid_results = engine.search("quantum computing", hybrid=True)
    assert hybrid_results[0]['id'] == 'keyword'


def test_bm25_pushdown_no_starvation(tmp_path):
    """With a narrow source filter, the matching row must survive BM25 even when many
    higher-BM25 rows in OTHER sources would otherwise consume the limit."""
    data = [{'id': f'noise{i}', 'text': 'python programming language tutorial', 'source': 'big'}
            for i in range(300)]
    data.append({'id': 'target', 'text': 'python programming language tutorial', 'source': 'rare'})
    path = _make_index(data, tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.random.randn(4).astype(np.float32)
    # Filter to the rare source — only 'target' matches. Pushdown must find it via BM25.
    results = engine.search("python programming", hybrid=True, sources={'rare'}, top_k=5)
    assert [r['id'] for r in results] == ['target']
    # provenance proves the BM25 leg fired for it (not just dense)
    res2 = engine.search("python programming", hybrid=True, sources={'rare'}, top_k=5, provenance=True)
    assert res2[0]['provenance']['bm25_rank'] is not None


def test_filtered_keyword_leg_costs_what_the_unfiltered_one_does():
    """A source filter must not make the keyword leg slower than the unfiltered query.

    As `rowid IN (SELECT value FROM json_each(?))` SQLite looked each allowed row up in the
    FTS index on its own: on a 154,484-entry index a 21-term query took 0.2 s unfiltered,
    3.5 s with 500 allowed rows and 121 s with 12,000 (2026-11-23)."""
    import random
    import time
    from emb.schema import Entry
    rng = random.Random(0)
    vocab = [f'w{i}' for i in range(400)]
    entries = [Entry(id=str(i), text=' '.join(rng.choices(vocab, k=40)), source='ab'[i % 2])
               for i in range(6000)]
    engine = SearchEngine.from_data(entries, np.zeros((6000, 4), dtype=np.float32),
                                    {'embedding_model': 'test'})
    query = ' '.join(vocab[:20])
    allowed = {i for i, e in enumerate(entries) if e.source == 'a'}
    every = engine._bm25_search(query, limit=6000, any_term=True)  # also builds the index
    start = time.perf_counter()
    engine._bm25_search(query, any_term=True)
    plain_seconds = time.perf_counter() - start
    start = time.perf_counter()
    kept = engine._bm25_search(query, valid_rowids=allowed, any_term=True)
    kept_seconds = time.perf_counter() - start
    # the same answer: the best 200 allowed rows, in rank order (scores, since ties may swap)
    assert all(i in allowed for i, _ in kept)
    assert [s for _, s in kept] == [s for i, s in every if i in allowed][:200]
    assert kept_seconds < 10 * plain_seconds + 0.05, (kept_seconds, plain_seconds)


def test_convex_fusion_runs_and_orders(tmp_path):
    path = _make_index([
        {'id': 'keyword', 'text': 'quantum entanglement', 'embedding': [0, 1, 0, 0]},
        {'id': 'dense', 'text': 'unrelated text here', 'embedding': [1, 0, 0, 0]},
        {'id': 'other', 'text': 'more filler content', 'embedding': [0, 0, 1, 0]},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)
    # alpha=1 → pure dense leg; 'dense' should top
    r_dense = engine.search("quantum entanglement", hybrid=True, fusion='convex', convex_alpha=1.0)
    assert r_dense[0]['id'] == 'dense'
    # alpha=0 → pure BM25 leg; 'keyword' (exact term match) should top
    r_bm25 = engine.search("quantum entanglement", hybrid=True, fusion='convex', convex_alpha=0.0)
    assert r_bm25[0]['id'] == 'keyword'


def test_passage_windows():
    from emb.search import passage_windows, RERANK_WINDOW_CHARS, RERANK_MAX_WINDOWS
    assert passage_windows("short text") == ["short text"]          # fast path: one window
    w = passage_windows("x" * 5000)
    assert len(w) > 1 and all(len(p) <= RERANK_WINDOW_CHARS for p in w)
    assert len(passage_windows("y" * 1_000_000)) <= RERANK_MAX_WINDOWS  # bounded


def test_rerank_maxpool_finds_needle_past_char_500(tmp_path):
    # The needle sits ~char 1400 — invisible to the old text[:500] truncation.
    needle_doc = ("filler " * 200) + "NEEDLE_ANSWER " + ("filler " * 200)
    path = _make_index([
        {'id': 'has_needle', 'text': needle_doc, 'embedding': [0, 1, 0, 0]},
        {'id': 'no_needle', 'text': 'totally unrelated content', 'embedding': [1, 0, 0, 0]},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)  # dense favors no_needle

    class _MockRR:  # scores a window 1.0 iff it contains the needle
        def predict(self, pairs):
            return [1.0 if 'NEEDLE_ANSWER' in doc else 0.0 for _, doc in pairs]
    engine._reranker = _MockRR()

    results = engine.search("find the needle", top_k=2, rerank=True)
    # Max-pool over windows surfaces the late-window needle → has_needle ranks #1,
    # despite dense favoring no_needle and the needle living past char 500.
    assert results[0]['id'] == 'has_needle'


def test_chunk_deduplication(tmp_path):
    """Chunks from same parent should be deduped to best one."""
    path = _make_index([
        {'id': 'ep1__chunk_0', 'text': 'first chunk', 'embedding': [1, 0, 0, 0],
         'metadata': {'parent_id': 'ep1', 'chunk_index': 0, 'total_chunks': 2}},
        {'id': 'ep1__chunk_1', 'text': 'second chunk', 'embedding': [0.9, 0.1, 0, 0],
         'metadata': {'parent_id': 'ep1', 'chunk_index': 1, 'total_chunks': 2}},
        {'id': 'ep2__chunk_0', 'text': 'other episode', 'embedding': [0.5, 0.5, 0, 0],
         'metadata': {'parent_id': 'ep2', 'chunk_index': 0, 'total_chunks': 1}},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)

    results = engine.search("test", top_k=10)
    parent_ids = [r['metadata'].get('parent_id') for r in results]
    # ep1 should appear only once (deduped)
    assert parent_ids.count('ep1') == 1
    assert parent_ids.count('ep2') == 1


def test_chunk_dedup_keeps_best(tmp_path):
    """Dedup should keep the chunk with highest score, not first chunk."""
    # chunk_1 has better embedding for our query
    path = _make_index([
        {'id': 'ep1__chunk_0', 'text': 'first chunk', 'embedding': [0.1, 0.9, 0, 0],
         'metadata': {'parent_id': 'ep1', 'chunk_index': 0}},
        {'id': 'ep1__chunk_1', 'text': 'second chunk', 'embedding': [1, 0, 0, 0],
         'metadata': {'parent_id': 'ep1', 'chunk_index': 1}},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)

    results = engine.search("test", top_k=10)
    assert len(results) == 1
    assert results[0]['id'] == 'ep1__chunk_1'  # Higher similarity to query


def test_entries_without_parent_id_not_deduped(tmp_path):
    """Entries without parent_id should each appear independently."""
    path = _make_index([
        {'id': 'a', 'text': 'first', 'embedding': [1, 0, 0, 0]},
        {'id': 'b', 'text': 'second', 'embedding': [0.9, 0.1, 0, 0]},
        {'id': 'c', 'text': 'third', 'embedding': [0.5, 0.5, 0, 0]},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)

    results = engine.search("test", top_k=10)
    assert len(results) == 3


def test_freshness_weighting(tmp_path):
    today = datetime.now().strftime('%Y-%m-%d')
    old = (datetime.now() - timedelta(days=365 * 3)).strftime('%Y-%m-%d')
    path = _make_index([
        {'id': 'new', 'text': 'recent entry', 'date': today, 'embedding': [0.5, 0.5, 0, 0]},
        {'id': 'old', 'text': 'old entry', 'date': old, 'embedding': [0.5, 0.5, 0, 0]},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([0.5, 0.5, 0, 0], dtype=np.float32) / np.linalg.norm([0.5, 0.5, 0, 0])

    # Without freshness: same similarity -> same order (arbitrary)
    results_no_fresh = engine.search("test", freshness_weight=0.0)

    # With freshness: recent should rank higher
    results_fresh = engine.search("test", freshness_weight=0.8)
    assert results_fresh[0]['id'] == 'new'


def test_freshness_no_date_gets_half(tmp_path):
    """Entry with no date should get freshness=0.5 (middle value)."""
    today = datetime.now().strftime('%Y-%m-%d')
    path = _make_index([
        {'id': 'dated', 'text': 'has date', 'date': today, 'embedding': [0.5, 0.5, 0, 0]},
        {'id': 'undated', 'text': 'no date', 'embedding': [0.5, 0.5, 0, 0]},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([0.5, 0.5, 0, 0], dtype=np.float32) / np.linalg.norm([0.5, 0.5, 0, 0])

    # With strong freshness, dated (today) should beat undated (0.5)
    results = engine.search("test", freshness_weight=0.9)
    assert results[0]['id'] == 'dated'


def test_sort_by_date(tmp_path):
    path = _make_index([
        {'id': 'old', 'text': 'old entry', 'date': '2020-01-01', 'embedding': [1, 0, 0, 0]},
        {'id': 'mid', 'text': 'mid entry', 'date': '2023-06-15', 'embedding': [0.5, 0.5, 0, 0]},
        {'id': 'new', 'text': 'new entry', 'date': '2025-12-01', 'embedding': [0, 0, 0, 1]},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)

    results = engine.search("test", sort_by='date')
    assert results[0]['id'] == 'new'
    assert results[1]['id'] == 'mid'
    assert results[2]['id'] == 'old'


def test_sort_by_date_clamps_future(tmp_path):
    """Future-dated entries (recurring calendar events) should not dominate date sort.

    Before the fix, a 2056 calendar entry would sort above a 2025 entity page
    because sort_by=date had no upper bound. After the fix, future dates are
    clamped to now(), so genuinely recent entries rank first.
    """
    from datetime import datetime, timedelta
    today = datetime.now().strftime('%Y-%m-%d')
    path = _make_index([
        {'id': 'future', 'text': 'recurring event', 'date': '2056-02-15', 'embedding': [0.3, 0, 0, 1]},
        {'id': 'today', 'text': 'entity page updated today', 'date': today, 'embedding': [1, 0, 0, 0]},
        {'id': 'old', 'text': 'old conversation', 'date': '2024-08-01', 'embedding': [0.5, 0.5, 0, 0]},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)

    results = engine.search("test", sort_by='date')
    # Both 'future' and 'today' clamp to the same date (now), so tiebreak is by score.
    # 'today' has higher similarity (1.0 vs 0.3), so it should win.
    assert results[0]['id'] == 'today', f"Expected 'today' first, got '{results[0]['id']}'"
    assert results[2]['id'] == 'old'


def test_search_result_format(tmp_path):
    path = _make_index([
        {'id': 'x', 'text': 'hello world', 'source': 'test', 'title': 'Test Entry', 'date': '2024-01-01'},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.random.randn(4).astype(np.float32)

    results = engine.search("hello")
    assert len(results) == 1
    r = results[0]
    assert 'id' in r
    assert 'source' in r
    assert 'title' in r
    assert 'date' in r
    assert 'text' in r
    assert 'similarity' in r
    assert 'metadata' in r


def test_text_truncated_in_output(tmp_path):
    """Output text should be truncated to 300 chars."""
    long_text = 'x' * 1000
    path = _make_index([
        {'id': 'a', 'text': long_text},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.random.randn(4).astype(np.float32)

    results = engine.search("test")
    assert len(results[0]['text']) == 300


def test_top_k_limits_results(tmp_path):
    entries = [{'id': f'e{i}', 'text': f'entry {i}'} for i in range(20)]
    path = _make_index(entries, tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.random.randn(4).astype(np.float32)

    results = engine.search("test", top_k=5)
    assert len(results) == 5


def test_empty_query_bm25(tmp_path):
    """Empty/whitespace query for BM25 should not crash."""
    path = _make_index([
        {'id': 'a', 'text': 'hello world'},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.random.randn(4).astype(np.float32)

    # Should not raise
    results = engine.search("   ", hybrid=True)
    assert isinstance(results, list)


def test_fts5_safe_query():
    """Test FTS5 query quoting for safety."""
    from emb.search import SearchEngine
    assert SearchEngine._fts5_safe_query('hello world') == '"hello" "world"'
    assert SearchEngine._fts5_safe_query('') == ''
    assert SearchEngine._fts5_safe_query('single') == '"single"'


def test_any_term_gives_a_sentence_query_a_keyword_leg():
    from emb.schema import Entry
    assert SearchEngine._fts5_safe_query('hello world', any_term=True) == '"hello" OR "world"'
    assert SearchEngine._fts5_safe_query('cat AND dog', any_term=True) == '"cat" AND "dog"'
    entries = [Entry(id='named', text='RIPO clips the ratio by the old probability', source='a'),
               Entry(id='other', text='a note on gardening', source='a')]
    engine = SearchEngine.from_data(entries, np.eye(2, 4, dtype=np.float32), {'embedding_model': 'test'})
    sentence = 'what does RIPO change about trust regions'
    assert engine._bm25_search(sentence) == []
    assert [i for i, _ in engine._bm25_search(sentence, any_term=True)] == [0]
    # the dense leg prefers the other entry; the keyword leg lifts the named one
    engine._encode_query = lambda q: np.array([0.4, 0.6, 0, 0], dtype=np.float32)
    assert engine.search(sentence, hybrid=True)[0]['id'] == 'other'
    ranked = engine.search(sentence, hybrid=True, any_term=True, provenance=True)
    assert ranked[0]['id'] == 'named'


def test_metadata_model_name(tmp_path):
    """Engine should pick up model name from index metadata."""
    path = _make_index([
        {'id': 'a', 'text': 'hello'},
    ], tmp_path, model='custom/model-name')
    engine = SearchEngine(path)
    assert engine._model_name == 'custom/model-name'


def test_rrf_fusion_combines_rankings(tmp_path):
    """RRF should combine dense and BM25 rankings."""
    # Entry 'a' has exact keyword match but bad embedding
    # Entry 'b' has good embedding but no keyword match
    # Entry 'c' has both keyword and decent embedding -> should win with RRF
    path = _make_index([
        {'id': 'keyword_only', 'text': 'machine learning algorithms',
         'embedding': [0, 0, 0, 1]},
        {'id': 'dense_only', 'text': 'unrelated text completely',
         'embedding': [1, 0, 0, 0]},
        {'id': 'both', 'text': 'machine learning is fascinating stuff',
         'embedding': [0.8, 0.2, 0, 0]},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)

    results = engine.search("machine learning", hybrid=True)
    # 'both' should be in top results since it has both signals
    ids = [r['id'] for r in results]
    # 'both' should rank at least top-2
    assert ids.index('both') <= 1


def test_source_half_lives(tmp_path):
    """Source-specific half-lives should be respected."""
    today = datetime.now().strftime('%Y-%m-%d')
    old_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
    path = _make_index([
        {'id': 'git_new', 'text': 'git commit', 'source': 'git', 'date': today,
         'embedding': [0.5, 0.5, 0, 0]},
        {'id': 'git_old', 'text': 'git commit old', 'source': 'git', 'date': old_date,
         'embedding': [0.5, 0.5, 0, 0]},
        {'id': 'book_old', 'text': 'book note', 'source': 'books', 'date': old_date,
         'embedding': [0.5, 0.5, 0, 0]},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([0.5, 0.5, 0, 0], dtype=np.float32) / np.linalg.norm([0.5, 0.5, 0, 0])

    # Books: no decay (None half-life -> freshness=1.0 always)
    # Git: 7-day half-life (30 days old -> heavily decayed)
    results = engine.search(
        "test", freshness_weight=0.9,
        source_half_lives={'git': 7, 'books': None}
    )
    # book_old with freshness=1.0 should beat git_old with heavy decay
    ids = [r['id'] for r in results]
    assert ids.index('book_old') < ids.index('git_old')


# ── Phase 1: from_data ──────────────────────────────────────

def test_from_data_basic(tmp_path):
    """SearchEngine.from_data should produce identical results to file-loaded."""
    from emb.schema import Entry as E
    entries = [
        E(id='a', text='hello world', source='test', embedding=[1, 0, 0, 0]),
        E(id='b', text='foo bar', source='test', embedding=[0, 0, 0, 1]),
    ]
    embeddings = np.array([e.embedding for e in entries], dtype=np.float32)
    # Normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    engine = SearchEngine.from_data(entries, embeddings, {'embedding_model': 'test'})
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)

    results = engine.search("test")
    assert len(results) == 2
    assert results[0]['id'] == 'a'


def test_from_data_matches_file_loaded(tmp_path):
    """from_data and file-loaded should return identical results."""
    entries_data = [
        {'id': 'x', 'text': 'alpha beta', 'source': 's1', 'embedding': [0.9, 0.1, 0, 0]},
        {'id': 'y', 'text': 'gamma delta', 'source': 's2', 'embedding': [0, 0.1, 0.9, 0]},
    ]
    path = _make_index(entries_data, tmp_path)
    file_engine = SearchEngine(path)

    from emb.schema import Entry as E
    entries = [E.from_dict(e) for e in entries_data]
    for e, d in zip(entries, entries_data):
        arr = np.array(d['embedding'], dtype=np.float32)
        e.embedding = (arr / np.linalg.norm(arr)).tolist()
    embeddings = np.array([e.embedding for e in entries], dtype=np.float32)

    data_engine = SearchEngine.from_data(entries, embeddings, {'embedding_model': 'test-model'})

    qvec = np.array([1, 0, 0, 0], dtype=np.float32)
    file_engine._encode_query = lambda q: qvec
    data_engine._encode_query = lambda q: qvec

    r1 = file_engine.search("test")
    r2 = data_engine.search("test")
    assert [r['id'] for r in r1] == [r['id'] for r in r2]


def test_from_data_with_source_half_lives():
    """Constructor-level source_half_lives should be used in search."""
    from emb.schema import Entry as E
    entries = [
        E(id='a', text='new git', source='git', date=datetime.now().strftime('%Y-%m-%d'),
          embedding=[0.5, 0.5, 0, 0]),
        E(id='b', text='old git', source='git',
          date=(datetime.now() - timedelta(days=60)).strftime('%Y-%m-%d'),
          embedding=[0.5, 0.5, 0, 0]),
    ]
    embeddings = np.array([e.embedding for e in entries], dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    engine = SearchEngine.from_data(
        entries, embeddings, {},
        source_half_lives={'git': 7}  # 7-day half-life
    )
    engine._encode_query = lambda q: np.array([0.5, 0.5, 0, 0], dtype=np.float32) / np.linalg.norm([0.5, 0.5, 0, 0])

    results = engine.search("test", freshness_weight=0.9)
    assert results[0]['id'] == 'a'


# ── Phase 2: Extension points ───────────────────────────────

def test_entry_filter(tmp_path):
    """entry_filter should restrict results."""
    path = _make_index([
        {'id': 'a', 'text': 'hello', 'source': 'x', 'metadata': {'channel': 'authored'}},
        {'id': 'b', 'text': 'world', 'source': 'y', 'metadata': {'channel': 'exhaust'}},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.random.randn(4).astype(np.float32)

    results = engine.search("test", entry_filter=lambda e: e.metadata.get('channel') == 'authored')
    assert len(results) == 1
    assert results[0]['id'] == 'a'


def test_dedup_key(tmp_path):
    """Custom dedup_key should group results."""
    path = _make_index([
        {'id': 'ep1_c0', 'text': 'chunk 0', 'source': 'podcast', 'embedding': [1, 0, 0, 0],
         'metadata': {'video_id': 'ep1'}},
        {'id': 'ep1_c1', 'text': 'chunk 1', 'source': 'podcast', 'embedding': [0.9, 0.1, 0, 0],
         'metadata': {'video_id': 'ep1'}},
        {'id': 'ep2_c0', 'text': 'other', 'source': 'podcast', 'embedding': [0.5, 0.5, 0, 0],
         'metadata': {'video_id': 'ep2'}},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)

    results = engine.search(
        "test",
        dedup_key=lambda r: r['entry'].metadata.get('video_id'),
    )
    video_ids = [r['metadata'].get('video_id') for r in results]
    assert video_ids.count('ep1') == 1


def test_provenance(tmp_path):
    """provenance=True should attach scoring details."""
    path = _make_index([
        {'id': 'a', 'text': 'hello', 'embedding': [1, 0, 0, 0]},
        {'id': 'b', 'text': 'world', 'embedding': [0, 1, 0, 0]},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)

    results = engine.search("test", provenance=True)
    assert 'provenance' in results[0]
    prov = results[0]['provenance']
    assert 'dense_sim' in prov
    assert 'dense_rank' in prov
    assert prov['dense_rank'] == 0  # top result

    # Without provenance
    results2 = engine.search("test", provenance=False)
    assert 'provenance' not in results2[0]


def test_provenance_hybrid(tmp_path):
    """Hybrid provenance should include BM25 fields."""
    path = _make_index([
        {'id': 'a', 'text': 'machine learning', 'embedding': [1, 0, 0, 0]},
        {'id': 'b', 'text': 'cooking pasta', 'embedding': [0, 1, 0, 0]},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)

    results = engine.search("machine learning", hybrid=True, provenance=True)
    prov = results[0]['provenance']
    assert 'rrf_dense' in prov
    assert 'rrf_total' in prov


def test_post_processor(tmp_path):
    """Post-processors should modify result ordering."""
    path = _make_index([
        {'id': 'a', 'text': 'alpha', 'embedding': [1, 0, 0, 0]},
        {'id': 'b', 'text': 'beta', 'embedding': [0, 1, 0, 0]},
    ], tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.array([1, 0, 0, 0], dtype=np.float32)

    # Post-processor that reverses order
    def reverse_proc(query, results, valid):
        results.reverse()
        return results

    results = engine.search("test", post_processors=[reverse_proc])
    assert results[0]['id'] == 'b'  # reversed


def test_fts5_preserves_operators():
    """FTS5 safe query should preserve AND/OR/NOT."""
    assert 'AND' in SearchEngine._fts5_safe_query('python AND machine')
    assert 'OR' in SearchEngine._fts5_safe_query('cat OR dog')
    assert 'NOT' in SearchEngine._fts5_safe_query('good NOT bad')
    # Regular words should be quoted
    result = SearchEngine._fts5_safe_query('hello world')
    assert '"hello"' in result
    assert '"world"' in result


def test_expand_sources():
    """expand_sources should expand group aliases."""
    from emb.search import expand_sources
    groups = {'health': {'research', 'docs'}, 'code': {'git'}}
    assert expand_sources({'health'}, groups) == {'research', 'docs'}
    assert expand_sources({'health', 'git'}, groups) == {'research', 'docs', 'git'}
    assert expand_sources({'unknown'}, groups) == {'unknown'}


def test_neighbor_index_basic():
    """NeighborIndex should find structural neighbors."""
    from emb.search import NeighborIndex
    from emb.schema import Entry as E
    entries = [
        E(id='a', text='x', metadata={'conv': 'c1'}),
        E(id='b', text='y', metadata={'conv': 'c1'}),
        E(id='c', text='z', metadata={'conv': 'c2'}),
    ]
    idx = NeighborIndex(entries, key_extractor=lambda e: [f"conv:{e.metadata.get('conv')}"])
    neighbors = idx.expand([0], entries, {0, 1, 2})
    assert 1 in neighbors  # same conv
    assert 2 not in neighbors  # different conv


def _lane(root, generation_id, texts):
    """An activated generation holding one entry per text."""
    from emb.generation import default_text_recipe, write_generation
    from emb.schema import Entry
    entries = [Entry(id=f'e{i}', text=t, source='notes') for i, t in enumerate(texts)]
    write_generation(
        root, entries, np.eye(len(texts), 4, dtype=np.float32),
        generation_id=generation_id, lane='text', embedding_model='test-model',
        recipes=[default_text_recipe('test-model', 4)],
        source_manifest={'fingerprints': {'notes': generation_id}},
        generator={'app_git_commit': 'a', 'emb_git_commit': 'e', 'generator_version': 't'},
    )


def test_a_generations_keyword_index_is_built_once_and_kept(tmp_path):
    """Each search of a generation rebuilt its FTS index in memory: 4.7 s on 154,484 entries."""
    _lane(tmp_path, 'g1', ['ratio clipping', 'gardening'])
    first = SearchEngine(tmp_path)
    assert [i for i, _ in first._bm25_search('clipping')] == [0]
    kept = tmp_path / 'fts' / 'g1.sqlite'
    built = kept.stat().st_mtime_ns
    assert [p.name for p in kept.parent.iterdir()] == ['g1.sqlite']  # no half-built file left

    again = SearchEngine(tmp_path)
    again.entries = [None, None]  # a rebuild would read them and fail
    assert [i for i, _ in again._bm25_search('clipping')] == [0]
    assert kept.stat().st_mtime_ns == built

    # a file that is not this generation's index is rebuilt, never searched
    kept.write_bytes(b'not a database')
    assert [i for i, _ in SearchEngine(tmp_path)._bm25_search('gardening')] == [1]

    # the next generation gets its own index and the old one goes
    _lane(tmp_path, 'g2', ['gardening', 'ratio clipping', 'a third'])
    assert [i for i, _ in SearchEngine(tmp_path)._bm25_search('clipping')] == [1]
    assert [p.name for p in kept.parent.iterdir()] == ['g2.sqlite']


def test_a_lane_that_cannot_be_written_still_searches(tmp_path):
    _lane(tmp_path, 'g1', ['ratio clipping', 'gardening'])
    kept = tmp_path / 'fts'
    kept.mkdir()
    kept.chmod(0o555)
    try:
        assert [i for i, _ in SearchEngine(tmp_path)._bm25_search('clipping')] == [0]
        assert list(kept.iterdir()) == []
    finally:
        kept.chmod(0o755)


def test_dates_are_parsed_only_when_a_search_reads_them():
    from emb.schema import Entry
    entries = [Entry(id='old', text='x', date='2020-01-01'), Entry(id='new', text='x', date='2026-06-01')]
    engine = SearchEngine.from_data(entries, np.eye(2, 4, dtype=np.float32), {'embedding_model': 'test'})
    engine._encode_query = lambda q: np.array([1, 1, 0, 0], dtype=np.float32)
    assert len(engine.search('x')) == 2
    assert engine._dates is None
    assert [r['id'] for r in engine.search('x', since=datetime(2025, 1, 1))] == ['new']


def _generation_engines(tmp_path, rows=400, dim=8):
    """A generation opened as SearchEngine opens it (entries read on demand) and the same
    data given whole, which takes the per-entry loop."""
    from emb.generation import LazyEntries, default_text_recipe, read_generation, write_generation
    from emb.schema import Entry

    rng = np.random.default_rng(7)
    words = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta']
    entries = [
        Entry(
            id=f'e{i}', text=' '.join(rng.choice(words, size=5)), source='abc'[i % 3],
            title=words[i % 8] if i % 2 else None,
            metadata={'parent_id': f'p{i % 37}'} if i % 3 == 0 else {},
        )
        for i in range(rows)
    ]
    vectors = rng.normal(size=(rows, dim)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    write_generation(
        tmp_path, entries, vectors, generation_id='g1', lane='text',
        embedding_model='test-model', recipes=[default_text_recipe('test-model', dim)],
        generator={'app_git_commit': 'a', 'emb_git_commit': 'e', 'generator_version': 't'},
    )
    on_demand = SearchEngine(tmp_path)
    assert isinstance(on_demand.entries, LazyEntries)
    whole = SearchEngine.from_data(read_generation(tmp_path)[0], vectors)
    queries = {q: rng.normal(size=dim).astype(np.float32)
               for q in ('alpha beta', 'gamma', 'zeta eta theta')}
    for engine in (on_demand, whole):
        engine._encode_query = lambda q: queries[q]
        engine._reranker = type('Fake', (), {
            'predict': staticmethod(lambda pairs: [float(len(p[1]) % 7) for p in pairs])})()
    return on_demand, whole, list(queries)


def test_generation_ranking_on_arrays_matches_the_entry_loop(tmp_path):
    on_demand, whole, queries = _generation_engines(tmp_path)
    assert on_demand._model_name == 'test-model'
    options = [
        {},
        {'hybrid': True},
        {'hybrid': True, 'any_term': True, 'top_k': 40},
        {'hybrid': True, 'any_term': True, 'sources': {'a', 'c'}},
        {'hybrid': True, 'sources': {'b'}, 'provenance': True},
        {'hybrid': True, 'fusion': 'convex', 'convex_alpha': 0.3, 'any_term': True},
        {'hybrid': True, 'fusion': 'convex', 'sources': {'a'}, 'provenance': True},
        {'min_similarity': 0.2, 'top_k': 60},
        {'hybrid': True, 'any_term': True, 'min_similarity': 0.1, 'sources': {'a', 'b'}},
        {'hybrid': True, 'any_term': True, 'dedup_key': lambda r: r['entry'].title},
        {'hybrid': True, 'any_term': True, 'rerank': True, 'top_k': 5, 'provenance': True},
        {'top_k': 0},
        {'sources': {'missing'}, 'hybrid': True},
    ]
    for query in queries:
        for option in options:
            assert on_demand.search(query, **option) == whole.search(query, **option), option
    assert not on_demand.entries.loaded  # no search parsed every entry


def test_generation_search_options_that_walk_entries_still_work(tmp_path):
    on_demand, whole, queries = _generation_engines(tmp_path)
    spread = lambda query, results, valid: list(reversed(results))
    options = [
        {'entry_filter': lambda entry: entry.source == 'a', 'hybrid': True, 'any_term': True},
        {'freshness_weight': 0.5},
        {'sort_by': 'date', 'top_k': 5},
        {'post_processors': [spread], 'top_k': 400},
    ]
    for option in options:
        assert on_demand.search(queries[0], **option) == whole.search(queries[0], **option)
    assert on_demand.entries.loaded


def test_dense_scores_reused_across_buckets_for_same_query(tmp_path):
    """Multi-bucket searches for the same query encode once and reuse dense scores."""
    on_demand, _, queries = _generation_engines(tmp_path, rows=60)
    calls = []
    qvec = np.array([1.0] + [0.0] * 7, dtype=np.float32)

    def encode(q):
        calls.append(q)
        return qvec

    on_demand._encode_query = encode
    r_a = on_demand.search(queries[0], sources={'a'}, hybrid=True, any_term=True)
    r_b = on_demand.search(queries[0], sources={'b'}, hybrid=True, any_term=True)
    r_c = on_demand.search(queries[0], sources={'c'}, hybrid=True, any_term=True)
    assert calls == [queries[0]]
    assert all(r['source'] == 'a' for r in r_a)
    assert all(r['source'] == 'b' for r in r_b)
    assert all(r['source'] == 'c' for r in r_c)

    r_pos = on_demand.search(queries[0], sources={'a'}, hybrid=False)
    assert calls == [queries[0]]

    # Reassigning _encode_query invalidates the cache immediately.
    on_demand._encode_query = lambda q: -qvec
    r_neg = on_demand.search(queries[0], sources={'a'}, hybrid=False)
    assert [r['id'] for r in r_neg] != [r['id'] for r in r_pos]


def test_bm25_source_pushdown_survives_porter_stem_collision(tmp_path):
    """Under Porter stemming, source='bookmark' and source='bookmarks' share a stem.
    Pushing source into FTS5 MUST NOT starve exact source='bookmark' hits when 300
    higher-ranked 'bookmarks' rows also match the stem."""
    data = [{'id': f'plural{i}', 'text': 'policy gradient clipping trust region', 'source': 'bookmarks'}
            for i in range(300)]
    data.append({'id': 'exact_target', 'text': 'policy gradient clipping', 'source': 'bookmark'})
    path = _make_index(data, tmp_path)
    engine = SearchEngine(path)
    engine._encode_query = lambda q: np.ones(4, dtype=np.float32) / 2.0
    results = engine.search('policy gradient', hybrid=True, any_term=True, sources={'bookmark'}, top_k=5, provenance=True)
    assert [r['id'] for r in results] == ['exact_target']
    assert results[0]['provenance']['bm25_rank'] == 0
