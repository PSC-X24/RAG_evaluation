"""
query -- E2graphRAG Retrieval Component

Given a user query, extracts entities from it and retrieves the most relevant
text chunks by combining graph-based search (entity co-occurrence graph) with
vector-based search (FAISS over the summary tree).  The result is a list of
Chunk objects ready to be injected into an LLM prompt.

Retriever class -- initialised once per document with:
    cache_tree:       dict   -- the summary tree (from build_summary_tree)
    G:                nx.Graph -- the entity co-occurrence graph (from extract_graph)
    index:            dict[str, list[str]] -- entity -> leaf ids  (from extract_graph)
    appearance_count: dict   -- term frequencies (from extract_graph)
    nlp:              Extractor -- same extractor used at indexing time
    tokenizer:        AutoTokenizer

Methods (input -> output):

    -- Initialisation helpers --

    get_inverse_index() -> dict[str, list[str]]
        Inverts self.index.  Input: nothing (uses self.index).
        Output: chunk_id -> list of entities present in that chunk.

    _collapse_tree(cache_tree) -> (list[str], list[str])
        Flattens every node of the tree (leaves + summaries) into two
        parallel lists: one of texts, one of node ids.
        Used to build the FAISS index over the whole tree.

    _build_faiss_index() -> faiss.IndexFlatIP
        Encodes every text in the collapsed tree with the embedding client,
        adds them to a FAISS inner-product index.  Returns the index.

    -- Core retrieval strategies --

    graph_filter(entities: list[str], k: int) -> list[tuple[str, str]]
        For every pair of query entities, checks if a path of length <= k
        exists in the graph G.
        Input:  list of entity strings + max hop count.
        Output: list of (entityA, entityB) pairs that are connected.

    index_mapping(entities: list) -> dict[str, list[str]]
        Looks up entities (strings or tuples of strings) in self.index
        to find which leaf chunks mention them.
        Input:  list of str or tuple[str, ...].
        Output: dict mapping entity_key -> list of chunk ids.
                For tuples, the chunk ids are the intersection across
                all members of the tuple.

    local_retrieval(entities, shortest_path_k=4) -> dict[str, list[str]]
        The graph-based strategy.  Calls graph_filter to keep only entity
        pairs within k hops, then index_mapping to get their chunks, then
        merge_keys to deduplicate.
        Input:  list of entity strings + max path length.
        Output: dict[entity_key -> list of chunk ids].

    dense_retrieval(query: str, k: int) -> dict[str, list[str]]
        The vector-based strategy.  Encodes the query, searches FAISS for
        the top-k most similar nodes in the collapsed tree.
        Input:  raw query string + number of results.
        Output: {"" -> list of chunk/summary ids}.

    -- Post-processing --

    merge_keys(neighbor_nodes: dict[str, list[str]]) -> dict[str, list[str]]
        If the same chunk appears under different entity keys, fuses those
        keys into one combined key (sorted, joined by "_").
        Input / Output: same format, but deduplicated.

    detect_contiguous_chunks(chunk_ids: list[str]) -> list[list[str]]
        Groups leaf ids into runs of consecutive ids.
        Input:  ["leaf_3", "leaf_5", "leaf_6", "leaf_7"].
        Output: [["leaf_3"], ["leaf_5", "leaf_6", "leaf_7"]].

    get_contiguous_chunks(leaf_nodes: list[str]) -> str
        Fetches the text of each leaf and merges them with sequential_merge
        (respecting overlap).  Returns one continuous string.

    format_res(res: dict[str, list[str]]) -> list[Chunk]
        Converts the internal dict representation into a list of Chunk
        objects (content + metadata), emitting one Chunk per retrieved id.

    -- Filtering / ranking --

    entityaware_filter(candidate_chunks, entities, top_k) -> dict[str, list[str]]
        Scores each candidate chunk by: (1) number of distinct entities it
        covers, (2) how many contiguous neighbor chunks share those entities,
        (3) total appearance count of those entities.  Keeps the top_k.

    occurrence_ranking(candidate_chunk_ids, entities, top_k) -> dict[str, list[str]]
        Simpler fallback ranker.  For each candidate, sums the appearance
        counts of the query entities inside it (recursing into children for
        summary nodes).  Keeps the top_k with nonzero counts.

    -- Main entry point --

    query(query: str, **kwargs) -> dict
        Full retrieval pipeline.
        Input:  raw query string.
        Output: dict with at least {"chunks": list[Chunk]}.
                In debug mode also contains entities, chunk_ids,
                retrieval_type, chunk_counts_history, etc.

        Internal flow:
        1. Extract entities from the query using nlp.naive_extract_graph.
        2. If no entities found -> pure dense_retrieval ("Global Search").
        3. Otherwise, try local_retrieval (graph shortest paths).
           a. If local_retrieval returns 0 chunks -> fallback to
              dense_retrieval + occurrence_ranking ("Occurrence Rerank").
           b. If too many chunks -> shrink shortest_path_k in a loop.
              - If shrinking reaches 0 chunks -> entityaware_filter on the
                last non-empty result ("EntityAware Filter").
              - Otherwise return the local result ("Local").
        4. Chunks are formatted into Chunk objects via format_res.
"""

import os
from collections import defaultdict
from copy import deepcopy
from itertools import combinations
from time import time

import faiss
import networkx as nx
import numpy as np
from transformers import AutoTokenizer

from src.components.embedding.embedding_client import get_embedder
from src.core.architecture.chunking import Chunk
from src.pipelines.e2graph_rag.build_summary_tree import sequential_merge
from src.pipelines.e2graph_rag.extract_graph import Extractor


class Retriever:
    """Retriever to be included in the E2graph IndexerRetriever."""

    def __init__(
        self,
        cache_tree: dict[str, dict],
        G: nx.Graph,
        index,
        appearance_count: dict[str, int],
        nlp: Extractor,
        tokenizer: AutoTokenizer,
        retrieval_start: str,
        use_bm25_support_path_retrieval: bool,
        use_hyde: bool,
        use_reworked_occurrence_scoring: bool,
        cache_folder: str | None = None,
        use_cache: bool = False,
        **kwargs,
    ) -> None:
        """Initialize the Retriever with the given parameters.

        Args:
            cache_tree: Summary tree of the document.
            G: Graph of the document.
            index: Noun to chunks index.
            appearance_count: Appearance count of the entities in the chunks.
            nlp: Extractor class.
            use_hyde: Whether to use HyDE for retrieval.
            **kwargs: Additional keyword arguments for configuration.

        """
        self.cache_tree = cache_tree
        self.collapse_tree, self.collapse_tree_ids = self._collapse_tree(self.cache_tree)
        self.G = G
        self.index = index
        self.appearance_count = appearance_count
        # get the inverse index, i.e., chunk_id to noun index.
        self.inverse_index = self.get_inverse_index()
        self.nlp = nlp
        self.use_hyde = use_hyde
        retrieval_start = retrieval_start.lower()
        assert retrieval_start in {
            "path",
            "local",
            "occurrence",
            "dense",
        }, f"Invalid retrieval_start: {retrieval_start}"
        self.retrieval_start = retrieval_start
        self.use_bm25_support = use_bm25_support_path_retrieval
        self.use_reworked_occurrence_scoring = use_reworked_occurrence_scoring
        self.reworked_occurrence_summary_epsilon = 0.8
        assert self.reworked_occurrence_summary_epsilon >= 0 and self.reworked_occurrence_summary_epsilon <= 1, (
            "reworked_occurrence_summary_epsilon must be in [0, 1]"
        )
        self._leaf_ids = {
            key for key in self.appearance_count.keys() if isinstance(key, str) and key.startswith("leaf_")
        }
        self._leaf_doc_count = max(1, len(self._leaf_ids))
        self.cache_folder = cache_folder
        self.use_cache = use_cache
        # set up the parameters.
        self.device = kwargs.get("device", "cuda:0")
        self.merge_num = kwargs.get("merge_num", 5)
        self.min_count = kwargs.get("min_count", 2)
        self.overlap = kwargs.get("overlap", 100)
        self.tokenizer = tokenizer
        self.embedder = get_embedder()
        timer = time()
        self._bm25_stats = self._compute_bm25_stats() if self.use_bm25_support else {"scale": 1.0}
        print(f"BM25 stats computed in {time() - timer:.2f} seconds.")
        timer = time()
        self.faiss_index = self._build_faiss_index()
        print(f"FAISS index built in {time() - timer:.2f} seconds.")

    def __del__(self):
        """Ensure proper cleanup of resources avoid the memory leak."""
        try:
            if hasattr(self, "embedder"):
                del self.embedder
            if hasattr(self, "faiss_index"):
                del self.faiss_index
        except Exception as e:
            print(f"Error during Retriever cleanup: {e}")

    def update(self, cache_tree, G, index, appearance_count):
        """Update the retriever, from a document to another document."""
        self.cache_tree = cache_tree
        self.collapse_tree, self.collapse_tree_ids = self._collapse_tree(self.cache_tree)
        self.G = G
        self.index = index
        self.appearance_count = appearance_count
        self._leaf_ids = {
            key for key in self.appearance_count.keys() if isinstance(key, str) and key.startswith("leaf_")
        }
        self._leaf_doc_count = max(1, len(self._leaf_ids))
        self.inverse_index = self.get_inverse_index()
        self.docs = self.collapse_tree
        self.faiss_index = self._build_faiss_index()

    def get_inverse_index(self):
        # get the inverse index, i.e., chunk_id to noun index.
        inverse_index = {}
        for key, value in self.index.items():
            for chunk_id in value:
                inverse_index.setdefault(chunk_id, []).append(key)
        return inverse_index

    def _collapse_tree(self, cache_tree: dict[str, dict]):
        # collapse the tree. for dense retrieval
        # return the collapsed tree.
        collapsed_tree = []
        collapsed_tree_ids = []
        for key, value in self.cache_tree.items():
            collapsed_tree.append(value["text"])
            collapsed_tree_ids.append(key)
        return collapsed_tree, collapsed_tree_ids

    def _detect_neighbor_nodes(self, keys: set[str], chunk_id: str) -> list[str]:
        # detect the neighbor nodes of the chunk_id.
        # return the neighbor nodes.
        int_chunk_id = int(chunk_id.split("_")[-1])
        front = True
        back = True
        neighbor_nodes = [chunk_id]
        front_int_chunk_id = int_chunk_id
        back_int_chunk_id = int_chunk_id
        while front or back:
            if front:
                front_int_chunk_id = front_int_chunk_id - 1
                if front_int_chunk_id < 0 or set(self.inverse_index.get(front_int_chunk_id, [])) & keys != keys:
                    front = False
                str_chunk_id = f"leaf_{front_int_chunk_id}"
                append = True
                for key in keys:
                    if str_chunk_id not in self.index.get(key, []):
                        append = False
                        front = False
                        break
                if append:
                    neighbor_nodes.append(str_chunk_id)
            if back:
                back_int_chunk_id += 1
                if set(self.inverse_index.get(back_int_chunk_id, [])) & keys != keys:
                    back = False
                str_chunk_id = f"leaf_{back_int_chunk_id}"
                append = True
                for key in keys:
                    if str_chunk_id not in self.index.get(key, []):
                        append = False
                        back = False
                        break
                if append:
                    neighbor_nodes.append(str_chunk_id)
        return neighbor_nodes

    def _build_faiss_index(self):
        # build the faiss index.
        # only used when the dense retrieval is implemented.
        # return the faiss index.
        cache_path = None
        if self.cache_folder:
            cache_path = os.path.join(self.cache_folder, "faiss.index")
            if self.use_cache and os.path.exists(cache_path):
                print("Loading FAISS index from cache...")
                try:
                    return faiss.read_index(cache_path)
                except Exception as e:
                    print(f"Failed to load FAISS index cache: {e}; rebuilding.")
        print("Building FAISS index over the collapsed tree...")
        docs = self.collapse_tree
        doc_embeds = self.embedder.encode(docs, batch_size=64, input_type="search_document", to_cache=True)
        # print("doc_embeds examples", doc_embeds[0:5][0:5])
        # print("doc_embeds shape", doc_embeds.shape)
        vector_database = faiss.IndexFlatIP(doc_embeds.shape[1])
        vector_database.add(doc_embeds)  # type: ignore
        if cache_path:
            assert self.cache_folder
            print("Saving FAISS index to cache...")
            os.makedirs(self.cache_folder, exist_ok=True)
            try:
                faiss.write_index(vector_database, cache_path)
            except Exception as e:
                print(f"Failed to write FAISS index cache: {e}")
        return vector_database

    def index_mapping(self, entities: list):
        # get the chunks from the cache tree.
        # for two types:
        # 1. entity is a list of strings, i.e., the entities are not related,
        chunk_ids = {}

        for entity in entities:
            if isinstance(entity, str):
                if entity in self.index.keys():
                    chunk_ids[entity] = self.index[entity]
            elif isinstance(entity, tuple):
                chunk_ids_set = set()
                entity_key = "_".join(entity)
                for e in entity:
                    if e in self.index.keys():
                        if chunk_ids_set == set():
                            chunk_ids_set = set(self.index[e])
                        else:
                            chunk_ids_set = chunk_ids_set & set(self.index[e])
                chunk_ids[entity_key] = sorted(list(chunk_ids_set))

        return chunk_ids

    def graph_filter(self, entities: list[str], k) -> list[tuple[str, str]]:
        # get the shortest path between the entities.
        shortest_path_pairs = []
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                head, tail = entities[i], entities[j]
                if head in self.G.nodes() and tail in self.G.nodes():
                    try:
                        shortest_path = nx.shortest_path(self.G, head, tail)
                    except nx.NetworkXNoPath:
                        continue
                    if len(shortest_path) <= k:
                        shortest_path_pairs.append((head, tail))

        return shortest_path_pairs

    def _leaf_id_sort_key(self, chunk_id: str) -> int:
        try:
            return int(chunk_id.split("_")[1])
        except (IndexError, ValueError):
            return 10**9

    def _edge_weight(self, head: str, tail: str) -> float:
        return float(self.G[head][tail].get("weight", 1.0))

    def _compute_bm25_stats(self) -> dict[str, float]:
        doc_lengths = []
        tf_values = []
        leaf_ids = [key for key in self.appearance_count.keys() if isinstance(key, str) and key.startswith("leaf_")]

        for leaf_id in leaf_ids:
            counts = self.appearance_count.get(leaf_id, {})
            if not isinstance(counts, dict) or not counts:
                print(
                    f"Warning: appearance_count for {leaf_id} is not a valid dict with counts in _compute_bm25_stats. Skipping."
                )
                continue
            length = sum(counts.values())
            doc_lengths.append(length)
            tf_values.extend(counts.values())

        if not doc_lengths or not tf_values:
            return {"avg_dl": 1.0, "avg_tf": 1.0, "avg_idf": 1.0, "scale": 1.0}

        avg_dl = float(sum(doc_lengths)) / float(len(doc_lengths))
        avg_tf = float(sum(tf_values)) / float(len(tf_values))

        idf_values = []
        total_docs = max(1, len(leaf_ids))
        for term, doc_ids in self.index.items():
            n = len({doc_id for doc_id in doc_ids if doc_id in self._leaf_ids})
            if n == 0:
                continue
            idf_values.append(np.log1p((total_docs - n + 0.5) / (n + 0.5)))
        avg_idf = float(sum(idf_values)) / float(len(idf_values)) if idf_values else 1.0

        k1 = 1.2
        b = 0.75
        avg_k = k1 * ((1 - b) + b * (avg_dl / avg_dl))
        avg_bm25 = avg_idf * ((k1 + 1) * avg_tf) / (avg_k + avg_tf)
        scale = (avg_tf / avg_bm25) if avg_bm25 else 1.0

        return {"avg_dl": avg_dl, "avg_tf": avg_tf, "avg_idf": avg_idf, "scale": scale}

    def _bm25_term_score(self, term: str, chunk_id: str) -> float:
        counts = self.appearance_count.get(chunk_id, {})
        tf = counts.get(term, 0)
        if tf == 0:
            return 0.0

        total_docs = self._leaf_doc_count
        n = len({doc_id for doc_id in self.index.get(term, []) if doc_id in self._leaf_ids})
        if n == 0:
            return 0.0

        k1 = 1.2
        b = 0.75
        dl = sum(counts.values())
        avdl = self._bm25_stats["avg_dl"]
        k = k1 * ((1 - b) + b * (dl / avdl))
        idf = np.log1p((total_docs - n + 0.5) / (n + 0.5))
        return idf * ((k1 + 1) * tf) / (k + tf)

    def _select_edge_chunk(self, head: str, tail: str):
        head_chunks = set(self.index.get(head, []))
        tail_chunks = set(self.index.get(tail, []))
        edge_chunks = head_chunks & tail_chunks
        if not edge_chunks:
            return None

        best_chunk = None
        best_score = float("-inf")
        for chunk_id in edge_chunks:
            if self.use_bm25_support:
                score = self._bm25_term_score(head, chunk_id) + self._bm25_term_score(tail, chunk_id)
            else:
                counts = self.appearance_count.get(chunk_id, {})
                score = counts.get(head, 0) + counts.get(tail, 0)
            if score > best_score:
                best_score = score
                best_chunk = chunk_id
            elif score == best_score and best_chunk is not None:
                if self._leaf_id_sort_key(chunk_id) < self._leaf_id_sort_key(best_chunk):
                    best_chunk = chunk_id
        if best_chunk is None:
            return None
        return best_chunk, best_score

    def _build_path_candidate(self, path_nodes: list[str], pair: tuple[str, str], alpha: float, beta: float):
        path_chunks = set()
        path_chunks_order = []
        edge_weight_score = 0.0
        chunk_support = 0.0

        for head, tail in zip(path_nodes, path_nodes[1:]):
            edge_weight_score += self._edge_weight(head, tail)
            selected = self._select_edge_chunk(head, tail)
            if selected is None:
                return None
            chunk_id, edge_score = selected
            if self.use_bm25_support:
                chunk_support += edge_score * self._bm25_stats["scale"]
            else:
                chunk_support += edge_score
            if chunk_id not in path_chunks:
                path_chunks.add(chunk_id)
                path_chunks_order.append(chunk_id)

        edge_count = max(1, len(path_nodes) - 1)
        length_penalty = 1.0 / (edge_count**alpha)
        base_score = edge_weight_score * length_penalty + beta * chunk_support
        return {
            "pair": pair,
            "path": path_nodes,
            "path_chunks": path_chunks,
            "path_chunks_order": path_chunks_order,
            "base_score": base_score,
        }

    def _enumerate_paths_for_pair(self, head: str, tail: str, max_len: int, paths_per_pair: int) -> list[list[str]]:
        try:
            paths = []
            for path in nx.shortest_simple_paths(self.G, head, tail):
                if len(path) - 1 > max_len:
                    break
                paths.append(path)
                if len(paths) >= paths_per_pair:
                    break
            return paths
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def path_retrieval(
        self,
        entities: list[str],
        top_k: int,
        max_path_len: int,
        paths_per_pair: int,
        alpha: float,
        beta: float,
        gamma: float,
        use_bm25_support: bool | None = None,
        debug: bool = True,
    ) -> dict[str, list[str]]:
        """Path-based local retrieval using edge-evidence chunks.

                Hyperparameters:
                - ``max_path_len``: Maximum edge length for candidate paths (L). Paths longer than
                    this are discarded.
                - ``paths_per_pair``: Maximum number of shortest paths enumerated per entity pair (P).
                - ``alpha``: Length penalty exponent. Score uses $1 / (edge_count^{\alpha})$.
                - ``beta``: Weight for chunk-support in the base score.
                - ``gamma``: Pair diversity bonus added when the pair is not yet selected.
                - ``chunk_support``: Sum of per-edge scores. With BM25 enabled, uses per-edge
                    BM25 for the two edge entities (scaled by a corpus-wide factor). Otherwise,
                    uses raw appearance counts for the two edge entities.

        Steps:
        1) Enumerate up to ``paths_per_pair`` shortest simple paths per entity pair
            with edge length <= ``max_path_len``.
        2) For each path, select one chunk per edge from index intersections;
            discard paths with any edge lacking evidence.
        3) Score each path by edge weights and chunk support with a length penalty.
        4) Select paths greedily by cost-adjusted score until the chunk budget is filled.
        5) Return chunk ids grouped by entity-pair key (then merged by ``merge_keys``).

        If ``debug`` is True, logs each step with truncation guards for large outputs.
        """
        debug = False  # On est en prod
        max_pairs_log = 8
        # max_paths_log = 6
        max_candidates_log = 8
        max_iters_log = 6

        if use_bm25_support is not None:
            self.use_bm25_support = use_bm25_support
            if self.use_bm25_support and "avg_dl" not in self._bm25_stats:
                self._bm25_stats = self._compute_bm25_stats()

        if debug:
            print("[PathRetrieval][Step2] Enumerating candidate paths")
            print(
                f"[PathRetrieval][Step2] entities={entities} max_path_len={max_path_len} paths_per_pair={paths_per_pair}"
            )
        candidates = []
        enumerated = 0
        for head, tail in combinations(entities, 2):
            if head not in self.G.nodes() or tail not in self.G.nodes():
                continue
            paths = self._enumerate_paths_for_pair(head, tail, max_path_len, paths_per_pair)
            if debug and enumerated < max_pairs_log:
                print(f"[PathRetrieval][Step2] pair=({head}, {tail}) paths={paths}")
                enumerated += 1
            for path in paths:
                candidate = self._build_path_candidate(path, (head, tail), alpha, beta)
                if candidate is not None:
                    candidates.append(candidate)

        if debug and enumerated >= max_pairs_log:
            print("[PathRetrieval][Step2] pair listing truncated")

        if not candidates:
            if debug:
                print("[PathRetrieval][Step2] No candidate paths with chunk evidence")
            return {}

        if debug:
            print(f"[PathRetrieval][Step3] candidates={len(candidates)}")
            for i, candidate in enumerate(candidates[:max_candidates_log]):
                print(
                    "[PathRetrieval][Step3] "
                    f"{i}: pair={candidate['pair']} path={candidate['path']} "
                    f"chunks={list(candidate['path_chunks_order'])} base_score={candidate['base_score']:.4f}"
                )
            if len(candidates) > max_candidates_log:
                print("[PathRetrieval][Step3] candidate listing truncated")

        selected_chunks = set()
        selected_pairs = set()
        selected_candidates = []
        remaining_budget = top_k
        iteration = 0

        while remaining_budget > 0:
            best_candidate = None
            best_score = None
            for candidate in candidates:
                new_chunks = candidate["path_chunks"] - selected_chunks
                if not new_chunks:
                    continue
                cost = len(new_chunks)
                pair_bonus = gamma if candidate["pair"] not in selected_pairs else 0.0
                score = (candidate["base_score"] + pair_bonus) / max(1, cost)
                if best_candidate is None or score > best_score:
                    best_candidate = candidate
                    best_score = score

            if best_candidate is None:
                break

            new_chunks = best_candidate["path_chunks"] - selected_chunks
            selected_chunks.update(new_chunks)
            selected_pairs.add(best_candidate["pair"])
            selected_candidates.append(best_candidate)
            remaining_budget -= len(new_chunks)

            if debug and iteration < max_iters_log:
                print(
                    "[PathRetrieval][Step4] "
                    f"iter={iteration} chose pair={best_candidate['pair']} path={best_candidate['path']} "
                    f"new_chunks={list(new_chunks)} remaining_budget={remaining_budget}"
                )
            iteration += 1

        if debug and iteration >= max_iters_log:
            print("[PathRetrieval][Step4] iteration logging truncated")

        if not selected_chunks:
            if debug:
                print("[PathRetrieval][Step4] No selected chunks after budgeted selection")
            return {}

        result: dict[str, list[str]] = {}
        seen_by_key = defaultdict(set)
        for candidate in selected_candidates:
            key = "_".join(sorted(candidate["pair"]))
            for chunk_id in candidate["path_chunks_order"]:
                if chunk_id not in seen_by_key[key]:
                    result.setdefault(key, []).append(chunk_id)
                    seen_by_key[key].add(chunk_id)

        if debug:
            print(f"[PathRetrieval][Step5] selected_pairs={list(selected_pairs)}")
            print(f"[PathRetrieval][Step5] result (pre-merge)={result}")

        return self.merge_keys(result)

    def merge_keys(self, neighbor_nodes: dict[str, list[str]]) -> dict[str, list[str]]:
        # merge the nodes with different keys.
        # return with the same format.
        chunks_to_keys = defaultdict(set)
        for key, chunk_lists in neighbor_nodes.items():
            for chunk in chunk_lists:
                chunks_to_keys[chunk].add(key)

        merged_result = {}
        for chunk, keys in chunks_to_keys.items():
            # get the new key.
            if len(keys) > 1:
                all_entities = set()
                for key in keys:
                    all_entities.update(key.split("_"))
                new_key = "_".join(sorted(all_entities))
            else:
                new_key = keys.pop()
            # add the chunk to the new key.
            if new_key in merged_result:
                merged_result.setdefault(new_key, []).append(chunk)
            else:
                merged_result[new_key] = [chunk]
        return merged_result

    def get_contiguous_chunks(self, leaf_nodes: list[str]) -> str:
        leaf_texts = []
        for leaf_node in leaf_nodes:
            leaf_text = self.cache_tree[leaf_node]["text"]
            leaf_texts.append(leaf_text)
        return sequential_merge(leaf_texts, self.tokenizer, self.overlap)

    def detect_contiguous_chunks(self, chunk_ids: list[str]) -> list[list[str]]:
        # Detect the contiguous chunks from the chunk_ids,
        # if there are contiguous chunks, return the list of the contiguous chunks.
        # otherwise, the only id will be a list.
        res = []
        current_chunk = []
        chunk_ids = sorted(chunk_ids, key=lambda x: int(x.split("_")[1]))
        for chunk_id in chunk_ids:
            # Extract the numeric part of the chunk_id
            id_num = int(chunk_id.split("_")[1])
            if not current_chunk:
                current_chunk.append(chunk_id)
            else:
                # Check if the current id is contiguous with the last one
                last_id_num = int(current_chunk[-1].split("_")[1])
                if id_num == last_id_num + 1:
                    current_chunk.append(chunk_id)
                else:
                    res.append(current_chunk)
                    current_chunk = [chunk_id]

        if current_chunk:
            res.append(current_chunk)

        return res

    def format_res(self, res: dict[str, list[str]], query_method_used: str) -> list[Chunk]:
        res_str = []
        for key, chunks in res.items():
            for chunk_id in chunks:
                str_of_list = self.cache_tree[chunk_id]["text"]
                res_str.append(
                    Chunk(
                        content=str_of_list,
                        metadata={"entity_key": key, "leaf_ids": [chunk_id], "query_method_used": query_method_used},
                    )
                )
        return res_str

    def local_retrieval(
        self,
        entities: list[str],
        shortest_path_k: int = 4,
        debug: bool = True,
    ) -> dict[str, list[str]]:
        debug = False  # On est en prod
        if debug:
            print("[LocalRetrieval][Step2] graph_filter")
            print(f"[LocalRetrieval][Step2] entities={entities} shortest_path_k={shortest_path_k}")
        debug = False  # On est en prod
        # initialize by shortest path
        shortest_path = self.graph_filter(entities, shortest_path_k)
        # it returns the list of pairs existing shortest path shorter than k.
        if debug:
            print(f"[LocalRetrieval][Step2] shortest_path_pairs={shortest_path}")

        # initialize the chunks.
        init_chunk_ids = self.index_mapping(shortest_path)
        if debug:
            print(f"[LocalRetrieval][Step3] index_mapping={init_chunk_ids}")

        neighbor_nodes = self.merge_keys(init_chunk_ids)
        if debug:
            print(f"[LocalRetrieval][Step4] merged_chunks={neighbor_nodes}")
        return neighbor_nodes

    def faiss_query(self, query, top_k):
        # Worry not; this is ran max 1x per query
        if self.use_hyde:
            from src.components.augmentation.hyde import HyDE

            query_rewriter = HyDE()
            queries = query_rewriter.augment(query)
            raise NotImplementedError(
                "HyDE augmentation is wrong for now; with Cohere input_types, using HyDE might need to set as search_document and not search_query, which is counterintuitive."
            )
            queries_embed = self.embedder.encode(queries, batch_size=32, input_type="search_document")
            query_embed = np.mean(queries_embed, axis=0).reshape(1, -1)
        else:
            query_embed = self.embedder.encode(query, input_type="search_query").reshape(1, -1)
        return self.faiss_index.search(query_embed, k=top_k)

    def dense_retrieval(self, query, k):
        # using dense retrieval to get the chunks.
        _, candidate_chunks_indexs = self.faiss_query(query, k)  # type: ignore
        # the normal faiss index return the (1, k) shape. squeeze it to (k,).
        candidate_chunks_indexs = candidate_chunks_indexs[0]
        candidate_chunk_ids = [self.collapse_tree_ids[i] for i in candidate_chunks_indexs]
        res = {"": candidate_chunk_ids}
        return res

    def _count_chunks(self, res: dict[str, list[str]]) -> int:
        # count the chunks. now that we separate leaves; not really relevant, but oh
        unique_chunk_ids = set()
        for chunk_ids in res.values():
            unique_chunk_ids.update(chunk_ids)
        return len(unique_chunk_ids)

    def _single_key_for_chunk(self, chunk_id: str, entities: list[str]) -> str:
        # Assign exactly one deterministic key per chunk.
        if not chunk_id.startswith("leaf_"):
            return "__summary__"

        chunk_counts = self.appearance_count.get(chunk_id, {})
        if not isinstance(chunk_counts, dict):
            chunk_counts = {}

        candidates = []
        for entity in entities:
            if chunk_id in self.index.get(entity, []):
                candidates.append((int(chunk_counts.get(entity, 0)), entity))

        if not candidates:
            return ""

        # Highest occurrence first, then lexical tie-break for determinism.
        candidates.sort(key=lambda x: (-x[0], x[1]))
        return candidates[0][1]

    def entityaware_filter(
        self, candidate_chunks: dict[str, list[str]], entities: list[str], top_k: int
    ) -> dict[str, list[str]]:
        # filter rules:
        # 1. the chunk includes more different entities, the priority is higher.
        # 2. if the chunk has longer neighbor nodes, the priority is higher.
        # 3. if the chunk includes the same number of entities, the higher the number of appearance of the entities is, the higher the priority is.
        # Initialize result dictionary
        chunks_info = []
        for key, value in candidate_chunks.items():
            for chunk_id in value:
                key_count = len(key.split("_"))
                set_key = set(key.split("_"))
                neighbor_nodes_count = len(self._detect_neighbor_nodes(keys=set_key, chunk_id=chunk_id))
                entity_count = 0
                for key_entity in key.split("_"):
                    entity_count += self.appearance_count[chunk_id].get(key_entity, 0)  # type: ignore
                chunk_id_info = {
                    "chunk_id": chunk_id,
                    "key_count": key_count,
                    "neighbor_nodes_count": neighbor_nodes_count,
                    "entity_count": entity_count,
                }
                chunks_info.append(chunk_id_info)
        # sort the chunks_info by the key_count, neighbor_nodes_count, and entity_count.
        sorted_chunks_info = sorted(
            chunks_info,
            key=lambda x: (
                x["key_count"],
                x["neighbor_nodes_count"],
                x["entity_count"],
            ),
            reverse=True,
        )
        # get the top k chunks.
        top_k_chunks = sorted_chunks_info[:top_k]
        # get the chunk_ids from the top_k_chunks.
        top_k_chunk_ids = [chunk["chunk_id"] for chunk in top_k_chunks]
        # return the result.
        filtered_res = {}
        for id in top_k_chunk_ids:
            key = self._single_key_for_chunk(id, entities)
            filtered_res.setdefault(key, []).append(id)
        return filtered_res

    def _check_children(self, chunk_id: str, entities: list[str], visited=None) -> int:
        if visited is None:
            visited = set()

        if chunk_id in visited:
            return 0

        visited.add(chunk_id)

        entity_count = 0

        children = self.cache_tree.get(chunk_id, {}).get("children", [])

        for child in children:
            if not child.startswith("leaf_"):
                entity_count += self._check_children(child, entities, visited)
            else:
                chunk_appearance_stat = self.appearance_count.get(child, {})
                for entity in entities:
                    entity_count += chunk_appearance_stat.get(entity, 0)  # type: ignore

        return entity_count

    def _leaf_occurrence_score(self, chunk_id: str, entities: list[str]) -> float:
        chunk_appearance_stat = self.appearance_count.get(chunk_id, {})
        if not chunk_appearance_stat:
            return 0.0

        raw_match = 0
        for entity in entities:
            raw_match += chunk_appearance_stat.get(entity, 0)  # type: ignore

        if raw_match == 0:
            return 0.0

        total_mentions = sum(chunk_appearance_stat.values())

        return raw_match / max(1, total_mentions)

    def _summary_occurrence_score(self, chunk_id: str, entities: list[str], cache: dict[str, float]) -> float:
        if chunk_id in cache:
            return cache[chunk_id]

        children = self.cache_tree.get(chunk_id, {}).get("children", [])
        if not children:
            cache[chunk_id] = 0.0
            return 0.0

        child_scores = []
        for child in children:
            if child.startswith("leaf_"):
                child_scores.append(self._leaf_occurrence_score(child, entities))
            else:
                child_scores.append(self._summary_occurrence_score(child, entities, cache))

        if not child_scores:
            cache[chunk_id] = 0.0
            return 0.0

        avg_score = float(sum(child_scores)) / float(len(child_scores))
        if len(child_scores) == 1:
            cache[chunk_id] = avg_score
            return avg_score

        sum_score = sum(child_scores)
        # The epsilon parameter controls the balance between average and sum. With epsilon=0, it's purely average; with epsilon=1, it's purely sum (how E²G did; but we still add normalization by total entity count). We can tune this parameter to find the best balance for retrieval performance.
        epsilon = self.reworked_occurrence_summary_epsilon
        score = (1.0 - epsilon) * avg_score + epsilon * sum_score
        cache[chunk_id] = score
        return score

    def occurrence_ranking(
        self, candidate_chunk_ids: list[str], entities: list[str], top_k: int
    ) -> dict[str, list[str]]:
        # Occurrence-based ranking: score candidates by total query-entity counts.
        if top_k <= 0:
            return {}

        if not candidate_chunk_ids:
            return {}

        # Keep candidate ordering stable while removing accidental duplicates.
        candidate_chunk_ids = list(dict.fromkeys(candidate_chunk_ids))
        # We cannot return more chunks than available candidates.
        top_k = min(top_k, len(candidate_chunk_ids))

        # no duplicates
        assert len(candidate_chunk_ids) == len(set(candidate_chunk_ids)), (
            "There should be no duplicate chunk ids in candidate_chunk_ids."
        )
        filtered_res = {}
        filtered_chunk_ids = []
        chunk_count = []

        summary_score_cache: dict[str, float] = {}

        for chunk_id in candidate_chunk_ids:
            if self.use_reworked_occurrence_scoring:
                if chunk_id.startswith("leaf_"):
                    chunk_count.append(self._leaf_occurrence_score(chunk_id, entities))
                else:
                    chunk_count.append(self._summary_occurrence_score(chunk_id, entities, summary_score_cache))
                continue

            # Summary nodes: recurse into children to compute an entity-count score.
            if not chunk_id.startswith("leaf_"):
                chunk_count.append(self._check_children(chunk_id, entities))
                continue

            # Leaf nodes: sum the occurrence counts for each query entity in this chunk.
            chunk_appearance_stat = self.appearance_count.get(chunk_id, {})
            this_chunk_count = 0
            for entity in entities:
                # We count every query entity occuring in the chunk
                this_chunk_count += chunk_appearance_stat.get(entity, 0)  # type: ignore
            chunk_count.append(this_chunk_count)

        # Convert scores to array for easier masking/sorting.
        chunk_count = np.array(chunk_count)
        nonzero_indices = np.nonzero(chunk_count)[0]

        # If nothing matches any query entity, fall back to the first top_k candidates.
        if len(nonzero_indices) == 0:
            return {"": candidate_chunk_ids[:top_k]}

        # Sort candidates by score (descending) and keep only nonzero matches.
        argsorted_chunk_ids = np.argsort(chunk_count)[::-1]
        filtered_chunk_ids = [candidate_chunk_ids[i] for i in argsorted_chunk_ids if chunk_count[i] > 0]

        # Enforce top_k results; if fewer, pad with remaining candidates.
        if len(filtered_chunk_ids) > top_k:
            filtered_chunk_ids = filtered_chunk_ids[:top_k]
        elif len(filtered_chunk_ids) < top_k:
            remaining = [chunk_id for chunk_id in candidate_chunk_ids if chunk_id not in set(filtered_chunk_ids)]
            needed = top_k - len(filtered_chunk_ids)
            filtered_chunk_ids.extend(remaining[:needed])

        # Rebuild the result mapping entity_key -> chunk ids.
        for id in filtered_chunk_ids:
            key = self._single_key_for_chunk(id, entities)
            filtered_res.setdefault(key, []).append(id)

        # Sanity check: every chosen id must appear in the rebuilt mapping.
        included_ids = set()
        for chunk_ids in filtered_res.values():
            included_ids.update(chunk_ids)
        assert set(filtered_chunk_ids).issubset(included_ids), (
            "filtered_res is missing some ids from filtered_chunk_ids."
        )

        # print(f"chunks kept after occurrence ranking: {filtered_res}")
        returned_chunk_count = len({chunk_id for chunk_ids in filtered_res.values() for chunk_id in chunk_ids})
        if returned_chunk_count != top_k:
            print(
                f"Warning: occurrence_ranking returned fewer than top_k chunks after filtering; returned {returned_chunk_count} chunks for top_k={top_k}."
            )
        return filtered_res

    def query(self, query, **kwargs):
        debug = False  # On est en prod
        # New field: top_k
        top_k = kwargs.get("max_chunk_setting", 25)

        retrieval_start = kwargs.get("retrieval_start", self.retrieval_start).lower()
        assert retrieval_start in {
            "path",
            "local",
            "occurrence",
            "dense",
        }, f"Invalid retrieval_start: {retrieval_start}"
        # step 1: extract the Entities from the query.
        # reuse the naive_extract_graph function, which is used in the graph building process.
        entities = self.nlp.naive_extract_graph(query.split("\n")[0])
        entities = entities["nouns"]

        # step 2.1: short circuit, if there is no entity, then return the naive dense retrieval.
        if debug:
            print(f"Extracted entities in the query: {entities}")

        if retrieval_start == "dense":
            # we don't use entities
            entities = []

        if len(entities) == 0:
            if debug:
                print("No entities detected, using dense retrieval.")
            chunk_ids = self.dense_retrieval(query, top_k)
            result = {"chunks": self.format_res(chunk_ids, query_method_used="Dense Retrieval")}
            if debug:
                supplement_info = self._build_supplement_info(
                    chunk_ids,
                    entities,
                    chunk_ids,
                    list(chunk_ids.keys()),
                    len(chunk_ids),
                    [],
                )
                result.update(supplement_info)
                result["retrieval_type"] = "Global Search"  # type: ignore
            return result

        use_path = retrieval_start == "path"
        if retrieval_start == "occurrence":
            if debug:
                print("Starting from occurrence ranking (skipping local/path retrieval).")
            local_res = {}
            shortest_path_k = kwargs.get("shortest_path_k", 4)
        elif use_path:
            # step 2.2 (path): initialize the chunks by path-based retrieval.
            path_max_len = kwargs.get("path_max_len", 4)
            paths_per_pair = kwargs.get("paths_per_pair", 2)
            path_alpha = kwargs.get("path_alpha", 1.4)
            path_beta = kwargs.get("path_beta", 0.1)
            path_gamma = kwargs.get("path_gamma", 1)
            use_bm25_support = kwargs.get("use_bm25_support", None)

            local_res = self.path_retrieval(
                entities,
                top_k,
                max_path_len=path_max_len,
                paths_per_pair=paths_per_pair,
                alpha=path_alpha,
                beta=path_beta,
                gamma=path_gamma,
                use_bm25_support=use_bm25_support,
                debug=debug,
            )

        elif retrieval_start == "local":
            # step 2.2 (legacy): initialize the chunks by shortest-path local retrieval.
            shortest_path_k = kwargs.get("shortest_path_k", 4)
            local_res = self.local_retrieval(entities, shortest_path_k, debug=debug)
        else:
            raise ValueError(f"Invalid retrieval_start: {retrieval_start}, not caught by the earlier assertion???")

        # step 2.2: check the result.
        # if the chunk count is larger than the max chunk setting, then change the setting, decrease the shortest path k, until the chunk count is less than the max chunk setting.
        # if the chunk count is 0, take it as dense retrieval.

        chunk_count = self._count_chunks(local_res)
        # record the chunk count history, for debug.
        chunk_counts_history = []
        if use_path:
            chunk_counts_history.append((path_max_len, chunk_count))
            if debug:
                print(
                    f"Initial chunk count from path retrieval: {chunk_count}, with max_path_len: {path_max_len}, between entities: {local_res.keys()}"
                )
        else:
            chunk_counts_history.append((shortest_path_k, chunk_count))
            if debug:
                print(
                    f"Initial chunk count from local retrieval: {chunk_count}, with shortest_path_k: {shortest_path_k}, between entities: {local_res.keys()}"
                )

        # if the chunk count is not enough, complete by occurrence ranking.
        if chunk_count < top_k:
            # New case: if we don't have enough with the initial shortest_path_k, we have to find new chunks to reach exactly top_k
            # If we have fewer, we actually also occurrence rank:
            if debug:
                print(
                    f"Not enough chunks retrieved from local retrieval; {chunk_count} < {top_k}, using occurrence ranking."
                )
            # retrieve the top 2 k chunks.
            _, candidate_chunks_indexs = self.faiss_query(
                query, top_k=top_k * 2
            )  # 2*top_k - chunk_count because we might remove up to chunk_count chunks to avoid duplicates
            candidate_chunks_indexs = candidate_chunks_indexs[0]
            candidate_chunk_ids = [self.collapse_tree_ids[i] for i in candidate_chunks_indexs]
            # Remove duplicates between local_res and candidate_chunk_ids
            local_ids = set()
            for chunk_ids in local_res.values():
                local_ids.update(chunk_ids)
            candidate_chunk_ids = [chunk_id for chunk_id in candidate_chunk_ids if chunk_id not in local_ids]
            # we do some occurrence ranking to select the best chunks from the candidates, and merge them with the local result.
            filtered_chunk_ids = self.occurrence_ranking(candidate_chunk_ids, entities, top_k - chunk_count)
            # return the entity_entityB: [chunk_id1, chunk_id2, ...]
            res_str_local: list[Chunk] = self.format_res(
                local_res,
                query_method_used="Path Retrieval" if use_path else "Local Retrieval",
            )
            res_str_occurrence: list[Chunk] = self.format_res(
                filtered_chunk_ids, query_method_used="Occurrence Ranking"
            )

            result = {"chunks": res_str_local + res_str_occurrence}
            if debug:
                combined = {key: list(value) for key, value in local_res.items()}
                for key, value in filtered_chunk_ids.items():
                    combined.setdefault(key, []).extend(value)
                combined = self.merge_keys(combined)
                supplement_info = self._build_supplement_info(
                    combined,
                    entities,
                    combined,
                    list(combined.keys()),
                    self._count_chunks(combined),
                    chunk_counts_history,
                )
                result.update(supplement_info)
                if use_path:
                    result["retrieval_type"] = (  # type: ignore
                        f"Path for {chunk_count} chunks, Occurrence Rerank for {top_k - chunk_count}"
                    )
                else:
                    result["retrieval_type"] = (  # type: ignore
                        f"Local for {chunk_count} chunks, Occurrence Rerank for {top_k - chunk_count}"
                    )
            return result

        if not use_path:
            while chunk_count > top_k:
                prev_local_res = deepcopy(local_res)
                # if the chunk count is larger than the max chunk setting
                # then change the setting, increase the min count and decrease the shortest path k.
                shortest_path_k -= 1
                # update the result with new restrictions.
                local_res = self.local_retrieval(entities, shortest_path_k, debug=debug)
                chunk_count = self._count_chunks(local_res)
                chunk_counts_history.append((shortest_path_k, chunk_count))

        # OUTDATED if the chunk count is 0, dense retrieval + entity filter.
        # OUTDATED if the chunk count is not 0, return the result.
        # Now, we don't accept fewer than k chunks; so if we have less we do some better heuristics
        if chunk_count == top_k:
            # format the result.
            res_str: list[Chunk] = self.format_res(
                local_res,
                query_method_used="Path Retrieval" if use_path else "Local Retrieval",
            )

            result = {"chunks": res_str}
            if debug:
                supplement_info = self._build_supplement_info(
                    local_res,
                    entities,
                    local_res,
                    list(local_res.keys()),
                    chunk_count,
                    chunk_counts_history,
                )
                result.update(supplement_info)
                if use_path:
                    result["retrieval_type"] = (  # type: ignore
                        f"Path, Loop for {len(chunk_counts_history) - 1} times"
                    )
                else:
                    result["retrieval_type"] = (  # type: ignore
                        f"Local, Loop for {len(chunk_counts_history) - 1} times"
                    )
            return result
        # OUTDATED the previous local result is not empty, so we can use it as candidate chunks.
        # the previous local result has at least top_k chunks, so we can use it as candidate chunks.
        if use_path:
            candidate_chunks = local_res
        else:
            candidate_chunks = prev_local_res
        res_ids = self.entityaware_filter(candidate_chunks, entities, top_k)
        chunk_count = self._count_chunks(res_ids)
        res_str: list[Chunk] = self.format_res(
            res_ids,
            query_method_used=(
                "EntityAware Filter over Path Retrieval" if use_path else "EntityAware Filter over Local Retrieval"
            ),
        )
        result = {"chunks": res_str}
        result["chunk_counts_history"] = chunk_counts_history
        if debug:
            supplement_info = self._build_supplement_info(
                res_ids,
                entities,
                res_ids,
                list(res_ids.keys()),
                top_k,
                chunk_counts_history,
            )
            result.update(supplement_info)
            result["retrieval_type"] = (  # type: ignore
                f"EntityAware Filter, Loop for {len(chunk_counts_history) - 1} times"
            )
        return result

    def _build_supplement_info(
        self,
        chunk_ids,
        entities,
        neighbor_nodes,
        keys,
        len_chunks,
        chunk_counts_history,
    ):
        return {
            "chunk_ids": chunk_ids,
            "entities": entities,
            "neighbor_nodes": neighbor_nodes,
            "keys": keys,
            "len_chunks": len_chunks,
            "chunk_counts_history": chunk_counts_history,
        }
