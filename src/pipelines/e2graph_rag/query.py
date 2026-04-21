"""
query -- E2graphRAG embedding-less retrieval component.

Given a user query, extracts entities from it and retrieves the most relevant
leaf text chunks using graph-based strategies only (path, local, or
occurrence). Dense / FAISS retrieval has been removed in the embedding-less
setup; we stop right after local retrieval.

Retriever class -- initialised once per document with:
    cache_tree:       dict[str, dict] -- flat dict of leaves
                                         {leaf_i: {"text": str, ...}}
    G:                nx.Graph -- the entity co-occurrence graph (from extract_graph)
    index:            dict[str, list[str]] -- entity -> leaf ids  (from extract_graph)
    appearance_count: dict   -- term frequencies (from extract_graph)
    nlp:              Extractor -- same extractor used at indexing time
    tokenizer:        AutoTokenizer
"""

from collections import defaultdict
from copy import deepcopy
from itertools import combinations

import networkx as nx
import numpy as np
from transformers import AutoTokenizer

from src.core.architecture.chunking import Chunk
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
        use_reworked_occurrence_scoring: bool,
        **kwargs,
    ) -> None:
        """Initialize the Retriever with the given parameters.

        Args:
            cache_tree: Flat dict of leaves keyed by ``leaf_i``.
            G: Graph of the document.
            index: Noun to chunks index.
            appearance_count: Appearance count of the entities in the chunks.
            nlp: Extractor class.
            tokenizer: Tokenizer used for indexing (kept for API symmetry).
            retrieval_start: ``path``, ``local``, or ``occurrence``.
            **kwargs: Additional keyword arguments for configuration.

        """
        self.cache_tree = cache_tree
        self.G = G
        self.index = index
        self.appearance_count = appearance_count
        self.inverse_index = self.get_inverse_index()
        self.nlp = nlp
        retrieval_start = retrieval_start.lower()
        assert retrieval_start in {
            "path",
            "local",
            "occurrence",
        }, f"Invalid retrieval_start: {retrieval_start}"
        self.retrieval_start = retrieval_start
        self.use_bm25_support = use_bm25_support_path_retrieval
        self.use_reworked_occurrence_scoring = use_reworked_occurrence_scoring
        self.reworked_occurrence_summary_epsilon = 0.8
        self._leaf_ids = {
            key for key in self.appearance_count.keys() if isinstance(key, str) and key.startswith("leaf_")
        }
        self._leaf_doc_count = max(1, len(self._leaf_ids))
        self.merge_num = kwargs.get("merge_num", 5)
        self.min_count = kwargs.get("min_count", 2)
        self.overlap = kwargs.get("overlap", 100)
        self.tokenizer = tokenizer
        self._bm25_stats = self._compute_bm25_stats() if self.use_bm25_support else {"scale": 1.0}

    def update(self, cache_tree, G, index, appearance_count):
        """Update the retriever, from a document to another document."""
        self.cache_tree = cache_tree
        self.G = G
        self.index = index
        self.appearance_count = appearance_count
        self._leaf_ids = {
            key for key in self.appearance_count.keys() if isinstance(key, str) and key.startswith("leaf_")
        }
        self._leaf_doc_count = max(1, len(self._leaf_ids))
        self.inverse_index = self.get_inverse_index()

    def get_inverse_index(self):
        inverse_index = {}
        for key, value in self.index.items():
            for chunk_id in value:
                inverse_index.setdefault(chunk_id, []).append(key)
        return inverse_index

    def _detect_neighbor_nodes(self, keys: set[str], chunk_id: str) -> list[str]:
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

    def index_mapping(self, entities: list):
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
        debug: bool = False,
    ) -> dict[str, list[str]]:
        """Path-based local retrieval using edge-evidence chunks."""
        if use_bm25_support is not None:
            self.use_bm25_support = use_bm25_support
            if self.use_bm25_support and "avg_dl" not in self._bm25_stats:
                self._bm25_stats = self._compute_bm25_stats()

        candidates = []
        for head, tail in combinations(entities, 2):
            if head not in self.G.nodes() or tail not in self.G.nodes():
                continue
            paths = self._enumerate_paths_for_pair(head, tail, max_path_len, paths_per_pair)
            for path in paths:
                candidate = self._build_path_candidate(path, (head, tail), alpha, beta)
                if candidate is not None:
                    candidates.append(candidate)

        if not candidates:
            return {}

        selected_chunks = set()
        selected_pairs = set()
        selected_candidates = []
        remaining_budget = top_k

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

        if not selected_chunks:
            return {}

        result: dict[str, list[str]] = {}
        seen_by_key = defaultdict(set)
        for candidate in selected_candidates:
            key = "_".join(sorted(candidate["pair"]))
            for chunk_id in candidate["path_chunks_order"]:
                if chunk_id not in seen_by_key[key]:
                    result.setdefault(key, []).append(chunk_id)
                    seen_by_key[key].add(chunk_id)

        return self.merge_keys(result)

    def merge_keys(self, neighbor_nodes: dict[str, list[str]]) -> dict[str, list[str]]:
        chunks_to_keys = defaultdict(set)
        for key, chunk_lists in neighbor_nodes.items():
            for chunk in chunk_lists:
                chunks_to_keys[chunk].add(key)

        merged_result: dict[str, list[str]] = {}
        for chunk, keys in chunks_to_keys.items():
            if len(keys) > 1:
                all_entities: set[str] = set()
                for key in keys:
                    all_entities.update(key.split("_"))
                new_key = "_".join(sorted(all_entities))
            else:
                new_key = keys.pop()
            if new_key in merged_result:
                merged_result.setdefault(new_key, []).append(chunk)
            else:
                merged_result[new_key] = [chunk]
        return merged_result

    def detect_contiguous_chunks(self, chunk_ids: list[str]) -> list[list[str]]:
        res = []
        current_chunk: list[str] = []
        chunk_ids = sorted(chunk_ids, key=lambda x: int(x.split("_")[1]))
        for chunk_id in chunk_ids:
            id_num = int(chunk_id.split("_")[1])
            if not current_chunk:
                current_chunk.append(chunk_id)
            else:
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
        debug: bool = False,
    ) -> dict[str, list[str]]:
        shortest_path = self.graph_filter(entities, shortest_path_k)
        init_chunk_ids = self.index_mapping(shortest_path)
        neighbor_nodes = self.merge_keys(init_chunk_ids)
        return neighbor_nodes

    def _count_chunks(self, res: dict[str, list[str]]) -> int:
        return len(res.values())

    def entityaware_filter(
        self, candidate_chunks: dict[str, list[str]], entities: list[str], top_k: int
    ) -> dict[str, list[str]]:
        chunks_info = []
        for key, value in candidate_chunks.items():
            for chunk_id in value:
                key_count = len(key.split("_"))
                set_key = set(key.split("_"))
                neighbor_nodes_count = len(self._detect_neighbor_nodes(keys=set_key, chunk_id=chunk_id))
                entity_count = 0
                for key_entity in key.split("_"):
                    entity_count += self.appearance_count[chunk_id].get(key_entity, 0)  # type: ignore
                chunks_info.append(
                    {
                        "chunk_id": chunk_id,
                        "key_count": key_count,
                        "neighbor_nodes_count": neighbor_nodes_count,
                        "entity_count": entity_count,
                    }
                )
        sorted_chunks_info = sorted(
            chunks_info,
            key=lambda x: (
                x["key_count"],
                x["neighbor_nodes_count"],
                x["entity_count"],
            ),
            reverse=True,
        )
        top_k_chunks = sorted_chunks_info[:top_k]
        top_k_chunk_ids = [chunk["chunk_id"] for chunk in top_k_chunks]
        filtered_res: dict[str, list[str]] = {}
        for id in top_k_chunk_ids:
            for entity in entities:
                if id in self.index.get(entity, []):
                    filtered_res.setdefault(entity, []).append(id)
        filtered_res = self.merge_keys(filtered_res)
        return filtered_res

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

    def occurrence_ranking(
        self, candidate_chunk_ids: list[str], entities: list[str], top_k: int
    ) -> dict[str, list[str]]:
        """Occurrence-based ranking over a list of leaf candidates."""
        assert len(candidate_chunk_ids) == len(set(candidate_chunk_ids)), (
            "There should be no duplicate chunk ids in candidate_chunk_ids."
        )
        chunk_count: list[float] = []

        for chunk_id in candidate_chunk_ids:
            if self.use_reworked_occurrence_scoring:
                chunk_count.append(self._leaf_occurrence_score(chunk_id, entities))
                continue
            chunk_appearance_stat = self.appearance_count.get(chunk_id, {})
            this_chunk_count = 0
            for entity in entities:
                this_chunk_count += chunk_appearance_stat.get(entity, 0)  # type: ignore
            chunk_count.append(this_chunk_count)

        chunk_count = np.array(chunk_count)
        nonzero_indices = np.nonzero(chunk_count)[0]
        if len(nonzero_indices) == 0:
            return {"": candidate_chunk_ids[:top_k]}

        argsorted_chunk_ids = np.argsort(chunk_count)[::-1]
        filtered_chunk_ids = [candidate_chunk_ids[i] for i in argsorted_chunk_ids if chunk_count[i] > 0]

        if len(filtered_chunk_ids) > top_k:
            filtered_chunk_ids = filtered_chunk_ids[:top_k]
        elif len(filtered_chunk_ids) < top_k:
            remaining = [chunk_id for chunk_id in candidate_chunk_ids if chunk_id not in set(filtered_chunk_ids)]
            needed = top_k - len(filtered_chunk_ids)
            filtered_chunk_ids.extend(remaining[:needed])

        filtered_res: dict[str, list[str]] = {}
        for id in filtered_chunk_ids:
            matched = False
            for entity in entities:
                if entity in self.inverse_index.get(id, []):
                    filtered_res.setdefault(entity, []).append(id)
                    matched = True
            if not matched:
                filtered_res.setdefault("", []).append(id)

        return self.merge_keys(filtered_res)

    def query(self, query, **kwargs):
        """Graph-only retrieval pipeline.

        Returns a dict with ``chunks`` (list[Chunk]). No dense / FAISS fallback:
        if entities cannot produce enough chunks, we fall back to
        ``occurrence_ranking`` over the full leaf set. If no entity is
        detected, we also rank all leaves by occurrence (which effectively
        returns the first top_k leaves when no entities match).
        """
        top_k = kwargs.get("max_chunk_setting", 25)
        retrieval_start = kwargs.get("retrieval_start", self.retrieval_start).lower()
        assert retrieval_start in {
            "path",
            "local",
            "occurrence",
        }, f"Invalid retrieval_start: {retrieval_start}"

        entities = self.nlp.naive_extract_graph(query.split("\n")[0])
        entities = entities["nouns"]

        all_leaf_ids = sorted(self._leaf_ids, key=self._leaf_id_sort_key)

        if len(entities) == 0:
            # No entities to exploit: rank every leaf by entity-count against the (empty)
            # query; this falls back to the first top_k leaves.
            chunk_ids = self.occurrence_ranking(all_leaf_ids, entities, top_k)
            return {"chunks": self.format_res(chunk_ids, query_method_used="Occurrence Ranking (no entities)")}

        use_path = retrieval_start == "path"
        shortest_path_k = kwargs.get("shortest_path_k", 4)

        if retrieval_start == "occurrence":
            local_res: dict[str, list[str]] = {}
        elif use_path:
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
                debug=False,
            )
        elif retrieval_start == "local":
            local_res = self.local_retrieval(entities, shortest_path_k, debug=False)
        else:
            raise ValueError(f"Invalid retrieval_start: {retrieval_start}")

        chunk_count = self._count_chunks(local_res)

        if chunk_count < top_k:
            local_ids: set[str] = set()
            for ids in local_res.values():
                local_ids.update(ids)
            candidate_pool = [lid for lid in all_leaf_ids if lid not in local_ids]
            needed = top_k - chunk_count
            filtered_chunk_ids = self.occurrence_ranking(candidate_pool, entities, needed)

            res_str_local: list[Chunk] = self.format_res(
                local_res,
                query_method_used="Path Retrieval" if use_path else "Local Retrieval",
            )
            res_str_occurrence: list[Chunk] = self.format_res(
                filtered_chunk_ids, query_method_used="Occurrence Ranking"
            )
            return {"chunks": res_str_local + res_str_occurrence}

        if not use_path:
            while chunk_count > top_k:
                prev_local_res = deepcopy(local_res)
                shortest_path_k -= 1
                local_res = self.local_retrieval(entities, shortest_path_k, debug=False)
                chunk_count = self._count_chunks(local_res)
                if shortest_path_k <= 0:
                    break

        if chunk_count == top_k:
            return {
                "chunks": self.format_res(
                    local_res,
                    query_method_used="Path Retrieval" if use_path else "Local Retrieval",
                )
            }

        candidate_chunks = local_res if use_path else prev_local_res  # type: ignore[possibly-undefined]
        res_ids = self.entityaware_filter(candidate_chunks, entities, top_k)
        return {
            "chunks": self.format_res(
                res_ids,
                query_method_used=(
                    "EntityAware Filter over Path Retrieval"
                    if use_path
                    else "EntityAware Filter over Local Retrieval"
                ),
            )
        }
