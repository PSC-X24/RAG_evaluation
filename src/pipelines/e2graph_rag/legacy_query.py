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
        objects (content + metadata).  Calls detect_contiguous_chunks and
        get_contiguous_chunks internally.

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
        assert use_hyde is False, "HyDE augmentation is not compatible with the legacy retriever."
        retrieval_start = retrieval_start.lower()
        assert retrieval_start == "local", (
            "Invalid retrieval_start for legacy retriever; expected 'local', got '{retrieval_start}'"
        )
        self.retrieval_start = retrieval_start
        assert use_bm25_support_path_retrieval is False, (
            "BM25 support path retrieval is not compatible with the legacy retriever."
        )
        assert use_reworked_occurrence_scoring is False, (
            "Reworked occurrence scoring is not compatible with the legacy retriever."
        )
        self.cache_folder = cache_folder
        self.use_cache = use_cache
        # set up the parameters.
        self.device = kwargs.get("device", "cuda:0")
        self.merge_num = kwargs.get("merge_num", 5)
        self.min_count = kwargs.get("min_count", 2)
        self.overlap = kwargs.get("overlap", 100)
        self.tokenizer = tokenizer
        self.embedder = get_embedder()
        self.faiss_index = self._build_faiss_index()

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
        docs = self.collapse_tree
        doc_embeds = self.embedder.encode(docs, batch_size=64, input_type="search_document")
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
            chunks = self.detect_contiguous_chunks(chunks)
            for chunk_list in chunks:
                str_of_list = self.get_contiguous_chunks(chunk_list)
                res_str.append(
                    Chunk(
                        content=str_of_list,
                        metadata={"entity_key": key, "leaf_ids": chunk_list, "query_method_used": query_method_used},
                    )
                )
        return res_str

    def local_retrieval(self, entities: list[str], shortest_path_k: int = 4) -> dict[str, list[str]]:
        # initialize by shortest path
        shortest_path = self.graph_filter(entities, shortest_path_k)
        # it returns the list of pairs existing shortest path shorter than k.

        # initialize the chunks.
        init_chunk_ids = self.index_mapping(shortest_path)

        neighbor_nodes = self.merge_keys(init_chunk_ids)
        return neighbor_nodes

    def faiss_query(self, query, top_k):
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
        # count the chunks.
        count = 0
        for chunk_ids in res.values():
            count += len(chunk_ids)
        return count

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
            for entity in entities:
                if id in self.index.get(entity, []):
                    filtered_res.setdefault(entity, []).append(id)
        filtered_res = self.merge_keys(filtered_res)
        print(f"filtered_res: {filtered_res}")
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

    def occurrence_ranking(
        self, candidate_chunk_ids: list[str], entities: list[str], top_k: int
    ) -> dict[str, list[str]]:
        # occurrence ranking.
        filtered_res = {}
        filtered_chunk_ids = []
        chunk_count = []

        for chunk_id in candidate_chunk_ids:
            if not chunk_id.startswith("leaf_"):
                chunk_count.append(self._check_children(chunk_id, entities))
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

        for id in filtered_chunk_ids:
            for entity in entities:
                if entity in self.inverse_index.get(id, []):
                    filtered_res.setdefault(entity, []).append(id)

        filtered_res = self.merge_keys(filtered_res)
        return filtered_res

    def query(self, query, **kwargs):
        debug = kwargs.get("debug", True)
        top_k = kwargs.get("max_chunk_setting", 25)
        retrieval_start = kwargs.get("retrieval_start", self.retrieval_start).lower()
        assert retrieval_start == "local", (
            f"Invalid retrieval_start for legacy retriever; expected 'local', got '{retrieval_start}'"
        )
        # step 1: extract the Entities from the query.
        # reuse the naive_extract_graph function, which is used in the graph building process.
        entities = self.nlp.naive_extract_graph(query.split("\n")[0])
        entities = entities["nouns"]

        if debug:
            print("Running legacy query for E²GraphRAG.")
            print(f"Extracted entities in the query: {entities}")
            print(f"Retrieval start: {retrieval_start}")

        # step 2.0: set up the parameters.
        shortest_path_k = kwargs.get("shortest_path_k", 4)

        # step 2.1: short circuit, if there is no entity, then return the naive dense retrieval.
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

        # step 2.2: initialize the chunks by wasd method.
        local_res = self.local_retrieval(entities, shortest_path_k)

        # step 2.2: check the result.
        # if the chunk count is larger than the max chunk setting, then change the setting, decrease the shortest path k, until the chunk count is less than the max chunk setting.
        # if the chunk count is 0, take it as dense retrieval.

        chunk_count = self._count_chunks(local_res)
        # record the chunk count history, for debug.
        chunk_counts_history = []
        chunk_counts_history.append((shortest_path_k, chunk_count))

        # if the chunk count is 0, occurrence ranking.
        if chunk_count == 0:
            if debug:
                print("No chunks retrieved from local retrieval, using occurrence ranking.")
            # retrieve the top 2 k chunks.
            _, candidate_chunks_indexs = self.faiss_query(query, top_k * 2)  # type: ignore
            candidate_chunks_indexs = candidate_chunks_indexs[0]
            candidate_chunk_ids = [self.collapse_tree_ids[i] for i in candidate_chunks_indexs]
            filtered_chunk_ids = self.occurrence_ranking(candidate_chunk_ids, entities, top_k)
            # return the entity_entityB: [chunk_id1, chunk_id2, ...]
            res_str: list[Chunk] = self.format_res(filtered_chunk_ids, query_method_used="Occurrence Ranking")

            result = {"chunks": res_str}
            if debug:
                supplement_info = self._build_supplement_info(
                    filtered_chunk_ids,
                    entities,
                    filtered_chunk_ids,
                    list(filtered_chunk_ids.keys()),
                    top_k,
                    chunk_counts_history,
                )
                result.update(supplement_info)
                result["retrieval_type"] = "Occurrence Rerank"  # type: ignore
            return result

        if debug:
            print(
                f"Initial chunk count from local retrieval: {chunk_count}, with shortest_path_k: {shortest_path_k}, between entities: {local_res.keys()}"
            )

        while chunk_count > top_k:
            prev_local_res = deepcopy(local_res)
            # if the chunk count is larger than the max chunk setting
            # then change the setting, increase the min count and decrease the shortest path k.
            shortest_path_k -= 1
            # update the result with new restrictions.
            local_res = self.local_retrieval(entities, shortest_path_k)
            chunk_count = self._count_chunks(local_res)
            chunk_counts_history.append((shortest_path_k, chunk_count))

        # if the chunk count is 0, dense retrieval + entity filter.
        # if the chunk count is not 0, return the result.
        if chunk_count != 0:
            # format the result.
            print(f"BOTTOM2TOP: final chunk_count {chunk_count}")
            res_str: list[Chunk] = self.format_res(local_res, query_method_used="Local Retrieval")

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
                result["retrieval_type"] = (  # type: ignore
                    f"Local, Loop for {len(chunk_counts_history) - 1} times"
                )
            return result
        # the previous local result is not empty, so we can use it as candidate chunks.
        candidate_chunks = prev_local_res
        res_ids = self.entityaware_filter(candidate_chunks, entities, top_k)
        chunk_count = self._count_chunks(res_ids)
        res_str: list[Chunk] = self.format_res(res_ids, query_method_used="EntityAware Filter")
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
