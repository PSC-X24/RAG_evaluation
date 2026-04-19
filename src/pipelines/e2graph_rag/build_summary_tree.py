"""
build_summary_tree -- E2graphRAG Indexing Component

Builds a hierarchical tree of summaries from raw text chunks (bottom-up).
Leaves hold the original text; each higher level holds LLM-generated summaries
of the level below.  This gives the retriever access to both fine-grained
details and broad, aggregated context.

Functions (input -> output):

    sequential_merge(chunks, tokenizer, overlap) -> str
        Takes a list of text chunks, drops the first 'overlap' tokens from
        every chunk after the first, and concatenates them into one string.
        Used to glue chunks together before sending them to the LLM.

    summarize_leaf(text, llm) -> str
        Sends raw (leaf-level) text to the LLM with a "summarize details"
        prompt.  Returns the generated summary string.

    summarize_summary(text, llm) -> str
        Same idea, but the input is already a summary from a lower level.
        Uses a different prompt ("summarize summary") to produce a more
        abstract, higher-level summary.

    build_tree(text_chunks, llm, tokenizer, overlap, merge_num,
               recycle_cache) -> (cache_dict, build_time)
        Main entry point.
        Input:  list[str] of text chunks + LLM pipeline + tokenizer.
        Output: a dict (the tree) mapping node ids to
                {"text": str, "children": list | None, "parent": str | None}
                and the wall-clock build time (float, or -1 if loaded from cache).
        Saves the tree to cache_folder/tree.json.

    load_cache_summary(cache_path) -> dict
        Reads a previously saved tree.json and returns it.

    visualize_summary_tree(tree, show_graph, max_text_len) -> None
        Pretty-prints the tree in the terminal and optionally opens a
        matplotlib window with a networkx layout.

Data path during indexing:
    1. text_chunks are stored as leaf_0, leaf_1, ...
    2. Every 'merge_num' consecutive leaves are merged (sequential_merge)
       and summarized (summarize_leaf) into summary_0_0, summary_0_1, ...
    3. The summaries themselves are grouped and summarized again
       (summarize_summary) into summary_1_0, summary_1_1, ...
    4. This repeats until fewer than ~1.2 * merge_num nodes remain.
    5. The full tree dict is written to tree.json.
"""

import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from textwrap import shorten
from typing import Any

import matplotlib.pyplot as plt  # type: ignore[import-untyped]
import networkx as nx  # type: ignore[import-untyped]
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from tqdm import tqdm
from transformers import AutoTokenizer, Pipeline

from src.components.embedding.embedding_client import get_embedder
from src.components.retrieval.bm25.rank import score_bm25
from src.pipelines.e2graph_rag.extract_graph import SpacyExtractor
from src.pipelines.e2graph_rag.prompt_dict import Prompts
from src.utils.inference import RateLimiter

# Thread-safe rate limiter for LLM calls
# 0.5 calls/sec = ~2.0 second minimum interval between consecutive LLM calls
_rate_limiter = RateLimiter(max_calls_per_second=0.5)

# Fix random seeds for reproducibility in clustering
random.seed(0)
np.random.seed(0)


def sequential_merge(chunks: list[str], tokenizer: AutoTokenizer, overlap: int) -> str:
    """Merge the chunks into a single text."""
    res = chunks[0]
    for i in range(1, len(chunks)):
        ids = tokenizer(chunks[i], return_tensors="pt")["input_ids"][0][overlap:]  # type: ignore
        res += tokenizer.decode(ids)  # type: ignore
    return res


def load_cache_summary(cache_path: str) -> list[str]:
    """Load the summary from the cache file.

    The cache file is a json file, name as {book_id}_summary.json.
    keys are:
    chunk_id:{
        "text: str,
        "children": List[str],
        "parent": str,
    }
    """
    with open(cache_path, encoding="utf-8") as f:
        print(f"Loading summary tree from cache: {cache_path}")
        return json.load(f)


def summarize_leaf(text: str, llm: Pipeline) -> list[str]:
    """Summarize the text into chunks."""
    prompt = Prompts["summarize_details"].format(content=text)
    # Apply rate limiting (thread-safe) before LLM call
    _rate_limiter.wait_if_needed()
    res: list[str] = llm(prompt)[0]["generated_text"][len(prompt) :]  # type: ignore
    return res


def summarize_summary(text: str, llm: Pipeline) -> list[str]:
    """Summarize the summary into chunks."""
    prompt = Prompts["summarize_summary"].format(summary=text)
    # Apply rate limiting (thread-safe) before LLM call
    _rate_limiter.wait_if_needed()
    res: list[str] = llm(prompt)[0]["generated_text"][len(prompt) :]  # type: ignore
    return res


def _cluster_by_labels(node_ids: list[str], labels) -> list[list[str]]:
    clusters: dict[int, list[str]] = {}
    for node_id, label in zip(node_ids, labels):
        clusters.setdefault(int(label), []).append(node_id)
    return [clusters[idx] for idx in sorted(clusters)]


def _merge_texts(cache: dict[str, dict], node_ids: list[str]) -> list[str]:
    return [cache[node_id]["text"] for node_id in node_ids]


def _rebalance_oversized_clusters(
    clusters: list[list[str]],
    merge_num: int,
    strategy: str,
    cache: dict[str, dict],
) -> list[list[str]]:
    """Keep cluster sizes under a soft cap by splitting oversized clusters.

    If any cluster exceeds 2 * merge_num, the cluster is split into two parts,
    preferably using a lightweight KMeans over text embeddings. A WARNING line is
    printed whenever this splitting happens.
    """
    if merge_num <= 0 or not clusters:
        return clusters

    max_cluster_size = 2 * merge_num
    oversized_before = [len(cluster) for cluster in clusters if len(cluster) > max_cluster_size]
    if not oversized_before:
        return clusters

    print(
        f"WARNING [clustering:{strategy}] oversized clusters detected "
        f"(max={max(oversized_before)}, cap={max_cluster_size}). Splitting oversized clusters..."
    )

    def _split_cluster(cluster_ids: list[str]) -> tuple[list[str], list[str]]:
        if len(cluster_ids) < 2:
            return cluster_ids, []

        mid = len(cluster_ids) // 2
        return cluster_ids[:mid], cluster_ids[mid:]

    split_count = 0
    idx = 0
    while idx < len(clusters):
        cluster = clusters[idx]
        if len(cluster) <= max_cluster_size:
            idx += 1
            continue

        left, right = _split_cluster(cluster)
        if not right:
            idx += 1
            continue

        clusters[idx] = left
        clusters.append(right)
        split_count += 1

    max_after = max(len(cluster) for cluster in clusters)
    print(
        f"WARNING [clustering:{strategy}] split {split_count} oversized clusters across {len(clusters)} clusters; "
        f"new max size={max_after}."
    )
    return clusters


def _cluster_ids(
    strategy: str,
    node_ids: list[str],
    cluster_size: int,
    cache: dict[str, dict],
    nlp: SpacyExtractor | None = None,
    to_cache: bool = True,
) -> list[list[str]]:
    """
    Supported strategies:
        - "document":
            Splits `node_ids` sequentially into contiguous batches of size `cluster_size`
            (order-preserving, no semantic clustering).
        - "k-means":
            Embeds merged node texts, then applies standard K-Means to group semantically
            similar nodes. The number of clusters is derived from `len(node_ids) / cluster_size`.
        - "k-clusters":
            Embeds merged node texts, then applies constrained K-Means
            (`KMeansConstrained`) with approximate size bounds to keep clusters closer
            to `cluster_size`.
        - "entity":
            Builds per-node BM25-weighted vectors from extracted entity appearance counts,
            then clusters those vectors with K-Means.
        - "entity-normalized":
            Same as "entity", but L2-normalizes each BM25 vector before K-Means to reduce
            per-node magnitude effects.
    Notes:
        - If entity-based strategies find no entities, the function falls back to "k-means".
        - Any unsupported `strategy` raises `ValueError`.
    """
    if strategy == "document":
        return [node_ids[i : i + cluster_size] for i in range(0, len(node_ids), cluster_size)]
    if strategy in ("k-means", "k-clusters"):
        embedder = get_embedder()
        texts = _merge_texts(cache, node_ids)
        embeddings = embedder.encode(texts, batch_size=64, input_type="clustering", to_cache=to_cache)
        k = max(2, math.ceil(len(node_ids) / cluster_size))

        if strategy == "k-means":
            model = KMeans(n_clusters=k, random_state=0, n_init="auto")
            labels = model.fit_predict(embeddings)
            clusters = _cluster_by_labels(node_ids, labels)
            return _rebalance_oversized_clusters(clusters, cluster_size, strategy, cache)

        # k-means-constrained to enforce cluster_size
        from k_means_constrained import KMeansConstrained

        size_max = int(cluster_size * 1.2)
        size_min = max(2, cluster_size // 2)  # Allow some flexibility
        model = KMeansConstrained(
            n_clusters=k,
            size_min=size_min,
            size_max=size_max,
            random_state=0,
        )
        labels = model.fit_predict(embeddings)
        clusters = _cluster_by_labels(node_ids, labels)
        return _rebalance_oversized_clusters(clusters, cluster_size, strategy, cache)

    if strategy in ("entity", "entity-normalized"):
        if nlp is None:
            nlp = SpacyExtractor()
        texts = _merge_texts(cache, node_ids)
        entity_counts: list[dict[str, int]] = [{} for _ in texts]
        all_entities: set[str] = set()

        def _extract_appearance(text: str) -> dict[str, int]:
            return nlp(text)["appearance_count"]

        max_workers = os.cpu_count() or 16
        processed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures_to_idx = {executor.submit(_extract_appearance, text): idx for idx, text in enumerate(texts)}
            for future in as_completed(futures_to_idx):
                idx = futures_to_idx[future]
                appearance = future.result()
                entity_counts[idx] = appearance
                all_entities.update(appearance.keys())

                processed += 1
                if processed % 100 == 0 or processed == len(texts):
                    print(f"Processing text {processed}/{len(texts)}...")
        print("Appearance counts computed.")
        if not all_entities:
            raise ValueError(
                "No entities found in any text. Cannot cluster by entity. Consider using 'k-means' strategy instead."
            )

        entities = sorted(all_entities)
        doc_lengths = [sum(counts.values()) for counts in entity_counts]
        avdl = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 1.0
        n_docs = len(entity_counts)
        doc_freq = {entity: sum(1 for counts in entity_counts if entity in counts) for entity in entities}

        # BM25 matrix: rows are chunks, columns are entities.
        bm25_matrix: list[list[float]] = []
        for doc_idx, counts in enumerate(entity_counts):
            if doc_idx % 10 == 0 or doc_idx == len(entity_counts) - 1:
                print(f"Computing BM25 for document {doc_idx + 1}/{n_docs} with {len(counts)} entities...")
            dl = doc_lengths[doc_idx] if doc_lengths else 0.0
            row: list[float] = []
            for entity in entities:
                freq = counts.get(entity, 0)
                if freq == 0:
                    row.append(0.0)
                    continue
                row.append(
                    score_bm25(
                        n=doc_freq[entity],
                        f=freq,
                        qf=1,
                        r=0,
                        N=n_docs,
                        dl=dl,
                        avdl=avdl if avdl > 0 else 1.0,
                    )
                )
            bm25_matrix.append(row)

        if len(node_ids) < 2:
            return [node_ids]

        # Normalize per-chunk vectors to reduce scale differences between chunks.
        if strategy == "entity-normalized":
            bm25_vectors = normalize(bm25_matrix, norm="l2", axis=1)
        else:
            bm25_vectors = bm25_matrix
        k = min(len(node_ids), max(2, math.ceil(len(node_ids) / cluster_size)))
        model = KMeans(n_clusters=k, random_state=0, n_init="auto")
        labels = model.fit_predict(bm25_vectors)
        clusters = _cluster_by_labels(node_ids, labels)
        return _rebalance_oversized_clusters(clusters, cluster_size, strategy, cache)

    raise ValueError(f"Unknown clustering strategy: {strategy}")


def build_tree(
    text_chunks: list[str],
    llm: Any,
    tokenizer: AutoTokenizer,
    overlap: int,
    merge_num: int,
    strategy: str,  # Among "document": natural E2Graph clustering, "k-means": embedding K-means, "k-clusters": embedding constrained k-means (slow), "entity"
    recycle_cache: bool,
    cache_folder: str,
):
    """Build the tree from the text."""
    build_start_time = time.time()
    if os.path.exists(cache_folder) and recycle_cache:
        return load_cache_summary(os.path.join(cache_folder, "tree.json")), -1

    cache = {}

    # leaf ids in the format of "leaf_{i}"
    # due to the leaf has no children, it is set as None.
    for i in range(len(text_chunks)):
        cache[f"leaf_{i}"] = {
            "text": text_chunks[i],
            "children": None,
            "parent": None,
        }
    print(
        f"Initial leaf nodes created: {len(text_chunks)}. Merging by approximate merge_num={merge_num} with strategy='{strategy}'..."
    )

    # do summarize for the first level.
    summary_id_count = 0
    leaf_ids = [f"leaf_{i}" for i in range(len(text_chunks))]
    leaf_clusters = _cluster_ids(strategy, leaf_ids, merge_num, cache)
    print("First level clustering done. Number of clusters formed:", len(leaf_clusters))
    leaf_summaries: list[str] = ["" for _ in leaf_clusters]

    def _summarize_leaf_cluster(cluster_ids: list[str]) -> str:
        merged_chunks = sequential_merge(
            _merge_texts(cache, cluster_ids), tokenizer, overlap if strategy == "document" else 0
        )
        return summarize_leaf(merged_chunks, llm)

    completed_leaf = 0
    leaf_workers = min(64, len(leaf_clusters))
    with ThreadPoolExecutor(max_workers=leaf_workers) as executor:
        futures_to_idx = {
            executor.submit(_summarize_leaf_cluster, cluster_ids): idx for idx, cluster_ids in enumerate(leaf_clusters)
        }
        for future in tqdm(
            as_completed(futures_to_idx),
            total=len(futures_to_idx),
            desc="Summary tree: leaf clusters",
            unit="cluster",
        ):
            idx = futures_to_idx[future]
            leaf_summaries[idx] = future.result()
            completed_leaf += 1
            if completed_leaf % 5 == 0 or completed_leaf == len(leaf_clusters):
                tqdm.write(f"Summarized leaf cluster {completed_leaf}/{len(leaf_clusters)}")

    for i, (cluster_ids, summary) in enumerate(zip(leaf_clusters, leaf_summaries)):
        cache[f"summary_0_{i}"] = {
            "text": summary,
            "children": cluster_ids,
            "parent": [],
        }
        for leaf_id in cluster_ids:
            cache[leaf_id]["parent"] = f"summary_0_{i}"

    summary_id_count = len(leaf_clusters)

    to_summarize = [f"summary_0_{i}" for i in range(summary_id_count)]
    level = 1
    # do summarize for the rest levels.
    print("Entering iterative clustering and summarization for higher levels : ")
    while len(to_summarize) > 1.2 * merge_num:
        print(f"Clustering {len(to_summarize)} nodes.")
        summary_clusters = _cluster_ids(strategy, to_summarize, merge_num, cache, to_cache=False)
        level_summaries: list[str] = ["" for _ in summary_clusters]

        def _summarize_summary_cluster(cluster_ids: list[str]) -> str:
            merged_chunks = sequential_merge(_merge_texts(cache, cluster_ids), tokenizer, 0)
            return summarize_summary(merged_chunks, llm)

        print(f"Clustering done, beginning summarization of {len(summary_clusters)} clusters at level {level}...")

        completed_level = 0
        level_workers = min(64, len(summary_clusters))
        with ThreadPoolExecutor(max_workers=level_workers) as executor:
            futures_to_idx = {
                executor.submit(_summarize_summary_cluster, cluster_ids): idx
                for idx, cluster_ids in enumerate(summary_clusters)
            }
            for future in tqdm(
                as_completed(futures_to_idx),
                total=len(futures_to_idx),
                desc=f"Summary tree: level {level} clusters",
                unit="cluster",
            ):
                idx = futures_to_idx[future]
                level_summaries[idx] = future.result()
                completed_level += 1
                if completed_level % 5 == 0 or completed_level == len(summary_clusters):
                    tqdm.write(f"Summarized level {level} cluster {completed_level}/{len(summary_clusters)}")

        for i, (cluster_ids, summary) in enumerate(zip(summary_clusters, level_summaries)):
            cache[f"summary_{level}_{i}"] = {
                "text": summary,
                "children": cluster_ids,
                "parent": [],
            }
            for child_id in cluster_ids:
                cache[child_id]["parent"] = f"summary_{level}_{i}"

        new_summary_id_count = len(summary_clusters)
        # update the to_summarize list.
        to_summarize = [f"summary_{level}_{i}" for i in range(new_summary_id_count)]
        level += 1

    # save the cache.
    os.makedirs(cache_folder, exist_ok=True)
    with open(os.path.join(cache_folder, "tree.json"), "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=4)
    build_end_time = time.time()
    return_time = build_end_time - build_start_time

    return cache, return_time


def _find_roots(tree: dict[str, dict]) -> list[str]:
    """Return the ids of root nodes in the summary tree.

    A root is any node that:
    - has children, and
    - either has an empty/None parent field or a parent id that is not present in the tree.
    """
    roots: list[str] = []
    for node_id, node in tree.items():
        children = node.get("children")
        if not children:
            # Leaves are never treated as roots, even if parent metadata is inconsistent.
            continue

        parent = node.get("parent")
        is_no_parent = parent in (None, [], "")
        is_orphan = isinstance(parent, str) and parent not in tree

        if is_no_parent or is_orphan:
            roots.append(node_id)
    return roots


def _build_children_map(tree: dict[str, dict]) -> dict[str, list[str]]:
    """Build a simple node -> children mapping from the cached tree."""
    children_map: dict[str, list[str]] = {}
    for node_id, node in tree.items():
        children = node.get("children") or []
        # Ensure we only keep children that actually exist in the tree.
        children_map[node_id] = [child for child in children if child in tree]
    return children_map


def _assign_positions(
    node_id: str,
    depth: int,
    children_map: dict[str, list[str]],
    pos: dict[str, tuple[float, float]],
    x_counter: list[float],
    vertical_spacing: float = 1.5,
    horizontal_spacing: float = 1.5,
) -> None:
    """Recursively assign 2D positions to nodes for a tidy tree layout.

    Leaves are placed from left to right, and internal nodes are centered
    above their children.
    """
    children = children_map.get(node_id, [])

    if not children:
        # Place leaf at current x position.
        pos[node_id] = (x_counter[0], -depth * vertical_spacing)
        x_counter[0] += horizontal_spacing
        return

    # First place all children.
    for child in children:
        _assign_positions(
            child,
            depth + 1,
            children_map,
            pos,
            x_counter,
            vertical_spacing=vertical_spacing,
            horizontal_spacing=horizontal_spacing,
        )

    # Then center this node above its children.
    child_xs = [pos[child][0] for child in children]
    pos[node_id] = (sum(child_xs) / len(child_xs), -depth * vertical_spacing)


def _pretty_print_tree(
    tree: dict[str, dict],
    node_id: str,
    children_map: dict[str, list[str]],
    indent: str = "",
    is_last: bool = True,
    max_text_len: int = 120,
) -> None:
    """Print a text-based view of the tree with indentation and snippets."""
    prefix = indent + ("└── " if is_last else "├── ")
    node = tree[node_id]
    raw_text = node.get("text", "")
    # Collapse whitespace and show only a short preview.
    normalized = " ".join(str(raw_text).split())
    snippet = shorten(normalized, width=max_text_len, placeholder="…")
    print(f"{prefix}{node_id}: {snippet}")

    children = children_map.get(node_id, [])
    if not children:
        return

    new_indent = indent + ("    " if is_last else "│   ")
    for idx, child_id in enumerate(children):
        _pretty_print_tree(
            tree,
            child_id,
            children_map,
            indent=new_indent,
            is_last=idx == len(children) - 1,
            max_text_len=max_text_len,
        )


def visualize_summary_tree(
    tree: dict[str, dict],
    show_graph: bool = True,
    max_text_len: int = 120,
) -> None:
    """Visualize a cached summary tree both textually and as a plotted graph.

    This function expects a JSON cache in the same format as ``tree.json``:
    node_id -> {\"text\": str, \"children\": list[str] | None, \"parent\": str | list[str] | None}.

    - It first prints a readable, indented text representation of the tree,
      showing each node id and a short snippet of its text.
    - Optionally, it then opens a matplotlib window with a tidy tree layout
      rendered via networkx.

    Args:
        cache_path: Optional path to a JSON cache. Defaults to the standard
            ``tree.json`` under ``cache_folder``.
        show_graph: If True, display a matplotlib figure with the tree.
        max_text_len: Maximum number of characters to show per node in the
            textual tree view.

    """
    if not tree:
        print("Summary tree is empty.")
        return

    roots = _find_roots(tree)
    if not roots:
        print("No roots found in the summary tree; nothing to visualize.")
        return

    children_map = _build_children_map(tree)

    # 1) Textual view.
    print("Summary tree (textual view):")
    for idx, root_id in enumerate(roots):
        _pretty_print_tree(
            tree,
            root_id,
            children_map,
            indent="",
            is_last=idx == len(roots) - 1,
            max_text_len=max_text_len,
        )

    if not show_graph:
        return

    # 2) Graph view with networkx + matplotlib.
    G = nx.DiGraph()
    for node_id, node in tree.items():
        G.add_node(node_id, text=node.get("text", ""))
        for child_id in children_map.get(node_id, []):
            G.add_edge(node_id, child_id)

    pos: dict[str, tuple[float, float]] = {}
    x_counter = [0.0]
    for root_id in roots:
        _assign_positions(root_id, 0, children_map, pos, x_counter)
        # Add a bit of horizontal spacing between disjoint trees.
        x_counter[0] += 1.5

    plt.figure(figsize=(12, 8))
    nx.draw(
        G,
        pos,
        with_labels=False,
        node_size=1500,
        node_color="#D8E6FF",
        edge_color="#888888",
        linewidths=1.0,
        width=1.0,
    )

    # Draw node labels as id + short text snippet for readability.
    labels: dict[str, str] = {}
    for node_id, data in G.nodes(data=True):
        raw_text = data.get("text", "")
        normalized = " ".join(str(raw_text).split())
        snippet = shorten(normalized, width=max_text_len, placeholder="…")
        labels[node_id] = f"{node_id}\n{snippet}"

    nx.draw_networkx_labels(G, pos, labels=labels, font_size=6)

    plt.title("Summary Tree")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    from src.components.chunking import tokenizer_mistral_7b
    from src.components.inference.llm_client import get_default_llm

    llm = get_default_llm()
    tokenizer = tokenizer_mistral_7b()

    # sample_text = [
    #     "John Doe, a software engineer at Google, visited New York last week. ",
    #     "He met with Jane Smith from Microsoft to discuss a potential partnership. ",
    #     "The meeting took place in the Empire State Building.",
    #     "Later, John and Jane attended a tech conference in San Francisco.",
    #     "They were joined by several other professionals from the tech industry, including Alice Johnson from Apple and Bob Brown from Amazon.",
    #     "During the conference, they discussed the latest trends in artificial intelligence and cloud computing.",
    #     "After the conference, John returned to New York while Jane headed back to Seattle.",
    #     "They both looked forward to future collaborations between their companies."
    # ]

    nb_of_lines = 20

    with open("tests/fixtures/bible_extract.txt", encoding="utf-8") as f:
        lines = f.readlines()

    sample_text = []
    for i in range(0, len(lines), nb_of_lines):
        sample_text.append("".join(lines[i : i + nb_of_lines]))

    tree, exectution_time = build_tree(
        text_chunks=sample_text,
        llm=llm,
        tokenizer=tokenizer,
        overlap=10,
        merge_num=3,
        strategy="document",
        recycle_cache=False,
        cache_folder=".cache/cache_build_tree_main",
    )

    print(f"Tree building took {exectution_time} seconds.")
    print(tree)
