"""
extract_graph -- E2graphRAG Indexing Component

Builds a weighted co-occurrence graph over all entities/nouns found in the
text chunks.  Two terms that appear in the same sentence produce an edge;
the edge weight counts how often they co-occur.

Classes (input -> output):

    Extractor (abstract)
        Base class.  Subclasses must implement:
            load_model(language) -> nlp model
            naive_extract_graph(text: str) -> dict with keys:
                "nouns":            list[str]           -- every entity/noun found
                "cooccurrence":     dict[(str,str), int] -- sentence-level pair counts
                "double_nouns":     dict[str, list[str]] -- multi-word name mappings
                "appearance_count": dict[str, int]       -- per-term frequency

    SpacyExtractor(language="en")
        Uses spacy (en_core_web_lg).  Extracts PERSON, ORG, GPE entities
        plus all NOUN/PROPN tokens.  Builds co-occurrence pairs within
        each sentence.

    BERTExtractor(language, ner_model_name, pos_model_name)
        Uses two HuggingFace pipelines (NER + POS).  Splits text into
        sub-chunks of 480 tokens (sliding window, overlap 50) to stay
        within BERT's 512-token limit, then aggregates.

Functions (input -> output):

    build_graph(triplets: list[[str, str, int]]) -> nx.Graph
        Takes a flat list of [node1, node2, weight] triplets, merges
        duplicate edges by summing weights, returns a networkx Graph.

    extract_graph(text: list[str], nlp: Extractor, use_cache) -> ((G, index, appearance_count), time)
        Main entry point.
        Input:  list of text chunks + an Extractor instance.
        Output: a tuple of
            G:                nx.Graph            -- the co-occurrence graph
            index:            dict[str, list[str]] -- entity -> list of leaf ids
                              e.g. {"Apple": ["leaf_10", "leaf_45"]}
            appearance_count: dict[str, int]       -- global term frequencies
                              (also contains per-leaf dicts keyed "leaf_i")
        and the wall-clock extraction time (float, or -1 if loaded from cache).
        Saves graph edges, index, and appearance_count as JSON files.

Data path during indexing:
    1. For each chunk i, call nlp.naive_extract_graph(chunk).
    2. Collect all nouns into the index: noun -> append "leaf_i".
    3. Collect all co-occurrence pairs into a global edge list.
    4. Aggregate appearance counts both per-leaf and globally.
    5. build_graph() merges duplicate edges and returns the final nx.Graph.
    6. Everything is saved to cache_folder/ as JSON.
"""

import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum
from itertools import combinations

import matplotlib.pyplot as plt
import networkx as nx

# import nltk
import spacy
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, pipeline

# Get logger for this module
logger = logging.getLogger(__name__)


class EntityExtractionMethod(Enum):
    """Methods for entity extraction."""

    Spacy = "Spacy"
    BERT_NER_POS = "BERT_NER_POS"


class Extractor:
    """Abstract Extractor class."""

    def __init__(self, language):
        """Define an abstract Extractor class from a language."""
        self.language = language
        self.nlp = self.load_model(language)
        self.method = "Extractor"

    def load_model(self, language):
        """Load the NLP model."""
        raise NotImplementedError("Subclass must implement the load_model method.")

    def __call__(self, text: str):
        """Process the text to extract entities and nouns."""
        raise NotImplementedError("Subclass must implement __call__ method")

    def naive_extract_graph(self, text: str):
        """Extract the entities and nouns (as the nodes of the graph) and their cooccurrence relations (as the edges of the graph) from the text."""
        raise NotImplementedError("Subclass must implement the naive_extract_graph method.")


class SpacyExtractor(Extractor):
    """Spacy based Extractor."""

    def __init__(self, language: str = "en"):
        """Define the SpacyExtractor from a language."""
        super().__init__(language)
        self.nlp = self.load_model(language)
        self.method = "Spacy"

    def load_model(self, language):
        """Load the Spacy model."""
        try:
            nlp = spacy.load("en_core_web_lg")
        except:
            logger.info("Downloading spacy model...")
            spacy.cli.download("en_core_web_lg")  # type: ignore
            nlp = spacy.load("en_core_web_lg")

        return nlp

    def naive_extract_graph(self, text: str):
        """Extract the entities and nouns (as the nodes of the graph) and their cooccurrence relations (as the edges of the graph) from the text."""
        doc = self.nlp(text)

        # noun pairs provide the edge.
        noun_pairs = {}

        # all_nouns saving the nodes.
        all_nouns = set()

        # process the name like John Brown
        double_nouns = {}
        appearance_count = {}

        # TODO: this is sentence co-occurrence; we could consider chunk co-occurent
        for sent in doc.sents:
            sentence_terms = []

            ent_positions = set()
            for ent in sent.ents:
                if ent.label_ == "PERSON":
                    # handle the name like John Brown, John Brown Smith.
                    name_parts = ent.text.split()
                    if len(name_parts) >= 2:
                        for name in name_parts:
                            double_nouns[name] = name_parts
                        sentence_terms.extend(name_parts)
                        for name in name_parts:
                            appearance_count[name] = appearance_count.get(name, 0) + 1
                    else:
                        sentence_terms.append(ent.text)
                        appearance_count[ent.text] = appearance_count.get(ent.text, 0) + 1

                # process the organization or country.
                elif ent.label_ in ["ORG", "GPE"]:
                    sentence_terms.append(ent.text)
                    appearance_count[ent.text] = appearance_count.get(ent.text, 0) + 1
                for token in ent:
                    ent_positions.add(token.i)

            for token in sent:
                if token.i in ent_positions:
                    continue
                if token.pos_ == "NOUN" and token.lemma_.strip():
                    sentence_terms.append(token.lemma_.lower())
                    appearance_count[token.lemma_.lower()] = appearance_count.get(token.lemma_.lower(), 0) + 1
                elif token.pos_ == "PROPN" and token.text.strip():
                    sentence_terms.append(token.lemma_.lower())
                    appearance_count[token.lemma_.lower()] = appearance_count.get(token.lemma_.lower(), 0) + 1
                elif token.pos_ == "PROPN" and token.text.strip():
                    sentence_terms.append(token.text)
                    appearance_count[token.text] = appearance_count.get(token.text, 0) + 1

            all_nouns.update(sentence_terms)

            # Count the cooccurrence of terms
            for i in range(len(sentence_terms)):
                for j in range(i + 1, len(sentence_terms)):
                    term1, term2 = sorted([sentence_terms[i], sentence_terms[j]])
                    pair = (term1, term2)
                    noun_pairs[pair] = noun_pairs.get(pair, 0) + 1

        return {
            "nouns": list(all_nouns),
            "cooccurrence": noun_pairs,
            "double_nouns": double_nouns,
            "appearance_count": appearance_count,
        }

    def __call__(self, text: str):
        """Use the Spacy model to process the text to extract entities and nouns."""
        return self.naive_extract_graph(text)


class BERTExtractor(Extractor):
    """BERT based Extractor."""

    def __init__(
        self,
        language: str = "en",
        ner_model_name="dslim/bert-base-NER",
        pos_model_name="QCRI/bert-base-multilingual-cased-pos-english",
    ):
        """Define the BERTExtractor from a language."""
        self.ner_model_name = ner_model_name
        self.pos_model_name = pos_model_name
        self.tokenizer = AutoTokenizer.from_pretrained("dslim/bert-base-NER")
        super().__init__(language)
        self.nlp_pipelines = self.load_model(language)
        self.method = "BERT_NER_POS"

    def load_model(self, language):
        """Load the BERT model and tokenizer for NER and POS.

        Returns:
            A dictionary containing the NER and POS transformer pipelines.

        """
        if language != "en":
            logger.warning("The current BERT models are primarily for English. Performance may vary.")

        try:
            # NER pipeline
            ner_pipeline = pipeline(
                "ner",
                model=self.ner_model_name,
                tokenizer=self.ner_model_name,
                device=0 if torch.cuda.is_available() else -1,
                grouped_entities=True,
                use_fast=True,
            )
            logger.info(f"BERT NER model '{self.ner_model_name}' loaded successfully.")

            # POS pipeline
            pos_pipeline = pipeline(
                "token-classification",
                model=self.pos_model_name,
                tokenizer=self.pos_model_name,
                device=0 if torch.cuda.is_available() else -1,
                aggregation_strategy="simple",  # Groups sub-tokens (e.g., 'engineer', '##ing')
                use_fast=True,
            )
            logger.info(f"BERT POS model '{self.pos_model_name}' loaded successfully.")

            return {"ner": ner_pipeline, "pos": pos_pipeline}
        except Exception as e:
            logger.error(f"Failed to load BERT models: {e}")
            raise

    def __call__(self, text: str):
        """Use the BERT model to process the text to extract entities and nouns."""
        return self.naive_extract_graph(text)

    def naive_extract_graph(self, text: str):
        """Extract the entities and nouns (as the nodes of the graph) and their cooccurrence relations (as the edges of the graph) from the text.

        The BERT model only process the text within 512 tokens, we split the chunks into smaller sub-chunks and then aggregate the results.
        """
        # aggregate the results.
        all_terms = set()
        appearance_count = {}

        max_length = 480
        overlap = 50

        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        input_ids = inputs["input_ids"][0]

        sub_chunks = []
        start = 0
        # 使用滑动窗口切分input_ids
        while start < len(input_ids):
            end = start + max_length
            sub_chunk_ids = input_ids[start:end]
            # 将切分后的token ids解码回文本
            sub_chunk_text = self.tokenizer.decode(sub_chunk_ids, skip_special_tokens=True)
            sub_chunks.append(sub_chunk_text)
            if end >= len(input_ids):
                break
            start += max_length - overlap

        # --- 对每个子块进行分析并合并结果 ---
        for sub_chunk in sub_chunks:
            ner_results = self.nlp["ner"](sub_chunk)
            pos_results = self.nlp["pos"](sub_chunk)

            for entity in ner_results:
                all_terms.add(entity["word"].strip())

            for token in pos_results:
                if token["entity_group"] in ["NOUN", "PROPN"]:
                    all_terms.add(token["word"].strip())

        noun_pairs = {}
        raise NotImplementedError("nltk support removed for faster code removed BERT support")  #
        # sentences = nltk.sent_tokenize(text)
        sentences = []
        for sentence in sentences:
            sentence_terms = set()
            for term in all_terms:
                if re.search(r"\b" + re.escape(term) + r"\b", sentence, re.IGNORECASE):
                    sentence_terms.add(term)
                    appearance_count[term] = appearance_count.get(term, 0) + 1

            # Count the cooccurrence of terms
            if len(sentence_terms) > 1:
                for pair in combinations(sorted(list(sentence_terms)), 2):
                    key = tuple(pair)
                    noun_pairs[key] = noun_pairs.get(key, 0) + 1

        return {
            "nouns": list(all_terms),
            "cooccurrence": noun_pairs,
            "double_nouns": {},
            "appearance_count": appearance_count,
        }


def build_graph(triplets: list[tuple[str, str, int]]) -> nx.Graph:
    """Build the graph from the triplets, merging weights of duplicate edges.

    Args:
        triplets: List of [node1, node2, weight] List
    Returns:
        NetworkX graph with merged weights

    """
    G = nx.Graph()

    edge_weights = {}
    for n1, n2, weight in triplets:
        edge = tuple(sorted([n1, n2]))
        edge_weights[edge] = edge_weights.get(edge, 0) + weight

    for (n1, n2), weight in edge_weights.items():
        G.add_edge(n1, n2, weight=weight)

    return G


def load_cache(method_name: str, cache_folder: str):
    """Load the cached graph, index, and appearance count from files."""
    graph_file_path = os.path.join(cache_folder, f"graph_{method_name}.json")
    index_file_path = os.path.join(cache_folder, f"index_{method_name}.json")
    appearance_count_file_path = os.path.join(cache_folder, f"appearance_count_{method_name}.json")
    edges = json.load(open(graph_file_path))
    index = json.load(open(index_file_path))
    appearance_count = json.load(open(appearance_count_file_path))
    graph = build_graph(edges)
    return graph, index, appearance_count


def save_graph(result, cache_path: str):
    """Save the graph to a cache file."""
    with open(cache_path, "w") as f:
        json.dump(result, f, indent=4)


def save_index(result, cache_path: str):
    """Save the index to a cache file."""
    with open(cache_path, "w") as f:
        json.dump(result, f, indent=4)


def save_appearance_count(result, cache_path: str):
    """Save the appearance count to a cache file."""
    with open(cache_path, "w") as f:
        json.dump(result, f, indent=4)


def _resolve_extraction_workers(text_count: int, max_workers: int | None) -> int:
    """Resolve number of workers used for graph extraction."""
    if text_count <= 1:
        return 1
    if max_workers is not None:
        return max(1, min(max_workers, text_count))
    workers_env = os.getenv("E2GRAPH_EXTRACT_WORKERS")
    if workers_env:
        try:
            parsed = int(workers_env)
            return max(1, min(parsed, text_count))
        except ValueError:
            logger.warning("Invalid E2GRAPH_EXTRACT_WORKERS value '%s'. Falling back to auto setting.", workers_env)
    cpu_count = os.cpu_count() or 1
    return max(1, min(text_count, min(8, cpu_count)))


def _extract_single_chunk(i: int, chunk: str, nlp: Extractor):
    """Run graph extraction for a single chunk and keep its index."""
    return i, nlp.naive_extract_graph(chunk)


def extract_graph(
    text: list[str],
    nlp: Extractor,
    cache_folder: str,
    use_cache: bool = True,
    max_workers: int | None = None,
    *,
    show_pbar: bool = True,
):
    """Extract the entity graph from the text chunks."""
    extract_start_time = time.time()
    if (
        use_cache
        and os.path.exists(os.path.join(cache_folder, f"graph_{nlp.method}.json"))
        and os.path.exists(os.path.join(cache_folder, f"index_{nlp.method}.json"))
        and os.path.exists(os.path.join(cache_folder, f"appearance_count_{nlp.method}.json"))
    ):
        method_name = nlp.method
        return (
            load_cache(method_name, cache_folder),
            -1,
        )  # en gros si le entity graph existe deja, on le charge et on retourne -1 comme temps d'extraction.
    else:
        graph_file_path = os.path.join(cache_folder, f"graph_{nlp.method}.json")
        index_file_path = os.path.join(cache_folder, f"index_{nlp.method}.json")
        appearance_count_file_path = os.path.join(cache_folder, f"appearance_count_{nlp.method}.json")
        edges = []
        index = {}
        appearance_count = {}
        workers = _resolve_extraction_workers(len(text), max_workers)

        if workers == 1:
            iterator = (
                _extract_single_chunk(i, chunk, nlp)
                for i, chunk in tqdm(
                    list(enumerate(text)),
                    desc=f"Entity extraction ({nlp.method})",
                    unit="chunk",
                    disable=not show_pbar,
                )
            )
        else:
            tqdm.write(f"Extracting {len(text)} chunks with {workers} workers using method {nlp.method}...")
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(_extract_single_chunk, i, chunk, nlp) for i, chunk in enumerate(text)]
                iterator = (
                    future.result()
                    for future in tqdm(
                        as_completed(futures),
                        total=len(futures),
                        desc=f"Entity extraction ({nlp.method})",
                        unit="chunk",
                        disable=not show_pbar,
                    )
                )

        for i, naive_result in iterator:
            if workers == 1 and i % 50 == 1:
                tqdm.write(f"Now extracting chunk {i}/{len(text)} with method {nlp.method}...")
            # not merge the entities.
            appearance_count[f"leaf_{i}"] = naive_result["appearance_count"]

            for noun in naive_result["nouns"]:
                if noun not in index:
                    index[noun] = []
                index[noun].append(f"leaf_{i}")

            for noun, count in naive_result["appearance_count"].items():
                appearance_count[noun] = appearance_count.get(noun, 0) + count

            # add the cooccurrence.
            for pair, weight in naive_result["cooccurrence"].items():
                head, tail = pair
                edges.append([head, tail, weight])
        print("Entity extraction done. Now building the graph...")
        # build the graph.
        G = build_graph(edges)
        # save the graph and index.
        save_graph(edges, graph_file_path)
        save_index(index, index_file_path)
        save_appearance_count(appearance_count, appearance_count_file_path)
        extract_end_time = time.time()
        print(f"Graph extraction and saving done. Time taken: {extract_end_time - extract_start_time} seconds.")
        return (G, index, appearance_count), extract_end_time - extract_start_time


if __name__ == "__main__":
    bert_extractor = BERTExtractor()
    Spacy_extractor = SpacyExtractor()

    sample_text = [
        "John Doe, a software engineer at Google, visited New York last week. ",
        "He met with Jane Smith from Microsoft to discuss a potential partnership. ",
        "The meeting took place in the Empire State Building.",
        "Later, John and Jane attended a tech conference in San Francisco.",
        "They were joined by several other professionals from the tech industry, including Alice Johnson from Apple and Bob Brown from Amazon.",
        "During the conference, they discussed the latest trends in artificial intelligence and cloud computing.",
        "After the conference, John returned to New York while Jane headed back to Seattle.",
        "They both looked forward to future collaborations between their companies.",
    ]

    (G, index, appearance_count), execution_time = extract_graph(
        text=sample_text,
        nlp=bert_extractor,
        cache_folder="cache_extract_graph_main",
        use_cache=False,
    )

    print(f"Graph extraction took {execution_time} seconds.")
    nx.draw(G, with_labels=True)
    plt.show()

    # graph_info_bert = bert_extractor(sample_text)
    # graph_info_spacy = Spacy_extractor(sample_text)

    # import json
    # print("Extracted Information:")
    # print(graph_info_bert)
    # print("\nSpacy Extracted Information:")
    # print(graph_info_spacy)

    # print("\nNouns (Entities and Common Nouns):")
    # print(sorted(graph_info_bert['nouns']))

    # print("\nCo-occurrence Pairs:")
    # for pair, weight in graph_info_bert['cooccurrence'].items():
    #     print(f"- {pair}: {weight} time(s)")
