import json
import os
from itertools import combinations

from Objects import DocumentChunk


class Graph:
    def __init__(self, neighbors: dict = None):
        """
        A graph class representing entities.
        The neighbors dictionary speeds up neighbor lookups.
        """

        self.neighbors = neighbors if neighbors else {}

    def add_chunk_to_g(self, chunk: DocumentChunk, nlp) -> list[str]:
        """
        Add a chunk and its corresponding entities to the graph.

        Args:
            - entities (list): List of entities extracted from the chunk.
            - chunk_id (str): Identifier of the chunk from which the entities were extracted.
        """

        processed_chunk = nlp(chunk.text_content)
        entities = []

        for token in processed_chunk:
            if token.pos_ in ["NOUN", "VERB", "ADJ", "PROPN"] and len(token.text) > 2:
                entity = token.text.lower()
                entities += [entity]

        for entity in entities:
            if entity not in self.neighbors:
                self.neighbors[entity] = []
            self.neighbors[entity].append(chunk.id)

        return entities

    def construct_c_evidence(self, query_entities: list) -> list[str]:
        """
        Constructs the set C_evidence of mutually co-occurring chunks for retrieval (cf. article).

        Args:
            Ph (list): Contains the pairs of query entities whose distance is less than h in the entity graph.
            summary_tree (dict): A dictionary where keys are node IDs and values are the associated nodes (either leaf or internal nodes).
            entity_chunk_correspondence (nx.Graph): A bipartite graph where each entity's neighbors are the chunks in which it appears.
        """

        C_evidence = set()

        for entity1, entity2 in combinations(query_entities, 2):
            common_ids = set(self.neighbors[entity1]) & set(self.neighbors[entity2])
            C_evidence.update(common_ids)

        return C_evidence

    # Backwards-compatible aliases (preserve existing callers)
    add_chunk_to_g_alias = add_chunk_to_g
    construct_c_evidence_alias = construct_c_evidence

    def save_graph_to_json(self, folder_path: str) -> None:
        """
        Saves an instance of Graph to the directory defined by file_path.

        Args:
            - folder_path (str): Directory path where the graph checkpoint will be stored.
        """

        with open(os.path.join(folder_path, "entity_chunk_graph.json"), "w") as f:
            json.dump(self.neighbors, f, indent=2)
