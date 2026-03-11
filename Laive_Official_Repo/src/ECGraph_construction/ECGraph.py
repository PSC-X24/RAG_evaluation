from datetime import datetime
from typing import Dict, List
import pandas as pd
import numpy as np
import joblib
import spacy
import json
import time
import re
import os

from line_profiler import profile

from src.ECGraph_construction.Graphs import Graph
from Objects import DocumentChunk

from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TimeElapsedColumn,
)
from rich.console import Console

console = Console()



class ECGraph:
    """
        Class implementation of the ECGraph structure.

        Args:
            chunks (List[DocumentChunk]): The chunks of the document.
            doc_id (str): The identifier of the document.
            log (bool, optional): Whether to log construction information. Defaults to False.
            language (str, optional): The dataset language, either 'ENG' or 'FR'. Defaults to "ENG".
            dataset_name (str, optional): The name of the dataset (e.g., "insuranceQA").
    """

    def __init__(
        self,
        chunks : List[DocumentChunk] = None,
        doc_id : str = "",
        log : bool = False,
        language : str  = 'ENG',
        dataset_name : str = '',):

        self.dataset_name = dataset_name
        self.log = log
        self.language = language
        
        if self.log:
            self.chunk_log = []
            self.time_log = []

        self.chunks = chunks 
        self.doc_id = doc_id
 
        self.tree: Dict[str, DocumentChunk] = {}
        self.Entity_Chunk_Graph = Graph()      


    def build_ECGraph(self) -> None:    
        """"
            Builds chunk tree and entity-chunk graph in one loop over the document.
        """
        
        self.spacy_model_name =  "en_core_web_md" if self.language == 'ENG' else  "fr_core_news_md"
        self.spacy_nlp = spacy.load(self.spacy_model_name, disable=["parser","ner","lemmatizer","attribute_ruler"])

        # Build leaves and elementary graphs
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            console=console
        ) as progress:
            
            leaf_task = progress.add_task(f"Processing chunks for document {self.doc_id}...", total=len(self.chunks))
            start_time = time.time()
            
            for chunk in self.chunks:
                self.tree[chunk.id] = chunk
                entities = self.Entity_Chunk_Graph.add_chunk_to_G(chunk, nlp = self.spacy_nlp)

                if self.log:
                    self.chunk_log.append({
                        "chunk_id": chunk.id,
                        "context": chunk.context_description,
                        "content" : chunk.text_content,
                        "entities": " -- ".join(entities)
                    })

                progress.advance(leaf_task)

            if self.log:
                self.time_log.append({
                    "step": "chunk_processing + graph construction",
                    "duration_seconds": round(time.time() - start_time, 4),
                    "number_of_entities": len(self.Entity_Chunk_Graph.neighbors)
                })

        # Logging 
        if self.log:
            try:
                safe_id = re.sub(r'[^A-Za-z0-9_-]', '_', self.doc_id.replace(' ', '_'))[:70]
                logs_folder = os.path.join(
                    "Debug",
                    self.dataset_name,
                    "logs", 
                    f"logs_{safe_id}",
                    datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
                )
                os.makedirs(logs_folder, exist_ok=True)

                # Saving The enitity Graph
                self.Entity_Chunk_Graph.save_graph_to_json(folder_path = logs_folder)
                console.log(f"[LOG] Entity-Chunk graph is saved in {logs_folder}")

                # Saving the chunk details (id, context, content, entities)
                chunk_df = pd.DataFrame(self.chunk_log)
                chunk_path = os.path.join(logs_folder, f"chunk_logs_{safe_id}.csv")
                chunk_df.to_csv(chunk_path, index=False)
                console.log(f"[LOG] Chunk details are saved in {chunk_path}")

                # Saving the time taken by different components 
                time_df = pd.DataFrame(self.time_log)
                time_path = os.path.join(logs_folder, f"time_log_{safe_id}.csv")
                time_df.to_csv(time_path, index=False)
                console.log(f"[LOG] Construction time is logged in {time_path}")

            except Exception as e:
                console.log(f"[ERROR] Failed to save logs for document '{self.doc_id}': {e}")
    
    @profile
    def retrieve(
            self, 
            query : str,
            faiss_scores : list, 
            query_entities : list, 
            k : int = 10, 
            log_retrieve : bool = False) -> list:
        """
            Retrieves relevant chunks based on the query.

            Methodology:
                - Use SpaCy to extract entities from the query.
                    - If no entities are found in the entity graph, use a classic RAG pipeline.
                    - Else:
                        - If at least two entities from the query are detected in the query:
                            - Retrieve using C_{evidence} while decreasing h.
                        - Else:
                            - Retrieve using the classical RAG pipeline and rerank using the indices cited in the article.

            Args:
                query (str): The input query.
                faiss_scores (faiss): List[Faiss Document, float] where each document is associated with its score compared to query.
                query_entities (list): Extracted entities from query using spacy.
                k (int, optional): The desired number of chunks to retrieve. Defaults to 10.
                log_retrieve (bool, optional): Whether to log the retrieval path for later analysis. Defaults to False.
        """

        if log_retrieve:
            retrieve_start_time = time.time() 
            res_debug_folder = os.path.join(
                    "Debug",
                    self.dataset_name,
                    "results_debug",
                    f"query_{re.sub(r'[^A-Za-z0-9_-]', '_', query.replace(' ', '_'))[:40]}",
                    datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
                    f"logs_{re.sub(r'[^A-Za-z0-9_-]', '_', self.doc_id.replace(' ', '_'))[:40]}",
                    f"k{k}",)
            
            os.makedirs(res_debug_folder, exist_ok=True)
            debug_result_log = {"query": query, "k": k, "Retrieval time": 0}            

        # Relevant entities to the documents
        intersection = [entity for entity in query_entities if entity in self.Entity_Chunk_Graph.neighbors]
        if log_retrieve:
            debug_result_log['Query entites'] = query_entities
            debug_result_log["Query entities intersection"] = intersection
        
        # Case of no relevant entities : Traditionnal RAG
        if not intersection :
            res =  [chunk for chunk, _ in faiss_scores[:k] ]

            if log_retrieve:
                debug_result_log["Empty intersection"] = {" Retrieved chunks": " -- ".join([chunk.metadata["id"] for chunk in res]) }
                retrieve_end_time = time.time()

        else:
            C_evidence = self.Entity_Chunk_Graph.construct_C_evidence(intersection)

            if log_retrieve:
                debug_result_log["C evidence"] = ' -- '.join(C_evidence)
            
            # Case of no relevant chunks or no relevantly related entities in the query
            if not C_evidence or len(C_evidence) == 0:
                res = [chunk for chunk, _ in faiss_scores[:2*k]]

                if log_retrieve :
                    debug_result_log["Empty C evidence"] = {
                        "2k retrieved chunks" : ' -- '.join([chunk.metadata["id"] for chunk in res]), 
                        }
                    retrieve_end_time = time.time()
            
            # Case of relevant chunks and relevant couples of entities in the query
            else:
                candidate_ids = list(C_evidence) 
                res = [self.tree[id].cast_to_langchain() for id in candidate_ids]

                if log_retrieve:
                    debug_result_log["C evidence non empty"] = {
                        "C evidence Retrieved Chunks": ' -- '.join(candidate_ids),
                    }
                    retrieve_end_time = time.time()

            if log_retrieve:
                debug_result_log["Retrieval time"] = round(retrieve_end_time - retrieve_start_time, 4)
                with open(os.path.join(res_debug_folder, "debug_result.json"), "w", encoding="utf-8") as f:
                    json.dump(debug_result_log, f, indent=2, ensure_ascii=False)
        
        return res

        
    def save(self, path: str) -> None:
        """"
            Saves the ECGraph to the directory defined by the path.

            Args:
                - path (str): Directory path where the ECGraph checkpoint will be stored.
        """

        os.makedirs(path, exist_ok=True)

        safe_id = re.sub(r'[^A-Za-z0-9_-]', '_', self.doc_id.replace(' ', '_'))
        
        joblib.dump({
            "tree" : self.tree,
            "entity_chunk_graph" : self.Entity_Chunk_Graph,
            "language" : self.language,
            "dataset_name" : self.dataset_name
        }, os.path.join(path, f"ecgraph_{safe_id}.pkl"))


    @staticmethod
    def load(path: str, doc_id: str) -> "ECGraph":
        """
            Load an ECGraph checkpoint from the specified directory.

            Args:
                - path (str): Directory path where the ECGraph checkpoint is stored.
                - doc_id (str): Identifier of the document for which the ECGraph should be loaded.
        """

        safe_id = re.sub(r'[^A-Za-z0-9_-]', '_', doc_id.replace(' ', '_'))
        data = joblib.load(os.path.join(path, f"ecgraph_{safe_id}.pkl"))

        ecg = ECGraph(
            doc_id = doc_id,
            language=data["language"],
            dataset_name=data["dataset_name"],
        )

        ecg.tree = data["tree"]
        ecg.Entity_Chunk_Graph = data["entity_chunk_graph"]

        return ecg

