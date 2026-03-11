from concurrent.futures import ThreadPoolExecutor, as_completed
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from sentence_transformers import CrossEncoder
from dotenv import load_dotenv
from datetime import date
import pandas as pd
import numpy as np 
import cohere
import pickle
import json
import torch
import time
import yaml
import spacy
import sys
import os

from line_profiler import profile

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.document_filtering.documents_filtering import DocumentFilter
from src.query_preprocessor.query_preprocessor import QueryProcessor
from src.query_classifier.Classifier import QueryClassifier
from src.ECGraph_construction.ECGraph import ECGraph
from utils import sanitize_filename



class Retriever:
    """
    Initialize a `Retriever` object that performs a hybrid retrieval pipeline 
    (FAISS dense retrieval + BM25 + ECGraph), with optional preprocessing, 
    query classification, and parallel execution.

    Args:
        - API_KEY (str): API key for the LLMs.
        - COHERE_API_KEY (str): API key for the Cohere client (used for reranking).
        - dataset_name (str): Name of the dataset. 
        - k (int): Number of relevant chunks to return.
        - embedding_model_name (str, optional): HuggingFace embedding model name for dense retrieval (FAISS). 
            Default is "sentence-transformers/all-MiniLM-L6-v2".
        - encoder_model_name (str, optional): Cross-encoder model name for re-ranking chunks in ECGraph. 
            Default is "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1".
        - temperature (float, optional): Temperature for LLM calls.
        - dataset_features (dict, optional): Mapping of dataset attributes (feature → description). Enables document filtering if provided.
        - dataset_description (str, optional): High-level description of the dataset, used by the query classifier.
        - language (str, optional): Language of the dataset ("FR" or "ENG"). Default is "ENG".
        - alpha (float, optional): Weighting coefficient between FAISS dense scores and BM25 scores during fusion.
        - log_retrieve (bool, optional): Whether to log detailed retrieval steps. Default is False.
        - log_cgraph_retrieve (bool, optional): Whether to log detailed steps of the ECGraph retrieval process. Default is False.
        - USE_PARALLEL_COMPUTING (bool, optional): If True, subqueries are processed in parallel with ThreadPoolExecutor. Default is False.
        - USE_PREPROCESSOR (bool, optional): Whether to enable the query preprocessing module. Default is False.
        - USE_CLASSIFIER (bool, optional): Whether to enable query classification and decomposition for complex queries. Default is False.
        - USE_ECGRAPH (bool, optional): Whether to enable ECGraph-based retrieval. Default is True.
        - USE_FUSION_RAG (bool, optional): Whether to enable hybrid retrieval (BM25 + FAISS). Default is True.
    """
    @profile
    def __init__(
        self,
        API_KEY : str,
        COHERE_API_KEY : str,
        dataset_name: str,
        k: int, 
        embedding_model_name : str = "sentence-transformers/all-MiniLM-L6-v2",
        encoder_model_name: str = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1', 
        temperature : float = 0.7, 
        dataset_features: dict = None,
        dataset_description : str = '',
        language : str = "ENG",
        alpha: float = 0.5,
        log_retrieve: bool = False,
        log_ecgraph_retrieve: bool = False,
        USE_PARALLEL_COMPUTING: bool = False,
        USE_PREPROCESSOR: bool = False,
        USE_CLASSIFIER: bool = False,
        USE_ECGRAPH: bool = True,
        USE_FUSION_RAG: bool = True,
    ):
        start_time = time.time()
        self.k = k
        self.api_key = API_KEY
        self.alpha = alpha
        self.epsilon = 1e-8
        self.log_retrieve = log_retrieve
        self.log_ecgraph_retrieve = log_ecgraph_retrieve
        self.USE_PARALLEL_COMPUTING = USE_PARALLEL_COMPUTING
        self.USE_PREPROCESSOR = USE_PREPROCESSOR
        self.USE_CLASSIFIER = USE_CLASSIFIER
        self.USE_FILTER = True if dataset_features else False
        self.USE_ECGRAPH = USE_ECGRAPH
        self.USE_FUSION_RAG = USE_FUSION_RAG

        # Initialize the preprocessor and the classfier
        if USE_PREPROCESSOR:
            self.query_preprocessor =  QueryProcessor(
                api_key = API_KEY, 
                temperature = temperature, 
                language = language
            )
        if self.USE_CLASSIFIER:
            self.query_classifier = QueryClassifier(
                api_key = API_KEY, 
                temperature = temperature, 
                language = language, 
                dataset_description = dataset_description
            )

        # Initialize the Docs Filter
        if self.USE_FILTER:
            self.docs_data = pd.read_csv(os.path.join("data", dataset_name, f'{dataset_name}_description.csv'), sep = ',')
            self.docs_filter = DocumentFilter(
                    api_key = API_KEY, 
                    docs_data = self.docs_data, 
                    dataset_name = dataset_name, 
                    attributes_description = dataset_features,
                    temperature = temperature,
                    language = language
                )
        
        # Documents index
        index = pd.read_csv(os.path.join("data", dataset_name, 'index.csv'), sep = ',')
        self.doc_to_index = {}
        for _, row in index.iterrows():
            if not pd.isna(row["title"]):
                self.doc_to_index[row["title"]] = str(int(row["id"]))
        
        # Initialize The embedder + Cross-Encoder + Cohere Reranker: 
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embed_model = HuggingFaceEmbeddings(model_name=embedding_model_name)
        self.cross_encoder = CrossEncoder(
            encoder_model_name,
            device=device,                      
            model_kwargs={
                "torch_dtype": torch.float16    
            } if device == "cuda" else {}
        )
        self.cohere_model = cohere.Client(COHERE_API_KEY)
        if self.USE_ECGRAPH:
            spacy_model_name =  "en_core_web_md" if language == 'ENG' else  "fr_core_news_md"
            self.spacy_nlp = spacy.load(spacy_model_name, disable=["parser","ner","lemmatizer","attribute_ruler"])

        self.checkpoints_folder = {
            "ECGraph": os.path.join("Debug", dataset_name, "Checkpoints", "ECGraph_Checkpoints"),
            "BM25": os.path.join("Debug", dataset_name, "Checkpoints", "BM25_Checkpoints"),
            "Dense Retrieval": os.path.join("Debug", dataset_name, "Checkpoints", "dense_index")
        }

        # Loading ECGraphs
        if self.USE_ECGRAPH:
            self.ecgraph_checkpoints = {}
            for doc_id in self.doc_to_index.values():
                try:
                    self.ecgraph_checkpoints[doc_id] = ECGraph.load(self.checkpoints_folder["ECGraph"], doc_id)
                except:
                    print(f"Failed to load ECgraph for document id {doc_id}")

        # Loading BM25
        self.bm25_checkpoints = {}
        for doc_id in self.doc_to_index.values():
            try:
                with open(os.path.join(self.checkpoints_folder["BM25"], f"bm25_{doc_id}.pkl"), "rb") as f:
                    self.bm25_checkpoints[doc_id] = pickle.load(f)
            except:
                print(f"Failed to load BM25 for document id {doc_id}")

        # Loading FAISS
        self.faiss_checkpoints = {}
        for doc_id in self.doc_to_index.values():
            try:
                self.faiss_checkpoints[doc_id] = FAISS.load_local(
                        os.path.join(self.checkpoints_folder["Dense Retrieval"], f"faiss_doc_{doc_id}"),
                        self.embed_model,
                        allow_dangerous_deserialization=True)
            except:
                print(f"Failed to load FAISS for document id {doc_id}")

        self.res_folder = os.path.join("Debug", dataset_name, "results", "Retriever", date.today().isoformat())
        os.makedirs(self.res_folder, exist_ok=True)

        print(f"✅ The Retriever is initialized in {round(time.time() - start_time, 4)} seconds.")

 
    @profile
    def retrieve(self, query: str, possible_docs: list = None) -> tuple[list, float]: 
        """
        Retrieve the top-k relevant chunks for a given query using a hybrid retrieval pipeline (BM25 + FAISS + optional ECGraph), 
        with optional preprocessing, classification, and filtering.

        Args:
            query (str): The input query string.
            possible_docs (list[str], optional): A list of document IDs that restricts 
                the retrieval scope to a predefined subset of documents. 
                If None, retrieval is performed over all available documents. 
                Defaults to None.

        Returns:
            tuple[list, float]: 
                - list: The top-k retrieved chunks (Faiss Document objects), ranked by relevance.  
                - float: The total execution time of the retrieval process (in seconds).
        """
        retrieval_start = time.time()
        print(f"🚀 Starting retrieval for query : {query}")

        # Query preprocessing
        if self.USE_PREPROCESSOR:
            initial_query = query
            query = self.query_preprocessor.process_query(query)
            print(f'🚦 Processed query : {query}')
            if self.log_retrieve:
                preprocesing_time = round(time.time() - retrieval_start, 4)

        # Filtering
        if possible_docs : 
            filtered_docs = possible_docs
            self.USE_FILTER = False
        else:
            if self.USE_FILTER:
                if self.log_retrieve:
                    filtering_start = time.time()
                filters, filtered_docs = self.docs_filter.filter(query)
                print(f'📁 Filtering completed: searching within {len(filtered_docs)} out of {len(self.docs_data)} documents.')
                if self.log_retrieve:
                    filtering_time = round(time.time() - filtering_start, 4) 
            else: 
                filtered_docs = list(self.doc_to_index.keys())

        # Query classification
        if self.USE_CLASSIFIER:
            if self.log_retrieve:
                classifying_start = time.time()
            subqueries = self.query_classifier.classify_and_decompose(query)
            if self.log_retrieve: 
                classifying_time = time.time() - classifying_start
        else :
            subqueries = [query]
        refiltering = False if len(subqueries) == 1 or possible_docs else True

        # Logging
        if self.log_retrieve:
            log_entry = {
                "Question": initial_query if self.USE_PREPROCESSOR else query,
                "Retrieval Time": 0,
                "Final Retrieved Chunks": [],
                "Processing time": preprocesing_time if self.USE_PREPROCESSOR else "PREPROCESOR NOT USED",
                "Generating filters time": filtering_time if self.USE_FILTER else "FILTER NOT USED",
                "Classifying time":  classifying_time if  self.USE_CLASSIFIER else "CLASSIFIER NOT USED",
                "Preprocessed Query": query if self.USE_PREPROCESSOR else "PREPROCESOR NOT USED",
                "Filtered Documents": filtered_docs,
                "Filters": filters if self.USE_FILTER else "FILTER NOT USED",
                "Subqueries": subqueries if self.USE_CLASSIFIER else "CLASSIFIER NOT USED",
                "Subquery Retrievals": [],
            }

        # Processing subqueries
        fusion_res = []
        if self.USE_PARALLEL_COMPUTING and len(subqueries) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(subqueries))) as executor:
                futures = {
                    executor.submit(
                        self.process_subquery,
                        query=query,
                        subquery=subq,
                        possible_docs=filtered_docs,
                        refiltering=refiltering
                    ): subq for subq in subqueries
                }
                for future in as_completed(futures):
                    res, sublog = future.result()
                    fusion_res.extend(res)
                    if self.log_retrieve:
                        log_entry["Subquery Retrievals"].append(sublog)
        else:
            for subquery in subqueries:
                res, sublog = self.process_subquery(
                    query = query, 
                    subquery = subquery, 
                    possible_docs = filtered_docs, 
                    refiltering = refiltering
                )
                fusion_res.extend(res)
                if self.log_retrieve:
                    log_entry["Subquery Retrievals"].append(sublog)
        
        # Sorting subqueries results
        retrieved_chunks_context = set()
        final_res = []
        for (chunk, score) in fusion_res:
            if chunk.metadata["id"] not in retrieved_chunks_context:    
                final_res.append((chunk, score))
                retrieved_chunks_context.add(chunk.metadata["id"])
        final_res.sort(key= lambda x: x[1], reverse=True)
        res = [chunk for chunk, _ in final_res[:self.k]]

        # Saving retrieve process
        if self.log_retrieve:
            log_entry["Final Retrieved Chunks"] = [{"id": chunk.metadata["id"], "score": score} for chunk, score in final_res[:self.k]]
            log_entry["Retrieval Time"] = round(time.time() - retrieval_start, 4)

            filename = sanitize_filename(query) + ".json"
            filepath = os.path.join(self.res_folder, filename)
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(log_entry, f, indent=2, ensure_ascii=False)
        
        total_time = round(time.time() - retrieval_start, 4)
        return res, total_time


    @profile
    def process_subquery(
        self,
        query: str,
        subquery: str,
        possible_docs: list[str],
        refiltering: bool
    ):
        """
        Process a subquery as part of the overall retrieval pipeline.  
        If the input query is simple, this function directly processes the original query.

        Args:
            query (str): The original user query.
            subquery (str): The current subquery to process. If the query was not decomposed, this will be the same as `query`.
            possible_docs (list[str]): List of candidate document IDs to search within.
            refiltering (bool): Whether to apply an additional filtering step for this subquery (True when multiple subqueries are present).

        Returns:
            tuple[list, dict]:
                - list: Retrieved chunks (Document objects) ranked by relevance.  
                - dict: A structured log of the retrieval process (empty if logging is disabled).
        """

        print(f'🔧 Processing subquery: {subquery}')
        #try:
        if self.log_retrieve:
            process_subquery_start = time.time()
            sublog = {
                "Subquery": subquery,
                "Retrieved Chunks": [],
                "Fusion Chunks": [],
                "Retrieved ECGraph Chunks": [],
            }
        
        # Generating filters for subquery
        if refiltering and self.USE_FILTER:
            filters, relevant_docs = self.docs_filter.filter(subquery)
            if self.log_retrieve:
                sublog["Filtered Documents For Subquery"] =  relevant_docs
                sublog["Filters for Subquery"] = filters
            relevant_docs = possible_docs if len(relevant_docs) == 0 else [doc_id for doc_id in relevant_docs if doc_id in possible_docs]
        else: 
            relevant_docs = possible_docs

        if self.log_retrieve:
            sublog["Kept Documents for subquery"] = relevant_docs

        ecgraph_retrieved_chunks = []
        fusion_retrieved_chunks = []

        # Extracting entities 
        if self.USE_ECGRAPH:
            extracted_subquery = self.spacy_nlp(subquery)
            query_entities = list()
            for token in extracted_subquery:
                if token.pos_ in ["NOUN", "VERB","ADJ","PROPN"] and len(token.text) > 2:
                    query_entities += [token.text.lower()]

        for doc_title in relevant_docs:
            # doc_id = str(doc_title)
            try:
                doc_id = str(self.doc_to_index[doc_title])

                # Retrieving chunks via BM25 and dense retrieval 
                data = self.bm25_checkpoints[doc_id]         
                doc_bm25 = data["bm25"]
                doc_chunks = data["chunks"]

                if self.USE_FUSION_RAG:
                    tokenized_query = subquery.lower().split()
                    bm25_scores = doc_bm25.get_scores(tokenized_query)
                    bm25_scores = (bm25_scores - np.min(bm25_scores)) / (np.max(bm25_scores) -  np.min(bm25_scores) + self.epsilon)

                doc_faiss_index = self.faiss_checkpoints[doc_id]
                dense_raw = doc_faiss_index.similarity_search_with_score(subquery, k=len(doc_chunks))

                if self.USE_FUSION_RAG:
                    dense_scores = np.zeros(len(doc_chunks))
                    for doc, score in dense_raw:
                        chunk_idx = int(doc.metadata["id"].split(".")[1]) - 1
                        dense_scores[chunk_idx] = score
                    dense_scores = 1 - (dense_scores - np.min(dense_scores)) / (np.max(dense_scores) - np.min(dense_scores) + self.epsilon)

                    combined_scores = self.alpha * dense_scores + (1-self.alpha) * bm25_scores
                    sorted_indices = np.argsort(combined_scores)[::-1][:min(self.k, len(combined_scores))]

                    fusion_retrieved_chunks += [(doc_chunks[i], combined_scores[i]) for i in sorted_indices]

                # Retrieving chunks via ECGraph
                if self.USE_ECGRAPH:
                    ecGraph = self.ecgraph_checkpoints[doc_id]
                    ecgraph_retrieved_chunks += ecGraph.retrieve(
                        query = subquery, 
                        faiss_scores = dense_raw, 
                        query_entities = query_entities, 
                        k = self.k, 
                        log_retrieve = self.log_ecgraph_retrieve
                    )

            except Exception as e :
                    print(f'Failed to retrieve from document_id : {doc_id}. Error : {e}') 
                     
        # Ranking ECgraph chunks via CrossEncoder
        pairs = [(query, chunk.page_content) for chunk in ecgraph_retrieved_chunks]
        scores = self.cross_encoder.predict(pairs, batch_size=64, show_progress_bar=False)
        scored_chunks = list(zip(ecgraph_retrieved_chunks, map(float, scores)))
        ecgraph_retrieved_chunks = scored_chunks

        ecgraph_retrieved_chunks.sort(key=lambda x: x[1], reverse=True)
        fusion_retrieved_chunks.sort(key=lambda x: x[1], reverse=True)
        
        if self.log_retrieve:
            sublog["Fusion Chunks"] = [{"id":chunk.metadata["id"], "score": score} for chunk, score in fusion_retrieved_chunks]
            sublog["Retrieved ECGraph Chunks"] = [{"id":chunk.metadata["id"], "score": score} for chunk, score in ecgraph_retrieved_chunks]

        ecgraph_chunks = [ chunk for (chunk, _) in ecgraph_retrieved_chunks[:self.k] ]
        fusion_chunks = [ chunk for (chunk, _) in fusion_retrieved_chunks[:self.k] ]

        # Reranking chunks with Cohere
        retrieved_docs_context = set()
        kept_chunks = []
        for chunk in (ecgraph_chunks + fusion_chunks):
            if chunk.metadata["id"] not in retrieved_docs_context : 
                retrieved_docs_context.add(chunk.metadata["id"])
                kept_chunks.append(chunk)

        returned_chunks = self.cohere_model.rerank(
            query=query,
            documents=[chunk.page_content for chunk in kept_chunks],
            top_n=self.k,
            model="rerank-v3.5"
        )
        print(f"✅ Reranking done with Cohere of {len(kept_chunks)} documents for subquery : {subquery}")

        final_res = [(kept_chunks[res.index], res.relevance_score) for res in returned_chunks.results]

        if self.log_retrieve:
            sublog["Retrieved Chunks"] = [{"id":chunk.metadata["id"], "score": score} for chunk, score in final_res]
            process_subquery_end = time.time()
            sublog["Process Subquery time"] = round(process_subquery_end - process_subquery_start, 4)
            return final_res, sublog

        return final_res, {}
        
        # except Exception as e :
        #      print(f"❌ Failed to answer subquery : {subquery}, error : {e}")
        #      return  [], {}


if __name__ == "__main__":

    load_dotenv()

    azure_api_key = os.getenv("AZURE_API_KEY")
    cohere_api_key = os.getenv("COHERE_API_KEY")
    
    if not azure_api_key:
        raise(Exception("ERROR: AZURE_API_KEY not found in .env"))
    
    with open("config/config_insuranceQA.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f).get("retrieval").copy()

    config["API_KEY"] = azure_api_key
    config["COHERE_API_KEY"] = cohere_api_key

    retriever = Retriever(**config)

    query = "Si je dois être hospitalisé, quelle est la prise en charge pour une chambre particulière dans les différentes formules de garantie HCR, de la HCR1 à la HCR4 pour une CCN HCR?"

    res, total_time = retriever.retrieve(query)
    ids = [chunk.metadata["id"] for chunk in res]
    print(f"Total time is {total_time} seconds.\nFinal results: {ids}")