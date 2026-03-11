from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
from typing import Dict
from tqdm import tqdm
import pandas as pd
import pickle
import torch
import os
import re

from src.dataset_processing.features_generation import FeatureExtractor
from src.ECGraph_construction.ECGraph import ECGraph
from Objects import Document, DocumentChunk


def main_index(
        API_KEY : str,
        documents : list[Document], 
        dataset_name : str,
        dataset_features : Dict[str, str] = None,
        temperature : float = 0.3,
        embedding_model_name : str = "sentence-transformers/all-MiniLM-L6-v2", 
        language : str = 'ENG',
        log : bool = False
    ) -> None:
    """
        Build and persist the main indexing components required for the retrieval architecture (BM25, FAISS, and ECGraph). 
        Optionally extracts and saves dataset-level features.

        For each document, this function:
            - Chunks the document into smaller segments.
            - Constructs an ECGraph and saves it to disk.
            - Creates BM25 and FAISS indices for retrieval and saves them to disk.
            - Optionally extracts metadata features and saves them in a CSV.

        Args:
            API_KEY (str): API key for the LLM.
            documents (list[Document]): List of `Document` objects to index.
            dataset_name (str): Dataset identifier.
            dataset_features (Dict[str, str], optional): Mapping of dataset features (feature name → description). If provided, enables feature 
                extraction and generates a dataset description CSV. Defaults to None.
            temperature (float, optional): Temperature parameter for the LLM. 
            embedding_model_name (str, optional): HuggingFace embedding model name for FAISS. 
                Defaults to "sentence-transformers/all-MiniLM-L6-v2".
            language (str, optional): Language of the documents ("ENG" or "FR"). Defaults to "ENG".
            log (bool, optional): Whether to log intermediate steps in ECGraph for debugging. Defaults to False.
    """
    
    if dataset_features:
        features_rows = {}
        feature_extractor = FeatureExtractor(
            api_key = API_KEY,
            temperature = temperature,
            language = language)

    embed_model = HuggingFaceEmbeddings(
        model_name=embedding_model_name,
        model_kwargs={'device': "cuda" if torch.cuda.is_available() else "cpu"},
        encode_kwargs={'normalize_embeddings': True}
    )

    for document in tqdm(documents, total=len(documents)):
        print(f"🔧 Processing document : {document.id}")
        try:
            # Chunking
            doc_chunks = DocumentChunk.chunk_document(document)
            doc_langchain_chunks = [chunk.cast_to_langchain() for chunk in doc_chunks]
            print(f"✅ {document.id} : Document chunks are created.")

            # ECGraph creation
            doc_ecgraph = ECGraph(
                chunks = doc_chunks,
                doc_id = document.id,
                dataset_name = dataset_name,
                log = log,
                language = language
            )

            doc_ecgraph.build_ECGraph()
            ec_graph_checkpoints_folder = os.path.join("Debug", dataset_name, "Checkpoints", "ECGraph_Checkpoints")
            doc_ecgraph.save(ec_graph_checkpoints_folder)
            print(f"✅ {document.title} : ECGraph is created and saved.")

            # Generate file features : 
            if dataset_features:
                document_content = '\n'.join([chunk.text_content for chunk in doc_chunks[:2]]) # Do not take all content of the file
                features_rows[document.id] = feature_extractor.extract_features(
                    features_description = dataset_features,
                    document_title = document.title,
                    document_content = document_content 
                )

            # Creating the BM25
            tokenized_corpus = [chunk.page_content.lower().split() for chunk in doc_langchain_chunks]
            doc_bm25 = BM25Okapi(tokenized_corpus)

            # Creating the faiss index for dense retrieval 
            doc_faiss_index = FAISS.from_documents(doc_langchain_chunks, embed_model)

            # Saving the BM25
            bm25_checkpoints_folder = os.path.join("Debug", dataset_name, "Checkpoints", "BM25_Checkpoints")
            os.makedirs(bm25_checkpoints_folder, exist_ok=True)

            with open(os.path.join(bm25_checkpoints_folder, f"bm25_{document.id}.pkl"), "wb") as f:
                pickle.dump({"bm25": doc_bm25, "chunks": doc_langchain_chunks}, f)

            # Saving the faiss index
            denseRAG_checkpoints_folder = os.path.join("Debug", dataset_name, "Checkpoints", "dense_index")
            os.makedirs(denseRAG_checkpoints_folder, exist_ok=True)
            doc_faiss_index.save_local(os.path.join(denseRAG_checkpoints_folder, f"faiss_doc_{document.id}"))
            print(f"✅ {document.title} : BM25 and Faiss indices are created and saved.")

            print(f"✅ Finished processing document : {document.title}")

        except Exception as e:
            print(f"❌ Failed to process document: {document.id}. Error : {e}")

    # Creating the dataset features csv
    if dataset_features:
        dataset_features_csv = pd.DataFrame.from_dict(features_rows, orient='index')
        dataset_features_csv.reset_index(inplace=True)
        dataset_features_csv.rename(columns={'index': 'document_id'}, inplace=True)
        dataset_features_csv = dataset_features_csv.replace("None", pd.NA)

        dataset_features_csv.to_csv(os.path.join("data", dataset_name, f'{dataset_name}_description.csv'), index=False)
        print(f"📊 {dataset_name}: Features dataframe successfully created.")
    

