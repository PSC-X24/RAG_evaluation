from retrieval import Retriever
from Indexing import main_index

from dotenv import load_dotenv
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import pandas as pd 
import numpy as np
from utils import *
import yaml
import time
import os

def main(
        process : str = "indexing",
        dataset_name : str = "",
    ):
    """
    """
    # Loading API keys
    load_dotenv()
    azure_api_key = os.getenv("AZURE_API_KEY")
    if not azure_api_key:
        raise(Exception("ERROR: AZURE_API_KEY not found in .env"))
    cohere_api_key = os.getenv("COHERE_API_KEY")
    if not cohere_api_key:
        raise(Exception("ERROR: COHERE_API_KEY not found in .env"))

    # Loading config file
    with open(f"config/config_{dataset_name}.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        print(f"🕶️ Config parameters : \n {config}")

    if process == "indexing":
        documents = []

        # Documents index
        index = pd.read_csv(os.path.join("data", dataset_name, 'index.csv'), sep = ',')
        doc_to_index = {}
        for _, row in index.iterrows():
            if not pd.isna(row["title"]):
                doc_to_index[row["title"]] = int(row["id"])

        # Parsing documents
        docs_dir = Path(f"data/{dataset_name}/documents") 
        pdf_paths = list(docs_dir.glob("*.pdf"))
        for file_path in tqdm(pdf_paths, desc="Processing PDFs", total=len(pdf_paths)):
            file_name = file_path.stem 
            id =  str(doc_to_index[file_name])
            document = parse_pdf(str(file_path), id=id, title=file_name, description=file_name)
            documents.append(document)

        config_index = config.get("indexing").copy()
        config_index["API_KEY"] = azure_api_key

        main_index(documents= documents, **config_index)

    elif process == "retrieval":
        config_retrieval = config.get("retrieval").copy()
        config_retrieval["API_KEY"] = azure_api_key
        config_retrieval["COHERE_API_KEY"] = cohere_api_key

        qna_csv = pd.read_csv(os.path.join("data", config_retrieval["dataset_name"], "Q&A.csv"), sep = ',')

        # Initialize Retriever
        retriever = Retriever(**config_retrieval)
        retrieve_time_list = []

        # Retrieval
        for i, row in tqdm(qna_csv.iterrows(), total = len(qna_csv)):
            if (i+1)%10 == 0:
                time.sleep(60)
            if pd.isna(row["Retrieved chunks"]):
                query = f'{row["Question"][:-1]}pour une {row["Produit"]} ?'
                try:
                    possible_docs = [id.strip() for id in row["Possible docs"].split(',')]
                except:
                    possible_docs = None
                print(f"🔧 Processing query number {i+1} ")
                try:
                    retrieved_chunks, retrieve_time = retriever.retrieve(query = query, possible_docs = possible_docs)
                    retrieve_time_list.append(retrieve_time)
                    retrieved_chunks_id = [chunk.metadata["id"] for chunk in retrieved_chunks]

                    qna_csv.at[i, "Retrieved chunks"] = ','.join(retrieved_chunks_id)
                    qna_csv.to_csv(os.path.join("data", config_retrieval["dataset_name"], "Q&A.csv"), index=False)
                    print(f"🎉 Finished processing query in {retrieve_time} seconds.")

                except Exception as e:
                    print(f"❌ Failed to process query : {query} \n Error {e}")

                #time.sleep(30)

        print(f"""
            For {len(retrieve_time_list)} questions:
                -- The mean of time is : {np.mean(retrieve_time_list)} seconds.
                -- The min time is {np.min(retrieve_time_list)} seconds.
                -- The max time is {np.max(retrieve_time_list)} seconds.
                -- Total time is {np.sum(retrieve_time_list)} seconds.
        """)

        # Plot time 
        plt.plot(retrieve_time_list, marker="o")  
        plt.title("Retrieval time plot")
        plt.xlabel("Question id")
        plt.ylabel("Time")
        plt.grid(True)
        plt.show()

    else:
        raise(Exception('Please choose a process between : "indexing" and "retrieval"'))


if __name__ == '__main__':
    dataset_name = "insuranceQA"
    # To index, uncomment : 
    #process = "indexing"
    # To retrieve, uncomment : 
    process = "retrieval"
    main( process = process, dataset_name = dataset_name) 

    

    