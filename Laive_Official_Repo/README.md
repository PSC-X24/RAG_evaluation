# AdvancedRAG-architecture-implementaion

## 📌 Overview
This repository provides an implementation of **Advanced Retrieval-Augmented Generation (RAG)** architecture.  
It demonstrates how to combine **retrievers** (for document search) and **generators** (for response synthesis) to build scalable, production-ready RAG pipelines.  

The project includes:
- Data preprocessing and indexing
- Retriever and generator modules
- Evaluation scripts
- Example workflows and notebooks

---

## 📂 Repository Structure
- AdvancedRAG-architecture-implementation/
  - Evaluation/ — RAG benchmarks for tests 
    - metrics.py — implementation of all the metrics
    - test_RAG.ipynb — Jupyter Notebook to test RAG architecture on a given Q&A dataset
    - test_apivia.py — Jupyter Notebook to test RAG architecture on apivia Q&A dataset
  - config/ - yaml files for parameters of advanced RAG configuration
    - config_financeQA.yaml — Pipeline config for the quarterly reports dataset
    - config_insuranceQA.yaml — Pipeline config for APIVIA dataset
  - data/
    - dataset_name/
      - description.yaml - Dataset description to construct the documents filter
      - index.csv - A table associating to each document its index
  - src/
    - ECgraph_construction/ - implementation of ECGraph indexing, retrieval and strorage as well as all the used graph functions
    - Document_filtering/ - implementation of the construction and usage of the document filter upon the description given in data/dataset_nam/description.yaml
    - Query_classifier/ - implementation of the LLM agent classifying and decomposing complexe questions
    - Query_preprocessor/ - implementation of the LLM agent rewriting the query in the best matters to the architecture
  - Indexing.py - implementation of the indexing stage
  - Objects.py - Definition of the Document and Document_chunk classes, as well as the LLM container
  - main.py - The main file to index and retrieve using the AdvancedRAG pipeline
 
## 👉🚀 How to Use

## Note de Taha: 
- Pour utiliser ce repo, il faut tout d'abord ajouter un dataset dans le dossier data, les fichiers nécessaires sont :  
    - **index.csv** : un tableau dont les colonnes principales sont id et title.  
    - **Q&A.csv** (supplémentaire) : un tableau contenant les questions avec leurs relevant chunks.  
    - **Dossier documents** : où on met les documents du dataset.  

- Ensuite, il faut ajouter un fichier yaml dans le dossier config portant le nom **config_{dataset_name}** avec dataset name le nom du dataset (comme insuranceQA par exemple). Il faut remplir ce fichier en suivant les deux exemples disponibles (**config_insuranceQA.yaml** et **config_financeQA.yaml**). Un descriptif de chaque attribut est présent dans les docstrings de **Indexing.py** et **retrieval.py**.  

- Quand tout cela est prêt, on peut lancer l'indexation, il suffit d'aller sur le fichier **main.py** et choisir à la fin du document comme valeur de `process = "indexing"`, et en modifiant le nom du dataset_name passé. Ce script va alors :  
  - Créer les ECGraphs de chaque document du dataset. Ils sont stockés dans `Debug/dataset_name/Checkpoints/ECGraph_Checkpoints`.  
  - Créer les faiss index de chaque document du dataset. Ils sont stockés dans `Debug/dataset_name/Checkpoints/dense_index`.  
  - Créer les BM25 de chaque document du dataset. Ils sont stockés dans `Debug/dataset_name/Checkpoints/BM25_Checkpoints`.  
  - Au cas où des dataset_features sont passés dans `config_dataset_name.yaml`, le script va créer aussi un csv nommé `{dataset_name}_description.csv` qui va être mis dans le chemin `data/dataset_name`, et contiendra les attributs extraits pour chaque document.  

- Les checkpoints sont repérés par l'id du document correspondant et qui est tiré depuis **index.csv**.  

- Pour l'étape du retrieval, il faut avoir un fichier **Q&A.csv** avec le code actuel (le fichier doit suivre le format trois colonnes : *Question*, *Relevant Chunks* et *Retrieved Chunks*, cette dernière colonne sera remplie durant le retrieval), ce fichier doit être mis dans le dossier `data/dataset_name`. Ensuite, il faut lancer **main.py** en mettant `process = "retrieval"` et en donnant le bon dataset_name. À la fin de l'exécution, le fichier **Q&A.csv** sera rempli et prêt à être passé dans un outil d'évaluation des métriques, disponible dans le fichier **Evaluation/test_RAG.ipynb** (à modifier selon le cas et le besoin).  

  - **Remarque** : Dans le code actuel, le **main.py** en phase de retrieval, fait un formatage de la question pour ajouter aussi le produit correspondant (cas du dataset apivia). Dans le cas d'un autre dataset, il faut modifier la query passée dans la ligne 75 du code.
