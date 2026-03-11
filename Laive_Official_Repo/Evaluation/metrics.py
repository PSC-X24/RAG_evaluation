import numpy as np


def Precision_k(responses : list, truth : list) -> float:
    """
    Implementation of the Precision@k metric for RAG evaluation
    """

    relevant = 0

    for response in responses:
        if response in truth:
            relevant +=1
    
    return relevant/len(responses)


def Recall_k(responses : list, truth : list) -> float:
    """
    Implementation of the Recall@k metric for RAG evaluation
    """

    relevant = 0

    for response in responses:
        if response in truth:
            relevant += 1

    return relevant/len(truth)


def NDCG_k(responses : list, truth : list) -> float:
    """
    Implementation of the NDCG@k metric for RAG evaluation
    """

    dcg = 0
    for i, response in enumerate(responses):
        if response in truth:
            dcg += 1 / np.log2(i + 2)

    return dcg / min(len(truth), len(responses))


def MRR(responses : list, truth : list):
    """
    Implementation of the MRR metric for RAG evaluation
    """
    
    for i in range(len(responses)):
        if responses[i] in truth:
            return 1 / (i+1)
        
    return 0


def HitRate(responses : list, truth : list) -> float:
    """
    Implementation of the MAP metric for RAG evaluation
    """

    for response in responses:
        if response in truth:
            return 1

    return 0 


def MAP(precisions : list) -> float:
    """
    Implementation of the MAP metric for RAG evaluation
    """

    return np.mean(precisions)

