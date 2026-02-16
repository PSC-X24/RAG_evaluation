from src.pipelines.BM25.query import QueryProcessor
import operator
import json


def test_bm25():
    with open("src/datasets/queries.json", "r", encoding="utf-8") as f:
        queries = json.load(f)

    with open("src/datasets/corpus.json", "r", encoding="utf-8") as f:
        corpus = json.load(f)

    proc = QueryProcessor(queries, corpus)
    results = proc.run()
    qid = 0
    for result in results:
        sorted_x = sorted(result.items(), key=operator.itemgetter(1))
        sorted_x.reverse()
        index = 0
        for i in sorted_x[:100]:
            tmp = (qid, i[0], index, i[1])
            print("{:>1}\tQ0\t{:>4}\t{:>2}\t{:>12}\tNH-BM25".format(*tmp))
            index += 1
        qid += 1


if __name__ == "__main__":
    test_bm25()
