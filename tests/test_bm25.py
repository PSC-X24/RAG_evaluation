import json
import operator
from pathlib import Path

import pytest

from src.components.retrieval.bm25.query import QueryProcessor

_REPO_ROOT = Path(__file__).resolve().parent.parent
_QUERIES = _REPO_ROOT / "src" / "datasets" / "queries.json"
_CORPUS = _REPO_ROOT / "src" / "datasets" / "corpus.json"


@pytest.mark.skipif(
    not (_QUERIES.is_file() and _CORPUS.is_file()),
    reason="BM25 fixture JSON not in repo (queries.json / corpus.json)",
)
def test_bm25():
    with open(_QUERIES, encoding="utf-8") as f:
        queries = json.load(f)

    with open(_CORPUS, encoding="utf-8") as f:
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
