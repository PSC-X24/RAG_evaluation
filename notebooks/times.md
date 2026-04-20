
DenseRAG tests on chunk size 1024

  # Indexing

# Vidore HR:

DenseRAG: 279s

# Vidore Energy:

DenseRAG: 771s

E²G classique: 1103s (environ 1/3 tree 1/3 graph 1/3 embed)
E²G trees: should be ~350s base; document took 546, k-means 1824???, k-clusters 1433, entity 1784, entity-normalized crash at normalizing (array too large for my computer)
  -> à part k-clusters, ils ont tous hit la size limit de cluster
  -> variabilité de l'ordre de 200s pour les calls API

  # Retrieval

# Vidore HR:

DenseRAG: 682s

# Vidore Energy

DenseRAG: 631s

E²G dense retrieval: 624s