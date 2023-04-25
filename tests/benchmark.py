import gzip
import pickle

import numpy as np
import scipy.sparse as sp

import openTSNE.nearest_neighbors
from openTSNE.utils import Timer
import openFA2

with Timer("Loading data...", verbose=True):
    with gzip.open("/Users/Pavlin/Dev/openTSNE/benchmarks/data/macosko_2015.pkl.gz", "rb") as f:
        data = pickle.load(f)

x = data["pca_50"]
y, cluster_ids = data["CellType1"], data["CellType2"]

np.random.seed(0)
sample_idx = np.random.choice(x.shape[0], replace=False, size=50)
x, y = x[sample_idx], y[sample_idx]

n_samples, n_dims = x.shape
k_neighbors = 30

with Timer("Finding nearest neighbors", verbose=True):
    knn = openTSNE.nearest_neighbors.Annoy(x, k_neighbors, metric="cosine")
    neighbors, distances = knn.build()

    # Construct the KNNG adjacency matrix
dist = sp.csr_matrix(
    (
        distances.ravel(),
        neighbors.ravel(),
        range(0, n_samples * k_neighbors + 1, k_neighbors),
    ),
    shape=(n_samples, n_samples),
    dtype=np.float64,
)
# Convert the weighted, directed KNNG into an undirected, undweighted
# adjacency matrix
adj = (dist.T + dist) > 0

# beta = 0.5
# sim = dist.copy()
# sim.data = np.exp(-beta * sim.data)
#
# adj = sim.T + sim

nn = (dist.T + dist > 0).tocsr()
lines = set()
lws = []
idx = list(range(n_samples))
for i, row in zip(idx, nn):
    idx_ = np.argsort(row.data)[::-1]
    for j_, j in enumerate(row.indices[idx_]):
        if i == j:
            continue
        if frozenset((i, idx[j])) not in lines:
            lines.add(frozenset((i, idx[j])))
            lws.append(row.data[j_])
lines = list(map(list, lines))
lws = np.array(lws)

init = openFA2.initialization.random(sp.csr_matrix(adj > 0, dtype=np.float64), random_state=0)

with Timer("Running ForceAtlas2", verbose=True):
    embedding = openFA2.forceatlas2(adj, init, n_iter=100, n_jobs=4, use_cpp=True, use_bh=True, theta=0)
