"""Layout quality on the iris KNN graph.

A ForceAtlas2 layout of a KNN graph should place neighbours in the graph
near one another in the plane, so a KNN classifier fit on the embedding
recovers the class labels. The random initialization it starts from carries
no class structure at all, which each test asserts before optimizing: the
accuracy threshold only means something if the starting point fails it.
"""

import unittest

import numpy as np
import scipy.sparse as sp
from sklearn import datasets, neighbors
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

from openGraphVis import ForceAtlas2, forceatlas2, initialization


def plot_embedding(embedding, ys):
    """Plot the embedding to facilitate debugging."""
    import matplotlib.pyplot as plt
    import pandas as pd

    y = pd.Series(ys).astype("category").cat.codes
    plt.scatter(embedding[:, 0], embedding[:, 1], c=y, s=20)
    plt.show()


class TestFA2CorrectnessSparseAdjMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        iris = datasets.load_iris()
        cls.x, cls.y = iris.data, iris.target
        adj: sp.csr_matrix = neighbors.kneighbors_graph(cls.x, n_neighbors=30)
        cls.adj = ((adj + adj.T) > 0).astype(np.float64)

    def knn_accuracy(self, embedding):
        knn = KNeighborsClassifier(n_neighbors=10)
        knn.fit(embedding, self.y)
        return accuracy_score(knn.predict(embedding), self.y)

    def test_initialization_not_modified(self):
        init = initialization.random(self.adj.shape[0], random_state=0)
        original = np.copy(init)
        embedding = forceatlas2(self.adj, init)

        # Ensure the original object is not being modified
        self.assertIsNot(init, embedding)
        self.assertFalse(np.allclose(init, embedding))
        np.testing.assert_array_equal(init, original)

    def test_iris_standard(self):
        init = initialization.random(self.adj.shape[0], random_state=0)

        # KNN should do poorly on a random initialization
        self.assertLess(self.knn_accuracy(init), 0.5)

        embedding = forceatlas2(self.adj, init)

        # Similar points should be grouped together, therefore KNN should do well
        self.assertGreater(self.knn_accuracy(embedding), 0.94)

    def test_iris_standard_estimator(self):
        init = initialization.random(self.adj.shape[0], random_state=0)

        # KNN should do poorly on a random initialization
        self.assertLess(self.knn_accuracy(init), 0.5)

        embedding = ForceAtlas2().fit(self.adj, initialization=init)

        # Similar points should be grouped together, therefore KNN should do well
        self.assertGreater(self.knn_accuracy(embedding), 0.94)

    def test_iris_chained_optimization(self):
        init = initialization.random(self.adj.shape[0], random_state=0)

        # Splitting a run in two continues the adaptive speed across the
        # split, so the layout must be as good as running it in one go
        partial = ForceAtlas2(n_iter=50).fit(self.adj, initialization=init)
        embedding = partial.optimize(50)

        self.assertGreater(self.knn_accuracy(embedding), 0.94)

    def test_iris_lin_log(self):
        init = initialization.random(self.adj.shape[0], random_state=0)

        # KNN should do poorly on a random initialization
        self.assertLess(self.knn_accuracy(init), 0.5)

        # Lin-log reaches its plateau within the same iteration budget as the
        # standard force model; past it the layout only keeps spreading out
        embedding = forceatlas2(self.adj, init, lin_log=True, n_iter=100)

        # Similar points should be grouped together, therefore KNN should do well
        self.assertGreater(self.knn_accuracy(embedding), 0.94)

    def test_gravity(self):
        init = initialization.random(self.adj.shape[0], random_state=0)
        embedding1 = forceatlas2(self.adj, init, gravity=1)
        embedding2 = forceatlas2(self.adj, init, gravity=5)

        # The embedding with stronger gravity should span a smaller space
        self.assertLess(np.max(np.abs(embedding2)), np.max(np.abs(embedding1)))

    def test_strong_gravity(self):
        init = initialization.random(self.adj.shape[0], random_state=0)

        embedding1 = forceatlas2(self.adj, init, use_strong_gravity=False)
        # Strong gravity requires ~750 iterations to converge on iris, but we're
        # not really testing that here
        embedding2 = forceatlas2(self.adj, init, use_strong_gravity=True)

        # The embedding with stronger gravity should span a smaller space
        self.assertLess(np.max(np.abs(embedding2)), np.max(np.abs(embedding1)))


class TestFA2CorrectnessDenseAdjMatrix(TestFA2CorrectnessSparseAdjMatrix):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.adj = cls.adj.toarray()


if __name__ == "__main__":
    unittest.main()
