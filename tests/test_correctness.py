import unittest

import numpy as np
import scipy.sparse as sp
from sklearn import datasets, neighbors
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

from openFA2 import initialization, forceatlas2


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

    def test_initialization_not_modified(self):
        init = initialization.random(self.adj, random_state=0)
        embedding = forceatlas2(self.adj, init)

        # Ensure the original object is not being modified
        self.assertIsNot(init, embedding)
        self.assertFalse(np.allclose(init, embedding))

    def test_iris_standard(self):
        init = initialization.random(self.adj, random_state=0)
        knn = KNeighborsClassifier(n_neighbors=10)

        # KNN should do poorly on a random initialization
        knn.fit(init, self.y)
        predictions = knn.predict(init)
        self.assertLess(accuracy_score(predictions, self.y), 0.5)

        embedding = forceatlas2(self.adj, init)

        # Similar points should be grouped together, therefore KNN should do well
        knn.fit(embedding, self.y)
        predictions = knn.predict(embedding)
        self.assertGreater(accuracy_score(predictions, self.y), 0.94)

    def test_iris_lin_log(self):
        init = initialization.random(self.adj, random_state=0)
        knn = KNeighborsClassifier(n_neighbors=10)

        # KNN should do poorly on a random initialization
        knn.fit(init, self.y)
        predictions = knn.predict(init)
        self.assertLess(accuracy_score(predictions, self.y), 0.5)

        # Lin-log mode converges more slowly than the standard force model
        embedding = forceatlas2(self.adj, init, lin_log=True, n_iter=300)

        # Similar points should be grouped together, therefore KNN should do well
        knn.fit(embedding, self.y)
        predictions = knn.predict(embedding)
        self.assertGreater(accuracy_score(predictions, self.y), 0.94)

    def test_gravity(self):
        init = initialization.random(self.adj, random_state=0)
        embedding1 = forceatlas2(self.adj, init, gravity=1)
        embedding2 = forceatlas2(self.adj, init, gravity=5)

        # The embedding with stronger gravity should span a smaller space
        self.assertLess(np.max(np.abs(embedding2)), np.max(np.abs(embedding1)))

    def test_strong_gravity(self):
        init = initialization.random(self.adj, random_state=0)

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
