import unittest
import numpy as np
import openFA2.libforceatlas2 as libforceatlas2
from sklearn import datasets, neighbors
import scipy.sparse as sp

from openFA2 import initialization
from openFA2.forceatlas2 import exact_gradient


class MyTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        iris = datasets.load_iris()
        cls.x, cls.y = iris.data, iris.target
        adj: sp.csr_matrix = neighbors.kneighbors_graph(cls.x, n_neighbors=30)
        cls.adj = ((adj + adj.T) > 0).astype(np.float64)
        cls.embedding = initialization.random(cls.adj, random_state=0)
        cls.mass = np.ones(cls.embedding.shape[0])

    def test_gradient_standard(self):
        true_gradient = exact_gradient(self.adj, self.embedding, self.mass)
        true_gradient_cc = libforceatlas2.exact_gradient(
            self.adj.indices.astype(np.int32),
            self.adj.indptr.astype(np.int32),
            self.adj.data.astype(np.float32),
            self.embedding.astype(np.float64),
            self.mass.astype(np.float64),
            2,
            False,
            1,
            False,
            False,
        )
        np.testing.assert_allclose(true_gradient_cc, true_gradient)

    def test_gradient_strong_gravity(self):
        true_gradient = exact_gradient(
            self.adj, self.embedding, self.mass, use_strong_gravity=True
        )
        true_gradient_cc = libforceatlas2.exact_gradient(
            self.adj.indices.astype(np.int32),
            self.adj.indptr.astype(np.int32),
            self.adj.data.astype(np.float32),
            self.embedding.astype(np.float64),
            self.mass.astype(np.float64),
            2,
            False,
            1,
            True,
            False,
        )
        np.testing.assert_allclose(true_gradient_cc, true_gradient)

    def test_gradient_lin_log(self):
        true_gradient = exact_gradient(
            self.adj, self.embedding, self.mass, lin_log=True
        )
        true_gradient_cc = libforceatlas2.exact_gradient(
            self.adj.indices.astype(np.int32),
            self.adj.indptr.astype(np.int32),
            self.adj.data.astype(np.float32),
            self.embedding.astype(np.float64),
            self.mass.astype(np.float64),
            2,
            False,
            1,
            False,
            True,
        )
        np.testing.assert_allclose(true_gradient_cc, true_gradient)

    def test_gradient_dissuade_hubs(self):
        true_gradient = exact_gradient(
            self.adj, self.embedding, 2 * self.mass, dissuade_hubs=True
        )
        true_gradient_cc = libforceatlas2.exact_gradient(
            self.adj.indices.astype(np.int32),
            self.adj.indptr.astype(np.int32),
            self.adj.data.astype(np.float32),
            self.embedding.astype(np.float64),
            2 * self.mass.astype(np.float64),
            2,
            True,
            1,
            False,
            False,
        )
        np.testing.assert_allclose(true_gradient_cc, true_gradient)


if __name__ == "__main__":
    unittest.main()
