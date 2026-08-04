"""A scikit-learn transformer interface to ForceAtlas2.

:class:`openFA2.ForceAtlas2` returns a rich :class:`~openFA2.FA2Embedding`
that can keep optimizing itself. Pipelines want a plain array from
``fit_transform`` instead, which is what this wrapper provides; the full
embedding remains available as ``embedding_``.
"""

import numpy as np

import openFA2


class ForceAtlas2(openFA2.ForceAtlas2):
    __doc__ = openFA2.ForceAtlas2.__doc__

    def fit(self, X, y=None):
        """Lay out a graph.

        Parameters
        ----------
        X: Union[SparseMatrix, DenseMatrix]
            The symmetric graph adjacency matrix.

        y: ignored

        """
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        """Lay out a graph and return the node positions.

        Parameters
        ----------
        X: Union[SparseMatrix, DenseMatrix]
            The symmetric graph adjacency matrix.

        y: ignored

        Returns
        -------
        np.ndarray
            The node positions in the embedding space.

        """
        self.embedding_ = super().fit(X)
        return self.embedding_.view(np.ndarray)
