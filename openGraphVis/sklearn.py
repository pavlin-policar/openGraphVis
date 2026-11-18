"""scikit-learn transformer interfaces to the layout algorithms.

The estimators in :mod:`openGraphVis` return a rich
:class:`~openGraphVis.base.LayoutEmbedding` that can keep optimizing itself.
Pipelines want a plain array from ``fit_transform`` instead, which is what
these wrappers provide; the full layout remains available as ``embedding_``.
"""

import numpy as np

import openGraphVis

__all__ = ["ForceAtlas2", "FruchtermanReingold", "YifanHu", "Noack", "SnapTFDP"]


class _TransformerMixin:
    """``fit_transform`` returning coordinates rather than a layout."""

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


class ForceAtlas2(_TransformerMixin, openGraphVis.ForceAtlas2):
    __doc__ = openGraphVis.ForceAtlas2.__doc__


class FruchtermanReingold(_TransformerMixin, openGraphVis.FruchtermanReingold):
    __doc__ = openGraphVis.FruchtermanReingold.__doc__


class YifanHu(_TransformerMixin, openGraphVis.YifanHu):
    __doc__ = openGraphVis.YifanHu.__doc__


class Noack(_TransformerMixin, openGraphVis.Noack):
    __doc__ = openGraphVis.Noack.__doc__


class SnapTFDP(_TransformerMixin, openGraphVis.SnapTFDP):
    __doc__ = openGraphVis.SnapTFDP.__doc__
