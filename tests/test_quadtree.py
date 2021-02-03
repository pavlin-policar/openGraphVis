import unittest
from openFA2.libforceatlas2 import Node


import numpy as np


def plot_tree(node, data):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111)

    centers = []
    _add_patch(ax, node, centers)
    centers = np.array(centers)

    plt.scatter(data[:, 0], data[:, 1], s=20)
    plt.scatter(centers[:, 0], centers[:, 1], edgecolors="r", facecolors="none",
                s=10, linewidths=1)

    # plt.savefig("quadtree.png", dpi=80, rasterize=True, transparent=True, bbox_inches="tight")
    plt.show()


def _add_patch(ax, node, centers):
    import matplotlib.patches as patches
    min_bounds = np.asarray(node.center) - node.length / 2
    ax.add_patch(patches.Rectangle(min_bounds, node.length, node.length, fill=False))

    if not node.is_leaf:
        for child in node.children:
            _add_patch(ax, child, centers)

    if node.num_points > 0:
        centers.append(node.center_of_mass)


class TestQuadTree(unittest.TestCase):
    def test_quad_tree_init_works(self):
        node = Node([0, 0], 5)
        self.assertEqual(node.center, [0, 0])
        self.assertEqual(node.length, 5)
        self.assertEqual(node.is_leaf, True)

    def test_adding_one_point_to_leaf(self):
        node = Node([0, 0], 5)
        node.add_point([2.1, 2.1])

        self.assertEqual(node.center_of_mass, [2.1, 2.1])
        self.assertEqual(node.is_leaf, True)

    def test_adding_two_points_to_leaf(self):
        node = Node([0, 0], 4)

        node.add_point([1, 0.5])
        node.add_point([-1, 0.5])

        self.assertEqual(node.num_points, 2)
        self.assertEqual(node.center_of_mass, [0, 0.5])
        self.assertEqual(node.center, [0, 0])

        # Check top-left quadrant
        self.assertIsNotNone(node.children[2])
        self.assertEqual(node.children[2].num_points, 1)
        self.assertEqual(node.children[2].center, [-1, 1])
        self.assertEqual(node.children[2].center_of_mass, [-1, 0.5])

        # Check top-right quadrant
        self.assertIsNotNone(node.children[3])
        self.assertEqual(node.children[3].num_points, 1)
        self.assertEqual(node.children[3].center, [1, 1])
        self.assertEqual(node.children[3].center_of_mass, [1, 0.5])

    def test_adding_two_points_to_leaf_numpy(self):
        node = Node([0, 0], 4)

        points = np.array([
            [1, 0.5],
            [-1, 0.5],
        ])
        node.add_point(points[0])
        node.add_point(points[1])

        # Check top-left quadrant
        self.assertIsNotNone(node.children[2])
        self.assertEqual(node.children[2].num_points, 1)
        self.assertEqual(node.children[2].center, [-1, 1])
        self.assertEqual(node.children[2].center_of_mass, [-1, 0.5])

        # Check top-right quadrant
        self.assertIsNotNone(node.children[3])
        self.assertEqual(node.children[3].num_points, 1)
        self.assertEqual(node.children[3].center, [1, 1])
        self.assertEqual(node.children[3].center_of_mass, [1, 0.5])

    def test_adding_points_numpy(self):
        node = Node([0, 0], 8)

        data = np.random.normal(0, 1, size=(50, 2))
        node.add_points(data)

        # plot_tree(node, data)

    def test_adding_points_numpy_duplicate(self):
        node = Node([0, 0], 8)

        data = np.random.normal(0, 1, size=(50, 2))
        data = np.vstack((data, data))
        node.add_points(data)

        plot_tree(node, data)
