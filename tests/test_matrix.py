import unittest
import numpy as np

import openFA2._matrix as matrix


def is_same_memory(x: np.ndarray, y: np.ndarray) -> bool:
    """Verify that two numpy arrays utilize the exact same memory."""
    # We're going to deal with a contiguous block of memory
    x, y = np.ravel(x), np.ravel(y)

    if x.shape[0] != y.shape[0]:
        return False

    dummy_value = -182821  # some value we aren't going to include in our tests
    for idx in range(len(x)):
        prev_value, x[idx] = x[idx], dummy_value
        # If y[i] was not changed with x[i], it's not the same memory
        is_same = x[idx] == y[idx]
        x[idx] = prev_value
        if not is_same:
            return False

    return True


class Test(unittest.TestCase):
    def test_dense_float_matrix_conversion(self):
        x = np.array([[1, 2], [3, 4]], dtype=np.float32)
        cxx_matrix = matrix.Float32Matrix(x)
        py_matrix = np.array(cxx_matrix, copy=False)
        np.testing.assert_equal(x, py_matrix)

    def test_does_not_copy_memory(self):
        x = np.array([[1, 2], [3, 4]], dtype=np.float32)
        cxx_matrix = matrix.Float32Matrix(x)
        # The explicit conversion back to python should work
        py_matrix = np.array(cxx_matrix, copy=False)
        self.assertTrue(is_same_memory(x, py_matrix))
        # And the inplicit conversion should work as well
        self.assertTrue(is_same_memory(x, cxx_matrix))


class TestMatrixDTypes(unittest.TestCase):
    def test_float32_matrix(self):
        x = np.array([[1, 2], [3, 4]], dtype=np.float32)
        mtx = matrix.Float32Matrix(x)
        np.testing.assert_equal(x, mtx)

    def test_float64_matrix(self):
        x = np.array([[1, 2], [3, 4]], dtype=np.float64)
        mtx = matrix.Float64Matrix(x)
        np.testing.assert_equal(x, mtx)

    def test_int32_matrix(self):
        x = np.array([[1, 2], [3, 4]], dtype=np.int32)
        mtx = matrix.Int32Matrix(x)
        np.testing.assert_equal(x, mtx)


if __name__ == "__main__":
    unittest.main()
