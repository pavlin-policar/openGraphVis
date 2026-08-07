Installation
============

PyPi
----

openGraphVis can be installed with

.. code-block:: text

    pip install openGraphVis

`PyPi package <https://pypi.org/project/openGraphVis/>`_

Wheels are published for Linux (x86_64 and aarch64), macOS (Apple Silicon and
Intel) and Windows (x64), covering every Python version from 3.10 onwards. On
these platforms nothing needs to be compiled.

Installing from source
----------------------

Building from source requires a Rust toolchain, most easily obtained through
`rustup <https://rustup.rs>`_. With one available, run

.. code-block:: text

    pip install .

in the root directory. The Rust extension is compiled during the install, and
the resulting build is tuned to the machine it was compiled on.

Threads
-------

Parallelism is handled inside the Rust extension and requires no configuration.
The number of threads is set per call through the ``n_jobs`` parameter, which
follows the scikit-learn convention: ``-1`` uses all processors, ``-2`` all but
one, and so on. The layout a run produces does not depend on this choice; see
``n_jobs`` in the :class:`~openGraphVis.ForceAtlas2` documentation.
