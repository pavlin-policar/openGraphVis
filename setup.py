import os

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup
import setuptools

ext_modules = [
    Pybind11Extension(
        "openFA2.libforceatlas2",
        ["src/libforceatlas2.cc"],
        include_dirs=["lib/eigen-3.4.0", "/opt/homebrew/opt/libomp/include"],
        library_dirs=["/opt/homebrew/opt/libomp/lib"],
        extra_compile_args=["-O3", "-ffast-math", "-Xpreprocessor", "-fopenmp"],
        extra_link_args=["-O3", "-ffast-math", "-lomp"],
    )
]

# Read in version
__version__: str = ""  # This is overridden by the next line
exec(open(os.path.join("openFA2", "version.py")).read())

setup(
    name="openFA2",
    version=__version__,
    license="BSD-3-Clause",

    author="Pavlin G. Poličar",
    author_email="pavlin.g.p@gmail.com",
    url="https://github.com/pavlin-policar/openFA2",

    packages=setuptools.find_packages(include=["openFA2", "openFA2.*"]),
    python_requires=">=3.6",
    setup_requires=["pybind11>=2.5.0"],
    install_requires=["numpy>=1.14.6", "scipy", "scikit-learn>=0.20"],

    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
