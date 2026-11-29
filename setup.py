from Cython.Build import cythonize
from setuptools import Extension, setup

setup(ext_modules=cythonize([
    Extension(
        "loopahead._automaton",
        sources=["loopahead/csrc/_automaton.pyx"],
        include_dirs=["loopahead/csrc"],
        language="c++",
        extra_compile_args=["-std=c++17", "-O2"],
    )
], compiler_directives={"language_level": 3}))
