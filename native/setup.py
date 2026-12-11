from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

setup(
    name='indic-shift-native',
    version='0.1.0',
    description='Optional native hot paths for the pinned IndicShift 1.x format',
    license='Apache-2.0',
    python_requires='>=3.10',
    install_requires=['tiktoken==0.14.0'],
    ext_modules=[Pybind11Extension('_indic_shift_native',['native.cpp'],cxx_std=17,extra_compile_args=['-O3','-fvisibility=hidden'])],
    cmdclass={'build_ext':build_ext},
)
