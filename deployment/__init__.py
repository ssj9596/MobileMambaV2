"""Inference backends. Import a backend explicitly to load its dependencies.

CUDA: ``from deployment.cuda import load_cuda_model``.
Importing this package alone does not import PyTorch, Triton, or CUDA kernels.
"""
