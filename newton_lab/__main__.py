"""Run a new physical trial with the optional CUDA backend."""
import os

if __name__ == "__main__":
    os.environ.setdefault("PALPATION_DEVICE", "cuda")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from .experiment import parse, run
    run(parse())
