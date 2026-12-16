"""Check the reference Newton installation before running a simulation."""

import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def check_versions():
    print(f"Python {sys.version.split()[0]} at {sys.executable}")
    errors = []
    if sys.version_info[:2] != (3, 12):
        errors.append("Isaac Lab 3.0.0 requires Python 3.12.")
    pins = Path(__file__).resolve().parents[1] / "requirements-newton.txt"
    for line in pins.read_text(encoding="utf-8").splitlines():
        spec = line.partition("#")[0].strip()
        if not spec:
            continue
        package, expected = spec.split("==")
        name = package.partition("[")[0]
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = "missing"
        print(f"{name} {installed}")
        if installed != expected:
            errors.append(f"Expected {spec}, found {installed}.")
    if errors:
        raise RuntimeError("\n".join(errors))


def check_device():
    import torch
    import warp as wp
    from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: F401
    from isaaclab_newton.physics import NewtonBuilderCfg, NewtonCfg, VBDSolverCfg  # noqa: F401

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access CUDA. Check the NVIDIA driver and GPU visibility.")
    wp.init()
    if not wp.is_cuda_available():
        raise RuntimeError("Warp cannot access CUDA. Check the NVIDIA driver and GPU visibility.")
    print(f"GPU {torch.cuda.get_device_name(0)}")
    # Test an actual device transfer through both runtimes.
    x = torch.ones(1, device="cuda:0", dtype=torch.float32)
    if wp.from_torch(x).numpy().item() != 1:
        raise RuntimeError("Torch to Warp transfer failed.")


def main():
    try:
        check_versions()
        check_device()
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}\nSee docs/newton-install.md.", file=sys.stderr)
        return 1
    print("Newton environment check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
