# Install the Newton simulator

Use this environment to press a new gel object and measure its motion. The [recorded replay](../README.md#start-here) has a separate CPU environment. A machine with only the replay dependencies can read saved results but cannot run these CUDA experiments.

## Before you start

- Use a 64-bit machine with an NVIDIA GPU and a driver compatible with the CUDA 13.0 PyTorch wheels. Check that `nvidia-smi` lists your GPU. The reference machine ran Windows x86-64 on an RTX 5070 Ti with driver 591.86. Linux x86-64 commands are included for convenience.
- Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/). The reference environment used uv 0.13.9 and CPython 3.12.16. Isaac Lab 3.0.0 requires the Python 3.12 series. The commands below let uv select that interpreter.
- Allow space for several gigabytes of packages, a download cache and your run outputs. On Windows, choose a short checkout path to avoid long filenames inside the environment.

The [pinned packages](../requirements-newton.txt) use the [Isaac Lab 3.0.0 wheel installation](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html) with [Newton 1.6.1](https://pypi.org/project/newton/1.6.1/) and Warp 1.17.0. The headless experiment builds its scene in memory. It needs no Isaac Sim desktop application, source checkout of the engines, custom engine patch or external scene download.

## Create a separate environment

Start in the repository root. If you need a fresh checkout, run these two commands first.

```sh
git clone https://github.com/JiruiUk/Uncertainty-learning-of-Deformable-object-.git
cd Uncertainty-learning-of-Deformable-object-
```

**Windows PowerShell**

```powershell
uv venv --python 3.12 .venv-newton
uv pip install --python .venv-newton/Scripts/python.exe -r requirements-newton.txt --index https://pypi.nvidia.com --torch-backend cu130
uv pip check --python .venv-newton/Scripts/python.exe
.\.venv-newton\Scripts\Activate.ps1
python -m newton_lab.check_env
```

If PowerShell does not permit environment activation, leave the execution policy unchanged and use `.\.venv-newton\Scripts\python.exe` in place of `python` throughout the guide.

**Linux Bash**

```bash
uv venv --python 3.12 .venv-newton
uv pip install --python .venv-newton/bin/python -r requirements-newton.txt --index https://pypi.nvidia.com --torch-backend cu130
uv pip check --python .venv-newton/bin/python
source .venv-newton/bin/activate
python -m newton_lab.check_env
```

These commands pin the simulation and numerical libraries. uv resolves their transitive dependencies. Keep the NVIDIA package index and the [CUDA wheel selector](https://docs.astral.sh/uv/guides/integration/pytorch/) in the install command. The default package index alone may lack the matching Isaac Lab and PyTorch builds.

## Verify the installation

`check_env` prints the interpreter and package versions, loads the Newton physics adapter and transfers a test value between PyTorch and Warp on the first visible CUDA device. Look for `Newton environment check passed.` This check does not run a physical press.

Run a single press to exercise the solver and camera acquisition. Use an unused output directory for each attempt.

```sh
python -m newton_lab --actions 136 --capture-only --out runs/first-newton-press
```

The first run can take longer while Warp compiles and caches kernels. If the default cache directory is unwritable, point `WARP_CACHE_PATH` at a writable directory before launching Python. If the package versions look right but a native library is missing, create a fresh environment in a new directory and reinstall the pinned wheels. For GPU failures, check `nvidia-smi` and confirm the interpreter above reports a `+cu130` PyTorch build.

Continue with the [experiment guide](newton.md) for action selection, support conditions, material generation and interpreting the outputs.
