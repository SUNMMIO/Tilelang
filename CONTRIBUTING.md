# Contributing to TileLang-Mesh

Bug reports, documentation improvements, tests, and code contributions are welcome. Use the
[SUNMMIO/Tilelang issue tracker](https://github.com/SUNMMIO/Tilelang/issues) for questions and proposed
changes.

## Before Opening a Pull Request

- Search existing issues and pull requests.
- Keep changes focused and include tests for behavior changes.
- Update user documentation when installation, APIs, targets, or behavior change.
- Do not include credentials, private build logs, proprietary hardware details, or generated binaries.

## Clone the Repository

Fork [SUNMMIO/Tilelang](https://github.com/SUNMMIO/Tilelang/fork), then clone your fork:

```bash
git clone git@github.com:<your-user>/Tilelang.git
cd Tilelang
git remote add upstream https://github.com/SUNMMIO/Tilelang.git
```

Contributors without NPU-IR access should initialize only public submodules:

```bash
git submodule update --init --recursive \
  3rdparty/tvm 3rdparty/cutlass 3rdparty/composable_kernel
```

Authorized SUNMMIO contributors can initialize all submodules:

```bash
git submodule update --init --recursive
```

## Development Environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel "build[uv]"
python -m pip install -r requirements-dev.txt
pre-commit install --install-hooks
```

Install a public-backend editable build:

```bash
CMAKE_ARGS="-DTILELANG_UPDATE_SUBMODULES=OFF -DUSE_SUNMMIO=OFF" \
  python -m pip install --no-build-isolation --editable . -v
```

Authorized SUNMMIO build:

```bash
CMAKE_ARGS="-DUSE_SUNMMIO=ON -DNPUIR_USE_LLVM_INSTALL_DIR=/path/to/llvm-install" \
  python -m pip install --no-build-isolation --editable . -v
```

The distribution is `tilelang-mesh` and the import package is `tilelang`. Do not install upstream
`tilelang` in the same environment. Uninstall this project with:

```bash
python -m pip uninstall tilelang-mesh
```

## Checks

Run formatting and static checks before submitting:

```bash
pre-commit run --all-files --show-diff-on-failure
```

Select tests appropriate to the changed backend. Public contributors can disable SUNMMIO; tests
marked `sunmmio_closed_runtime` require access-controlled dependencies.

```bash
pytest testing/python/<relevant-test-file>.py
```

For C++ changes, configure and run the repo-local C++ tests when applicable:

```bash
cmake -S . -B build -G Ninja -DTILELANG_BUILD_CPP_TESTS=ON
ninja -C build
ctest --test-dir build --output-on-failure
```

Build documentation with warnings treated as errors:

```bash
python -m pip install -r docs/requirements.txt
sphinx-build -W --keep-going -b html docs docs/_build/html
```

Packaging changes should build and validate a wheel, then install it from outside the source tree.
Source-distribution validation remains deferred until the NPU-IR packaging boundary is resolved.

### SunMMIO CI on self-hosted runners

The [SunMMIO workflow](.github/workflows/sunmmio-ci.yml) runs the build and codegen checks on
trusted runners with Docker and a writable `/opt/ci-cache/sunmmio` directory. By default,
Docker uses the local `ubuntu:24.04` image and pulls it only if missing. Checkout, cache
misses and APT index refreshes still need network access.

The runner mounts `/opt/ci-cache/sunmmio` at `/ci-cache` in the container.

- `bootstrap/` holds the Linux x86-64 uv wheel and `run-clang-tidy.py`. To prefill it,
  use the filenames and SHA-256 hashes in [sunmmio-deps.sh](.github/scripts/sunmmio-deps.sh).
  CI downloads missing files and verifies both new and cached files. Replace any file
  that fails verification before retrying.
- `uv/` stores Python dependencies. CI tries `uv pip install --offline` first and retries
  with the configured index if uv reports missing cached dependencies. Unpinned packages
  can stay at their cached versions across runs.
- `apt/<codename>-<architecture>/` stores package lists and downloaded packages. Jobs
  take an exclusive cache lock before installing. CI refreshes the lists on first use and
  after 24 hours, then removes obsolete packages.

Each job mounts a private directory under `RUNNER_TEMP` at `/tmp` for virtual environments
and the clang-tidy build. The job removes these files before stopping the container.
Place the runner work directory and persistent cache on a filesystem with room for builds.

Set the Actions repository variable `TILELANG_CI_ENABLE_SUNSIM` to `true` to request A4E
simulation. Set it to `false` or leave it unset to run only the standard checks. With simulation
enabled, a runner missing the local `sunmmio-ci-tilelang:latest` tag logs a warning, uses
`ubuntu:24.04` and skips the A4E step. The switch can stay enabled when changing runners.
Check the A4E step to confirm simulation coverage.

On each runner that supports simulation, tag the approved local image after verifying that it
includes the A4E runtime and the sunsim 0.0.7 wheel expected by the workflow.

```bash
docker image tag sunmmio-ci-tilelang:261223-r1 sunmmio-ci-tilelang:latest
```

To upgrade or roll back, repeat the command with the desired compatible version as the source.
The workflow logs the image ID used by the container.

When enabled and available, CI starts the A4E image with `--pull=never` and uses its toolchain
to build and package `suvm_device.ll` for SuComm kernels. After the standard tests, CI
installs the bundled sunsim wheel offline into the project test environment. At least one
test marked both `sunmmio_closed_runtime` and `sunmmio_sunsim` must run and the suite must
pass. Docker access errors, broken images and test failures still fail the job.

## Pull Request Content

Describe:

- What changed and why
- Supported and affected backends
- Tests run and their results
- API or behavior compatibility impact
- Documentation updates
- Any remaining limitation

Release-facing changes should add an entry to [CHANGELOG.md](CHANGELOG.md).
