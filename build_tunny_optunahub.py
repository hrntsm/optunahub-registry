# /// script
# requires-python = ">=3.10"
# dependencies = ["build==1.6.1", "setuptools==84.2.1", "wheel==0.48.0"]
# ///
"""Build the Tunny OptunaHub wheel with `uv run --script build_tunny_optunahub.py`."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
TARGET_SAMPLERS = (
    "auto_sampler",
    "carbo",
    "cma_es_refinement",
    "ctpe",
    "differential_evolution",
    "gp_acqf_samplers",
    "grey_wolf_optimization",
    "hebo",
    "hype",
    "implicit_natural_gradient",
    "mocma",
    "moead",
    "morbo",
    "nsgaii_with_initial_trials",
    "pso",
    "restart_cmaes",
    "speaii",
    "turbo",
    "value_at_risk",
    "whale_optimization",
)
PYPROJECT = """\
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "tunny-optunahub"
version = "1.6.0.dev3"
description = "Selected samplers and callbacks from the OptunaHub Registry"
requires-python = ">=3.10"
license-files = ["LICENSE", "licenses/*.txt"]
dependencies = [
    "optuna>=5.1,<6",
    "optunahub",
    "scipy>=1.13.1",
    "torch",
    "cmaes>=0.10.0",
    "hebo",
    "numpy",
    "packaging",
    "typing-extensions",
]

[tool.setuptools.packages.find]
include = ["tunny_optunahub*"]
namespaces = false
"""


def copy_text(source: Path, target: Path) -> None:
    target.write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))


def copy_package(source: Path, target: Path) -> None:
    if not (source / "__init__.py").is_file():
        raise FileNotFoundError(f"Missing registry package: {source}")
    target.mkdir()
    for item in sorted(source.iterdir()):
        if item.name in {"tests", "example.py"} or item.match("test_*.py"):
            continue
        if item.is_file() and item.suffix == ".py":
            copy_text(item, target / item.name)
        elif (item / "__init__.py").is_file():
            copy_package(item, target / item.name)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="tunny_optunahub_") as tmp:
        project = Path(tmp)
        (project / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
        # Deflate output varies across Python builds. The distribution ZIP compresses the wheel.
        (project / "setup.cfg").write_text(
            "[bdist_wheel]\ncompression = stored\n", encoding="utf-8"
        )
        package = project / "tunny_optunahub"
        package.mkdir()
        (package / "__init__.py").touch()
        licenses = project / "licenses"
        licenses.mkdir()
        copy_text(ROOT / "LICENSE", project / "LICENSE")
        for category, names in (("samplers", TARGET_SAMPLERS), ("callbacks", ("terminator",))):
            group = package / category
            group.mkdir()
            (group / "__init__.py").touch()
            for name in names:
                source = ROOT / "package" / category / name
                copy_package(source, group / name)
                copy_text(source / "LICENSE", licenses / f"{name}.txt")

        # Archive timestamps must not depend on the checkout or temporary file creation time.
        subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--no-isolation", "-o", str(ROOT / "dist")],
            cwd=project,
            env={**os.environ, "SOURCE_DATE_EPOCH": "315532800"},
            check=True,
        )


if __name__ == "__main__":
    main()
