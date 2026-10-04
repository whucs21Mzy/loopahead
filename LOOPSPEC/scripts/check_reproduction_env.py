"""Check pinned CPU-side dependencies without initializing or querying GPUs."""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sys


EXPECTED = {
    'torch': '2.11.0',
    'sglang': '0.5.14',
    'transformers': '5.8.1',
    'flashinfer-python': '0.6.12',
    'flashinfer-cubin': '0.6.12',
    'triton': '3.6.0',
    'sglang-kernel': '0.4.4',
    'nvidia-cutlass-dsl-libs-cu13': '4.5.2',
}


def inspect_dependencies(version=metadata.version):
    packages, errors = {}, []
    for name, expected in EXPECTED.items():
        try:
            installed = version(name)
        except metadata.PackageNotFoundError:
            installed = None
        packages[name] = dict(expected=expected, installed=installed)
        if installed is None or installed.split('+', 1)[0] != expected:
            errors.append(f'{name}: expected {expected}, got {installed}')
    return packages, errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New JSON file; existing files are not overwritten')
    args = parser.parse_args(argv)
    packages, errors = inspect_dependencies()
    if sys.version_info[:2] != (3, 11):
        errors.append('Python 3.11 is required by pyproject.toml')
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        errors.append('The locked environment targets Linux x86-64')
    report = dict(python=sys.version, executable=sys.executable,
        platform=platform.platform(), packages=packages, errors=errors,
        dependency_check_passed=not errors, gpu_checked=False,
        note='Metadata only: does not establish driver, kernel, GPU or model correctness.')
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            stream.write(rendered)
    print(rendered, end='')
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
