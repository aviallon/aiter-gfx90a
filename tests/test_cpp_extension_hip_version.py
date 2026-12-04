# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Regression tests for the ROCm version parsing in aiter/jit/utils/cpp_extension.py.

``hipconfig --version`` does not always print only the version: when the process
inherits ``LD_PRELOAD``ed libraries, the profiling SDK appends a banner to the
same stdout, e.g.

    Streaming Performance Monitor (SPM) is not supported on gfx90a devices
    7.15.26333-0000000

A later ``int()`` over that whole string aborted every worker at import time.

The module is imported from its real source (not a copy) with
``subprocess.check_output`` stubbed, so these tests need neither a GPU nor a
ROCm install: ``python3 -m pytest tests/test_cpp_extension_hip_version.py``.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

UTILS_DIR = Path(__file__).resolve().parents[1] / "aiter" / "jit" / "utils"
CPP_EXTENSION = UTILS_DIR / "cpp_extension.py"

# What the serving image prints today, measured in the pod (ROCm 7.15).
CLEAN = "7.15.26333-0000000\n"
# The line added to that stdout by libhsa-runtime64's rocprofiler-register under
# `rocprofv3` (the value the parser must ignore, not choke on).
SPM_BANNER = "Streaming Performance Monitor (SPM) is not supported on gfx90a devices\n"


def _load(hipconfig_output: str):
    """Import a fresh copy of cpp_extension.py with hipconfig stubbed."""
    spec = importlib.util.spec_from_file_location(
        "_cpp_extension_under_test", CPP_EXTENSION
    )
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(UTILS_DIR))
    try:
        with (
            mock.patch.object(
                subprocess, "check_output", return_value=hipconfig_output
            ),
            mock.patch.object(shutil, "which", lambda name: f"/opt/rocm/bin/{name}"),
        ):
            spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(UTILS_DIR))
    return module


@pytest.mark.parametrize(
    "output, expected",
    [
        pytest.param(CLEAN, (7, 15), id="clean"),
        pytest.param(SPM_BANNER + CLEAN, (7, 15), id="banner-before"),
        pytest.param(CLEAN + SPM_BANNER, (7, 15), id="banner-after"),
        pytest.param(SPM_BANNER + CLEAN + SPM_BANNER, (7, 15), id="banner-both-sides"),
        pytest.param(SPM_BANNER, None, id="no-version-at-all"),
    ],
)
def test_rocm_version_ignores_extra_output(output, expected):
    module = _load(output)
    assert module.ROCM_VERSION == expected
    # hipconfig did answer, so platform detection must stay on: IS_HIP_EXTENSION
    # only checks that HIP_VERSION is not None, never that ROCM_VERSION parsed.
    assert module.IS_HIP_EXTENSION is True


def test_rocm_version_is_the_first_version_in_the_output():
    # A banner that happens to carry its own version must not win over the one
    # hipconfig reports first.
    module = _load("7.2.26015-0000000\ntooling 9.9.9\n")
    assert module.ROCM_VERSION == (7, 2)
