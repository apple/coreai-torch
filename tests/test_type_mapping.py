# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Tests for coreai_torch._type_mapping."""

import pytest
import torch
from coreai._compiler.ir import Float4E2M1FNType

from coreai_torch._type_mapping import _get_coreai_to_torch_dtype
from coreai_torch.converter import Context


@pytest.mark.skipif(
    not hasattr(torch, "float4_e2m1fn_x2"),
    reason="torch.float4_e2m1fn_x2 is not available",
)
def test_coreai_to_torch_dtype_includes_float4() -> None:
    with Context():
        mapping = _get_coreai_to_torch_dtype()
        assert mapping[Float4E2M1FNType.get()] is torch.float4_e2m1fn_x2  # type: ignore[attr-defined]
