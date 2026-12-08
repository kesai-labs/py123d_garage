// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KE:SAI

// The op schemas of the TransFuser kernels any sm_80 or newer GPU runs.

#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(py123d_garage_extensions, m) {
  m.def("fusion_upsample_add(Tensor x, Tensor grid) -> Tensor");
  m.def("fusion_upsample_add_backward(Tensor grad, int grid_height, int grid_width) -> Tensor");
}
