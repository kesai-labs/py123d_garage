# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

from __future__ import annotations

import importlib

from py123d_garage.common.runtime_typing import import_unwrapped

importlib.import_module("py123d_garage.policy.base_bev.features")
import_unwrapped("py123d_garage.policy.base_bev.lidar_depth")
