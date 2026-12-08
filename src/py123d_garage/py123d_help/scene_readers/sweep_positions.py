# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
The points of a recorded LiDAR sweep, kept per worker, and those of a kedec sweep without its features, several times
faster than py123d's decoder.

py123d's decoder restores every feature (intensity, per-point times) and builds the positions with NumPy, one temporary
array per step. A label that stacks twenty sweeps per sample needs the positions alone, so this reader decodes only the
channels the positions are made of, each in one compiled pass over its bytes, and builds the positions in one more
pass: the angles of the grid mode are a table entry per beam and column plus a small residual, so their cosines and
sines come from the tables' and an angle addition instead of a trigonometric call per point.

The format is py123d's (py123d.common.io.lidar.kedec_lidar_io, version 1); the positions agree with its decoder's to
float32 rounding.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numba
import numpy as np
import numpy.typing as npt
from py123d.api import SceneAPI
from py123d.api.scene.arrow.arrow_scene_api import ArrowSceneAPI
from py123d.api.scene.arrow.modalities.sync_utils import get_timestamp_array
from py123d.common.io.lidar.kedec import zstd_parts
from py123d.common.io.lidar.kedec.grid import _COS_MIN  # pyright: ignore[reportPrivateUsage]
from py123d.common.io.lidar.kedec.spherical import _angle_tables  # pyright: ignore[reportPrivateUsage]
from py123d.common.io.lidar.kedec_lidar_io import (
    _CODEC_PART,  # pyright: ignore[reportPrivateUsage]
    BEAM_FEATURE,
    COLUMN_FEATURE,
    _rotation,  # pyright: ignore[reportPrivateUsage]
    is_kedec_binary,
    read_kedec_head,
)
from py123d.datatypes import LidarID, ModalityType, Timestamp
from py123d.datatypes.modalities.base_modality import get_modality_key

from py123d_garage.py123d_help.scene_readers.sensors import lidar_at_anchor

# Decoded sweeps a worker keeps, by log, LiDAR and time: the samples of one log, built in order by one worker, share most
# of their sweeps, and a sample's labels read its anchor sweep more than once. About 1 to 4 MB each.
_SWEEP_CACHE_SIZE = 64
_SWEEP_CACHE: OrderedDict[tuple[str, str, int], npt.NDArray[np.float32]] = OrderedDict()
# The sign bit, which maps a signed channel's values onto unsigned ones in their order.
_SIGN_BIT = np.uint64(1 << 63)
# Largest residual angle the kernel adds through its series; a larger one takes the exact cosine and sine.
_SMALL_ANGLE_RAD = 0.05


def sweep_positions(scene_api: SceneAPI, lidar_id: LidarID, time_us: int) -> npt.NDArray[np.float32] | None:
    """
    One recorded sweep's points in the frame the log stores them in, decoded once per worker: through the fast reader
    for a kedec sweep of an Arrow log, else through py123d's.

    Args:
        scene_api: the scene.
        lidar_id: the LiDAR.
        time_us: the sweep's recorded time.

    Returns:
        (x, y, z) per point, read-only (copy before changing them); None if the recording has no sweep at that time.
    """
    key = (scene_api.log_name, lidar_id.name, time_us)
    cached = _SWEEP_CACHE.get(key)
    if cached is not None:
        _SWEEP_CACHE.move_to_end(key)
        return cached
    blob = _stored_sweep(scene_api, lidar_id, time_us)
    if blob is not None and is_kedec_binary(blob):
        points = kedec_positions(blob)
    else:
        lidar = scene_api.get_lidar_at_timestamp(time_us, lidar_id, criteria="exact")
        if lidar is None:
            return None
        points = np.ascontiguousarray(lidar.xyz, dtype=np.float32)
    points.setflags(write=False)
    _SWEEP_CACHE[key] = points
    while len(_SWEEP_CACHE) > _SWEEP_CACHE_SIZE:
        _SWEEP_CACHE.popitem(last=False)
    return points


@dataclass(frozen=True)
class RecordedSweep:
    """A recorded sweep's time and points, the part of a sweep the garage reads (scene_readers.sensors.LidarSweep)."""

    # The sweep's recorded time.
    timestamp: Timestamp
    # (x, y, z) per point in the ego frame at that time, read-only.
    xyz: npt.NDArray[np.float32]


def anchor_sweep(scene_api: SceneAPI) -> RecordedSweep | None:
    """
    The merged LiDAR's sweep of the anchor iteration, or else the top LiDAR's, through sweep_positions.

    Args:
        scene_api: scene anchored at the current frame.

    Returns:
        the sweep; None when neither LiDAR recorded one there.
    """
    if not isinstance(scene_api, ArrowSceneAPI):
        lidar = lidar_at_anchor(scene_api)
        return None if lidar is None else RecordedSweep(timestamp=lidar.timestamp, xyz=lidar.xyz)
    for lidar_id in (LidarID.LIDAR_MERGED, LidarID.LIDAR_TOP):
        time_us = scene_api.get_modality_column_at_iteration(0, "timestamp_us", ModalityType.LIDAR, lidar_id)
        if time_us is None:
            continue
        points = sweep_positions(scene_api, lidar_id, int(time_us))
        if points is not None:
            return RecordedSweep(timestamp=Timestamp.from_us(int(time_us)), xyz=points)
    return None


def _stored_sweep(scene_api: SceneAPI, lidar_id: LidarID, time_us: int) -> bytes | None:
    """
    The stored bytes of one recorded sweep of an Arrow log.

    Args:
        scene_api: the scene.
        lidar_id: the LiDAR.
        time_us: the sweep's recorded time.

    Returns:
        the sweep's blob; None where the log is no Arrow log, stores its sweeps by path, holds this LiDAR only inside
        a merged table (whose split by sensor py123d's reader does), or has no sweep at that time.
    """
    if not isinstance(scene_api, ArrowSceneAPI):
        return None
    merged = scene_api.get_modality_metadata(ModalityType.LIDAR, LidarID.LIDAR_MERGED) is not None
    if merged and lidar_id != LidarID.LIDAR_MERGED:
        return None
    key = get_modality_key(ModalityType.LIDAR, lidar_id)
    table = scene_api._modality_table(key)  # pyright: ignore[reportPrivateUsage]
    column = f"{key}.data"
    if table is None or column not in table.column_names:
        return None
    times_us, ascending = get_timestamp_array(table, f"{key}.timestamp_us")
    if not ascending:
        return None
    index = int(np.searchsorted(times_us, time_us))
    if index >= len(times_us) or int(times_us[index]) != time_us:
        return None
    blob = table[column][index].as_py()
    return blob if isinstance(blob, bytes) else None


def kedec_positions(blob: bytes) -> npt.NDArray[np.float32]:
    """
    The points of a kedec blob in the frame it stores them in, in the stored order.

    Args:
        blob: the kedec blob.

    Returns:
        (x, y, z) per point.

    Raises:
        ValueError: if the blob is corrupt, of an unknown version or mode, or lacks a channel of its mode.
    """
    head, offset = read_kedec_head(blob)
    view = memoryview(blob)
    feature_types = {str(name): np.dtype(dtype) for name, dtype, _ in head["features"]}
    sections: list[npt.NDArray[np.float32]] = []
    for section in head["sections"]:
        num_points = int(section["n"])
        params = section["params"]
        grid = section["mode"] == "grid"
        if not grid and section["mode"] != "spherical":
            raise ValueError(f"kedec: unknown section mode {section['mode']!r}.")
        wanted = {f"{_CODEC_PART}r"}
        wanted |= (
            {f"{_CODEC_PART}s_a", f"{_CODEC_PART}s_e", f"{_CODEC_PART}tables", BEAM_FEATURE, COLUMN_FEATURE}
            if grid
            else {f"{_CODEC_PART}a", f"{_CODEC_PART}e"}
        )
        channels: dict[str, npt.NDArray[np.int64]] = {}
        tables = b""
        for name, kind, size, descriptor in section["parts"]:
            part = view[offset : offset + int(size)]
            offset += int(size)
            if name not in wanted:
                continue
            if kind == "z":
                tables = zstd_parts.decompress(bytes(part), int(descriptor["u"]))
            elif kind == "i":
                signed = name.startswith(_CODEC_PART) or np.issubdtype(feature_types[name], np.signedinteger)
                channels[name.removeprefix(_CODEC_PART)] = _int_channel(descriptor, bytes(part), num_points, signed)
            else:
                raise ValueError(f"kedec: the part {name!r} of kind {kind!r} is no channel of the positions.")
        missing = {name.removeprefix(_CODEC_PART) for name in wanted} - channels.keys() - {"tables"}
        if missing or (grid and not tables):
            raise ValueError(f"kedec: a {section['mode']} section lacks {sorted(missing)}.")
        pose = np.asarray(section["pose"], dtype=np.float64)
        rotation = _rotation(section["pose"]) if params["frame"] == "pose" else np.eye(3)
        if grid:
            points = _grid_section(tables, channels, params, np.ascontiguousarray(rotation), pose[:3].copy())
        else:
            offset_index, cosines, sines = _angle_tables(float(params["angle_step"]))
            azimuth_index, elevation_index = channels["a"] + offset_index, channels["e"] + offset_index
            if num_points and (
                min(int(azimuth_index.min()), int(elevation_index.min())) < 0
                or max(int(azimuth_index.max()), int(elevation_index.max())) >= len(cosines)
            ):
                raise ValueError("kedec: a spherical angle lies outside -360 to 360 degrees.")
            points = _spherical_positions(
                channels["r"],
                channels["a"],
                channels["e"],
                int(offset_index),
                np.ascontiguousarray(cosines, dtype=np.float64),
                np.ascontiguousarray(sines, dtype=np.float64),
                float(params["range_step"]),
                np.ascontiguousarray(rotation),
                pose[:3].copy(),
            )
        sections.append(points)
    if not sections:
        return np.zeros((0, 3), dtype=np.float32)
    return sections[0] if len(sections) == 1 else np.concatenate(sections)


def _int_channel(
    descriptor: dict[str, Any],
    compressed: bytes,
    num_values: int,
    signed: bool,
) -> npt.NDArray[np.int64]:
    """
    One integer channel of py123d's int coding, as int64.

    Args:
        descriptor: the channel's descriptor: m the minimum, w the byte width, d 1 for differences, u the plane bytes.
        compressed: the channel's compressed byte planes.
        num_values: the values of the channel.
        signed: whether the channel's dtype is signed.

    Returns:
        the values.

    Raises:
        ValueError: for a descriptor that does not fit the channel.
    """
    width = int(descriptor["w"])
    if not 0 <= width <= 8 or int(descriptor["u"]) != width * num_values:
        raise ValueError(f"kedec: an integer channel of {num_values} values has an invalid descriptor {descriptor}.")
    planes = np.frombuffer(zstd_parts.decompress(compressed, int(descriptor["u"])), dtype=np.uint8)
    return _unplaned(planes, num_values, width, bool(int(descriptor["d"])), np.uint64(int(descriptor["m"])), signed)


def _grid_section(
    tables: bytes,
    channels: dict[str, npt.NDArray[np.int64]],
    params: dict[str, Any],
    rotation: npt.NDArray[np.float64],
    translation: npt.NDArray[np.float64],
) -> npt.NDArray[np.float32]:
    """
    The points of one grid-mode section.

    Args:
        tables: the section's elevation per beam, azimuth per column and azimuth offset per beam, as float32 bytes.
        channels: the section's integer channels by name.
        params: the section's parameters.
        rotation: the rotation of the section's frame into the blob's.
        translation: its translation.

    Returns:
        (x, y, z) per point.

    Raises:
        ValueError: if the tables have the wrong size or an index lies outside them.
    """
    num_beams, num_columns = int(params["n_beams"]), int(params["n_columns"])
    values = np.frombuffer(tables, dtype=np.float32).astype(np.float64)
    if len(values) != 2 * num_beams + num_columns:
        raise ValueError("kedec: the grid tables have the wrong size.")
    elevations = values[:num_beams]
    azimuths = values[num_beams : num_beams + num_columns]
    offsets = values[num_beams + num_columns :]
    beam, column = channels[BEAM_FEATURE], channels[COLUMN_FEATURE]
    if len(beam) and (
        int(beam.min()) < 0 or int(beam.max()) >= num_beams or int(column.min()) < 0 or int(column.max()) >= num_columns
    ):
        raise ValueError("kedec: a beam or column index lies outside the grid tables.")
    return _grid_positions(
        channels["r"],
        channels["s_a"],
        channels["s_e"],
        beam,
        column,
        np.ascontiguousarray(elevations),
        np.cos(elevations),
        np.sin(elevations),
        np.cos(azimuths),
        np.sin(azimuths),
        np.cos(offsets),
        np.sin(offsets),
        np.ascontiguousarray(azimuths),
        np.ascontiguousarray(offsets),
        float(params["range_step"]),
        float(params["side_step"]),
        float(_COS_MIN),
        rotation,
        translation,
    )


@numba.njit(cache=True)
def _unplaned(
    planes: npt.NDArray[np.uint8],
    num_values: int,
    width: int,
    differences: bool,
    minimum: np.uint64,
    signed: bool,
) -> npt.NDArray[np.int64]:  # pragma: no cover - compiled
    """
    The values of a channel from its byte planes: the bytes of every value, least significant plane first, then the
    running sum of zigzag differences where the channel stores those, then the minimum, all modulo 2^64.

    Args:
        planes: width planes of num_values bytes each.
        num_values: the values.
        width: bytes per value, 0 to 8.
        differences: whether the planes hold zigzag differences between neighbours.
        minimum: the channel's minimum, in the unsigned image of its dtype.
        signed: whether the dtype is signed, whose unsigned image flips the sign bit.

    Returns:
        the values as int64.
    """
    out = np.empty(num_values, dtype=np.int64)
    one = np.uint64(1)
    zero = np.uint64(0)
    total = np.uint64(0)
    for index in range(num_values):
        value = np.uint64(0)
        for plane in range(width):
            value |= np.uint64(planes[plane * num_values + index]) << np.uint64(8 * plane)
        if differences:
            total = total + ((value >> one) ^ (zero - (value & one)))
            value = total
        value = value + minimum
        if signed:
            value ^= _SIGN_BIT
        out[index] = np.int64(value)
    return out


@numba.njit(cache=True)
def _grid_positions(
    ranges: npt.NDArray[np.int64],
    azimuth_steps: npt.NDArray[np.int64],
    elevation_steps: npt.NDArray[np.int64],
    beam: npt.NDArray[np.int64],
    column: npt.NDArray[np.int64],
    elevations: npt.NDArray[np.float64],
    elevation_cosines: npt.NDArray[np.float64],
    elevation_sines: npt.NDArray[np.float64],
    azimuth_cosines: npt.NDArray[np.float64],
    azimuth_sines: npt.NDArray[np.float64],
    offset_cosines: npt.NDArray[np.float64],
    offset_sines: npt.NDArray[np.float64],
    azimuths: npt.NDArray[np.float64],
    offsets: npt.NDArray[np.float64],
    range_step: float,
    side_step: float,
    cosine_floor: float,
    rotation: npt.NDArray[np.float64],
    translation: npt.NDArray[np.float64],
) -> npt.NDArray[np.float32]:  # pragma: no cover - compiled
    """
    The positions of a grid-mode section: each point's elevation is its beam's plus a residual, its azimuth its
    column's plus its beam's offset plus a residual, the residuals in side steps at the point's range.

    Args:
        ranges: the range per point, in range steps.
        azimuth_steps: the azimuth residual per point, in side steps.
        elevation_steps: the elevation residual per point, in side steps.
        beam: the beam per point.
        column: the column per point.
        elevations: the elevation per beam.
        elevation_cosines: its cosine.
        elevation_sines: its sine.
        azimuth_cosines: the cosine of the azimuth per column.
        azimuth_sines: its sine.
        offset_cosines: the cosine of the azimuth offset per beam.
        offset_sines: its sine.
        azimuths: the azimuth per column.
        offsets: the azimuth offset per beam.
        range_step: meters per range step.
        side_step: meters per side step.
        cosine_floor: the smallest cosine of the elevation the azimuth residual is scaled by.
        rotation: the rotation of the section's frame into the blob's.
        translation: its translation.

    Returns:
        (x, y, z) per point.
    """
    out = np.empty((ranges.shape[0], 3), dtype=np.float32)
    for index in range(ranges.shape[0]):
        distance = ranges[index] * range_step
        decoded_range = max(distance, range_step)
        point_beam = beam[index]
        point_column = column[index]
        elevation_cosine = elevation_cosines[point_beam]
        elevation_sine = elevation_sines[point_beam]
        if elevation_steps[index] != 0:
            residual = elevation_steps[index] * side_step / decoded_range
            if abs(residual) < _SMALL_ANGLE_RAD:
                squared = residual * residual
                cosine = 1.0 - squared * (0.5 - squared * (1.0 / 24.0 - squared * (1.0 / 720.0 - squared / 40320.0)))
                sine = residual * (
                    1.0
                    - squared * (1.0 / 6.0 - squared * (1.0 / 120.0 - squared * (1.0 / 5040.0 - squared / 362880.0)))
                )
                elevation_cosine, elevation_sine = (
                    elevation_cosine * cosine - elevation_sine * sine,
                    elevation_sine * cosine + elevation_cosine * sine,
                )
            else:
                elevation = elevations[point_beam] + residual
                elevation_cosine = np.cos(elevation)
                elevation_sine = np.sin(elevation)
        azimuth_cosine = (
            azimuth_cosines[point_column] * offset_cosines[point_beam]
            - azimuth_sines[point_column] * offset_sines[point_beam]
        )
        azimuth_sine = (
            azimuth_sines[point_column] * offset_cosines[point_beam]
            + azimuth_cosines[point_column] * offset_sines[point_beam]
        )
        if azimuth_steps[index] != 0:
            residual = azimuth_steps[index] * side_step / (decoded_range * max(elevation_cosine, cosine_floor))
            if abs(residual) < _SMALL_ANGLE_RAD:
                squared = residual * residual
                cosine = 1.0 - squared * (0.5 - squared * (1.0 / 24.0 - squared * (1.0 / 720.0 - squared / 40320.0)))
                sine = residual * (
                    1.0
                    - squared * (1.0 / 6.0 - squared * (1.0 / 120.0 - squared * (1.0 / 5040.0 - squared / 362880.0)))
                )
                azimuth_cosine, azimuth_sine = (
                    azimuth_cosine * cosine - azimuth_sine * sine,
                    azimuth_sine * cosine + azimuth_cosine * sine,
                )
            else:
                azimuth = azimuths[point_column] + offsets[point_beam] + residual
                azimuth_cosine = np.cos(azimuth)
                azimuth_sine = np.sin(azimuth)
        horizontal = distance * elevation_cosine
        x = horizontal * azimuth_cosine
        y = horizontal * azimuth_sine
        z = distance * elevation_sine
        out[index, 0] = rotation[0, 0] * x + rotation[0, 1] * y + rotation[0, 2] * z + translation[0]
        out[index, 1] = rotation[1, 0] * x + rotation[1, 1] * y + rotation[1, 2] * z + translation[1]
        out[index, 2] = rotation[2, 0] * x + rotation[2, 1] * y + rotation[2, 2] * z + translation[2]
    return out


@numba.njit(cache=True)
def _spherical_positions(
    ranges: npt.NDArray[np.int64],
    azimuth_steps: npt.NDArray[np.int64],
    elevation_steps: npt.NDArray[np.int64],
    offset_index: int,
    cosines: npt.NDArray[np.float64],
    sines: npt.NDArray[np.float64],
    range_step: float,
    rotation: npt.NDArray[np.float64],
    translation: npt.NDArray[np.float64],
) -> npt.NDArray[np.float32]:  # pragma: no cover - compiled
    """
    The positions of a spherical-mode section, whose angles are whole angle steps.

    Args:
        ranges: the range per point, in range steps.
        azimuth_steps: the azimuth per point, in angle steps.
        elevation_steps: the elevation per point, in angle steps.
        offset_index: the table index of the angle 0.
        cosines: the cosine per angle step.
        sines: the sine per angle step.
        range_step: meters per range step.
        rotation: the rotation of the section's frame into the blob's.
        translation: its translation.

    Returns:
        (x, y, z) per point.
    """
    out = np.empty((ranges.shape[0], 3), dtype=np.float32)
    for index in range(ranges.shape[0]):
        azimuth = azimuth_steps[index] + offset_index
        elevation = elevation_steps[index] + offset_index
        distance = ranges[index] * range_step
        horizontal = distance * cosines[elevation]
        x = horizontal * cosines[azimuth]
        y = horizontal * sines[azimuth]
        z = distance * sines[elevation]
        out[index, 0] = rotation[0, 0] * x + rotation[0, 1] * y + rotation[0, 2] * z + translation[0]
        out[index, 1] = rotation[1, 0] * x + rotation[1, 1] * y + rotation[1, 2] * z + translation[1]
        out[index, 2] = rotation[2, 0] * x + rotation[2, 1] * y + rotation[2, 2] * z + translation[2]
    return out
