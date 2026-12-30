"""Compact 4-byte-aligned little-endian binary protocol (TVF1 / TVB1)."""

from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from typing import Any

import numpy as np

from trajview.parsers.models import Frame

MAGIC_FRAME = b"TVF1"
MAGIC_BATCH = b"TVB1"

_U32_LE = struct.Struct("<I")
_MAX_SPECIES = 65535


def _pad_json_4(raw: bytes) -> bytes:
    rem = len(raw) % 4
    if rem == 0:
        return raw
    return raw + (b" " * (4 - rem))


def encode_frame(index: int, frame: Frame) -> bytes:
    """Encode a single Frame into the 4-byte-aligned TVF1 binary format."""
    if not isinstance(index, int) or isinstance(index, bool):
        raise TypeError(f"Frame index must be an int, got {type(index).__name__}")

    positions = np.ascontiguousarray(frame.positions, dtype="<f4")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(
            f"Expected positions shape (N, 3), got {positions.shape}"
        )
    n_atoms = int(positions.shape[0])

    if len(frame.species) != n_atoms:
        raise ValueError(
            f"species length ({len(frame.species)}) does not match n_atoms ({n_atoms})"
        )

    species_table: list[str] = []
    species_to_idx: dict[str, int] = {}
    species_indices = np.empty(n_atoms, dtype="<u2")
    for i, label in enumerate(frame.species):
        idx = species_to_idx.get(label)
        if idx is None:
            idx = len(species_table)
            if idx > _MAX_SPECIES:
                raise ValueError(
                    f"Too many unique species ({idx + 1}); TVF1 supports up to {_MAX_SPECIES + 1}"
                )
            species_table.append(label)
            species_to_idx[label] = idx
        species_indices[i] = idx

    has_box = frame.box_matrix is not None
    box_bytes = b""
    if has_box:
        box_matrix = np.ascontiguousarray(frame.box_matrix, dtype="<f4")
        if box_matrix.shape != (3, 3):
            raise ValueError(f"Expected box_matrix shape (3, 3), got {box_matrix.shape}")
        if frame.box_origin is not None:
            box_origin = np.ascontiguousarray(frame.box_origin, dtype="<f4")
            if box_origin.shape != (3,):
                raise ValueError(f"Expected box_origin shape (3,), got {box_origin.shape}")
        else:
            box_origin = np.zeros(3, dtype="<f4")
        box_bytes = box_origin.tobytes() + box_matrix.tobytes()

    has_atom_ids = frame.atom_ids is not None
    atom_ids_bytes = b""
    if has_atom_ids:
        atom_ids = np.ascontiguousarray(frame.atom_ids, dtype="<i4")
        if atom_ids.shape != (n_atoms,):
            raise ValueError(
                f"Expected atom_ids shape ({n_atoms},), got {atom_ids.shape}"
            )
        atom_ids_bytes = atom_ids.tobytes()

    timestep = int(frame.timestep) if frame.timestep is not None else None
    header = {
        "index": int(index),
        "timestep": timestep,
        "n_atoms": n_atoms,
        "has_box": has_box,
        "has_atom_ids": has_atom_ids,
        "species_table": species_table,
    }
    header_json = _pad_json_4(
        json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )

    species_pad = b"\x00\x00" if (n_atoms % 2 == 1) else b""

    payload = b"".join(
        (
            MAGIC_FRAME,
            _U32_LE.pack(len(header_json)),
            header_json,
            box_bytes,
            positions.tobytes(),
            species_indices.tobytes(),
            species_pad,
            atom_ids_bytes,
        )
    )
    return payload


def decode_frame(data: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Decode a TVF1 binary payload into a dictionary of NumPy arrays and metadata."""
    view = memoryview(data)
    total = len(view)
    if total < 8:
        raise ValueError(f"TVF1 payload too short: {total} bytes")
    if total % 4 != 0:
        raise ValueError(f"TVF1 payload length ({total}) is not a multiple of 4 bytes")
    if view[:4].tobytes() != MAGIC_FRAME:
        raise ValueError(f"Invalid TVF1 magic: {view[:4].tobytes()!r}")

    (header_len,) = _U32_LE.unpack_from(view, 4)
    if header_len % 4 != 0:
        raise ValueError(f"TVF1 header length ({header_len}) is not a multiple of 4 bytes")
    offset = 8
    header_end = offset + header_len
    if header_end > total:
        raise ValueError(
            f"TVF1 header overflows buffer ({header_end} > {total})"
        )

    header_raw = view[offset:header_end].tobytes()
    header = json.loads(header_raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("TVF1 header JSON must be an object")
    offset = header_end

    n_atoms = int(header["n_atoms"])
    if n_atoms < 0:
        raise ValueError(f"Invalid negative n_atoms in TVF1 header: {n_atoms}")
    has_box = bool(header["has_box"])
    has_atom_ids = bool(header["has_atom_ids"])
    species_table = list(header["species_table"])

    box_origin: np.ndarray | None = None
    box_matrix: np.ndarray | None = None
    if has_box:
        if offset + 48 > total:
            raise ValueError("Truncated TVF1 box section")
        box_origin = np.frombuffer(view, dtype="<f4", count=3, offset=offset).astype(
            np.float32, copy=True
        )
        offset += 12
        box_matrix = (
            np.frombuffer(view, dtype="<f4", count=9, offset=offset)
            .reshape((3, 3))
            .astype(np.float32, copy=True)
        )
        offset += 36

    pos_bytes = n_atoms * 3 * 4
    if offset + pos_bytes > total:
        raise ValueError("Truncated TVF1 positions section")
    positions = (
        np.frombuffer(view, dtype="<f4", count=n_atoms * 3, offset=offset)
        .reshape((n_atoms, 3))
        .astype(np.float32, copy=True)
    )
    offset += pos_bytes

    spec_bytes = n_atoms * 2
    spec_pad = 2 if (n_atoms % 2 == 1) else 0
    if offset + spec_bytes + spec_pad > total:
        raise ValueError("Truncated TVF1 species_indices section")
    species_indices = np.frombuffer(
        view, dtype="<u2", count=n_atoms, offset=offset
    ).astype(np.uint16, copy=True)
    offset += spec_bytes + spec_pad

    if n_atoms > 0 and len(species_table) == 0:
        raise ValueError("TVF1 species_table is empty for non-empty frame")
    if n_atoms > 0 and int(np.max(species_indices)) >= len(species_table):
        raise ValueError("TVF1 species index out of range of species_table")
    species = [species_table[int(idx)] for idx in species_indices]

    atom_ids: np.ndarray | None = None
    if has_atom_ids:
        ids_bytes = n_atoms * 4
        if offset + ids_bytes > total:
            raise ValueError("Truncated TVF1 atom_ids section")
        atom_ids = np.frombuffer(view, dtype="<i4", count=n_atoms, offset=offset).astype(
            np.int32, copy=True
        )
        offset += ids_bytes

    if offset != total:
        raise ValueError(f"Unexpected trailing bytes in TVF1 payload: {total - offset}")

    return {
        "index": int(header["index"]),
        "timestep": int(header["timestep"]) if header["timestep"] is not None else None,
        "n_atoms": n_atoms,
        "has_box": has_box,
        "has_atom_ids": has_atom_ids,
        "species_table": species_table,
        "species_indices": species_indices,
        "species": species,
        "positions": positions,
        "box_origin": box_origin,
        "box_matrix": box_matrix,
        "atom_ids": atom_ids,
    }


def encode_batch(frames: Sequence[bytes | Frame | tuple[int, Frame]]) -> bytes:
    """Encode a sequence of TVF1 payloads (or Frames) into the TVB1 batch format."""
    parts: list[bytes] = [MAGIC_BATCH, _U32_LE.pack(len(frames))]
    for item in frames:
        if isinstance(item, (bytes, bytearray, memoryview)):
            raw = bytes(item)
            if len(raw) < 8 or raw[:4] != MAGIC_FRAME or len(raw) % 4 != 0:
                raise ValueError("Batch item bytes must be a valid 4-byte-aligned TVF1 payload")
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], Frame):
            raw = encode_frame(item[0], item[1])
        elif isinstance(item, Frame):
            raw = encode_frame(item.index, item)
        else:
            raise TypeError(
                f"Unsupported batch item type: {type(item).__name__} "
                "(expected TVF1 bytes, Frame, or (index, Frame))"
            )
        parts.append(_U32_LE.pack(len(raw)))
        parts.append(raw)
    return b"".join(parts)


def decode_batch(data: bytes | bytearray | memoryview) -> list[dict[str, Any]]:
    """Decode a TVB1 batch payload into a list of decoded TVF1 frame dicts."""
    view = memoryview(data)
    total = len(view)
    if total < 8:
        raise ValueError(f"TVB1 payload too short: {total} bytes")
    if total % 4 != 0:
        raise ValueError(f"TVB1 payload length ({total}) is not a multiple of 4 bytes")
    if view[:4].tobytes() != MAGIC_BATCH:
        raise ValueError(f"Invalid TVB1 magic: {view[:4].tobytes()!r}")

    (n_frames,) = _U32_LE.unpack_from(view, 4)
    offset = 8
    decoded: list[dict[str, Any]] = []
    for i in range(n_frames):
        if offset + 4 > total:
            raise ValueError(f"Truncated TVB1 frame length at entry {i}")
        (frame_len,) = _U32_LE.unpack_from(view, offset)
        offset += 4
        if frame_len % 4 != 0:
            raise ValueError(
                f"TVB1 entry {i} length ({frame_len}) is not a multiple of 4 bytes"
            )
        frame_end = offset + frame_len
        if frame_end > total:
            raise ValueError(
                f"Truncated TVB1 entry {i}: {frame_end} > {total}"
            )
        decoded.append(decode_frame(view[offset:frame_end]))
        offset = frame_end

    if offset != total:
        raise ValueError(f"Unexpected trailing bytes in TVB1 payload: {total - offset}")
    return decoded
