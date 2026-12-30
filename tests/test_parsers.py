"""Unit tests for lazy trajectory parsers and CLI inspection tool."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from trajview import Frame, TrajectoryInfo, open_trajectory
from trajview.cli import main as cli_main
from trajview.parsers.lammps import LammpsTrajectoryReader


def _write_text(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def test_lammps_orthogonal_element_type_and_sorting(tmp_path: Path) -> None:
    content = """\
ITEM: TIMESTEP
100
ITEM: NUMBER OF ATOMS
3
ITEM: BOX BOUNDS pp pp pp
0.0 10.0
-2.0 8.0
1.0 6.0
ITEM: ATOMS id element x y z
3 O 5.0 6.0 7.0
1 H 1.0 2.0 3.0
2 C 3.0 4.0 5.0
ITEM: TIMESTEP
200
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0.0 12.0
0.0 12.0
0.0 12.0
ITEM: ATOMS id type x y z
10 2 2.5 3.5 4.5
5 1 0.5 1.5 2.5
"""
    traj = _write_text(tmp_path / "ortho.lammpstrj", content)
    before_files = set(tmp_path.iterdir())

    with open_trajectory(traj) as reader:
        info = reader.info()
        assert isinstance(info, TrajectoryInfo)
        assert info.format == "lammpstrj"
        assert info.n_frames == 2
        assert info.n_atoms_first_frame == 3
        assert len(reader) == 2

        f0 = reader.get_frame(0)
        assert isinstance(f0, Frame)
        assert f0.index == 0
        assert f0.timestep == 100
        assert f0.positions.dtype == np.float32
        assert f0.positions.shape == (3, 3)
        assert f0.atom_ids is not None
        assert f0.atom_ids.dtype == np.int32
        np.testing.assert_array_equal(f0.atom_ids, np.array([1, 2, 3], dtype=np.int32))
        assert f0.species == ["H", "C", "O"]
        np.testing.assert_allclose(
            f0.positions,
            np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [5.0, 6.0, 7.0]], dtype=np.float32),
        )
        np.testing.assert_allclose(f0.box_origin, np.array([0.0, -2.0, 1.0], dtype=np.float32))
        np.testing.assert_allclose(
            f0.box_matrix,
            np.diag([10.0, 10.0, 5.0]).astype(np.float32),
        )
        assert f0.metadata["scaled"] is False
        assert f0.metadata["unwrapped"] is False
        assert f0.metadata["triclinic"] is False
        assert f0.metadata["sorted_by_id"] is True

        f1 = reader.get_frame(-1)
        assert f1.index == 1
        assert f1.timestep == 200
        np.testing.assert_array_equal(f1.atom_ids, np.array([5, 10], dtype=np.int32))
        assert f1.species == ["1", "2"]
        np.testing.assert_allclose(
            f1.positions,
            np.array([[0.5, 1.5, 2.5], [2.5, 3.5, 4.5]], dtype=np.float32),
        )

    assert set(tmp_path.iterdir()) == before_files


def test_lammps_dump_extension_and_small_chunk_boundaries(tmp_path: Path) -> None:
    content = """\
ITEM: TIMESTEP
0
ITEM: NUMBER OF ATOMS
1
ITEM: BOX BOUNDS pp pp pp
0.0 5.0
0.0 5.0
0.0 5.0
ITEM: ATOMS id type x y z
1 1 1.0 2.0 3.0
ITEM: TIMESTEP
10
ITEM: NUMBER OF ATOMS
1
ITEM: BOX BOUNDS pp pp pp
0.0 5.0
0.0 5.0
0.0 5.0
ITEM: ATOMS id type x y z
1 1 2.0 3.0 4.0
ITEM: TIMESTEP
20
ITEM: NUMBER OF ATOMS
1
ITEM: BOX BOUNDS pp pp pp
0.0 5.0
0.0 5.0
0.0 5.0
ITEM: ATOMS id type x y z
1 1 3.0 4.0 5.0
"""
    traj = _write_text(tmp_path / "small.dump", content)

    with open_trajectory(traj) as reader:
        assert reader.info().format == "lammpstrj"
        assert reader.info().n_frames == 3

    # Deliberately tiny chunk size to stress marker overlap across boundaries
    with LammpsTrajectoryReader(traj, chunk_size=19) as reader:
        assert reader.info().n_frames == 3
        assert reader.get_frame(1).timestep == 10
        assert reader.get_frame(2).timestep == 20


def test_lammps_triclinic_scaled_and_unwrapped_scaled(tmp_path: Path) -> None:
    # True box parameters:
    xlo, xhi = 1.0, 11.0
    ylo, yhi = -2.0, 6.0
    zlo, zhi = 0.5, 5.5
    xy, xz, yz = 2.0, -1.5, 1.0

    # Official LAMMPS bounding box values
    xlo_b = xlo + min(0.0, xy, xz, xy + xz)
    xhi_b = xhi + max(0.0, xy, xz, xy + xz)
    ylo_b = ylo + min(0.0, yz)
    yhi_b = yhi + max(0.0, yz)
    zlo_b, zhi_b = zlo, zhi

    origin = np.array([xlo, ylo, zlo], dtype=np.float64)
    cell = np.array(
        [
            [xhi - xlo, 0.0, 0.0],
            [xy, yhi - ylo, 0.0],
            [xz, yz, zhi - zlo],
        ],
        dtype=np.float64,
    )
    scaled_f0 = np.array([[0.25, 0.5, 0.75], [0.0, 1.0, 0.2]], dtype=np.float64)
    expected_f0 = origin + scaled_f0 @ cell

    scaled_f1 = np.array([[1.2, -0.3, 0.4]], dtype=np.float64)
    expected_f1 = origin + scaled_f1 @ cell

    content = f"""\
ITEM: TIMESTEP
50
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS xy xz yz pp pp pp
{xlo_b} {xhi_b} {xy}
{ylo_b} {yhi_b} {xz}
{zlo_b} {zhi_b} {yz}
ITEM: ATOMS id type xs ys zs
2 2 {scaled_f0[1, 0]} {scaled_f0[1, 1]} {scaled_f0[1, 2]}
1 1 {scaled_f0[0, 0]} {scaled_f0[0, 1]} {scaled_f0[0, 2]}
ITEM: TIMESTEP
60
ITEM: NUMBER OF ATOMS
1
ITEM: BOX BOUNDS xy xz yz pp pp pp
{xlo_b} {xhi_b} {xy}
{ylo_b} {yhi_b} {xz}
{zlo_b} {zhi_b} {yz}
ITEM: ATOMS id element xsu ysu zsu
1 Ar {scaled_f1[0, 0]} {scaled_f1[0, 1]} {scaled_f1[0, 2]}
"""
    traj = _write_text(tmp_path / "triclinic.lammpstrj", content)

    with open_trajectory(traj) as reader:
        f0 = reader.get_frame(0)
        assert f0.metadata["triclinic"] is True
        assert f0.metadata["scaled"] is True
        assert f0.metadata["unwrapped"] is False
        assert f0.metadata["coord_columns"] == ["xs", "ys", "zs"]
        np.testing.assert_allclose(f0.box_origin, origin.astype(np.float32), atol=1e-5)
        np.testing.assert_allclose(f0.box_matrix, cell.astype(np.float32), atol=1e-5)
        np.testing.assert_allclose(f0.positions, expected_f0.astype(np.float32), atol=1e-5)

        f1 = reader.get_frame(1)
        assert f1.metadata["scaled"] is True
        assert f1.metadata["unwrapped"] is True
        assert f1.metadata["coord_columns"] == ["xsu", "ysu", "zsu"]
        assert f1.species == ["Ar"]
        np.testing.assert_allclose(f1.positions, expected_f1.astype(np.float32), atol=1e-5)


def test_lammps_coordinate_priority_and_variable_atoms_including_zero(tmp_path: Path) -> None:
    content = """\
ITEM: TIMESTEP
0
ITEM: NUMBER OF ATOMS
1
ITEM: BOX BOUNDS pp pp pp
0.0 10.0
0.0 10.0
0.0 10.0
ITEM: ATOMS id type xs ys zs xu yu zu x y z
1 1 0.1 0.2 0.3 9.0 9.0 9.0 3.0 4.0 5.0
ITEM: TIMESTEP
1
ITEM: NUMBER OF ATOMS
0
ITEM: BOX BOUNDS pp pp pp
0.0 10.0
0.0 10.0
0.0 10.0
ITEM: ATOMS id type xu yu zu
ITEM: TIMESTEP
2
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0.0 10.0
0.0 10.0
0.0 10.0
ITEM: ATOMS id type xs ys zs xu yu zu
1 1 0.1 0.2 0.3 7.0 8.0 9.0
2 2 0.4 0.5 0.6 11.0 12.0 13.0
"""
    traj = _write_text(tmp_path / "priority.lammpstrj", content)

    with open_trajectory(traj) as reader:
        assert reader.info().n_frames == 3

        f0 = reader.get_frame(0)
        assert f0.metadata["coord_columns"] == ["x", "y", "z"]
        np.testing.assert_allclose(f0.positions, np.array([[3.0, 4.0, 5.0]], dtype=np.float32))

        f1 = reader.get_frame(1)
        assert f1.positions.shape == (0, 3)
        assert f1.species == []
        assert f1.atom_ids is not None and f1.atom_ids.shape == (0,)

        f2 = reader.get_frame(2)
        assert f2.metadata["coord_columns"] == ["xu", "yu", "zu"]
        assert f2.metadata["scaled"] is False
        assert f2.metadata["unwrapped"] is True
        np.testing.assert_allclose(
            f2.positions,
            np.array([[7.0, 8.0, 9.0], [11.0, 12.0, 13.0]], dtype=np.float32),
        )


def test_xyz_multiframe_variable_atoms_extra_columns_and_blank_lines(tmp_path: Path) -> None:
    content = """\
3
frame 0 comment with extra info
O  0.000  0.000  0.000  0.1 -0.2
H  0.957  0.000  0.000  extra_token
H -0.240  0.927  0.000

2
frame 1 comment
C 1.0 2.0 3.0 99
N 4.0 5.0 6.0


"""
    traj = _write_text(tmp_path / "multi.xyz", content)

    with open_trajectory(traj) as reader:
        info = reader.info()
        assert info.format == "xyz"
        assert info.n_frames == 2
        assert info.n_atoms_first_frame == 3

        f1 = reader.get_frame(-1)
        assert f1.index == 1
        assert f1.timestep is None
        assert f1.atom_ids is None
        assert f1.box_matrix is None
        assert f1.box_origin is None
        assert f1.metadata["comment"] == "frame 1 comment"
        assert f1.species == ["C", "N"]
        np.testing.assert_allclose(
            f1.positions,
            np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        )

        f0 = reader.get_frame(0)
        assert f0.index == 0
        assert f0.metadata["comment"] == "frame 0 comment with extra info"
        assert f0.species == ["O", "H", "H"]
        assert f0.positions.shape == (3, 3)


def test_pdb_single_frame_triclinic_cryst1_and_element_fallback(tmp_path: Path) -> None:
    a, b, c = 10.0, 12.0, 15.0
    alpha, beta, gamma = 90.0, 90.0, 120.0
    cryst_line = f"CRYST1{a:9.3f}{b:9.3f}{c:9.3f}{alpha:7.2f}{beta:7.2f}{gamma:7.2f} P 1           1\n"
    atom1 = f"{'ATOM  ':6s}{1:5d} {'CA':^4s} {'ALA':3s} {'A':1s}{1:4d}    {1.234:8.3f}{2.345:8.3f}{3.456:8.3f}  1.00  0.00          {'C':>2s}\n"
    # Blank element field -> fallback to atom name '1HG2' cleaned to 'HG'
    atom2 = f"{'HETATM':6s}{2:5d} {'1HG2':4s} {'LIG':3s} {'B':1s}{2:4d}    {4.000:8.3f}{5.000:8.3f}{6.000:8.3f}  1.00  0.00            \n"
    traj = _write_text(tmp_path / "single.pdb", cryst_line + atom1 + atom2 + "END\n")

    with open_trajectory(traj) as reader:
        info = reader.info()
        assert info.format == "pdb"
        assert info.n_frames == 1
        assert info.n_atoms_first_frame == 2

        f0 = reader.get_frame(0)
        assert f0.species == ["C", "HG"]
        np.testing.assert_array_equal(f0.atom_ids, np.array([1, 2], dtype=np.int32))
        np.testing.assert_allclose(
            f0.positions,
            np.array([[1.234, 2.345, 3.456], [4.0, 5.0, 6.0]], dtype=np.float32),
            atol=1e-3,
        )
        assert f0.box_origin is not None
        np.testing.assert_allclose(f0.box_origin, np.zeros(3, dtype=np.float32))
        expected_cell = np.array(
            [
                [a, 0.0, 0.0],
                [b * math.cos(math.radians(gamma)), b * math.sin(math.radians(gamma)), 0.0],
                [0.0, 0.0, c],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(f0.box_matrix, expected_cell, atol=1e-4)


def test_pdb_multimodel_global_and_per_model_cryst1(tmp_path: Path) -> None:
    global_cryst = f"CRYST1{20.0:9.3f}{21.0:9.3f}{22.0:9.3f}{90.0:7.2f}{90.0:7.2f}{90.0:7.2f} P 1           1\n"
    local_cryst = f"CRYST1{30.0:9.3f}{31.0:9.3f}{32.0:9.3f}{90.0:7.2f}{90.0:7.2f}{90.0:7.2f} P 1           1\n"
    m1_atom = f"{'ATOM  ':6s}{1:5d} {'OW':^4s} {'SOL':3s} {' ':1s}{1:4d}    {1.0:8.3f}{2.0:8.3f}{3.0:8.3f}  1.00  0.00          {'O':>2s}\n"
    m2_atom = f"{'ATOM  ':6s}{1:5d} {'OW':^4s} {'SOL':3s} {' ':1s}{1:4d}    {7.0:8.3f}{8.0:8.3f}{9.0:8.3f}  1.00  0.00          {'O':>2s}\n"
    m3_atom = f"{'ATOM  ':6s}{1:5d} {'HW1':4s} {'SOL':3s} {' ':1s}{1:4d}    {10.0:8.3f}{11.0:8.3f}{12.0:8.3f}  1.00  0.00            \n"
    content = (
        global_cryst
        + "MODEL        1\n"
        + m1_atom
        + "ENDMDL\n"
        + "MODEL        2\n"
        + local_cryst
        + m2_atom
        + "ENDMDL\n"
        + "MODEL        3\n"
        + m3_atom
        + "ENDMDL\n"
    )
    traj = _write_text(tmp_path / "models.pdb", content)

    with open_trajectory(traj) as reader:
        info = reader.info()
        assert info.n_frames == 3
        assert info.n_atoms_first_frame == 1

        f0 = reader.get_frame(0)
        assert f0.metadata["model_number"] == 1
        np.testing.assert_allclose(f0.box_matrix, np.diag([20.0, 21.0, 22.0]).astype(np.float32))

        f1 = reader.get_frame(1)
        assert f1.metadata["model_number"] == 2
        np.testing.assert_allclose(f1.box_matrix, np.diag([30.0, 31.0, 32.0]).astype(np.float32))
        np.testing.assert_allclose(f1.positions, np.array([[7.0, 8.0, 9.0]], dtype=np.float32))

        f2 = reader.get_frame(-1)
        assert f2.index == 2
        assert f2.metadata["model_number"] == 3
        assert f2.species == ["HW"]
        np.testing.assert_allclose(f2.box_matrix, np.diag([20.0, 21.0, 22.0]).astype(np.float32))


def test_random_access_errors_and_closed_reader(tmp_path: Path) -> None:
    xyz = _write_text(
        tmp_path / "sample.xyz",
        "1\nf0\nH 0 0 0\n1\nf1\nH 1 1 1\n1\nf2\nH 2 2 2\n",
    )
    reader = open_trajectory(xyz)
    assert reader.get_frame(2).index == 2
    assert reader.get_frame(-3).index == 0
    assert reader.get_frame(1).index == 1

    with pytest.raises(IndexError):
        reader.get_frame(3)
    with pytest.raises(IndexError):
        reader.get_frame(-4)

    reader.close()
    with pytest.raises(ValueError):
        reader.get_frame(0)

    bad_ext = _write_text(tmp_path / "bad.dcd", "")
    with pytest.raises(ValueError):
        open_trajectory(bad_ext)

    with pytest.raises(FileNotFoundError):
        open_trajectory(tmp_path / "missing.xyz")


def test_cli_inspect_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    content = """\
ITEM: TIMESTEP
42
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0.0 10.0
0.0 10.0
0.0 10.0
ITEM: ATOMS id element x y z
1 O 1.0 2.0 3.0
2 H 4.0 5.0 6.0
"""
    traj = _write_text(tmp_path / "cli_test.lammpstrj", content)

    rc = cli_main(["inspect", str(traj), "--frame", "0"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "Format:" in captured.out
    assert "lammpstrj" in captured.out
    assert "Timestep:" in captured.out
    assert "42" in captured.out
    assert "Peak RSS:" in captured.out
    assert "Box a:" in captured.out

    proc = subprocess.run(
        [sys.executable, "-m", "trajview.cli", "inspect", str(traj), "--frame", "-1"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Frame index:   0" in proc.stdout
