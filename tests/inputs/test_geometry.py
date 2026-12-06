"""Unit tests for ``RiverGeometry.from_rasters``.

The five-raster reader was the one migrated pyramids call site the suite never executed, so
the ``filterwarnings`` guard in ``[tool.pytest.ini_options]`` could not police it: a
deprecated facade call here would have warned only when someone ran the flood model. These
tests put the reader under the guard and close the coverage hole in the public classmethod.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference

from hapi.inputs import RiverGeometry

CELL_SIZE = 4000.0
"""Cell size in metres for every synthetic raster here (matches the Coello grid)."""

EPSG = 32618
"""Projected CRS (UTM 18N) for every synthetic raster here (matches the Coello grid)."""


@pytest.fixture
def write_raster(tmp_path):
    """Return a factory that writes a small GeoTIFF and yields its path.

    Args:
        tmp_path: pytest's per-test temporary directory.

    Returns:
        Callable[..., str]: A factory taking the pixel ``array`` and a file ``name``,
            returning the path of the written GeoTIFF.
    """

    def _write(array: np.ndarray, name: str) -> str:
        path = tmp_path / name
        Dataset.from_array(
            array,
            geo_ref=GeoReference(
                geo=(0.0, CELL_SIZE, 0.0, array.shape[0] * CELL_SIZE, 0.0, -CELL_SIZE),
                epsg=EPSG,
            ),
            no_data_value=-9999,
            path=path,
        ).close()
        return str(path)

    return _write


@pytest.fixture
def five_rasters(write_raster):
    """Write five distinct 3x4 rasters and return their paths in reader order.

    Args:
        write_raster: The single-raster writing factory.

    Returns:
        tuple[list[str], list[np.ndarray]]: The five paths, and the arrays written to them.
    """
    arrays = [np.full((3, 4), float(i + 1)) for i in range(5)]
    names = ["dem", "bankfull", "width", "roughness", "floodplain"]
    paths = [write_raster(a, f"{n}.tif") for a, n in zip(arrays, names, strict=True)]
    return paths, arrays


def test_from_rasters_reads_the_five_arrays_in_order(five_rasters):
    """Test that each raster lands on the attribute its position names.

    Args:
        five_rasters: Five distinct rasters and the arrays written to them.

    Test scenario:
        The reader takes five positional paths and the attributes are not interchangeable --
        the Muskingum loop reads ``bankfull_depth`` to decide whether a cell is a river cell,
        so a swap would silently change which cells route hydraulically. Each raster carries a
        distinct constant value, so a transposition shows up as a wrong attribute.
    """
    paths, arrays = five_rasters
    geometry = RiverGeometry.from_rasters(*paths)

    for name, expected in zip(
        (
            "dem",
            "bankfull_depth",
            "river_width",
            "river_roughness",
            "flood_plain_roughness",
        ),
        arrays,
        strict=True,
    ):
        np.testing.assert_array_equal(
            getattr(geometry, name), expected, err_msg=f"{name} got the wrong raster"
        )


def test_from_rasters_accepts_a_path_object(five_rasters):
    """Test that ``Path`` arguments read exactly as ``str`` ones do.

    Args:
        five_rasters: Five distinct rasters and the arrays written to them.

    Test scenario:
        The signature is typed ``str | Path`` and pyramids accepts both, so the reader must
        not depend on the argument already being a string.
    """
    paths, arrays = five_rasters
    geometry = RiverGeometry.from_rasters(*(Path(p) for p in paths))

    assert geometry.shape == (3, 4), (
        f"expected the written 3x4 grid, got {geometry.shape}"
    )
    np.testing.assert_array_equal(geometry.dem, arrays[0])


def test_from_rasters_rejects_a_raster_on_a_different_grid(write_raster, five_rasters):
    """Test that a raster of the wrong shape is named rather than carried.

    Args:
        write_raster: The single-raster writing factory.
        five_rasters: Five rasters sharing a 3x4 grid.

    Test scenario:
        A cell index must mean the same place in all five. The check lives in
        ``__post_init__``, but reaching it through ``from_rasters`` is what pins that the
        reader does not bypass the invariant -- and the message has to name the odd raster,
        since the caller passed five paths positionally.
    """
    paths, _ = five_rasters
    paths[2] = write_raster(np.ones((2, 4)), "narrow.tif")

    with pytest.raises(
        ValueError, match=r"river_width is \(2, 4\) and dem is \(3, 4\)"
    ):
        RiverGeometry.from_rasters(*paths)


def test_from_rasters_rejects_a_missing_path(five_rasters, tmp_path):
    """Test that a path which does not exist is refused by pyramids.

    Args:
        five_rasters: Five rasters sharing a 3x4 grid.
        tmp_path: pytest's per-test temporary directory.

    Test scenario:
        Path validation is delegated to ``Dataset.read_file`` rather than pre-checked, so this
        pins that the delegation still surfaces a missing file instead of failing later with a
        shape error from a partially built set.
    """
    paths, _ = five_rasters
    paths[3] = str(tmp_path / "absent.tif")

    with pytest.raises(FileNotFoundError):
        RiverGeometry.from_rasters(*paths)
