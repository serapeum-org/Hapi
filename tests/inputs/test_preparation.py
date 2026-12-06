import ast
import tomllib
import warnings
from math import ceil
from pathlib import Path

import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference
from pyramids.dataset import DatasetCollection as Datacube
from pyramids.feature import FeatureCollection
from shapely.geometry import Polygon

from hapi.inputs import PARAMETERS_LIST, Inputs, read_rasters
from hapi.inputs.rasters import _infer_date_format

# UTM 18N covers the Coello basin, which the fixtures carry in geographic coordinates.
PARAMETER_EPSG = 32618
PARAMETER_CELL_SIZE = 5_000.0
PARAMETER_MARGIN = 10_000.0
# Separates the two parameter sets so a bound says which directory it came from:
# `max/` rasters are built around this offset, `min/` rasters around zero. In the older
# single-set fixture it is instead added to the border ring, to put an unmasked read far
# from the in-basin value.
PARAMETER_OUTSIDE_OFFSET = 1_000
# Second in-basin value, offset from the one the bound's column must report, so `min` and
# `max` differ inside the mask and each assertion pins its own statistic. Small enough to
# stay clear of the +/-1 border ring, large enough to exceed assert_allclose's default rtol.
PARAMETER_SPREAD = 0.5


def test_prepare_inputs(
    coello_prec_path: str, coello_acc_path: str, rrm_test_results: str
):
    """Test prepare_inputs function in Inputs class"""
    rpath = Path(f"{rrm_test_results}/prepare_inputs")
    # if rpath.exists():
    #     rpath.unlink()

    inputs = Inputs(coello_acc_path)
    inputs.prepare_inputs(coello_prec_path, rpath)
    assert rpath.exists()
    files = list(rpath.iterdir())
    assert len(files) == 10
    cube = Datacube.from_files(rpath)
    # if rpath.exists():
    #     rpath.unlink()


class TestExtractParameters:
    @pytest.mark.fig_share
    def test_as_raster(
        self,
        download_03_parameter,
        coello_prec_path: str,
        coello_acc_path: str,
        rrm_test_results: str,
    ):
        """Test extract_parameters function in Inputs class"""
        rpath = Path(f"{rrm_test_results}/extract_parameter")
        # if rpath.exists():
        #     rpath.unlink()

        inputs = Inputs(coello_acc_path)
        inputs.extract_parameters(None, "3", as_raster=True, save_to=rpath)
        assert rpath.exists()
        files = list(rpath.iterdir())
        assert len(files) == 19
        cube = Datacube.from_files(rpath)
        # if rpath.exists():
        #     rpath.unlink()

    # def test_as_raster_false(
    #     self,
    #     download_03_parameter,
    #     coello_acc_path: str,
    #     coello_basin: FeatureCollection,
    # ):
    #     """Test extract_parameters function in Inputs class"""
    #     inputs = Inputs(coello_acc_path)
    #     par = inputs.extract_parameters(coello_basin, "03")
    #     par_vals = [
    #         0.8952,
    #         1.0,
    #         1.230,
    #         3.099,
    #         0.07358,
    #         0.05464,
    #         548.72,
    #         3.085,
    #         1.0,
    #         0.911,
    #         0.8657,
    #         0.5961,
    #         0.09381,
    #         38.313,
    #         3.919,
    #         1.873,
    #         1.0,
    #         0.20,
    #     ]
    #     assert np.isclose(
    #         par.loc[:, "max"].to_list(), par_vals, atol=0.001, rtol=0.001
    #     ).all()


@pytest.fixture
def max_min_parameter_set(tmp_path, coello_basin, monkeypatch) -> None:
    """Write synthetic `max/` and `min/` HBV parameter sets over the Coello basin.

    `extract_parameters_boundaries` reads two directories of 18 rasters and reports one
    statistic from each, so each raster is built to discriminate all three ways the reader
    can be wrong:

    - **Wrong directory.** The `max/` set is built around `PARAMETER_OUTSIDE_OFFSET` and
      the `min/` set around zero, so a bound says which directory it came from. This is
      what catches both loops being wired to the same one.
    - **Wrong statistic column.** Inside the basin each raster carries two values, one
      `PARAMETER_SPREAD` from the other, on alternating rows: the value the bound's column
      must report (the maximum in `max/`, the minimum in `min/`) and one on the far side.
      So `min != max` inside the mask and reading the other column fails.
    - **No mask.** A border ring the basin cannot reach sits beyond the reported value --
      above it in `max/`, below it in `min/` -- so an unmasked read reports the ring.

    The two in-basin values are laid out as contiguous top/bottom halves, not alternating
    rows. `extract_parameters_boundaries` reads `stats()` at its default `approx_ok=True`,
    so GDAL computes approximate statistics from a decimated sample of the band -- which
    aliases a row-parity pattern and reports `min == max`, making the whole raster
    non-discriminating. Measured on this grid: parity gives `min=1001.00 max=1001.00` at
    `approx_ok=True` (and `min=1000.50` only at `approx_ok=False`), while the halves give
    `min=1000.50 max=1001.00` either way.

    Args:
        tmp_path: Pytest temporary directory.
        coello_basin: The Coello catchment polygon fixture.
        monkeypatch: Pytest monkeypatch fixture, used to point `HAPI_DATA_DIR` here.
    """
    x_min, y_min, x_max, y_max = coello_basin.to_crs(crs=PARAMETER_EPSG).total_bounds
    ring = int(PARAMETER_MARGIN / PARAMETER_CELL_SIZE)
    cols = 2 * ring + ceil((x_max - x_min) / PARAMETER_CELL_SIZE)
    rows = 2 * ring + ceil((y_max - y_min) / PARAMETER_CELL_SIZE)

    for bound, offset in (("max", PARAMETER_OUTSIDE_OFFSET), ("min", 0)):
        directory = tmp_path / bound
        directory.mkdir()
        for position, name in enumerate(PARAMETERS_LIST, start=1):
            reported = offset + position
            if bound == "max":
                other, ring_value = reported - PARAMETER_SPREAD, reported + 1
            else:
                other, ring_value = reported + PARAMETER_SPREAD, reported - 1
            array = np.full((rows, cols), float(ring_value), dtype=np.float32)
            array[ring:-ring, ring:-ring] = float(other)
            half = ring + (rows - 2 * ring) // 2
            array[ring:half, ring:-ring] = float(reported)
            Dataset.from_array(
                array,
                geo_ref=GeoReference(
                    geo=(
                        x_min - PARAMETER_MARGIN,
                        PARAMETER_CELL_SIZE,
                        0.0,
                        y_max + PARAMETER_MARGIN,
                        0.0,
                        -PARAMETER_CELL_SIZE,
                    ),
                    epsg=PARAMETER_EPSG,
                ),
                no_data_value=-9999.0,
                path=directory / f"{name}.tif",
            ).close()

    monkeypatch.setenv("HAPI_DATA_DIR", str(tmp_path))


def test_extract_parameters_boundaries_reads_each_bound_from_its_directory(
    coello_basin: FeatureCollection, max_min_parameter_set
):
    """Test that the upper bound comes from `max/` and the lower from `min/`.

    Args:
        coello_basin: The Coello catchment polygon fixture.
        max_min_parameter_set: Synthetic `max/` and `min/` sets under `HAPI_DATA_DIR`.

    Test scenario:
        The real test of this reader is `fig_share`-marked, so it needs the FigShare
        download and never runs in CI -- which left the two zonal-statistics calls
        unexercised. The two sets are offset by a known constant, so swapping the
        directories or reading the wrong column shows up as a numeric mismatch rather than
        as a plausible-looking frame.
    """
    par = Inputs.extract_parameters_boundaries(coello_basin)

    positions = np.arange(1, len(PARAMETERS_LIST) + 1, dtype=float)

    assert list(par.index) == PARAMETERS_LIST, (
        f"expected one row per parameter in PARAMETERS_LIST order, got {list(par.index)}"
    )
    np.testing.assert_allclose(
        par["ub"].to_numpy(dtype=float),
        positions + PARAMETER_OUTSIDE_OFFSET,
        err_msg="ub must be the max/ raster's basin value, one per parameter",
    )
    np.testing.assert_allclose(
        par["lb"].to_numpy(dtype=float),
        positions,
        err_msg="lb must be the min/ raster's basin value, one per parameter",
    )


def test_extract_parameters_boundaries_requires_the_max_and_min_directories(
    coello_basin: FeatureCollection, tmp_path, monkeypatch
):
    """Test that a data directory without `max/` and `min/` is refused.

    Args:
        coello_basin: The Coello catchment polygon fixture.
        tmp_path: Pytest temporary directory.
        monkeypatch: Pytest monkeypatch fixture, used to point `HAPI_DATA_DIR` here.

    Test scenario:
        `HAPI_DATA_DIR` is where the FigShare download lands, so on a machine that has
        never run it the directory exists but is empty. The reader has to say so rather
        than failing later inside pyramids on a missing file.
    """
    monkeypatch.setenv("HAPI_DATA_DIR", str(tmp_path))

    with pytest.raises(FileNotFoundError):
        Inputs.extract_parameters_boundaries(coello_basin)


@pytest.mark.fig_share
def test_extract_parameters_boundaries(
    download_max_min_parameter, coello_basin: FeatureCollection
):
    """Test extract_parameters function in Inputs class"""
    par = Inputs.extract_parameters_boundaries(coello_basin)
    upper_bound_valid = [
        2.262565,
        1,
        1.49494,
        4.502295,
        0.138411,
        0.079819,
        608.27124,
        3.669066,
        1,
        1,
        0.865717,
        0.8,
        0.107622,
        72.304459,
        5.275979,
        2.34628,
        1,
        0.2,
    ]
    lower_bound_valid = [
        -0.966476,
        1,
        1.044623,
        0.55258,
        0.035901,
        0.011214,
        50,
        1.148444,
        1,
        0.460137,
        0.227757,
        0.123802,
        0.005037,
        16.123743,
        1.657871,
        1.194185,
        1,
        0.2,
    ]
    assert np.isclose(
        par.loc[:, "ub"], upper_bound_valid, rtol=0.00001, atol=0.00001
    ).all()
    assert np.isclose(
        par.loc[:, "lb"], lower_bound_valid, rtol=0.00001, atol=0.00001
    ).all()


def test_create_lumped_parameter():
    path = "tests/datasets/coello/prec"
    lumped_data = Inputs.create_lumped_inputs(
        path,
        regex_string=r"\d{4}.\d{2}.\d{2}",
        date=True,
        file_name_data_fmt="%Y.%m.%d",
    )
    # independent expectation: numpy mean over the valid (non-nodata) cells of
    # each raster, bypassing the GDAL band-statistics path that
    # create_lumped_inputs relies on (pyramids >= 0.32 returns exact band
    # statistics instead of the sampled values returned by older versions)
    cube = Datacube.from_files(
        path, date_format="%Y.%m.%d", date_regex=r"\d{4}.\d{2}.\d{2}"
    )
    expected = []
    for i in range(cube.time_length):
        dataset = cube.iloc(i)
        arr = dataset.io.read_array(band=0).astype(np.float64)
        valid = arr[~np.isclose(arr, dataset.no_data_value[0], rtol=1e-5)]
        expected.append(valid.mean())
    assert len(lumped_data) == 10
    assert np.isclose(lumped_data, expected, atol=0.001, rtol=0.001).all()
    # anchor a couple of values against fixed references so a regression in the
    # raw raster reads cannot silently shift both sides of the comparison
    assert np.isclose(lumped_data[1], 0.2987198, atol=0.001)
    assert np.isclose(lumped_data[2], 44.0648258, atol=0.001)


class TestChronologicalReading:
    """Tests for the date-ordered reading that replaced ``Inputs.rename_files``."""

    def test_create_lumped_inputs_orders_by_parsed_date(self, tmp_path):
        """Test that Hapi reads a raster folder chronologically without a rename step.

        Args:
            tmp_path: pytest's per-test temporary directory.

        Test scenario:
            This is the capability that justified deleting ``Inputs.rename_files``, whose
            only purpose was to rewrite file names with an order prefix. Three uniform
            rasters are written whose dates are deliberately not in name order, each with
            a distinct value, and read through ``Inputs.create_lumped_inputs`` — Hapi's
            own consumer of ordered reading. Its per-raster spatial means must come back
            chronologically. Exercising ``Inputs`` rather than ``Datacube`` directly is
            what makes this a test of Hapi: the previous version called pyramids straight
            and passed unchanged against ``main``.
        """
        for stamp, value in (
            ("2020.02.01", 3.0),
            ("2020.01.02", 1.0),
            ("2020.01.10", 2.0),
        ):
            Dataset.from_array(
                np.full((2, 2), value, dtype="float32"),
                geo_ref=GeoReference(
                    top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326
                ),
                no_data_value=-9999.0,
                path=tmp_path / f"prec_{stamp}.tif",
            ).close()

        averages = Inputs.create_lumped_inputs(
            tmp_path,
            regex_string=r"\d{4}.\d{2}.\d{2}",
            date=True,
            file_name_data_fmt="%Y.%m.%d",
        )

        assert [float(v) for v in averages] == [1.0, 2.0, 3.0], (
            "Hapi must return the catchment averages in date order, so no rename step "
            f"is needed; got {[float(v) for v in averages]}"
        )

    def test_rename_files_is_gone(self):
        """Test that the deleted helper is no longer on the public surface.

        Test scenario:
            ``Inputs.rename_files`` was removed because pyramids already orders by the
            parsed date. Pinning its absence keeps a merge from quietly reintroducing it.
        """
        assert not hasattr(Inputs, "rename_files"), (
            "Inputs.rename_files was deleted; read_multiple_files(with_order=True) "
            "supersedes it"
        )


class TestPrepareInputs:
    """Tests for ``Inputs.prepare_inputs``."""

    def test_missing_inputs_dir_raises_before_opening_the_dem(self, tmp_path):
        """Test that a missing input directory fails fast, without reading the DEM.

        Args:
            tmp_path: pytest's per-test temporary directory.

        Test scenario:
            The validation used to run *after* ``Dataset.read_file(self.source_dem)``, so
            a missing input directory surfaced only once the DEM had been opened — and a
            bogus DEM path raised the wrong error first. The DEM path here does not exist
            either; the ``FileNotFoundError`` must still name the input directory.
        """
        missing = tmp_path / "absent"

        with pytest.raises(FileNotFoundError) as exc_info:
            Inputs("dem-that-does-not-exist.tif").prepare_inputs(
                missing, tmp_path / "out"
            )

        assert str(missing) in str(exc_info.value), (
            "the error should name the missing input directory, not the DEM; got "
            f"{exc_info.value}"
        )

    def test_accepts_path_objects_for_both_directories(self, tmp_path):
        """Test that ``pathlib.Path`` arguments are accepted for input and output.

        Args:
            tmp_path: pytest's per-test temporary directory.

        Test scenario:
            The signature is annotated ``str | Path``, but the body used to warn (via a
            bare ``print``) whenever ``outputs_dir`` was not a ``str`` — contradicting the
            annotation while doing nothing. Passing ``Path`` for both arguments must work
            silently and write the aligned rasters.
        """
        dem_path = tmp_path / "dem.tif"
        Dataset.from_array(
            np.ones((4, 4), dtype="float32"),
            geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=1.0, epsg=4326),
            no_data_value=-9999.0,
            path=dem_path,
        ).close()

        src_dir = tmp_path / "src"
        src_dir.mkdir()
        Dataset.from_array(
            np.full((4, 4), 5.0, dtype="float32"),
            geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=1.0, epsg=4326),
            no_data_value=-9999.0,
            path=src_dir / "prec_2020.01.01.tif",
        ).close()

        out_dir = tmp_path / "out"
        Inputs(dem_path).prepare_inputs(src_dir, out_dir)

        assert [f.name for f in sorted(out_dir.iterdir())] == ["prec_2020.01.01.tif"], (
            f"expected the source file name to be preserved, got {list(out_dir.iterdir())}"
        )


class TestVectorTypes:
    """Tests that Hapi speaks pyramids' vector type and no longer needs geopandas."""

    @pytest.fixture
    def basin(self):
        """Return a single-polygon catchment as a plain GeoDataFrame.

        Returns:
            GeoDataFrame: One square polygon in WGS 84.
        """
        return FeatureCollection(
            {"id": [1]},
            geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])],
            crs="EPSG:4326",
        )

    @pytest.fixture
    def utm_parameter_set(self, tmp_path, coello_basin, monkeypatch) -> str:
        """Write the 18 HBV parameter rasters in UTM 18N over the Coello basin.

        Each raster holds its own 1-based position in `PARAMETERS_LIST` over the basin
        bounding box, and `PARAMETER_OUTSIDE_OFFSET` above that in a border ring that the
        basin cannot reach. A statistic read back therefore says both which file it came
        from and whether the basin was applied as a mask: an unmasked read would report
        the ring value instead.

        The rasters are projected while the basin is geographic, matching the real Beck
        et al. sets, which are not necessarily in the catchment's CRS.

        Args:
            tmp_path: Pytest temporary directory.
            coello_basin: The Coello catchment polygon fixture.
            monkeypatch: Pytest monkeypatch fixture, used to point `HAPI_DATA_DIR` here.

        Returns:
            str: The scenario name to pass to `extract_parameters`.
        """
        scenario = "1"
        directory = tmp_path / scenario
        directory.mkdir()

        x_min, y_min, x_max, y_max = coello_basin.to_crs(
            crs=PARAMETER_EPSG
        ).total_bounds
        ring = int(PARAMETER_MARGIN / PARAMETER_CELL_SIZE)
        cols = 2 * ring + ceil((x_max - x_min) / PARAMETER_CELL_SIZE)
        rows = 2 * ring + ceil((y_max - y_min) / PARAMETER_CELL_SIZE)

        for position, name in enumerate(PARAMETERS_LIST, start=1):
            array = np.full(
                (rows, cols), position + PARAMETER_OUTSIDE_OFFSET, dtype=np.float32
            )
            array[ring:-ring, ring:-ring] = position
            Dataset.from_array(
                array,
                geo_ref=GeoReference(
                    geo=(
                        x_min - PARAMETER_MARGIN,
                        PARAMETER_CELL_SIZE,
                        0.0,
                        y_max + PARAMETER_MARGIN,
                        0.0,
                        -PARAMETER_CELL_SIZE,
                    ),
                    epsg=PARAMETER_EPSG,
                ),
                no_data_value=-9999.0,
                path=directory / f"{name}.tif",
            ).close()

        monkeypatch.setenv("HAPI_DATA_DIR", str(tmp_path))
        return scenario

    def test_extract_parameters_accepts_a_frame(self, coello_basin, utm_parameter_set):
        """Test the zonal-statistics branch of `extract_parameters`.

        Args:
            coello_basin: The Coello catchment polygon fixture.
            utm_parameter_set: Synthetic projected parameter set; its name is the scenario.

        Test scenario:
            `as_raster=False` had no live coverage — the only other test for the method
            passes `as_raster=True`, which takes the other branch, and it reaches its data
            through a live FigShare download besides. Exercising Hapi here rather than
            calling `FeatureCollection(...)` directly is the point: a test that only wraps
            a frame proves nothing about Hapi and passes against `main` too.

            The parameter set is built here rather than downloaded because the real one
            comes from FigShare into `HAPI_DATA_DIR`, which is empty on CI.

            Each raster carries its own position over the basin and a higher value in a
            border ring, so the statistics below pin three things: the rows come back one
            per parameter in `PARAMETERS_LIST` order, each row's statistic came from its
            own file, and the basin was applied as a mask — reading a whole raster would
            report the ring value instead.
        """
        inputs = Inputs("tests/datasets/coello/gis/acc4000.tif")

        stats = inputs.extract_parameters(
            coello_basin, utm_parameter_set, as_raster=False
        )

        positions = [float(position) for position in range(1, len(PARAMETERS_LIST) + 1)]
        assert list(stats.columns) == ["min", "max", "mean", "std"], (
            f"expected the four stat columns, got {list(stats.columns)}"
        )
        assert list(stats.index) == PARAMETERS_LIST, (
            f"expected one row per HBV parameter in order, got {list(stats.index)}"
        )
        assert stats["mean"].astype(float).tolist() == pytest.approx(positions), (
            "each raster should report its own position as the in-basin mean; got "
            f"{stats['mean'].tolist()}"
        )
        assert stats["max"].astype(float).tolist() == pytest.approx(positions), (
            "a max above the position means the out-of-basin ring was read, so the "
            f"basin was not applied as a mask; got {stats['max'].tolist()}"
        )

    def test_hapi_does_not_import_geopandas(self):
        """Test that no Hapi module imports geopandas directly.

        Test scenario:
            geopandas was dropped from ``[project].dependencies`` because nothing in
            ``src/hapi`` imports it any more — it arrives transitively through
            pyramids-core. That matters beyond tidiness: pyramids excludes geopandas on
            win_arm64 (it vendors the vector stack there), and Hapi's unconditional pin
            overrode that exclusion. This scan keeps the import from creeping back and
            re-breaking that platform.
        """
        offenders = []
        # tests/ too: the runtime dependency was dropped, so a geopandas import anywhere
        # the suite loads breaks collection on win_arm64, where it cannot be installed.
        repo_root = Path(__file__).resolve().parents[2]
        roots = [repo_root / "src" / "hapi", repo_root / "tests"]
        for module in sorted(m for root in roots for m in root.rglob("*.py")):
            with warnings.catch_warnings():
                # Parsing every test module surfaces unrelated pre-existing escape
                # warnings (e.g. a Windows path in a calibration fixture); this guard is
                # about imports, not lexical hygiene.
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(module.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                if any(name.split(".")[0] == "geopandas" for name in names):
                    offenders.append(f"{module}:{node.lineno}")

        assert not offenders, (
            "these modules import geopandas directly; use pyramids.feature."
            f"FeatureCollection instead: {offenders}"
        )

    def test_geopandas_is_not_a_declared_dependency(self):
        """Test that geopandas is absent from the project's runtime dependencies.

        Test scenario:
            Pairs with the import scan: the declaration and the imports must agree, so a
            future edit cannot reinstate the pin without also reinstating a use for it.
        """
        repo_root = Path(__file__).resolve().parents[2]
        manifest = tomllib.loads(
            (repo_root / "pyproject.toml").read_text(encoding="utf-8")
        )
        declared = manifest["project"]["dependencies"]

        assert not any("geopandas" in spec for spec in declared), (
            "geopandas is declared again in [project].dependencies but nothing in "
            "src/hapi imports it; it arrives transitively via pyramids-core, which "
            "deliberately excludes it on win_arm64"
        )


class TestReadRastersOrdering:
    """Tests for ``read_rasters``, the adapter over ``DatasetCollection.from_files``."""

    @pytest.fixture
    def unpadded_rasters(self, tmp_path):
        """Write 12 rasters whose index is not zero-padded, each holding its own index.

        Args:
            tmp_path: pytest's per-test temporary directory.

        Returns:
            Path: The folder holding ``0_Par_x.tif`` ... ``11_Par_x.tif``.
        """
        for i in range(12):
            Dataset.from_array(
                np.full((4, 4), float(i), dtype=np.float32),
                geo_ref=GeoReference(geo=(0.0, 0.05, 0.0, 0.2, 0.0, -0.05), epsg=4326),
                no_data_value=-9999.0,
            ).io.to_file(tmp_path / f"{i}_Par_x.tif")
        return tmp_path

    def test_numeric_mode_orders_by_value_not_lexicographically(self, unpadded_rasters):
        """Test that a non zero-padded index is ordered numerically.

        Test scenario:
            ``from_files`` sorts only by date; its default order is lexicographic, which puts
            ``10_`` before ``2_``. Parameter rasters and the Rhine meteo rasters are not
            zero-padded, so relying on that order would silently scramble the cube --
            assigning each parameter to the wrong HBV slot. Each raster carries its own index
            as its pixel value, so the cube's values spell out the recovered order.
        """
        cube = read_rasters(unpadded_rasters, regex_string=r"\d+", date=False)

        recovered = [int(cube.values[i].flat[0]) for i in range(cube.time_length)]

        assert recovered == list(range(12)), (
            f"expected the rasters in numeric index order, got {recovered}"
        )

    def test_numeric_mode_start_end_filter_on_the_index(self, unpadded_rasters):
        """Test that integer ``start``/``end`` select an inclusive index range.

        Test scenario:
            ``03run_model.py`` reads a season with ``date=False, start=1, end=365``, so the
            bounds must be read as indices rather than parsed as dates.
        """
        cube = read_rasters(
            unpadded_rasters, regex_string=r"\d+", date=False, start=3, end=7
        )

        recovered = [int(cube.values[i].flat[0]) for i in range(cube.time_length)]

        assert recovered == [3, 4, 5, 6, 7], (
            f"expected indices 3..7 inclusive, got {recovered}"
        )


class TestReadRastersDateInference:
    """Tests for the date-format inference that keeps the default read chronological."""

    @pytest.fixture
    def dated_rasters(self, tmp_path):
        """Write 12 rasters named with an unpadded index and a dotted date.

        Args:
            tmp_path: pytest's per-test temporary directory.

        Returns:
            Path: Folder holding `0_precip_2009.01.01.tif` ... `11_precip_2009.01.12.tif`,
                each raster carrying its day-of-month as its pixel value.
        """
        for i in range(12):
            Dataset.from_array(
                np.full((4, 4), float(i + 1), dtype=np.float32),
                geo_ref=GeoReference(geo=(0.0, 0.05, 0.0, 0.2, 0.0, -0.05), epsg=4326),
                no_data_value=-9999.0,
            ).io.to_file(tmp_path / f"{i}_precip_2009.01.{i + 1:02d}.tif")
        return tmp_path

    @pytest.mark.parametrize(
        "sample, expected",
        [
            ("2009.01.01", "%Y.%m.%d"),
            ("2009_01_01", "%Y_%m_%d"),
            ("2009-01-01", "%Y-%m-%d"),
            ("20090101", "%Y%m%d"),
        ],
    )
    def test_unambiguous_layouts_are_inferred(self, sample: str, expected: str):
        """Test that a leading four-digit year pins the whole layout.

        Args:
            sample: The substring the regex matched out of a file name.
            expected: The `strptime` format it implies.

        Test scenario:
            A four-digit leading run can only be a year, so the two pairs after it can only
            be month then day. The separators are kept verbatim so `%Y.%m.%d` and `%Y_%m_%d`
            are told apart, and the run-together CHIRPS/ERA5 forms both resolve.
        """
        assert _infer_date_format(sample) == expected, (
            f"Expected {expected} for {sample}, got {_infer_date_format(sample)}"
        )

    def test_a_separator_carrying_a_format_directive_is_refused(self):
        """Test that a `%` between the digit runs is not spliced into the format.

        Test scenario:
            The separators are copied into the format verbatim, so one containing `%` would
            build a directive the caller never meant -- `2009%m01%m01` would come out as
            `%Y%m%m%m%d`. Refusing sends it down the unordered path instead.
        """
        assert _infer_date_format("2009%m01%m01") is None, (
            "a separator holding a format directive must be refused"
        )

    @pytest.mark.parametrize("sample", ["01.01.2009", "2009.01", "not-a-date", "12345"])
    def test_ambiguous_layouts_are_refused(self, sample: str):
        """Test that a layout the digits cannot settle returns None rather than a guess.

        Args:
            sample: A substring whose date layout is ambiguous or absent.

        Test scenario:
            `03.02.1990` is either 3 February or 2 March; nothing in the digits says which,
            and guessing wrong reorders the whole cube. Refusing sends the read down the
            unordered path with a warning instead.
        """
        assert _infer_date_format(sample) is None, (
            f"{sample} should be refused, got {_infer_date_format(sample)}"
        )

    def test_default_read_is_chronological_without_an_explicit_format(
        self, dated_rasters
    ):
        """Test that omitting `file_name_data_fmt` still orders the cube by date.

        Test scenario:
            The docs' own call form passes no format. Reading the folder in file-name order
            put `10_precip_2009.01.11` in slot 1 -- and because that path also left the time
            axis unset, neither the length check nor the calendar check could see it. Each
            raster carries its day-of-month as its value, so the cube spells out its order.
        """
        cube = read_rasters(dated_rasters, regex_string=r"\d{4}.\d{2}.\d{2}", date=True)

        recovered = [int(cube.values[i].flat[0]) for i in range(cube.time_length)]

        assert recovered == list(range(1, 13)), (
            f"expected the rasters in date order, got {recovered}"
        )

    def test_the_inferred_read_still_builds_the_time_axis(self, dated_rasters):
        """Test that the inferred format produces the dates the calendar check needs.

        Test scenario:
            `MeteoInputs.validate_against` only cross-checks the drivers against the model's
            date range when the cube carries a time axis. The unordered path left it None, so
            the check was skipped in exactly the case that needed it most.
        """
        cube = read_rasters(dated_rasters, regex_string=r"\d{4}.\d{2}.\d{2}", date=True)

        assert cube.time is not None, "the inferred read must build a time axis"
        assert cube.time[0].strftime("%Y-%m-%d") == "2009-01-01", (
            f"the axis should start at the first date, got {cube.time[0]}"
        )
        assert len(cube.time) == 12, f"expected 12 dates, got {len(cube.time)}"

    def test_an_unmatched_regex_warns_instead_of_ordering_silently(self, dated_rasters):
        """Test that a regex matching no file name says so rather than reading unordered.

        Test scenario:
            The fallback is still a lexicographic read, which is what caused the original
            defect. It is now reached only when the dates cannot be found at all, and it
            announces itself so the caller can fix the regex.
        """
        with pytest.warns(UserWarning, match="matched no file name"):
            read_rasters(dated_rasters, regex_string=r"\d{8}", date=True)

    def test_an_ambiguous_layout_warns_and_names_what_it_saw(self, tmp_path):
        """Test that a day-first date warns rather than being silently misread.

        Test scenario:
            `03.02.1990` cannot be resolved from the digits, so the read falls back and the
            warning names the string it could not place and how to resolve it.
        """
        for day in (1, 2):
            Dataset.from_array(
                np.full((4, 4), float(day), dtype=np.float32),
                geo_ref=GeoReference(geo=(0.0, 0.05, 0.0, 0.2, 0.0, -0.05), epsg=4326),
                no_data_value=-9999.0,
            ).io.to_file(tmp_path / f"precip_{day:02d}.02.1990.tif")

        with pytest.warns(UserWarning, match="file_name_data_fmt"):
            read_rasters(tmp_path, regex_string=r"\d{2}.\d{2}.\d{4}", date=True)
