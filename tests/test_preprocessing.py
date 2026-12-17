import itertools
import warnings

import numpy as np
import pytest
import xarray as xr

from xmip.postprocessing import EXACT_ATTRS
from xmip.preprocessing import (
    broadcast_lonlat,
    cmip6_renaming_dict,
    combined_preprocessing,
    correct_coordinates,
    correct_lon,
    correct_units,
    fix_metadata,
    maybe_convert_bounds_to_vertex,
    maybe_convert_vertex_to_bounds,
    parse_lon_lat_bounds,
    promote_empty_dims,
    rename_cmip6,
    replace_x_y_nominal_lat_lon,
    sort_vertex_order,
    _interp_nominal_lon,
)


def create_test_ds(xname, yname, zname, xlen, ylen, zlen):
    x = np.linspace(0, 359, xlen)
    y = np.linspace(-90, 89, ylen)
    z = np.linspace(0, 5000, zlen)

    data = np.random.rand(len(x), len(y), len(z))
    ds = xr.DataArray(data, coords=[(xname, x), (yname, y), (zname, z)]).to_dataset(
        name="test"
    )
    ds.attrs["source_id"] = "test_id"
    # if x and y are not lon and lat, add lon and lat to make sure there are no conflicts
    lon = ds[xname] * xr.ones_like(ds[yname])
    lat = xr.ones_like(ds[xname]) * ds[yname]
    if xname != "lon" and yname != "lat":
        ds = ds.assign_coords(lon=lon, lat=lat)
    else:
        ds = ds.assign_coords(longitude=lon, latitude=lat)
    return ds


@pytest.mark.parametrize("xname", ["i", "x"])
@pytest.mark.parametrize("yname", ["j", "y"])
@pytest.mark.parametrize("zname", ["lev", "olev", "olevel"])
@pytest.mark.parametrize("missing_dim", [None, "x", "y", "z"])
def test_rename_cmip6(xname, yname, zname, missing_dim):
    xlen, ylen, zlen = (10, 5, 6)
    ds = create_test_ds(xname, yname, zname, xlen, ylen, zlen)

    if missing_dim == "x":
        ds = ds.isel({xname: 0}).squeeze()
    elif missing_dim == "y":
        ds = ds.isel({yname: 0}).squeeze()
    elif missing_dim == "z":
        ds = ds.isel({zname: 0}).squeeze()

    ds_renamed = rename_cmip6(ds, cmip6_renaming_dict())
    assert set(ds_renamed.dims).issubset(set(["x", "y", "lev"]))
    if not missing_dim == "x":
        assert xlen == len(ds_renamed.x)
    if not missing_dim == "y":
        assert ylen == len(ds_renamed.y)
    if not missing_dim == "z":
        assert zlen == len(ds_renamed.lev)


@pytest.mark.parametrize("xname", ["i", "x"])
@pytest.mark.parametrize("yname", ["j", "y"])
def test_rename_cmip6_worst_case(xname, yname):
    xlen, ylen, zlen = (10, 5, 6)
    ds = create_test_ds(xname, yname, "lev", xlen, ylen, zlen)

    print(ds.lon)
    # now rename only some of the coordinates to the correct naming
    ds = ds.assign_coords(
        {"lon": ds.lon.reset_coords(drop=True).rename({xname: "x", yname: "y"})}
    )
    ds_renamed = rename_cmip6(ds, cmip6_renaming_dict())

    assert set(ds_renamed.dims) == set(["x", "y", "lev"])


def test_broadcast_lonlat():
    x = np.arange(-180, 179, 5)
    y = np.arange(-90, 90, 6)
    data = np.random.rand(len(x), len(y))
    ds = xr.DataArray(data, dims=["x", "y"], coords={"x": x, "y": y}).to_dataset(
        name="test"
    )
    # lon/lat get (y, x), the data keeps its (x, y) order
    expected = ds.copy()
    expected.coords["lon"] = (ds.x * xr.ones_like(ds.y)).transpose("y", "x")
    expected.coords["lat"] = (xr.ones_like(ds.x) * ds.y).transpose("y", "x")

    ds_test = broadcast_lonlat(ds)
    xr.testing.assert_identical(expected, ds_test)


def test_promote_empty_dims():
    xlen, ylen, zlen = (10, 5, 6)
    ds = create_test_ds("x", "y", "z", xlen, ylen, zlen)
    ds = ds.drop_vars(["x", "y", "z"])
    ds_promoted = promote_empty_dims(ds)
    assert set(["x", "y", "z"]).issubset(set(ds_promoted.coords))


@pytest.mark.parametrize("nans", [True, False])
@pytest.mark.parametrize("dask", [True, False])
def test_replace_x_y_nominal_lat_lon(dask, nans):
    x = np.linspace(0, 720, 10)
    y = np.linspace(-200, 140, 5)
    lon = xr.DataArray(np.linspace(0, 360, len(x)), coords=[("x", x)])
    lat = xr.DataArray(np.linspace(-90, 90, len(y)), coords=[("y", y)])
    llon = lon * xr.ones_like(lat)
    llat = xr.ones_like(lon) * lat

    data = np.random.rand(len(x), len(y))
    ds = xr.DataArray(data, coords=[("x", x), ("y", y)]).to_dataset(name="data")
    ds.coords["lon"] = llon
    ds.coords["lat"] = llat

    if nans:
        lon = ds["lon"].load().data
        lon[0, :] = np.nan
        lon[-1, :] = np.nan
        lon[:, 0] = np.nan
        lon[:, -1] = np.nan
        lon[15:23, 23:26] = np.nan
        ds["lon"].data = lon

        # for lats put only some nans in the middle.
        # I currently have no way to interpolate lats at the edge.
        lat = ds["lat"].load().data
        lat[15:23, 23:26] = np.nan
        ds["lat"].data = lat

    if dask:
        ds = ds.chunk({"x": -1, "y": -1})
        ds.coords["lon"] = ds.coords["lon"].chunk({"x": -1, "y": -1})
        ds.coords["lat"] = ds.coords["lat"].chunk({"x": -1, "y": -1})

    replaced_ds = replace_x_y_nominal_lat_lon(ds)

    assert all(~np.isnan(replaced_ds.x))
    assert all(~np.isnan(replaced_ds.y))

    assert all(replaced_ds.x.diff("x") > 0)
    assert all(replaced_ds.y.diff("y") > 0)
    assert len(replaced_ds.lon.shape) == 2
    assert len(replaced_ds.lat.shape) == 2
    assert set(replaced_ds.lon.dims) == set(["x", "y"])
    assert set(replaced_ds.lat.dims) == set(["x", "y"])
    assert all(~np.isnan(replaced_ds.x))
    assert all(~np.isnan(replaced_ds.y))

    # test a dataset that would result in duplicates with current method
    x = np.linspace(0, 720, 4)
    y = np.linspace(-200, 140, 3)
    llon = xr.DataArray(
        np.array([[0, 50, 100, 150], [0, 50, 100, 150], [0, 50, 100, 150]]),
        coords=[("y", y), ("x", x)],
    )
    llat = xr.DataArray(
        np.array([[0, 0, 10, 0], [10, 0, 0, 0], [20, 20, 20, 20]]),
        coords=[("y", y), ("x", x)],
    )
    data = np.random.rand(len(x), len(y))
    ds = xr.DataArray(data, coords=[("x", x), ("y", y)]).to_dataset(name="data")
    ds.coords["lon"] = llon
    ds.coords["lat"] = llat

    if dask:
        ds = ds.chunk({"x": -1, "y": -1})
        ds.coords["lon"] = ds.coords["lon"].chunk({"x": -1, "y": -1})
        ds.coords["lat"] = ds.coords["lat"].chunk({"x": -1, "y": -1})

    replaced_ds = replace_x_y_nominal_lat_lon(ds)
    assert all(~np.isnan(replaced_ds.x))
    assert all(~np.isnan(replaced_ds.y))
    assert len(replaced_ds.y) == len(np.unique(replaced_ds.y))
    assert len(replaced_ds.x) == len(np.unique(replaced_ds.x))
    # make sure values are sorted in ascending order
    assert all(replaced_ds.x.diff("x") > 0)
    assert all(replaced_ds.y.diff("y") > 0)
    assert len(replaced_ds.lon.shape) == 2
    assert len(replaced_ds.lat.shape) == 2
    assert set(replaced_ds.lon.dims) == set(["x", "y"])
    assert set(replaced_ds.lat.dims) == set(["x", "y"])


def test_interp_nominal_lon():
    """
    Check that https://github.com/jbusecke/xMIP/issues/295 was fixed in https://github.com/jbusecke/xMIP/pull/296

    In https://github.com/jbusecke/xMIP/blob/0270f4b4977d512adc2337d4a547b39e25d2f2da/tests/test_preprocessing.py,
    the old issue was replicated (and illustrated that the tests would have failed then).
    """

    def _get_dummy_longitude() -> np.ndarray:
        # Totally arbitrary data (although len(lon) has to be > 360 to see the issue)
        lon = np.linspace(0, 360, 513)[:-1]

        # Add some NaN values just as an example
        lon[2 + 30 : len(lon) // 2 + 50] = np.nan
        return lon

    def _lons_parsed_make_sense(
        input_lons: np.ndarray, lons_parsed: np.ndarray
    ) -> bool:
        """
        Check if the parsed longitudes make sense.
        Since we know that the input-lons are all monotonically increasing, the parsed lons should also do that.
        """
        accepted_differences_between_lon_coords = np.unique(np.diff(input_lons))
        if len(accepted_differences_between_lon_coords) not in [1, 2]:
            raise RuntimeError(
                f"Cannot work with changed format of inputdata {accepted_differences_between_lon_coords}"
            )
        diff_pars_lons = np.unique(np.diff(lons_parsed))
        return np.all(
            [x in accepted_differences_between_lon_coords for x in diff_pars_lons]
        )

    lons = _get_dummy_longitude()
    lons_parsed = _interp_nominal_lon(lons)
    assert _lons_parsed_make_sense(lons, lons_parsed)


@pytest.mark.parametrize(
    "coord",
    [
        "x",
        "y",
        "lon",
        "lat",
        "lev",
        "lev_bounds",
        "lon_bounds",
        "lat_bounds",
        "time_bounds",
        "lat_verticies",
        "lon_verticies",
    ],
)
def test_correct_coordinates(coord):
    xlen, ylen, zlen = (10, 5, 6)
    ds = create_test_ds("xx", "yy", "zz", xlen, ylen, zlen)
    # set a new variable
    ds = ds.assign({coord: ds.test})

    ds_corrected = correct_coordinates(ds)
    assert coord in list(ds_corrected.coords)


@pytest.mark.parametrize(
    "bad_coord",
    [
        v
        for values in cmip6_renaming_dict().values()
        for v in values
        if v not in cmip6_renaming_dict().keys()
    ],
)
def test_renamed_coordinates(bad_coord):
    xlen, ylen, zlen = (10, 5, 6)
    ds = create_test_ds("xx", "yy", "zz", xlen, ylen, zlen)
    # set a new variable which we want to rename
    ds = ds.assign({bad_coord: ds.test})

    ds_corrected = correct_coordinates(ds)
    assert bad_coord not in list(ds_corrected.coords)


def test_parse_lon_lat_bounds():
    lon = np.arange(0, 10)
    lat = np.arange(20, 30)
    data = np.random.rand(len(lon), len(lat))
    ds = xr.DataArray(data, dims=["x", "y"], coords={"x": lon, "y": lat}).to_dataset(
        name="test"
    )
    ds.coords["lon"] = ds.x * xr.ones_like(ds.y)
    ds.coords["lat"] = xr.ones_like(ds.x) * ds.y

    ds.coords["lon_bounds"] = (
        xr.DataArray([-0.1, -0.1, 0.1, 0.1], dims=["vertex"]) + ds["lon"]
    )
    ds.coords["lat_bounds"] = (
        xr.DataArray([-0.1, 0.1, 0.1, -0.1], dims=["vertex"]) + ds["lat"]
    )

    ds_test = parse_lon_lat_bounds(ds)
    assert "lon_verticies" in ds_test.coords
    assert "lat_verticies" in ds_test.coords

    # introduce a time diemension
    for wrong_coord in ["lon_bounds", "lat_bounds"]:
        # TODO: this should also test lev_bounds.
        # Are there other coords that should be purged of the
        ds_wrong = ds.copy()
        ds_wrong.coords[wrong_coord] = ds_wrong.coords[wrong_coord] * xr.DataArray(
            range(5), dims=["time"]
        )

        ds_test2 = parse_lon_lat_bounds(ds_wrong)
        assert "time" in ds_wrong.dims
        assert "time" not in ds_test2.variables


@pytest.mark.parametrize("missing_values", [False, 1e36, -1e36, 1001, -1001])
@pytest.mark.parametrize(
    "shift",
    [
        -70,
        -180,
        -360,
    ],
)  # cant handle positive shifts yet
def test_correct_lon(missing_values, shift):
    xlen, ylen, zlen = (40, 20, 6)
    ds = create_test_ds("x", "y", "lev", xlen, ylen, zlen)
    ds = ds.assign_coords(x=ds.x.data + shift)
    lon = ds["lon"].reset_coords(drop=True)
    ds = ds.assign_coords(lon=lon + shift)
    if missing_values:
        # CESM-FV has some super high missing values. Test removal
        lon = ds["lon"].load().data
        lon[10:20, 10:20] = missing_values
        ds["lon"].data = lon

    ds_lon_corrected = correct_lon(ds)
    assert ds_lon_corrected.lon.min() >= 0
    assert ds_lon_corrected.lon.max() <= 360


def test_correct_units():
    lev = np.arange(0, 200)
    data = np.random.rand(*lev.shape)
    ds = xr.DataArray(data, dims=["lev"], coords={"lev": lev}).to_dataset(name="test")
    ds.attrs["source_id"] = "something"
    ds.lev.attrs["units"] = "centimeters"

    ds_test = correct_units(ds)
    assert ds_test.lev.attrs["units"] == "m"
    np.testing.assert_allclose(ds_test.lev.data, ds.lev.data / 100.0)


def test_correct_units_missing():
    lev = np.arange(0, 200)
    data = np.random.rand(*lev.shape)
    ds = xr.DataArray(data, dims=["lev"], coords={"lev": lev}).to_dataset(name="test")
    ds.attrs["source_id"] = "something"
    # should this raise a warning but pass?
    msg = "Unit correction failed with: Cannot convert variables"
    with pytest.warns(UserWarning, match=msg):
        ds_test = correct_units(ds)
    assert "units" not in ds_test.lev.attrs.keys()


def test_maybe_convert_bounds_to_vertex():
    # create a ds with bounds
    lon = np.arange(0, 10)
    lat = np.arange(20, 30)
    data = np.random.rand(len(lon), len(lat))
    ds = xr.DataArray(
        data, dims=["lon", "lat"], coords={"lon": lon, "lat": lat}
    ).to_dataset(name="test")
    for va in ["lon", "lat"]:
        ds.coords[va + "_bounds"] = ds[va] + xr.DataArray([-0.01, 0.01], dims=["bnds"])

    # create expected dataset
    lon_b = xr.ones_like(ds.lat) * ds.coords["lon_bounds"]
    lat_b = xr.ones_like(ds.lon) * ds.coords["lat_bounds"]

    lon_v = xr.concat(
        [lon_b.isel(bnds=ii).squeeze(drop=True) for ii in [0, 0, 1, 1]], dim="vertex"
    )
    lon_v = lon_v.reset_coords(drop=True)

    lat_v = xr.concat(
        [lat_b.isel(bnds=ii).squeeze(drop=True) for ii in [0, 1, 1, 0]], dim="vertex"
    )
    lat_v = lat_v.reset_coords(drop=True)

    ds_expected = ds.copy()
    ds_expected = ds_expected.assign_coords(lon_verticies=lon_v, lat_verticies=lat_v)

    xr.testing.assert_identical(ds_expected, maybe_convert_bounds_to_vertex(ds))
    # check that datasets that already conform to this are not changed
    xr.testing.assert_identical(
        ds_expected, maybe_convert_bounds_to_vertex(ds_expected)
    )


def test_maybe_convert_vertex_to_bounds():
    # create a ds with verticies
    lon = np.arange(0, 10)
    lat = np.arange(20, 30)
    data = np.random.rand(len(lon), len(lat))
    ds = xr.DataArray(data, dims=["x", "y"], coords={"x": lon, "y": lat}).to_dataset(
        name="test"
    )
    ds.coords["lon"] = ds.x * xr.ones_like(ds.y)
    ds.coords["lat"] = xr.ones_like(ds.x) * ds.y

    ds.coords["lon_verticies"] = (
        xr.DataArray([-0.1, -0.1, 0.1, 0.1], dims=["vertex"]) + ds["lon"]
    )
    ds.coords["lat_verticies"] = (
        xr.DataArray([-0.1, 0.1, 0.1, -0.1], dims=["vertex"]) + ds["lat"]
    )
    ds = promote_empty_dims(ds)

    # create expected dataset
    ds_expected = ds.copy()
    for va in ["lon", "lat"]:
        ds_expected.coords[va + "_bounds"] = (
            xr.DataArray([-0.1, 0.1], dims=["bnds"]) + ds_expected[va]
        )
    ds_expected = promote_empty_dims(ds_expected)

    ds_test = maybe_convert_vertex_to_bounds(ds)

    xr.testing.assert_identical(ds_expected, ds_test)
    # check that datasets that already conform to this are not changed
    xr.testing.assert_identical(
        ds_expected, maybe_convert_vertex_to_bounds(ds_expected)
    )

    assert np.all(ds_test.lon_bounds.diff("bnds") > 0)
    assert np.all(ds_test.lat_bounds.diff("bnds") > 0)


def test_sort_vertex_order():
    ordered_points = np.array([[1, 1, 2, 2], [3, 4, 4, 3]]).T

    # check every permutation of the points
    for order in list(itertools.permutations([0, 1, 2, 3])):
        points_scrambled = ordered_points[order, :]

        # create xarray
        lon_v = xr.DataArray(
            points_scrambled[:, 0],
            dims=["vertex"],
            coords={"x": 0, "y": 0},
            name="lon_bounds",
        ).expand_dims(["x", "y"])
        lat_v = xr.DataArray(
            points_scrambled[:, 1],
            dims=["vertex"],
            coords={"x": 0, "y": 0},
            name="lat_bounds",
        ).expand_dims(["x", "y"])
        da = (
            xr.DataArray([np.nan], coords={"x": 0, "y": 0})
            .expand_dims(["x", "y"])
            .to_dataset(name="test")
        )
        da = da.assign_coords({"lon_verticies": lon_v, "lat_verticies": lat_v})

        da_sorted = sort_vertex_order(da).squeeze()
        new = np.vstack((da_sorted.lon_verticies, da_sorted.lat_verticies)).T

        np.testing.assert_allclose(new, ordered_points)

        assert da_sorted.lon_verticies.isel(vertex=0) < da_sorted.lon_verticies.isel(
            vertex=3
        )
        assert da_sorted.lon_verticies.isel(vertex=1) < da_sorted.lon_verticies.isel(
            vertex=2
        )

        assert da_sorted.lat_verticies.isel(vertex=0) < da_sorted.lat_verticies.isel(
            vertex=1
        )
        assert da_sorted.lat_verticies.isel(vertex=3) < da_sorted.lat_verticies.isel(
            vertex=2
        )

        # shift the vertex by one and see if the result is the same
        da_shift = da.copy()
        da_shift = da_shift.assign_coords(vertex=da_shift.vertex + 10)
        da_sorted_shift = sort_vertex_order(da_shift).squeeze()
        np.testing.assert_allclose(da_sorted_shift.vertex.data, np.arange(4))


def test_fix_metadata():
    # Create a dataset with matching attrs
    ds = xr.Dataset()
    ds.attrs = {
        "source_id": "GFDL-CM4",
        "experiment_id": "historical",
        "branch_time_in_parent": "nonsense",
    }
    ds_fixed = fix_metadata(ds)
    assert ds_fixed.attrs["branch_time_in_parent"] == 91250

    # Test that another dataset is untouched
    ds = xr.Dataset()
    ds.attrs = {
        "source_id": "GFDL-CM4",
        "experiment_id": "other",
        "branch_time_in_parent": "nonsense",
    }
    ds_fixed = fix_metadata(ds)
    assert ds_fixed.attrs["branch_time_in_parent"] == "nonsense"


# Combination test - involving #
@pytest.mark.parametrize("add_coords", [True, False])
@pytest.mark.parametrize("shift", [0, 10])
def test_combined_preprocessing_dropped_coords(add_coords, shift):
    """Check if coordinates are properly dropped"""
    # create a 2d dataset
    xlen, ylen, zlen = (10, 5, 1)
    ds = (
        create_test_ds("x", "y", "dummy", xlen, ylen, zlen).squeeze().drop_vars("dummy")
    )
    x_bnds = xr.concat([ds.x, ds.x], "bnds")
    ds = ds.assign_coords(x_bounds=x_bnds)

    if add_coords:
        ds = ds.assign_coords(bnds=np.arange(len(ds.bnds)) + shift)

    ds = combined_preprocessing(ds)

    assert "bnds" not in ds.coords


def test_rename_mislabeled_coords():
    """Test if the renaming is applied to datavariables"""
    # create a 2d dataset
    xlen, ylen, zlen = (10, 5, 3)
    ds = create_test_ds("x", "y", "z", xlen, ylen, zlen).squeeze()
    ds["nav_lon"] = ds.lon  # assign longitude as data variable
    ds = ds.drop_vars(["lon"])

    ds_pp = rename_cmip6(ds)
    np.testing.assert_allclose(ds.nav_lon.data, ds_pp.lon.data)


def test_duplicate_renamed_coordinates():
    # create a 2d dataset
    xlen, ylen, zlen = (10, 5, 3)
    ds = create_test_ds("x", "y", "lev", xlen, ylen, zlen)
    ds = ds.drop_vars("lon")  # drop the original longitude
    # assign two coordinates which should both be renamed according to the renaming dict
    coord_da_1 = xr.DataArray(np.random.rand(xlen, ylen), dims=["x", "y"])
    coord_da_2 = xr.DataArray(np.random.rand(xlen, ylen), dims=["x", "y"])
    ds = ds.assign_coords(longitude=coord_da_1, nav_lon=coord_da_2)
    print(ds)
    with pytest.warns(
        match="While renaming to target `lon`, more than one candidate was found"
    ):
        ds_pp = rename_cmip6(ds)

    assert "nav_lon" in ds_pp.coords
    xr.testing.assert_allclose(
        ds_pp.lon.reset_coords(drop=True).drop(["x", "y"]), coord_da_1
    )


def test_renamed_coordinate_exists():
    # create a 2d dataset
    xlen, ylen, zlen = (10, 5, 3)
    ds = create_test_ds("x", "y", "lev", xlen, ylen, zlen)
    # assign two coordinates which should both be renamed according to the renaming dict
    coord_da = xr.DataArray(np.random.rand(xlen, ylen), dims=["x", "y"])
    ds = ds.assign_coords(longitude=coord_da)

    ds_pp = rename_cmip6(ds)
    # make sure the original lon is intact
    xr.testing.assert_allclose(ds_pp.lon, ds.lon)
    assert "longitude" in ds_pp


def test_preserve_attrs():
    # create a 2d dataset
    xlen, ylen, zlen = (10, 5, 1)
    ds = (
        create_test_ds("x", "y", "dummy", xlen, ylen, zlen).squeeze().drop_vars("dummy")
    )
    ds.attrs = {"preserve_this": "here"}

    # TODO:  there are a bunch of errors if the metadata is not full.
    # I should probably ignore them and still put the datset out?
    # Well for now create one
    for att in EXACT_ATTRS:
        ds.attrs[att] = "a"

    ds_pp = combined_preprocessing(ds)
    assert ds_pp.attrs["preserve_this"] == "here"


def _vertex_ds(lon_v, lat_v):
    """2D grid dataset with CMIP vertex names, vertices of shape (j, i, 4)."""
    ny, nx = lon_v.shape[:2]
    return xr.Dataset(
        {"tos": (("j", "i"), np.zeros((ny, nx)))},
        coords={
            "lon": (("j", "i"), lon_v.mean(-1)),
            "lat": (("j", "i"), lat_v.mean(-1)),
            "vertices_longitude": (("j", "i", "vertices"), lon_v),
            "vertices_latitude": (("j", "i", "vertices"), lat_v),
        },
        attrs={"source_id": "dummy", "experiment_id": "historical"},
    )


def test_lon_bounds_across_0E_gfdl_cell():
    # raw GFDL-ESM4 cell (y=457, x=599), https://github.com/jbusecke/xMIP/issues/386
    lon_v = np.array([[[0.0009418, -0.49906784, -0.5, 0.0]]])
    lat_v = np.array([[[65.0, 65.0, 65.5, 65.5]]])
    lon_b = combined_preprocessing(_vertex_ds(lon_v, lat_v)).lon_bounds
    np.testing.assert_allclose(lon_b.squeeze(), [359.5005, 360.00047], atol=1e-4)


def test_lon_bounds_global_vertex_grid_exact():
    # no modulo 360: the last column ends at 360, the first starts at 0
    edges = np.arange(0.0, 361.0, 90.0)
    west, east = edges[:-1], edges[1:]
    lon_v = np.stack([west, east, east, west], axis=-1)[None]
    lat_v = np.broadcast_to([0.0, 0.0, 10.0, 10.0], lon_v.shape)
    lon_b = combined_preprocessing(_vertex_ds(lon_v, lat_v)).lon_bounds
    lon_b = lon_b.transpose("y", "x", "bnds").values[0]
    np.testing.assert_allclose(lon_b, np.stack([west, east], axis=-1))


def test_maybe_convert_vertex_to_bounds_nan_vertex():
    lon_v = xr.DataArray([10.0, np.nan, 20.0, 30.0], dims=["vertex"])
    ds = xr.Dataset(coords={"lon_verticies": lon_v, "lat_verticies": lon_v * 0})
    np.testing.assert_allclose(maybe_convert_vertex_to_bounds(ds).lon_bounds, [10, 25])


def test_rename_cmip6_no_dim_renaming_warning():
    """Ensure rename_cmip6 preserves dim coordinates and indexes without xarray warnings."""
    ds = xr.Dataset(
        {"sithick": (("nj", "ni", "olevel"), np.ones((4, 5, 2)))},
        coords={
            "nj": ("nj", np.arange(4), {"long_name": "cell index y"}),
            "ni": ("ni", np.arange(5), {"long_name": "cell index x"}),
            "olevel": ("olevel", [5.0, 15.0], {"units": "m"}),
            "longitude": (("nj", "ni"), np.zeros((4, 5))),
            "latitude": (("nj", "ni"), np.zeros((4, 5))),
            "vertices_longitude": (("nj", "ni", "nvertices"), np.zeros((4, 5, 4))),
        },
        attrs={"source_id": "test_id"},
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds_renamed = rename_cmip6(ds)

    assert set(ds_renamed.dims) == {"y", "x", "lev", "vertex"}
    for dim, orig in [("y", "nj"), ("x", "ni"), ("lev", "olevel")]:
        assert dim in ds_renamed.xindexes
        np.testing.assert_array_equal(ds_renamed[dim].values, ds[orig].values)
        assert ds_renamed[dim].attrs == ds[orig].attrs

    # Unindexed dimension coordinates should also be renamed and indexed without warning
    ds_unindexed = ds.drop_indexes(["nj", "ni", "olevel"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds_unindexed_renamed = rename_cmip6(ds_unindexed)

    for dim, orig in [("y", "nj"), ("x", "ni"), ("lev", "olevel")]:
        assert dim in ds_unindexed_renamed.xindexes
        np.testing.assert_array_equal(ds_unindexed_renamed[dim].values, ds[orig].values)

    # Coordinate-less dim with an existing 1D target coordinate should swap cleanly
    ds_existing_target = xr.Dataset(
        {"tos": (("nj", "ni"), np.ones((4, 5)))},
        coords={
            "y": ("nj", np.arange(4)),
            "x": ("ni", np.arange(5)),
        },
        attrs={"source_id": "test_id"},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds_swapped = rename_cmip6(ds_existing_target)

    assert set(ds_swapped.dims) == {"y", "x"}
    assert "y" in ds_swapped.xindexes
    assert "x" in ds_swapped.xindexes

    # Coordinate-less dim matching target with a 1D candidate coord should not warn
    ds_cand_coord = xr.Dataset(
        {"tos": (("x", "y"), np.ones((5, 4)))},
        coords={"ni": ("x", np.arange(5)), "nj": ("y", np.arange(4))},
        attrs={"source_id": "test_id"},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds_cand_renamed = rename_cmip6(ds_cand_coord)

    assert "x" in ds_cand_renamed.xindexes
    assert "y" in ds_cand_renamed.xindexes

    # Fallback lon/lat dim with an existing 1D x/y coordinate should not warn
    ds_lonlat_fallback = xr.Dataset(
        {"tos": (("lat", "lon"), np.ones((4, 5)))},
        coords={"y": ("lat", np.arange(4)), "x": ("lon", np.arange(5))},
        attrs={"source_id": "test_id"},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds_fallback_renamed = rename_cmip6(ds_lonlat_fallback)

    assert set(ds_fallback_renamed.dims) == {"y", "x"}
    assert "y" in ds_fallback_renamed.xindexes
    assert "x" in ds_fallback_renamed.xindexes
