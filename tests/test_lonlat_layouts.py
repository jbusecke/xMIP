"""Lon/lat layouts of CMIP models through `combined_preprocessing`.

Each layout is a synthetic dataset with the dimension structure and topology of
a CMIP grid. See https://github.com/jbusecke/xMIP/issues/382
"""

import itertools

import numpy as np
import pytest
import xarray as xr

from xmip.preprocessing import (
    _is_unstructured,
    broadcast_lonlat,
    combined_preprocessing,
    rename_cmip6,
)

NX, NY = 8, 6
EXTRA_SIZES = {"member_id": 2, "time": 2, "lev": 3}
LON_RANGES = {"0_360": 0.0, "-180_180": -180.0, "seam_inside": -280.0}
LAT_DIRS = ["ascending", "descending"]
GRIDS_1D = ["rectilinear_1d", "rectilinear_xy_dims"]
GRIDS_2D = ["rectilinear_2d", "tripolar", "rotated_pole"]
# geographic longitude of the grid origin of the curvilinear grids
CURVILINEAR_LON0 = 70.0


def xfail(reason, raises=AssertionError):
    return pytest.mark.xfail(strict=True, raises=raises, reason=reason)


# grids, as functions of the fractional index position (fi along x, fj along y)


def wrap_lon(lon, convention):
    lo = LON_RANGES[convention]
    return (lon - lo) % 360 + lo


def rectilinear_grid(fi, fj, nx, ny, lon0):
    return lon0 + 360.0 / nx * (fi + 0.5), -90.0 + 180.0 / ny * (fj + 0.5)


def rotated_pole_grid(fi, fj, nx, ny, pole_lon, pole_lat=70.0):
    """Grid in rotated coordinates (CF `rotated_latitude_longitude`).

    It goes all around in rotated lon, and the rotated lat band excludes both
    geographic poles, so no cell contains a pole.
    """
    rlon = np.deg2rad(360.0 / nx * (fi + 0.5) - 180.0)
    rlat = np.deg2rad(-65.0 + 130.0 / ny * (fj + 0.5))
    plon, plat = np.deg2rad(pole_lon), np.deg2rad(pole_lat)
    lat = np.arcsin(
        np.sin(rlat) * np.sin(plat) + np.cos(rlat) * np.cos(rlon) * np.cos(plat)
    )
    lon = (
        plon
        + np.pi
        + np.arctan2(
            np.cos(rlat) * np.sin(rlon),
            np.sin(plat) * np.cos(rlat) * np.cos(rlon) - np.cos(plat) * np.sin(rlat),
        )
    )
    return np.rad2deg(lon), np.rad2deg(lat)


def tripolar_grid(fi, fj, nx, ny, lon0, lat_join=40.0):
    """Regular south of `lat_join`, a bipolar cap in the top two rows.

    In the polar stereographic plane the rows of the cap are ellipses through the
    two poles at (lon0 +- 180, lat_join) and (lon0, lat_join). The top edge
    (fj = ny - 1/2) is the fold: there corner i meets corner nx - i.
    """
    lam = np.deg2rad(360.0 / nx * (fi + 0.5) - 180.0)
    fj_join = ny - 2.5
    t = np.clip((fj - fj_join) / (ny - 0.5 - fj_join), 0, 1)
    lat_south = -80.0 + (lat_join + 80.0) * (fj + 0.5) / (fj_join + 0.5)
    radius = np.tan(np.deg2rad(90.0 - lat_join) / 2)
    xs, ys = np.cos(lam), (1 - t) * np.sin(lam)
    lat_north = 90.0 - 2 * np.rad2deg(np.arctan(radius * np.hypot(xs, ys)))
    lat = np.where(fj <= fj_join, lat_south, lat_north)
    return lon0 + np.rad2deg(np.arctan2(ys, xs)), lat


def grid_lonlat(grid, fi, fj, nx, ny, lat_dir, lon_convention, lon_offset):
    """Geographic lon/lat. Lon is in `lon_convention`, wrapped per value for 2D grids."""
    if lat_dir == "descending":
        fj = (ny - 1) - fj
    if grid in ["tripolar", "rotated_pole"]:
        func = tripolar_grid if grid == "tripolar" else rotated_pole_grid
        lon, lat = func(fi, fj, nx, ny, CURVILINEAR_LON0 + lon_offset)
        return wrap_lon(lon, lon_convention), lat
    return rectilinear_grid(fi, fj, nx, ny, LON_RANGES[lon_convention] + lon_offset)


# oracles


def circular_mean_lon(*lons):
    rad = np.deg2rad(np.stack(lons))
    return np.rad2deg(np.arctan2(np.sin(rad).mean(0), np.cos(rad).mean(0)))


def assert_lon_close(actual, expected, name, upper=360):
    """Same longitude modulo 360, and in the 0..360 range of `correct_lon`."""
    diff = (np.asarray(actual) - np.asarray(expected) + 180) % 360 - 180
    np.testing.assert_allclose(diff, 0, atol=1e-9, err_msg=name)
    assert np.all((actual >= 0) & (actual <= upper)), name


def make_layout(
    grid="rectilinear_1d",
    data_order="yx",
    coord_order="yx",
    extra_dims=(),
    lat_dir="ascending",
    lon_convention="0_360",
    lon_offset=0.0,
    bounds=None,
    bounds_axis="last",
    vertex_perm=(0, 1, 2, 3),
    bounds_time=False,
    halo=0,
    index_coords=True,
    xdim=None,
    ydim=None,
    lon_name="lon",
    lat_name="lat",
    lon_bounds_name="lon_bnds",
    lat_bounds_name="lat_bnds",
    bnds_dim=None,
    nx=NX,
    ny=NY,
):
    """Builds a CMIP-like dataset and the expected output with the dims (y, x, ...).

    grid: "rectilinear_1d" (dims lon/lat), "rectilinear_xy_dims" (dims x/y hold
    lon/lat), or one of GRIDS_2D (2D lon/lat on index dims).
    bounds: None, "bnds_1d" (lon_bnds(x, bnds)), "bnds_2d" (lon_bnds(y, x, bnds)),
    or "vertex" (lon_bnds(y, x, vertices), counterclockwise in index space, then
    reordered by `vertex_perm`). `bounds_axis` puts the bounds dim first, in the
    middle or last. `halo` repeats the first columns at the end (2D grids only).
    """
    if bnds_dim is None:
        bnds_dim = "vertices" if bounds == "vertex" else "bnds"
    if xdim is None:
        xdim, ydim = ("lon", "lat") if grid == "rectilinear_1d" else ("x", "y")
    hdims = {"yx": (ydim, xdim), "xy": (xdim, ydim)}
    ix = np.concatenate([np.arange(nx), np.arange(halo)])
    fi, fj = np.meshgrid(ix, np.arange(ny))

    def lonlat(dfi, dfj):
        return grid_lonlat(
            grid, fi[..., None] + dfi, fj[..., None] + dfj, nx, ny,
            lat_dir, lon_convention, lon_offset,
        )  # fmt: skip

    lon2d, lat2d = (a[..., 0] for a in lonlat(np.zeros(1), np.zeros(1)))
    # bounds follow the index direction: bnds 0 is at index - 1/2
    lon_b, _ = lonlat(np.array([-0.5, 0.5]), np.zeros(2))
    _, lat_b = lonlat(np.zeros(2), np.array([-0.5, 0.5]))
    lon_v, lat_v = lonlat(
        np.array([-0.5, 0.5, 0.5, -0.5]), np.array([-0.5, -0.5, 0.5, 0.5])
    )

    def place(arr_yx, dims_yx):
        """Orders an array with the dims `dims_yx` like the source file."""
        dims = list(dims_yx)
        hpos = [i for i, d in enumerate(dims) if d in (xdim, ydim)]
        if coord_order == "xy" and len(hpos) == 2:
            arr_yx = np.swapaxes(arr_yx, *hpos)
            dims[hpos[0]], dims[hpos[1]] = dims[hpos[1]], dims[hpos[0]]
        if bnds_dim in dims and bounds_axis != "last":
            target = 0 if bounds_axis == "first" else 1
            arr_yx = np.moveaxis(arr_yx, dims.index(bnds_dim), target)
            dims.insert(target, dims.pop(dims.index(bnds_dim)))
        if bounds_time and bnds_dim in dims:
            arr_yx = np.broadcast_to(arr_yx, (EXTRA_SIZES["time"], *arr_yx.shape))
            dims.insert(0, "time")
        return tuple(dims), arr_yx

    coords = {}
    if grid == "rectilinear_1d":
        coords[xdim], coords[ydim] = lon2d[0, :], lat2d[:, 0]
    elif grid == "rectilinear_xy_dims":
        coords["x"], coords["y"] = lon2d[0, :], lat2d[:, 0]
    else:
        if index_coords:
            coords[xdim], coords[ydim] = np.arange(len(ix)), np.arange(ny)
        coords[lon_name] = place(lon2d, (ydim, xdim))
        coords[lat_name] = place(lat2d, (ydim, xdim))

    if bounds == "bnds_1d":
        coords[lon_bounds_name] = place(lon_b[0], (xdim, bnds_dim))
        coords[lat_bounds_name] = place(lat_b[:, 0], (ydim, bnds_dim))
    elif bounds in ["bnds_2d", "vertex"]:
        lon_bv, lat_bv = (lon_b, lat_b) if bounds == "bnds_2d" else (lon_v, lat_v)
        if bounds == "vertex":
            lon_bv, lat_bv = lon_bv[..., vertex_perm], lat_bv[..., vertex_perm]
        coords[lon_bounds_name] = place(lon_bv, (ydim, xdim, bnds_dim))
        coords[lat_bounds_name] = place(lat_bv, (ydim, xdim, bnds_dim))

    data_dims = (*extra_dims, *hdims[data_order])
    sizes = {**EXTRA_SIZES, xdim: len(ix), ydim: ny}
    shape = tuple(sizes[di] for di in data_dims)
    data = np.arange(np.prod(shape), dtype=float).reshape(shape)
    ds = xr.Dataset(
        {"tos": (data_dims, data, {"standard_name": "sea_surface_temperature"})},
        coords=coords,
        attrs={"source_id": "dummy", "experiment_id": "historical"},
    )

    if bounds == "vertex":
        lon_vv, lat_vv = lon_v, lat_v
    else:
        # `maybe_convert_bounds_to_vertex` builds the vertices from the bounds
        lon_vv, lat_vv = lon_b[..., [0, 1, 1, 0]], lat_b[..., [0, 0, 1, 1]]
    # the order of `sort_vertex_order`: lower left, upper left, upper right, lower right
    perm = [0, 3, 2, 1] if lat_dir == "ascending" else [3, 0, 1, 2]
    lon_vv, lat_vv = lon_vv[..., perm], lat_vv[..., perm]
    if bounds == "vertex":
        # `maybe_convert_vertex_to_bounds`: centers of the west/east, south/north faces
        lon_b = np.stack(
            [
                circular_mean_lon(lon_vv[..., 0], lon_vv[..., 1]),
                circular_mean_lon(lon_vv[..., 2], lon_vv[..., 3]),
            ],
            axis=-1,
        )
        lat_b = np.stack(
            [lat_vv[..., [0, 3]].mean(-1), lat_vv[..., [1, 2]].mean(-1)], axis=-1
        )
    expected = {
        "bounds": bounds,
        "lon": lon2d,
        "lat": lat2d,
        "lon_bounds": lon_b,
        "lat_bounds": lat_b,
        "lon_verticies": lon_vv,
        "lat_verticies": lat_vv,
        "tos": xr.DataArray(data, dims=data_dims).rename({xdim: "x", ydim: "y"}),
    }
    return ds, expected


# assertions; each one checks every variable and reports all mismatches together

BOUND_DIMS = {
    "lon_bounds": "bnds",
    "lat_bounds": "bnds",
    "lon_verticies": "vertex",
    "lat_verticies": "vertex",
}


def assert_lonlat_dims(ds_out):
    wrong = {n: ds_out[n].dims for n in ["lon", "lat"] if ds_out[n].dims != ("y", "x")}
    assert not wrong, wrong


def assert_values(ds_out, expected, names, derived=False):
    for name in names:
        trailing = [BOUND_DIMS[name]] if name in BOUND_DIMS else []
        actual = ds_out[name].transpose("y", "x", *trailing).values
        if name.startswith("lon"):
            # bounds from vertices may exceed 360 at the seam; the width stays positive
            upper = 720 if derived and name == "lon_bounds" else 360
            assert_lon_close(actual, expected[name], name, upper)
            if upper > 360:
                assert np.all(np.diff(actual, axis=-1) > 0), name
        else:
            np.testing.assert_allclose(actual, expected[name], err_msg=name)


def assert_lonlat_values(ds_out, expected):
    assert_values(ds_out, expected, ["lon", "lat"])


def assert_data(ds_out, expected):
    da = expected["tos"]
    assert set(ds_out.tos.dims) == set(da.dims)
    np.testing.assert_array_equal(ds_out.tos.transpose(*da.dims).values, da.values)


# the exact dims of bounds and vertices that are broadcast from 1D bounds
EXACT_1D_BOUND_DIMS = {
    "lon_bounds": ("y", "x", "bnds"),
    "lat_bounds": ("y", "x", "bnds"),
    "lon_verticies": ("vertex", "y", "x"),
    "lat_verticies": ("vertex", "y", "x"),
}


def assert_bounds_dims(ds_out, bounds):
    """Exact dims for 1D-source bounds; for 2D sources only y before x."""
    wrong = {}
    for name, bdim in BOUND_DIMS.items():
        dims = ds_out[name].dims
        if bounds == "bnds_1d":
            if dims != EXACT_1D_BOUND_DIMS[name]:
                wrong[name] = dims
        elif set(dims) != {"y", "x", bdim} or dims.index("y") > dims.index("x"):
            wrong[name] = dims
    assert not wrong, wrong


def assert_bounds_values(ds_out, expected, derived=False):
    """Vertices, and the bounds that the source gives. `derived=True` checks only
    the bounds that `maybe_convert_vertex_to_bounds` makes from vertices."""
    if derived:
        names = ["lon_bounds", "lat_bounds"]
    elif expected["bounds"] == "vertex":
        names = ["lon_verticies", "lat_verticies"]
    else:
        names = list(BOUND_DIMS)
    assert_values(ds_out, expected, names, derived=derived)


# lon/lat without bounds


def _lonlat_cases():
    cases = []
    for grid in GRIDS_1D + GRIDS_2D:
        for data_order in ["yx", "xy"]:
            for coord_order in ["yx", "xy"] if grid in GRIDS_2D else ["yx"]:
                cases.append(
                    pytest.param(
                        grid,
                        data_order,
                        coord_order,
                        id=f"{grid}-data_{data_order}-coords_{coord_order}",
                    )
                )
    return cases


@pytest.mark.parametrize("lon_convention", list(LON_RANGES))
@pytest.mark.parametrize("lat_dir", LAT_DIRS)
@pytest.mark.parametrize("grid, data_order, coord_order", _lonlat_cases())
def test_lonlat_dims(grid, data_order, coord_order, lat_dir, lon_convention):
    ds, _ = make_layout(
        grid=grid,
        data_order=data_order,
        coord_order=coord_order,
        lat_dir=lat_dir,
        lon_convention=lon_convention,
    )
    assert_lonlat_dims(combined_preprocessing(ds))


@pytest.mark.parametrize("lon_convention", list(LON_RANGES))
@pytest.mark.parametrize("lat_dir", LAT_DIRS)
@pytest.mark.parametrize("grid, data_order, coord_order", _lonlat_cases())
def test_lonlat_values(grid, data_order, coord_order, lat_dir, lon_convention):
    ds, expected = make_layout(
        grid=grid,
        data_order=data_order,
        coord_order=coord_order,
        lat_dir=lat_dir,
        lon_convention=lon_convention,
    )
    ds_out = combined_preprocessing(ds)
    assert_data(ds_out, expected)
    assert_lonlat_values(ds_out, expected)


GRID_DATA_CASES = [
    pytest.param(grid, data_order, id=f"{grid}-data_{data_order}")
    for grid in GRIDS_1D + GRIDS_2D
    for data_order in ["yx", "xy"]
]


@pytest.mark.parametrize("grid, data_order", GRID_DATA_CASES)
def test_data_unchanged(grid, data_order):
    """Data variables keep their dim order, values and attributes."""
    ds, expected = make_layout(
        grid=grid, data_order=data_order, extra_dims=("time", "lev")
    )
    ds_out = combined_preprocessing(ds)
    assert ds_out.tos.dims == expected["tos"].dims
    np.testing.assert_array_equal(ds_out.tos.values, expected["tos"].values)
    assert ds_out.tos.attrs == ds.tos.attrs
    assert ds_out.attrs == ds.attrs


@pytest.mark.parametrize(
    "grid, data_order",
    [
        pytest.param(grid, data_order, id=f"{grid}-data_{data_order}")
        for grid in GRIDS_1D
        for data_order in ["yx", "xy"]
    ],
)
def test_broadcast_lonlat_dims(grid, data_order):
    ds, _ = make_layout(grid=grid, data_order=data_order)
    assert_lonlat_dims(broadcast_lonlat(rename_cmip6(ds)))


EXTRA_DIMS = [("time",), ("lev",), ("time", "lev"), ("member_id", "time", "lev")]


@pytest.mark.parametrize("data_order", ["yx", "xy"])
@pytest.mark.parametrize("extra_dims", EXTRA_DIMS, ids="-".join)
@pytest.mark.parametrize("grid", ["rectilinear_1d", "tripolar"])
def test_lonlat_extra_dims_dims(grid, extra_dims, data_order):
    ds, _ = make_layout(grid=grid, data_order=data_order, extra_dims=extra_dims)
    assert_lonlat_dims(combined_preprocessing(ds))


@pytest.mark.parametrize("data_order", ["yx", "xy"])
@pytest.mark.parametrize("extra_dims", EXTRA_DIMS, ids="-".join)
@pytest.mark.parametrize("grid", ["rectilinear_1d", "tripolar"])
def test_lonlat_extra_dims_values(grid, extra_dims, data_order):
    ds, expected = make_layout(grid=grid, data_order=data_order, extra_dims=extra_dims)
    ds_out = combined_preprocessing(ds)
    assert_data(ds_out, expected)
    assert_lonlat_values(ds_out, expected)


# grid topology and special layouts


def test_rotated_pole_grid_matches_cartopy():
    ccrs = pytest.importorskip("cartopy.crs")
    fi, fj = np.meshgrid(np.arange(NX), np.arange(NY))
    lon, lat = rotated_pole_grid(fi, fj, NX, NY, pole_lon=250.0)
    rlon = 360.0 / NX * (fi + 0.5) - 180.0
    rlat = -65.0 + 130.0 / NY * (fj + 0.5)
    rotated = ccrs.RotatedPole(pole_longitude=250.0, pole_latitude=70.0)
    points = ccrs.PlateCarree().transform_points(rotated, rlon, rlat)
    assert_lon_close(wrap_lon(lon, "0_360"), wrap_lon(points[..., 0], "0_360"), "lon")
    np.testing.assert_allclose(lat, points[..., 1], atol=1e-9)


def test_tripolar_grid_topology():
    fi, fj = np.meshgrid(np.arange(NX), np.arange(NY))
    _, lat = tripolar_grid(fi, fj, NX, NY, CURVILINEAR_LON0)
    # lat changes along x in the bipolar cap
    assert lat[-1].std() > 1
    # fold: on the top edge, corner i is the same point as corner NX - i
    ci = np.arange(NX + 1) - 0.5
    lon_f, lat_f = tripolar_grid(ci, np.full(NX + 1, NY - 0.5), NX, NY, 0.0)
    assert_lon_close(wrap_lon(lon_f, "0_360"), wrap_lon(lon_f[::-1], "0_360"), "fold")
    np.testing.assert_allclose(lat_f, lat_f[::-1])


@pytest.mark.parametrize("grid", GRIDS_2D)
def test_halo_columns_kept(grid):
    """Repeated seam columns (e.g. NEMO halos) are kept, not removed."""
    ds, expected = make_layout(grid=grid, bounds="vertex", halo=2)
    ds_out = combined_preprocessing(ds)
    assert ds_out.sizes["x"] == NX + 2
    assert_data(ds_out, expected)
    assert_lonlat_dims(ds_out)
    assert_lonlat_values(ds_out, expected)
    assert_bounds_values(ds_out, expected)


@pytest.mark.parametrize("grid", GRIDS_2D)
def test_missing_index_coords(grid):
    ds, expected = make_layout(grid=grid, bounds="vertex", index_coords=False)
    ds_out = combined_preprocessing(ds)
    assert_lonlat_dims(ds_out)
    assert_lonlat_values(ds_out, expected)
    assert_bounds_values(ds_out, expected)


def _mixed_layout(one_d):
    ds, expected = make_layout(grid="rectilinear_2d")
    # lon of rectilinear_2d only changes along x, lat only along y
    if one_d == "lon":
        ds = ds.assign_coords(lon=("x", ds.lon.values[0, :]))
    else:
        ds = ds.assign_coords(lat=("y", ds.lat.values[:, 0]))
    return ds, expected


@pytest.mark.parametrize("one_d", ["lon", "lat"])
def test_mixed_1d_2d_lonlat_dims(one_d):
    ds, _ = _mixed_layout(one_d)
    assert_lonlat_dims(combined_preprocessing(ds))


@pytest.mark.parametrize("one_d", ["lon", "lat"])
def test_mixed_1d_2d_lonlat_values(one_d):
    ds, expected = _mixed_layout(one_d)
    assert_lonlat_values(combined_preprocessing(ds), expected)


# unstructured cell grids: ICON (dim `i`, triangles) and AWI/FESOM (dim `ncells`,
# up to 18 vertices, unused ones filled with NaN)
UNSTRUCTURED = {
    "icon": dict(cell="i", nv=3, out_cell="x"),
    "awi": dict(cell="ncells", nv=18, out_cell="ncells"),
}


def _unstructured(kind, bounds):
    cell, nv = UNSTRUCTURED[kind]["cell"], UNSTRUCTURED[kind]["nv"]
    n = 7
    rng = np.random.default_rng(0)
    lon = np.linspace(-170, 165, n)
    lat = np.linspace(-60, 60, n)
    coords = {
        "longitude": (cell, lon),
        "latitude": (cell, lat),
        "time": ("time", np.arange(2)),
    }
    data_vars = {
        "tos": (("time", cell), rng.normal(size=(2, n))),
        "time_bnds": (("time", "bnds"), np.zeros((2, 2))),
    }
    if bounds:
        lon_v = lon[:, None] + rng.uniform(-5, 5, (n, nv))
        lat_v = lat[:, None] + rng.uniform(-5, 5, (n, nv))
        lon_v[:, 3:] = lat_v[:, 3:] = np.nan
        data_vars["vertices_longitude"] = ((cell, "vertices"), lon_v)
        data_vars["vertices_latitude"] = ((cell, "vertices"), lat_v)
    return xr.Dataset(
        data_vars,
        coords=coords,
        attrs={"source_id": "dummy", "experiment_id": "historical"},
    )


@pytest.mark.parametrize("bounds", [False, True])
@pytest.mark.parametrize("kind", list(UNSTRUCTURED))
def test_unstructured_passthrough(kind, bounds):
    """Unstructured grids keep 1D lon/lat on the cell dim and their (cell, vertex) bounds."""
    ds = _unstructured(kind, bounds)
    cell = UNSTRUCTURED[kind]["out_cell"]
    ds_out = combined_preprocessing(ds)

    assert ds_out.tos.dims == ("time", cell)
    np.testing.assert_allclose(ds_out.tos.values, ds.tos.values)
    np.testing.assert_allclose(ds_out.lon.values, ds.longitude.values % 360)
    np.testing.assert_allclose(ds_out.lat.values, ds.latitude.values)
    for name in ["lon", "lat"]:
        assert ds_out[name].dims == (cell,), name
    assert "lon_bounds" not in ds_out.variables
    assert "lat_bounds" not in ds_out.variables

    if bounds:
        assert ds_out.lon_verticies.dims == (cell, "vertex")
        assert ds_out.lat_verticies.dims == (cell, "vertex")
        np.testing.assert_allclose(
            ds_out.lon_verticies.values, ds.vertices_longitude.values % 360
        )
        np.testing.assert_allclose(
            ds_out.lat_verticies.values, ds.vertices_latitude.values
        )
    else:
        assert "lon_verticies" not in ds_out.variables


@pytest.mark.parametrize("grid", GRIDS_1D + GRIDS_2D)
def test_structured_not_unstructured(grid):
    """Structured grids, including 1D lon/lat on separate dims, keep the x/y path."""
    ds, _ = make_layout(grid=grid)
    ds = broadcast_lonlat(rename_cmip6(ds))
    assert not _is_unstructured(ds)
    assert ds.lon.ndim == 2


@pytest.mark.parametrize(
    "grid, bounds",
    [
        pytest.param("rectilinear_1d", "bnds_1d", id="1d"),
        pytest.param("tripolar", "vertex", id="2d"),
    ],
)
def test_dask_lazy_dims(grid, bounds):
    ds, _ = make_layout(grid=grid, bounds=bounds)
    assert_lonlat_dims(
        combined_preprocessing(
            ds.chunk({"y" if grid != "rectilinear_1d" else "lat": 2})
        )
    )


@pytest.mark.parametrize(
    "grid, bounds, chunk_dim",
    [("rectilinear_1d", "bnds_1d", "lat"), ("tripolar", "vertex", "y")],
)
def test_dask_lazy_values(grid, bounds, chunk_dim):
    ds, expected = make_layout(grid=grid, bounds=bounds, extra_dims=("time",))
    ds_out = combined_preprocessing(ds.chunk({chunk_dim: 2}))
    lazy = ["tos"] if grid == "rectilinear_1d" else ["tos", "lon", "lat"]
    for name in lazy:
        assert ds_out[name].chunks is not None, name
    assert_data(ds_out, expected)
    assert_lonlat_values(ds_out, expected)
    assert_bounds_values(ds_out, expected)


# names that `rename_cmip6` maps


NAMES_1D = [
    dict(xdim="lon", ydim="lat"),
    dict(xdim="longitude", ydim="latitude"),
    dict(lon_bounds_name="lon_bounds", lat_bounds_name="lat_bounds"),
    dict(lon_bounds_name="longitude_bnds", lat_bounds_name="latitude_bnds"),
    dict(lon_bounds_name="bounds_lon", lat_bounds_name="bounds_lat"),
    dict(bnds_dim="axis_nbounds"),
    dict(bnds_dim="d2"),
]
NAMES_2D = [
    dict(xdim="x", ydim="y", lon_name="lon", lat_name="lat"),
    dict(xdim="i", ydim="j", lon_name="longitude", lat_name="latitude"),
    dict(xdim="ni", ydim="nj", lon_name="nav_lon", lat_name="nav_lat"),
    dict(xdim="xh", ydim="yh"),
    dict(xdim="nlon", ydim="nlat"),
    dict(lon_bounds_name="lon_bounds", lat_bounds_name="lat_bounds"),
    dict(lon_bounds_name="vertices_longitude", lat_bounds_name="vertices_latitude"),
    dict(lon_bounds_name="bounds_nav_lon", lat_bounds_name="bounds_nav_lat"),
    dict(lon_bounds_name="x_bnds", lat_bounds_name="y_bnds"),
    dict(bnds_dim="vertex"),
    dict(bnds_dim="nvertex"),
    dict(bnds_dim="nvertices"),
]


def _names_id(names):
    return "-".join(f"{v}" for v in names.values())


NAMES_CASES = [
    pytest.param("rectilinear_1d", "bnds_1d", names, id=f"1d-{_names_id(names)}")
    for names in NAMES_1D
] + [
    pytest.param("tripolar", "vertex", names, id=f"2d-{_names_id(names)}")
    for names in NAMES_2D
]


@pytest.mark.parametrize("grid, bounds, names", NAMES_CASES)
def test_renamed_layout_values(grid, bounds, names):
    ds, expected = make_layout(grid=grid, bounds=bounds, **names)
    ds_out = combined_preprocessing(ds)
    assert_data(ds_out, expected)
    assert_lonlat_values(ds_out, expected)
    assert_bounds_values(ds_out, expected)


@pytest.mark.parametrize("grid, bounds, names", NAMES_CASES)
def test_renamed_layout_dims(grid, bounds, names):
    ds, _ = make_layout(grid=grid, bounds=bounds, **names)
    ds_out = combined_preprocessing(ds)
    assert_lonlat_dims(ds_out)
    assert_bounds_dims(ds_out, bounds)


# bounds and vertices


BOUNDS_CASES = [
    ("rectilinear_1d", "bnds_1d", "yx"),
    ("rectilinear_xy_dims", "bnds_1d", "yx"),
    ("rectilinear_2d", "bnds_2d", "yx"),
    ("rectilinear_2d", "bnds_2d", "xy"),
    ("rectilinear_2d", "vertex", "yx"),
    ("rectilinear_2d", "vertex", "xy"),
    ("tripolar", "vertex", "yx"),
    ("tripolar", "vertex", "xy"),
    ("rotated_pole", "vertex", "yx"),
    ("rotated_pole", "vertex", "xy"),
]


def _bounds_cases():
    return [
        pytest.param(*case, lat_dir, id="-".join([*case, lat_dir]))
        for case in BOUNDS_CASES
        for lat_dir in LAT_DIRS
    ]


@pytest.mark.parametrize("lon_convention", list(LON_RANGES))
@pytest.mark.parametrize("grid, bounds, coord_order, lat_dir", _bounds_cases())
def test_bounds_dims(grid, bounds, coord_order, lat_dir, lon_convention):
    ds, _ = make_layout(
        grid=grid,
        bounds=bounds,
        coord_order=coord_order,
        lat_dir=lat_dir,
        lon_convention=lon_convention,
    )
    assert_bounds_dims(combined_preprocessing(ds), bounds)


def _bounds_values_cases(derived):
    cases = []
    for grid, bounds, coord_order in BOUNDS_CASES:
        if derived and bounds != "vertex":
            continue
        for lat_dir in LAT_DIRS:
            for lon_convention in LON_RANGES:
                layout = dict(
                    grid=grid,
                    bounds=bounds,
                    coord_order=coord_order,
                    lat_dir=lat_dir,
                    lon_convention=lon_convention,
                )
                cases.append(
                    pytest.param(
                        layout,
                        id="-".join(layout.values()),
                    )
                )
    return cases


@pytest.mark.parametrize("layout", _bounds_values_cases(derived=False))
def test_bounds_values(layout):
    ds, expected = make_layout(**layout)
    assert_bounds_values(combined_preprocessing(ds), expected)


@pytest.mark.parametrize("layout", _bounds_values_cases(derived=True))
def test_bounds_from_vertices_values(layout):
    ds, expected = make_layout(**layout)
    assert_bounds_values(combined_preprocessing(ds), expected, derived=True)


AXIS_CASES = [
    ("rectilinear_1d", "bnds_1d", "first"),
    ("rectilinear_2d", "bnds_2d", "first"),
    ("rectilinear_2d", "bnds_2d", "middle"),
    ("tripolar", "vertex", "first"),
    ("tripolar", "vertex", "middle"),
]


@pytest.mark.parametrize(
    "grid, bounds, bounds_axis",
    [
        pytest.param(
            *case,
            id="-".join(case),
        )
        for case in AXIS_CASES
    ],
)
def test_bounds_axis_position_dims(grid, bounds, bounds_axis):
    ds, _ = make_layout(grid=grid, bounds=bounds, bounds_axis=bounds_axis)
    assert_bounds_dims(combined_preprocessing(ds), bounds)


@pytest.mark.parametrize(
    "grid, bounds, bounds_axis",
    [
        pytest.param(
            *case,
            id="-".join(case),
        )
        for case in AXIS_CASES
    ],
)
def test_bounds_axis_position_values(grid, bounds, bounds_axis):
    ds, expected = make_layout(grid=grid, bounds=bounds, bounds_axis=bounds_axis)
    assert_bounds_values(combined_preprocessing(ds), expected)


# 2D source bounds: y before x, and the bounds dim keeps its position in the file
SOURCE_AXIS_DIMS = {
    "first": ("{b}", "y", "x"),
    "middle": ("y", "{b}", "x"),
    "last": ("y", "x", "{b}"),
}


@pytest.mark.parametrize("coord_order", ["yx", "xy"])
@pytest.mark.parametrize("bounds_axis", list(SOURCE_AXIS_DIMS))
@pytest.mark.parametrize(
    "grid, bounds", [("rectilinear_2d", "bnds_2d"), ("tripolar", "vertex")]
)
def test_bounds_axis_position_kept(grid, bounds, bounds_axis, coord_order):
    ds, _ = make_layout(
        grid=grid, bounds=bounds, bounds_axis=bounds_axis, coord_order=coord_order
    )
    ds_out = combined_preprocessing(ds)
    names = (
        ["lon_verticies", "lat_verticies"]
        if bounds == "vertex"
        else ["lon_bounds", "lat_bounds"]
    )
    expected = tuple(
        d.format(b=BOUND_DIMS[names[0]]) for d in SOURCE_AXIS_DIMS[bounds_axis]
    )
    wrong = {n: ds_out[n].dims for n in names if ds_out[n].dims != expected}
    assert not wrong, wrong


@pytest.mark.parametrize("lat_dir", LAT_DIRS)
@pytest.mark.parametrize(
    "vertex_perm",
    [
        pytest.param(
            p,
            id="".join(map(str, p)),
        )
        for p in itertools.permutations(range(4))
    ],
)
def test_vertex_order_any_input_permutation(vertex_perm, lat_dir):
    ds, expected = make_layout(
        grid="rotated_pole", bounds="vertex", vertex_perm=vertex_perm, lat_dir=lat_dir
    )
    assert_bounds_values(combined_preprocessing(ds), expected)


@pytest.mark.parametrize(
    "grid, bounds",
    [
        pytest.param("rectilinear_1d", "bnds_1d", id="1d"),
        pytest.param("tripolar", "vertex", id="2d"),
    ],
)
def test_bounds_with_time_dim(grid, bounds):
    """Bounds with a time dim (e.g. SAM0-UNICON) lose it."""
    ds, expected = make_layout(grid=grid, bounds=bounds, bounds_time=True)
    ds_out = combined_preprocessing(ds)
    for name in BOUND_DIMS:
        assert "time" not in ds_out[name].dims, name
    assert_bounds_values(ds_out, expected)


SEAM_CASES = [
    # rectilinear: a bound at exactly 0; tripolar: a vertex at exactly 0
    ("rectilinear_1d", "bnds_1d", "vertex_at_0", 0.0),
    ("rectilinear_1d", "bnds_1d", "middle_cell_across_0", -22.5),
    ("tripolar", "vertex", "vertex_at_0", -CURVILINEAR_LON0),
    ("tripolar", "vertex", "middle_cell_across_0", -22.5 - CURVILINEAR_LON0),
]


@pytest.mark.parametrize(
    "grid, bounds, lon_offset",
    [
        pytest.param(
            grid,
            bounds,
            offset,
            id=f"{grid}-{offset_id}",
        )
        for grid, bounds, offset_id, offset in SEAM_CASES
    ],
)
def test_lon_bounds_at_the_seam(grid, bounds, lon_offset):
    """Cells at 0E keep the right vertices and a positive width modulo 360."""
    ds, expected = make_layout(grid=grid, bounds=bounds, lon_offset=lon_offset)
    ds_out = combined_preprocessing(ds)
    assert_bounds_values(ds_out, expected)
    width = ds_out.lon_bounds.diff("bnds") % 360
    assert ((width > 0) & (width < 180)).all()
