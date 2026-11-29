"""Lon/lat layouts of CMIP models through `combined_preprocessing`.

Each layout is a synthetic dataset with the dimension structure of a CMIP grid.
See https://github.com/jbusecke/xMIP/issues/382
"""

import numpy as np
import pytest
import xarray as xr

from xmip.preprocessing import broadcast_lonlat, combined_preprocessing, rename_cmip6

NX, NY = 8, 5
EXTRA_SIZES = {"member_id": 2, "time": 2, "lev": 3}
# no cell center or bound is exactly 0, see `test_lon_bounds_at_the_seam`
LON0 = {"0_360": 23.5, "-180_180": -156.5, "seam_inside": -256.5}
LAT_DIRS = ["ascending", "descending"]
GRIDS_1D = ["rectilinear_1d", "rectilinear_xy_dims"]
GRIDS_2D = ["rectilinear_2d", "tripolar", "rotated_pole"]


def xfail(reason):
    return pytest.mark.xfail(strict=True, reason=reason)


XFAIL_382 = xfail("#382: `broadcast_lonlat` gives 1D lon/lat the dims (x, y)")
XFAIL_382_BOUNDS = xfail("#382: 1D bounds and their vertices are broadcast to (x, y)")
XFAIL_XY_SOURCE = xfail("2D lon/lat and bounds with dims (x, y) in the source keep it")
XFAIL_VERTEX_ORDER = xfail(
    "`maybe_convert_bounds_to_vertex` assumes ascending bounds, "
    "so descending lat gives the wrong vertex order"
)
XFAIL_SEAM = xfail(
    "`correct_lon` wraps each bound on its own, so a cell at 0E gets bounds out of order"
)


def grid_lonlat(grid, fi, fj, lon0, lat_dir):
    """lon/lat at the (fractional) index positions `fi` (x) and `fj` (y)."""
    lat0, dlat = (-60.0, 30.0) if lat_dir == "ascending" else (60.0, -30.0)
    lon = lon0 + 45.0 * fi
    lat = lat0 + dlat * fj
    if grid == "tripolar":
        # the northern rows bend in longitude, as in the arctic part of a tripolar grid
        lon = lon + 2.0 * fj**2 * np.sin(np.pi * fi / NX)
    elif grid == "rotated_pole":
        lon = lon + 3.0 * fj
        lat = lat + 1.5 * fi
    return lon, lat


def expected_lon(lon):
    # the convention of `correct_lon`
    return np.where(lon > 0, lon, lon + 360)


def make_layout(
    grid="rectilinear_1d",
    data_order="yx",
    coord_order="yx",
    extra_dims=(),
    lat_dir="ascending",
    lon0=LON0["0_360"],
    bounds=None,
    xdim=None,
    ydim=None,
    lon_name="lon",
    lat_name="lat",
    lon_bounds_name="lon_bnds",
    lat_bounds_name="lat_bnds",
    bnds_dim=None,
):
    """Builds a CMIP-like dataset and the expected values with the dims (y, x, ...).

    grid: "rectilinear_1d" (dims lon/lat), "rectilinear_xy_dims" (dims x/y hold
    lon/lat), or one of GRIDS_2D (2D lon/lat on index dims).
    bounds: None, "bnds_1d" (lon_bnds(x, bnds)), "bnds_2d" (lon_bnds(y, x, bnds)),
    or "vertex" (lon_bnds(y, x, vertices), counterclockwise in index space).
    """
    if bnds_dim is None:
        bnds_dim = "vertices" if bounds == "vertex" else "bnds"
    if xdim is None:
        xdim, ydim = ("lon", "lat") if grid == "rectilinear_1d" else ("x", "y")
    hdims = {"yx": (ydim, xdim), "xy": (xdim, ydim)}

    def to_order(arr_yx, order):
        return arr_yx if order == "yx" else np.swapaxes(arr_yx, 0, 1)

    fi, fj = np.meshgrid(np.arange(NX), np.arange(NY))
    lon2d, lat2d = grid_lonlat(grid, fi, fj, lon0, lat_dir)
    # bounds follow the index direction: bnds 0 is at index - 1/2
    bi = fi[..., None] + np.array([-0.5, 0.5])
    bj = fj[..., None] + np.array([-0.5, 0.5])
    lon_b, lat_b = grid_lonlat(grid, bi, bj, lon0, lat_dir)
    vi = fi[..., None] + np.array([-0.5, 0.5, 0.5, -0.5])
    vj = fj[..., None] + np.array([-0.5, -0.5, 0.5, 0.5])
    lon_v, lat_v = grid_lonlat(grid, vi, vj, lon0, lat_dir)

    coords = {}
    if grid == "rectilinear_1d":
        coords[xdim] = lon2d[0, :]
        coords[ydim] = lat2d[:, 0]
    elif grid == "rectilinear_xy_dims":
        coords["x"] = lon2d[0, :]
        coords["y"] = lat2d[:, 0]
    else:
        coords[xdim] = np.arange(NX)
        coords[ydim] = np.arange(NY)
        coords[lon_name] = (hdims[coord_order], to_order(lon2d, coord_order))
        coords[lat_name] = (hdims[coord_order], to_order(lat2d, coord_order))

    if bounds == "bnds_1d":
        coords[lon_bounds_name] = ((xdim, bnds_dim), lon_b[0])
        coords[lat_bounds_name] = ((ydim, bnds_dim), lat_b[:, 0])
    elif bounds in ["bnds_2d", "vertex"]:
        lon_bv, lat_bv = (lon_b, lat_b) if bounds == "bnds_2d" else (lon_v, lat_v)
        dims = (*hdims[coord_order], bnds_dim)
        coords[lon_bounds_name] = (dims, to_order(lon_bv, coord_order))
        coords[lat_bounds_name] = (dims, to_order(lat_bv, coord_order))

    data_dims = (*extra_dims, *hdims[data_order])
    shape = tuple(EXTRA_SIZES.get(di, NX if di == xdim else NY) for di in data_dims)
    data = np.arange(np.prod(shape), dtype=float).reshape(shape)
    ds = xr.Dataset(
        {"tos": (data_dims, data)},
        coords=coords,
        attrs={"source_id": "dummy", "experiment_id": "historical"},
    )

    if bounds == "vertex":
        lon_vv, lat_vv = lon_v, lat_v
    else:
        # `maybe_convert_bounds_to_vertex` builds the vertices from the bounds
        lon_vv, lat_vv = lon_b[..., [0, 1, 1, 0]], lat_b[..., [0, 0, 1, 1]]
    # reorder to the convention of `sort_vertex_order`:
    # lower left, upper left, upper right, lower right
    perm = [0, 3, 2, 1] if lat_dir == "ascending" else [3, 0, 1, 2]
    expected = {
        "lon": expected_lon(lon2d),
        "lat": lat2d,
        "lon_bounds": expected_lon(lon_b),
        "lat_bounds": lat_b,
        "lon_verticies": expected_lon(lon_vv[..., perm]),
        "lat_verticies": lat_vv[..., perm],
        "tos": xr.DataArray(data, dims=data_dims).rename({xdim: "x", ydim: "y"}),
    }
    return ds, expected


def assert_lonlat_dims(ds_out):
    for name in ["lon", "lat"]:
        assert ds_out[name].dims == ("y", "x"), name


def assert_lonlat_values(ds_out, expected):
    for name in ["lon", "lat"]:
        actual = ds_out[name].transpose("y", "x").values
        np.testing.assert_allclose(actual, expected[name], err_msg=name)


def assert_data(ds_out, expected):
    da = expected["tos"]
    assert set(ds_out.tos.dims) == set(da.dims)
    np.testing.assert_array_equal(ds_out.tos.transpose(*da.dims).values, da.values)


BOUND_DIMS = {
    "lon_bounds": "bnds",
    "lat_bounds": "bnds",
    "lon_verticies": "vertex",
    "lat_verticies": "vertex",
}


def assert_bounds_dims(ds_out):
    for name, bdim in BOUND_DIMS.items():
        dims = ds_out[name].dims
        assert set(dims) == {"y", "x", bdim}, name
        assert dims.index("y") < dims.index("x"), f"{name}: {dims}"


def assert_bounds_values(ds_out, expected, names=tuple(BOUND_DIMS)):
    for name in names:
        actual = ds_out[name].transpose("y", "x", BOUND_DIMS[name]).values
        np.testing.assert_allclose(actual, expected[name], err_msg=name)


# lon/lat without bounds


def _lonlat_cases(dims_marks):
    cases = []
    for grid in GRIDS_1D + GRIDS_2D:
        for data_order in ["yx", "xy"]:
            for coord_order in ["yx", "xy"] if grid in GRIDS_2D else ["yx"]:
                marks = []
                if dims_marks and grid in GRIDS_1D:
                    marks = [XFAIL_382]
                elif dims_marks and coord_order == "xy":
                    marks = [XFAIL_XY_SOURCE]
                cases.append(
                    pytest.param(
                        grid,
                        data_order,
                        coord_order,
                        marks=marks,
                        id=f"{grid}-data_{data_order}-coords_{coord_order}",
                    )
                )
    return cases


@pytest.mark.parametrize("lon_convention", list(LON0))
@pytest.mark.parametrize("lat_dir", LAT_DIRS)
@pytest.mark.parametrize("grid, data_order, coord_order", _lonlat_cases(True))
def test_lonlat_dims(grid, data_order, coord_order, lat_dir, lon_convention):
    ds, _ = make_layout(
        grid=grid,
        data_order=data_order,
        coord_order=coord_order,
        lat_dir=lat_dir,
        lon0=LON0[lon_convention],
    )
    assert_lonlat_dims(combined_preprocessing(ds))


@pytest.mark.parametrize("lon_convention", list(LON0))
@pytest.mark.parametrize("lat_dir", LAT_DIRS)
@pytest.mark.parametrize("grid, data_order, coord_order", _lonlat_cases(False))
def test_lonlat_values(grid, data_order, coord_order, lat_dir, lon_convention):
    ds, expected = make_layout(
        grid=grid,
        data_order=data_order,
        coord_order=coord_order,
        lat_dir=lat_dir,
        lon0=LON0[lon_convention],
    )
    ds_out = combined_preprocessing(ds)
    assert_data(ds_out, expected)
    assert_lonlat_values(ds_out, expected)


@pytest.mark.parametrize(
    "grid, data_order",
    [
        pytest.param(grid, data_order, id=f"{grid}-data_{data_order}")
        for grid in GRIDS_1D + GRIDS_2D
        for data_order in ["yx", "xy"]
    ],
)
def test_data_dim_order_unchanged(grid, data_order):
    """Documents the current behaviour: data variables keep their dim order."""
    ds, expected = make_layout(
        grid=grid, data_order=data_order, extra_dims=("time", "lev")
    )
    ds_out = combined_preprocessing(ds)
    assert ds_out.tos.dims == expected["tos"].dims


@pytest.mark.parametrize(
    "grid, data_order",
    [
        pytest.param(grid, data_order, marks=XFAIL_382, id=f"{grid}-data_{data_order}")
        for grid in GRIDS_1D
        for data_order in ["yx", "xy"]
    ],
)
def test_broadcast_lonlat_dims(grid, data_order):
    ds, expected = make_layout(grid=grid, data_order=data_order)
    ds_out = broadcast_lonlat(rename_cmip6(ds))
    assert_lonlat_values(ds_out, {k: expected[k] for k in ["lon", "lat"]})
    assert_lonlat_dims(ds_out)


@pytest.mark.parametrize("data_order", ["yx", "xy"])
@pytest.mark.parametrize(
    "extra_dims",
    [("time",), ("lev",), ("time", "lev"), ("member_id", "time", "lev")],
    ids="-".join,
)
@pytest.mark.parametrize(
    "grid",
    [pytest.param("rectilinear_1d", marks=XFAIL_382), "tripolar"],
)
def test_lonlat_extra_dims(grid, extra_dims, data_order):
    ds, expected = make_layout(grid=grid, data_order=data_order, extra_dims=extra_dims)
    ds_out = combined_preprocessing(ds)
    assert_data(ds_out, expected)
    assert_lonlat_values(ds_out, expected)
    assert_lonlat_dims(ds_out)


# names that `rename_cmip6` maps


NAMES_1D = [
    dict(xdim="lon", ydim="lat"),
    dict(xdim="longitude", ydim="latitude"),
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
    dict(lon_bounds_name="vertices_longitude", lat_bounds_name="vertices_latitude"),
    dict(lon_bounds_name="bounds_nav_lon", lat_bounds_name="bounds_nav_lat"),
    dict(lon_bounds_name="x_bnds", lat_bounds_name="y_bnds"),
    dict(bnds_dim="vertex"),
    dict(bnds_dim="nvertex"),
    dict(bnds_dim="nvertices"),
]


def _names_id(names):
    return "-".join(f"{v}" for v in names.values())


@pytest.mark.parametrize(
    "grid, bounds, names",
    [
        pytest.param("rectilinear_1d", "bnds_1d", names, id=f"1d-{_names_id(names)}")
        for names in NAMES_1D
    ]
    + [
        pytest.param("tripolar", "vertex", names, id=f"2d-{_names_id(names)}")
        for names in NAMES_2D
    ],
)
def test_renamed_layout_values(grid, bounds, names):
    ds, expected = make_layout(grid=grid, bounds=bounds, **names)
    ds_out = combined_preprocessing(ds)
    assert_data(ds_out, expected)
    assert_lonlat_values(ds_out, expected)
    names = ["lon_verticies", "lat_verticies"]
    if bounds != "vertex":
        names += ["lon_bounds", "lat_bounds"]
    assert_bounds_values(ds_out, expected, names)


@pytest.mark.parametrize(
    "grid, bounds, names",
    [
        pytest.param(
            "rectilinear_1d",
            "bnds_1d",
            names,
            marks=XFAIL_382,
            id=f"1d-{_names_id(names)}",
        )
        for names in NAMES_1D
    ]
    + [
        pytest.param("tripolar", "vertex", names, id=f"2d-{_names_id(names)}")
        for names in NAMES_2D
    ],
)
def test_renamed_layout_dims(grid, bounds, names):
    ds, _ = make_layout(grid=grid, bounds=bounds, **names)
    ds_out = combined_preprocessing(ds)
    assert_lonlat_dims(ds_out)
    assert_bounds_dims(ds_out)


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


def _bounds_cases(marks_for):
    return [
        pytest.param(
            *case,
            lat_dir,
            marks=marks_for(*case, lat_dir),
            id="-".join([*case, lat_dir]),
        )
        for case in BOUNDS_CASES
        for lat_dir in LAT_DIRS
    ]


def _bounds_dims_marks(grid, bounds, coord_order, lat_dir):
    if bounds == "bnds_1d":
        return [XFAIL_382_BOUNDS]
    if coord_order == "xy":
        return [XFAIL_XY_SOURCE]
    return []


def _bounds_values_marks(grid, bounds, coord_order, lat_dir):
    if bounds != "vertex" and lat_dir == "descending":
        return [XFAIL_VERTEX_ORDER]
    return []


@pytest.mark.parametrize("lon_convention", list(LON0))
@pytest.mark.parametrize(
    "grid, bounds, coord_order, lat_dir", _bounds_cases(_bounds_dims_marks)
)
def test_bounds_dims(grid, bounds, coord_order, lat_dir, lon_convention):
    ds, _ = make_layout(
        grid=grid,
        bounds=bounds,
        coord_order=coord_order,
        lat_dir=lat_dir,
        lon0=LON0[lon_convention],
    )
    assert_bounds_dims(combined_preprocessing(ds))


@pytest.mark.parametrize("lon_convention", list(LON0))
@pytest.mark.parametrize(
    "grid, bounds, coord_order, lat_dir", _bounds_cases(_bounds_values_marks)
)
def test_bounds_values(grid, bounds, coord_order, lat_dir, lon_convention):
    ds, expected = make_layout(
        grid=grid,
        bounds=bounds,
        coord_order=coord_order,
        lat_dir=lat_dir,
        lon0=LON0[lon_convention],
    )
    names = ["lon_verticies", "lat_verticies"]
    if bounds != "vertex":
        names += ["lon_bounds", "lat_bounds"]
    # bounds derived from vertices are cell-edge means, not checked here
    assert_bounds_values(combined_preprocessing(ds), expected, names)


@pytest.mark.parametrize(
    "lon0",
    [
        pytest.param(22.5, id="bound_at_0"),
        pytest.param(LON0["-180_180"], id="cell_across_0"),
    ],
)
@pytest.mark.parametrize(
    "grid, bounds", [("rectilinear_1d", "bnds_1d"), ("tripolar", "vertex")]
)
@XFAIL_SEAM
def test_lon_bounds_at_the_seam(grid, bounds, lon0):
    ds, _ = make_layout(grid=grid, bounds=bounds, lon0=lon0)
    ds_out = combined_preprocessing(ds)
    # every cell keeps an eastward width below 180 degrees
    width = ds_out.lon_bounds.diff("bnds")
    assert ((width > 0) & (width < 180)).all()


# end to end with xESMF


@pytest.mark.parametrize("data_order", ["yx", "xy"])
@pytest.mark.parametrize("lat_dir", LAT_DIRS)
@pytest.mark.parametrize("lon_start", [0.9375, -179.0625], ids=["0_360", "-180_180"])
@XFAIL_382
def test_xesmf_periodic_seam(lon_start, lat_dir, data_order):
    """The MRE of #382: periodic regridding must not fill the seam with 0."""
    xe = pytest.importorskip("xesmf")
    lat = np.arange(-89.375, 90, 1.25)
    if lat_dir == "descending":
        lat = lat[::-1]
    lon = lon_start + 1.875 * np.arange(192)
    field = lat[:, None] + 10 * np.cos(np.deg2rad(lon))[None, :]
    ds = xr.Dataset(
        {"ts": (("lat", "lon"), field)},
        coords={"lat": lat, "lon": lon},
        attrs={"source_id": "dummy", "experiment_id": "historical"},
    )
    if data_order == "xy":
        ds = ds.transpose("lon", "lat")
    target = xr.Dataset(
        coords={"lat": [-20.0, 0.0, 40.0], "lon": [0.0, 90.0, 180.0, 359.5]}
    )
    expected = target.lat + 10 * np.cos(np.deg2rad(target.lon))

    ds_pp = combined_preprocessing(ds)
    out = xe.Regridder(ds_pp, target, "bilinear", periodic=True)(ds_pp.ts)
    np.testing.assert_allclose(
        out.transpose("lat", "lon").values,
        expected.transpose("lat", "lon").values,
        atol=0.01,
    )
