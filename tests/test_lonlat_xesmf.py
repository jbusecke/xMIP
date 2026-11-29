"""Periodic xESMF regridding of `combined_preprocessing` output.

See https://github.com/jbusecke/xMIP/issues/382
"""

import numpy as np
import pytest
import xarray as xr
import xesmf

from xmip.preprocessing import combined_preprocessing

from .test_lonlat_layouts import XFAIL_382, XFAIL_XY_SOURCE, grid_lonlat, make_layout

ATTRS = {"source_id": "dummy", "experiment_id": "historical"}


def regrid(ds, target, name):
    return xesmf.Regridder(ds, target, "bilinear", periodic=True)(ds[name])


def access_grid_ds(field, lat, lon):
    return xr.Dataset(
        {"ts": (("lat", "lon"), field)}, coords={"lat": lat, "lon": lon}, attrs=ATTRS
    )


@pytest.mark.parametrize(
    "variant",
    ["raw", pytest.param("xmip", marks=XFAIL_382), "xmip_coords_transposed"],
)
def test_issue_mre(variant):
    """The MRE of #382, with the raw and the coordinate-only transpose controls."""
    lat = np.arange(-89.375, 90, 1.25)
    lon = np.arange(0.9375, 360, 1.875)
    ds = access_grid_ds(np.broadcast_to(lat[:, None], (lat.size, lon.size)), lat, lon)
    if variant != "raw":
        ds = combined_preprocessing(ds)
    if variant == "xmip_coords_transposed":
        ds = ds.assign_coords(
            lon=ds.lon.transpose("y", "x"), lat=ds.lat.transpose("y", "x")
        )
    target = xr.Dataset(coords={"lat": [-20.0, 0.0, 40.0], "lon": [0.0, 200.0]})
    out = regrid(ds, target, "ts")
    np.testing.assert_allclose(
        out.values.round(1), [[-20.0, -20.0], [0.0, 0.0], [40.0, 40.0]]
    )


def smooth_field(lon, lat):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return 10 * (np.sin(lat) + np.cos(lat) * np.cos(lon))


TARGET = xr.Dataset(
    coords={"lat": [-30.0, 0.0, 30.0], "lon": [0.0, 90.0, 180.0, 270.0, 359.5]}
)


def expected_on_target():
    lat, lon = xr.broadcast(TARGET.lat, TARGET.lon)
    return smooth_field(lon, lat).transpose("lat", "lon").values


@pytest.mark.parametrize("data_order", ["yx", "xy"])
@pytest.mark.parametrize("lat_dir", ["ascending", "descending"])
@pytest.mark.parametrize("lon_start", [0.9375, -179.0625], ids=["0_360", "-180_180"])
@XFAIL_382
def test_periodic_seam_1d_source(lon_start, lat_dir, data_order):
    lat = np.arange(-89.375, 90, 1.25)
    if lat_dir == "descending":
        lat = lat[::-1]
    lon = lon_start + 1.875 * np.arange(192)
    ds = access_grid_ds(smooth_field(lon[None, :], lat[:, None]), lat, lon)
    if data_order == "xy":
        ds = ds.transpose("lon", "lat")
    ds_pp = combined_preprocessing(ds)
    out = regrid(ds_pp, TARGET, "ts").transpose("lat", "lon")
    np.testing.assert_allclose(out.values, expected_on_target(), atol=0.05)


@pytest.mark.parametrize(
    "coord_order", ["yx", pytest.param("xy", marks=XFAIL_XY_SOURCE)]
)
@pytest.mark.parametrize("grid", ["rotated_pole", "tripolar"])
def test_periodic_seam_curvilinear(grid, coord_order):
    """2D -180..180 grid: the lon seam and the x-index seam are inside the array."""
    nx, ny = 72, 36
    ds, _ = make_layout(
        grid=grid, coord_order=coord_order, lon_convention="-180_180", nx=nx, ny=ny
    )
    ds["tos"] = smooth_field(ds.lon, ds.lat)
    # points on the x-index seam (between the last and the first column)
    fj = np.array([8.0, 12.5, 17.0])
    lon_t, lat_t = grid_lonlat(
        grid, np.full(fj.shape, -0.5), fj, nx, ny, "ascending", "-180_180", 0.0
    )
    target = xr.Dataset(coords={"lon": ("loc", lon_t), "lat": ("loc", lat_t)})
    ds_pp = combined_preprocessing(ds)
    regridder = xesmf.Regridder(
        ds_pp, target, "bilinear", periodic=True, locstream_out=True
    )
    out = regridder(ds_pp.tos)
    np.testing.assert_allclose(out.values, smooth_field(lon_t, lat_t), atol=0.05)
