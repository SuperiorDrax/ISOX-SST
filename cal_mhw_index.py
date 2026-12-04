import xarray as xr
import numpy as np


def calculate_mhw_severity_index(
        sst_files,
        climatology_file,
        output_file=None
):
    """
    Calculate daily MHW severity index:

        S_i,t =
        (SST_i,t - SST_clim_i,d)
        /
        (SST_90_i,d - SST_clim_i,d)

    Parameters
    ----------
    sst_files : list
        SST files for target years.

    climatology_file : str
        1991-2020 climatology file.

    output_file : str, optional
        Output NetCDF file.

    Returns
    -------
    severity : xr.DataArray
    """

    # ==========================================================
    # 1. Read SST
    # ==========================================================

    ds_sst = xr.open_mfdataset(
        sst_files,
        combine="by_coords"
    )

    sst = ds_sst["sst"]

    # Kelvin -> Celsius
    # if sst.attrs.get("units") == "K":

    sst = sst - 273.15

    # ==========================================================
    # 2. Read climatology
    # ==========================================================

    clim = xr.open_dataset(
        climatology_file
    )

    sst_clim = clim["seas"]

    sst_90 = clim["thresh"]

    # ==========================================================
    # 3. Calculate climatological day
    # ==========================================================

    try:
        valid_time = sst["valid_time"]
    except:
        valid_time = sst["time"]

    doy = valid_time.dt.dayofyear

    is_leap_year = valid_time.dt.is_leap_year

    # Map all dates to 366-day calendar
    #
    # Normal year:
    #
    # Feb 28 -> 59
    # Mar 1  -> 61
    #
    # Leap year:
    #
    # Feb 28 -> 59
    # Feb 29 -> 60
    # Mar 1  -> 61

    clim_day = xr.where(
        (~is_leap_year) & (doy >= 60),
        doy + 1,
        doy
    )

    # ==========================================================
    # 4. Match climatology to each date
    # ==========================================================

    sst_clim_t = sst_clim.sel(
        dayofyear=clim_day
    )

    sst_90_t = sst_90.sel(
        dayofyear=clim_day
    )

    # ==========================================================
    # 5. Calculate severity index
    # ==========================================================

    denominator = sst_90_t - sst_clim_t

    severity = (
        sst - sst_clim_t
    ) / denominator

    severity.name = "mhw_severity"

    severity.attrs = {
        "long_name":
            "Marine heatwave severity index",

        "description":
            "(SST - climatology) / "
            "(90th percentile - climatology)",

        "climatology_period":
            "1991-2020",

        "percentile":
            90
    }

    # ==========================================================
    # 6. Save
    # ==========================================================

    if output_file is not None:

        severity.to_netcdf(
            output_file
        )

        print(
            f"Saved severity index to:\n"
            f"{output_file}"
        )

    return severity

if __name__ == '__main__':
    severity = calculate_mhw_severity_index(
        sst_files=[
            # "sst.2024.daily.nc",
            # "isox.forecast.20250707.nc",
            "sst.2024.daily.swin.20.nc",
        ],

        climatology_file=
            "sst_climatology_1991_2020.nc",

        output_file=
            "swin.2024.20.index.nc"
    )