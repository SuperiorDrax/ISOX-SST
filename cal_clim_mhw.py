import numpy as np
import xarray as xr
from pathlib import Path


def calculate_sst_climatology(
        data_dir,
        start_year=1991,
        end_year=2020,
        pctile=90,
        window_half_width=5,
        smooth_percentile=True,
        smooth_percentile_width=31,
        output_file=None,
        convert_to_celsius=True
):
    """
    Calculate daily SST climatology and percentile threshold.

    Input files:
        sst.1991.daily.nc
        sst.1992.daily.nc
        ...
        sst.2020.daily.nc

    Expected SST structure:

        sst(
            valid_time: time,
            latitude: 73,
            longitude: 144
        )

    Returns
    -------
    clim : xarray.Dataset

        Dimensions:
            dayofyear: 366
            latitude: 73
            longitude: 144

        Variables:
            seas
            thresh
    """

    data_dir = Path(data_dir)

    # ==========================================================
    # 1. Locate all files
    # ==========================================================

    files = []

    for year in range(start_year, end_year + 1):

        file_path = data_dir / f"sst.{year}.daily.nc"

        if not file_path.exists():
            raise FileNotFoundError(
                f"File not found: {file_path}"
            )

        files.append(str(file_path))

    print(f"Found {len(files)} files.")

    # ==========================================================
    # 2. Open all yearly files
    # ==========================================================

    ds = xr.open_mfdataset(
        files,
        combine="by_coords"
    )

    sst = ds["sst"]

    print("Original data:")
    print(sst)

    # ==========================================================
    # 3. Convert Kelvin to Celsius
    # ==========================================================

    if convert_to_celsius:

        # K -> degC
        sst = sst - 273.15

        sst.attrs["units"] = "degC"

    # ==========================================================
    # 4. Construct a 366-day calendar
    # ==========================================================

    valid_time = sst["valid_time"]

    # Original day of year
    doy = valid_time.dt.dayofyear

    # Leap year flag
    is_leap_year = valid_time.dt.is_leap_year

    # Convert all dates to a leap-year calendar:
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
    #
    # Therefore, for normal years, all days after
    # Feb 28 need to be shifted by +1.

    clim_day = xr.where(
        (~is_leap_year) & (doy >= 60),
        doy + 1,
        doy
    )

    sst = sst.assign_coords(
        clim_day=("valid_time", clim_day.data)
    )

    # ==========================================================
    # 5. Calculate climatology and percentile threshold
    # ==========================================================

    seas_list = []
    thresh_list = []
    valid_days = []

    print(
        "Calculating daily climatology and "
        f"{pctile}th percentile..."
    )

    for d in range(1, 367):

        # Feb 29 is calculated later
        if d == 60:
            continue

        # ------------------------------------------------------
        # Daily window
        #
        # window_half_width = 5
        #
        # For d = 100:
        #
        # 95, 96, ..., 100, ..., 104, 105
        #
        # total = 11 days
        # ------------------------------------------------------

        target_days = np.arange(
            d - window_half_width,
            d + window_half_width + 1
        )

        # Circular calendar
        #
        # Example:
        #
        # day 1:
        # -5 -> 361
        # -4 -> 362
        # ...
        # 1  -> 1
        # ...
        # 6  -> 6
        #
        target_days = (
            (target_days - 1) % 366
        ) + 1

        # Select all years and all grid points
        data_window = sst.where(
            sst["clim_day"].isin(target_days),
            drop=True
        )

        # ------------------------------------------------------
        # Seasonal climatology
        # ------------------------------------------------------

        seas = data_window.mean(
            dim="valid_time",
            skipna=True
        )

        # ------------------------------------------------------
        # Percentile threshold
        # ------------------------------------------------------

        thresh = data_window.quantile(
            pctile / 100.0,
            dim="valid_time",
            skipna=True
        )

        seas_list.append(seas)
        thresh_list.append(thresh)

        valid_days.append(d)

    # ==========================================================
    # 6. Combine days into dayofyear dimension
    # ==========================================================

    valid_days = np.array(valid_days)

    seas = xr.concat(
        seas_list,
        dim=xr.DataArray(
            valid_days,
            dims="dayofyear",
            name="dayofyear"
        )
    )

    thresh = xr.concat(
        thresh_list,
        dim=xr.DataArray(
            valid_days,
            dims="dayofyear",
            name="dayofyear"
        )
    )

    # ==========================================================
    # 7. Calculate February 29
    # ==========================================================

    seas_feb29 = (
        seas.sel(dayofyear=59)
        +
        seas.sel(dayofyear=61)
    ) / 2.0

    thresh_feb29 = (
        thresh.sel(dayofyear=59)
        +
        thresh.sel(dayofyear=61)
    ) / 2.0

    seas_feb29 = seas_feb29.expand_dims(
        dayofyear=[60]
    )

    thresh_feb29 = thresh_feb29.expand_dims(
        dayofyear=[60]
    )

    # ==========================================================
    # 8. Insert February 29
    # ==========================================================

    seas = xr.concat(
        [
            seas.sel(dayofyear=slice(1, 59)),
            seas_feb29,
            seas.sel(dayofyear=slice(61, 366))
        ],
        dim="dayofyear"
    )

    thresh = xr.concat(
        [
            thresh.sel(dayofyear=slice(1, 59)),
            thresh_feb29,
            thresh.sel(dayofyear=slice(61, 366))
        ],
        dim="dayofyear"
    )

    # ==========================================================
    # 9. Smooth along dayofyear
    # ==========================================================

    if smooth_percentile:

        seas = smooth_circular_dayofyear(
            seas,
            window=smooth_percentile_width
        )

        thresh = smooth_circular_dayofyear(
            thresh,
            window=smooth_percentile_width
        )

    # ==========================================================
    # 10. Create output Dataset
    # ==========================================================

    clim = xr.Dataset(
        {
            "seas": seas,
            "thresh": thresh
        }
    )

    clim["seas"].attrs = {
        "long_name":
            "Daily SST climatology",

        "climatology_period":
            f"{start_year}-{end_year}",

        "units":
            "degC" if convert_to_celsius else "K"
    }

    clim["thresh"].attrs = {
        "long_name":
            f"{pctile}th percentile SST threshold",

        "climatology_period":
            f"{start_year}-{end_year}",

        "percentile":
            pctile,

        "window_half_width":
            window_half_width,

        "units":
            "degC" if convert_to_celsius else "K"
    }

    # ==========================================================
    # 11. Save
    # ==========================================================

    if output_file is not None:

        clim.to_netcdf(output_file)

        print(
            f"Climatology saved to:\n"
            f"{output_file}"
        )

    ds.close()

    return clim

def smooth_circular_dayofyear(
        da,
        window=31
):
    """
    Circular running mean along dayofyear.

    Input:
        da(dayofyear, latitude, longitude)

    Example:
        window = 31

    The smoothing window crosses the year boundary:

        Dec 20 ... Dec 31
        Jan 1  ... Jan 15
    """

    if window % 2 == 0:

        raise ValueError(
            "window must be an odd number."
        )

    half = window // 2

    # Days before January 1
    left = da.isel(
        dayofyear=slice(-half, None)
    )

    # Days after December 31
    right = da.isel(
        dayofyear=slice(0, half)
    )

    # Circularly padded array
    da_pad = xr.concat(
        [
            left,
            da,
            right
        ],
        dim="dayofyear"
    )

    # Running mean
    da_smooth = (
        da_pad
        .rolling(
            dayofyear=window,
            center=True
        )
        .mean()
    )

    # Remove padding
    da_smooth = da_smooth.isel(
        dayofyear=slice(
            half,
            half + da.sizes["dayofyear"]
        )
    )

    # Restore original day coordinate
    da_smooth = da_smooth.assign_coords(
        dayofyear=da.dayofyear
    )

    return da_smooth

if __name__ == "__main__":
    clim = calculate_sst_climatology(
        data_dir="./",
        start_year=1991,
        end_year=2020,
        pctile=90,
        window_half_width=5,
        smooth_percentile=True,
        smooth_percentile_width=31,
        output_file="sst_climatology_1991_2020.nc",
        convert_to_celsius=True
    )
