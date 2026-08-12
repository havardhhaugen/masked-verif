import xarray as xr
import numpy as np
import argparse

def find_valid_locations(
        ds_template: xr.Dataset,
        ds_mask: xr.Dataset,
        mask_variable: str,
        mask_value: int = 1,
        cutoff: float = 5, # in kilometers
) -> list:
    lon_template = ds_template['lon'].values.flatten()
    lat_template = ds_template['lat'].values.flatten()
    locations = ds_template['location'].values.flatten()

    lon_mask = ds_mask['longitude'].values.flatten()
    lat_mask = ds_mask['latitude'].values.flatten()
    mask = ds_mask[mask_variable].values.flatten()

    # For each point in the template dataset, find the closest point in the mask dataset
    valid_locations = []
    for loc, (lon_t, lat_t) in zip(locations, zip(lon_template, lat_template)):
        d = haversine_distance(lon_t, lat_t, lon_mask, lat_mask).flatten()
        min_idx = np.unravel_index(np.argmin(d), d.shape)
        if d[min_idx] <= cutoff:
            if mask[min_idx] == mask_value:
                valid_locations.append(loc)

    return valid_locations

def haversine_distance(lon1, lat1, lon2, lat2):
    """
    Compute haversine distances between two sets of points.
    lon1, lat1: arrays of shape (n1,) or scalars -> treated as (1,)
    lon2, lat2: arrays of shape (n2,) or scalars -> treated as (1,)
    Returns: distance array of shape (n1, n2)
    """
    # Convert latitude and longitude from degrees to radians
    # atleast_1d ensures scalars become shape-(1,) arrays
    lon1 = np.deg2rad(np.atleast_1d(np.asarray(lon1, dtype=float)))
    lat1 = np.deg2rad(np.atleast_1d(np.asarray(lat1, dtype=float)))
    lon2 = np.deg2rad(np.atleast_1d(np.asarray(lon2, dtype=float)))
    lat2 = np.deg2rad(np.atleast_1d(np.asarray(lat2, dtype=float)))

    # Broadcast to (n1, n2)
    lon1, lon2 = lon1[:, np.newaxis], lon2[np.newaxis, :]
    lat1, lat2 = lat1[:, np.newaxis], lat2[np.newaxis, :]

    # Haversine formula
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    radius_earth_km = 6371  # Radius of the Earth in kilometers
    return radius_earth_km * c

def __main__():
    parser = argparse.ArgumentParser()
    parser.add_argument('--template-file', required=True, type=str, help='Path to the template dataset (NetCDF file)')
    parser.add_argument('--mask-file', required=True, type=str, help='Path to the mask dataset (NetCDF file)')
    parser.add_argument('--mask-variable', required=True, type=str, help='Variable name in the mask dataset to check for value 1')
    parser.add_argument('--mask-value', required=False, type=int, default=1, help='Value in the mask variable to consider as valid (default: 1)')
    parser.add_argument('--cutoff', required=False, type=float, default=5.0, help='Cutoff distance in kilometers (default: 5 km)')
    args = parser.parse_args()

    ds_template = xr.open_dataset(args.template_file)
    ds_mask = xr.open_dataset(args.mask_file)
    mask_variable = args.mask_variable
    mask_value = args.mask_value
    cutoff = args.cutoff

    locations = find_valid_locations(ds_template, ds_mask, mask_variable, mask_value, cutoff)
    print(*locations)

if __name__ == "__main__":
    __main__()
