"""
I/O Utilities for 2D Scalar Fields

Support for NumPy, NetCDF, HDF5, and other formats.
"""

import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Tuple


def load_field(path: str, variable: Optional[str] = None) -> np.ndarray:
    """
    Load a 2D scalar field from file.
    
    Args:
        path: Path to file
        variable: Variable name (for NetCDF/HDF5)
        
    Returns:
        2D numpy array
    """
    path = Path(path)
    suffix = path.suffix.lower()
    
    if suffix == '.npy':
        return np.load(path)
    
    elif suffix == '.npz':
        data = np.load(path)
        if variable:
            return data[variable]
        else:
            # Return first array
            return data[list(data.keys())[0]]
    
    elif suffix in ['.nc', '.nc4']:
        try:
            import xarray as xr
            ds = xr.open_dataset(path)
            if variable:
                return ds[variable].values
            else:
                # Return first data variable
                var_name = list(ds.data_vars)[0]
                data = ds[var_name].values
                # Handle 3D+ by taking first slice
                while data.ndim > 2:
                    data = data[0]
                return data
        except ImportError:
            raise ImportError("xarray required for NetCDF: pip install xarray netCDF4")
    
    elif suffix in ['.h5', '.hdf5', '.hdf']:
        try:
            import h5py
            with h5py.File(path, 'r') as f:
                if variable:
                    return f[variable][:]
                else:
                    # Find first dataset
                    def find_dataset(group):
                        for key in group.keys():
                            item = group[key]
                            if isinstance(item, h5py.Dataset):
                                return item[:]
                            elif isinstance(item, h5py.Group):
                                result = find_dataset(item)
                                if result is not None:
                                    return result
                        return None
                    return find_dataset(f)
        except ImportError:
            raise ImportError("h5py required for HDF5: pip install h5py")
    
    elif suffix in ['.tif', '.tiff']:
        try:
            from PIL import Image
            return np.array(Image.open(path))
        except ImportError:
            raise ImportError("Pillow required for TIFF: pip install Pillow")
    
    else:
        raise ValueError(f"Unsupported format: {suffix}")


# Alias for compatibility
load_dem = load_field


def get_field_info(data: np.ndarray) -> Dict[str, Any]:
    """Get information about a field array."""
    return {
        'shape': data.shape,
        'dtype': str(data.dtype),
        'min': float(np.nanmin(data)),
        'max': float(np.nanmax(data)),
        'mean': float(np.nanmean(data)),
        'std': float(np.nanstd(data)),
        'has_nan': bool(np.any(np.isnan(data))),
        'range': float(np.nanmax(data) - np.nanmin(data))
    }


# Alias for compatibility
get_dem_info = get_field_info


def save_field(path: str, data: np.ndarray, variable: str = 'data') -> None:
    """Save a 2D field to file."""
    path = Path(path)
    suffix = path.suffix.lower()
    
    if suffix == '.npy':
        np.save(path, data)
    
    elif suffix == '.npz':
        np.savez(path, **{variable: data})
    
    elif suffix in ['.nc', '.nc4']:
        try:
            import xarray as xr
            da = xr.DataArray(data, name=variable)
            da.to_netcdf(path)
        except ImportError:
            raise ImportError("xarray required: pip install xarray netCDF4")
    
    elif suffix in ['.h5', '.hdf5']:
        try:
            import h5py
            with h5py.File(path, 'w') as f:
                f.create_dataset(variable, data=data)
        except ImportError:
            raise ImportError("h5py required: pip install h5py")
    
    else:
        raise ValueError(f"Unsupported format: {suffix}")

