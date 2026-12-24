import numpy as np
import pandas as pd
import re
import copy
import warnings
from io import StringIO
from os import PathLike
from typing import List, Dict, Union

def combine_geometry(*dataframes: pd.DataFrame, names: Union[List[str], Dict[int, str]] = None) -> pd.DataFrame:
    r"""
    Combine an arbitrary number of pandas DataFrames with geometries into one while retaining
    the ability to distinguish and recover the original DataFrames.

    This function adds a 'source' column to each DataFrame to identify its
    origin, concatenates them, and sets a multi-level index using the 'source'
    column and the original index. 
    
    It also stores and recovers attributes of the original dataframes.

    :func:`read_geometry` gives a geometry in latitude and longitude local coordinates
    relative to a reference point of its own. Here, all such geometries get the reference
    point of the first one.

    Parameters
    ----------
    *dataframes : :obj:`pandas.DataFrame`
        An arbitrary number of DataFrames to be combined.
    names : :obj:`typing.Union[List[str], Dict[int, str]]`, optional
        Names to use as identifiers for the DataFrames, all different. Can be a list of
        strings or a dictionary mapping DataFrame positions to names. If not provided,
        default names 'df0', 'df1', etc. will be used.

    Returns
    -------
    combined: :obj:`pandas.DataFrame`
        A combined DataFrame with a multi-level index and additional methods:
        
        - ``get_names()``: Returns a list of internal DataFrame names;
        - ``recover(name)``: Recovers a specific DataFrame by name.

        pandas does not pass these methods on to a copy, a part or a sorted version of the
        combined DataFrame: use :func:`get_geometry_names` and :func:`recover_geometry` for it.

    Raises
    ------
    ValueError
        If no DataFrames are provided, if the number of names doesn't match
        the number of DataFrames, if two names are equal, or if only some of the geometries
        were read from latitude and longitude, so that their relative position is not known.

    Examples
    --------
    >>> import pandas as pd
    >>> df1 = pd.DataFrame({'A': [1, 2], 'B': [3, 4]})
    >>> df2 = pd.DataFrame({'A': [5, 6], 'B': [7, 8]})
    >>> df3 = pd.DataFrame({'A': [9, 10], 'B': [11, 12]})
    >>> combined = combine_df(df1, df2, df3, names=['First', 'Second', 'Third'])
    >>> print(combined.get_names())
    ['First', 'Second', 'Third']
    >>> recovered_df2 = combined.recover('Second')
    >>> print(recovered_df2)
       A  B
    0  5  7
    1  6  8
    """
    if not dataframes:
        raise ValueError("At least one DataFrame must be provided.")

    if names is None:
        names = [f'df{i}' for i in range(len(dataframes))]
    elif isinstance(names, dict):
        names = [names.get(i, f'df{i}') for i in range(len(dataframes))]
    elif len(names) != len(dataframes):
        raise ValueError("The number of names must match the number of DataFrames.")
    if len(set(names)) != len(names):
        raise ValueError(f"The names of the geometries must be different, got {list(names)}.")

    dataframes = _with_common_reference(dataframes, names)

    # Store attributes of each DataFrame
    attributes = {}
    labeled_dfs = []
    # noise_units = set()
    # noise_types = set()
    for df, name in zip(dataframes, names):
        df_copy = df.copy()
        df_copy['source'] = name
        labeled_dfs.append(df_copy)
        # Save all attributes, including private ones, using a deep copy
        attributes[name] = copy.deepcopy(df.attrs)
        # Add noise unit to the list
        # noise_units.add(df.attrs.get('noise_unit', 'Unknown'))
        # noise_types.add(df.attrs.get('noise_type', 'Unknown'))

    # Combine the DataFrames
    combined_df = pd.concat(labeled_dfs)
    combined_df = combined_df.set_index(['source', combined_df.index])

    # Store the attributes in the combined DataFrame
    combined_df.attrs['original_attributes'] = attributes

    # Add methods to return the names of internal DataFrames and to recover one of them
    combined_df.get_names = lambda: get_geometry_names(combined_df)
    combined_df.recover = lambda name: recover_geometry(combined_df, name)

    # Add a special attribute to identify this as a combined DataFrame
    combined_df.attrs['_is_combined'] = True
    
    # Add noise unit if it is consistent across the all input dfs
    # if len(noise_units) == 1:
    #     combined_df.attrs['noise_unit'] = noise_units.pop()
    #     combined_df.attrs['noise_type'] = noise_types.pop()

    # Add a method to check if this is a combined DataFrame
    combined_df.is_combined = lambda: True

    return combined_df

def _with_common_reference(dataframes, names) -> List[pd.DataFrame]:
    r"""The geometries with the reference point of the first one, if they were read from latitude and longitude."""
    references = [(df.attrs.get('reference_latitude'), df.attrs.get('reference_longitude')) for df in dataframes]
    local = [name for name, reference in zip(names, references) if None in reference]
    if len(local) == len(names):
        return list(dataframes)
    if local:
        raise ValueError(
            f"The geometries {local} have local coordinates, but the others were read from latitude and longitude, "
            "so their relative position is not known. Set attrs['reference_latitude'] and "
            "attrs['reference_longitude'] of a geometry with local coordinates to the latitude and longitude of its "
            "origin.")

    moved = []
    for df, (lat, lon) in zip(dataframes, references):
        if (lat, lon) != references[0]:
            df = df.copy()
            # One degree in metres at the reference point of this geometry, and its coordinates in degrees
            (degree_x,), (degree_y,), _, _ = global2local([lat + 1.0], [lon + 1.0], lat, lon)
            df['X'], df['Y'], *_ = global2local(lat + df['Y'] / degree_y, lon + df['X'] / degree_x, *references[0])
            df.attrs['reference_latitude'], df.attrs['reference_longitude'] = references[0]
        moved.append(df)
    return moved

def get_geometry_names(combined_geometry_df: pd.DataFrame) -> List[str]:
    r"""
    Names of the geometries in a combined geometry, in the order of their rows.

    Parameters
    ----------
    combined_geometry_df : :obj:`pandas.DataFrame`
        Combined geometry DataFrame created by :func:`combine_geometry`, or a copy, a part
        or a sorted version of it.

    Returns
    -------
    names : :obj:`list` of :obj:`str`
        Names of the geometries.
    """
    return combined_geometry_df.index.get_level_values('source').unique().tolist()

def recover_geometry(combined_geometry_df: pd.DataFrame, geometry_name: str) -> pd.DataFrame:
    r"""
    Recover one geometry of a combined geometry, with its original attributes.

    Parameters
    ----------
    combined_geometry_df : :obj:`pandas.DataFrame`
        Combined geometry DataFrame created by :func:`combine_geometry`, or a copy, a part
        or a sorted version of it.
    geometry_name : :obj:`str`
        Name of the geometry.

    Returns
    -------
    geometry_df : :obj:`pandas.DataFrame`
        The rows of the geometry, without the column ``Name`` if none of them has a name.

    Raises
    ------
    ValueError
        If no geometry with this name exists in the combined geometry.
    """
    rows = combined_geometry_df.index.get_level_values('source') == geometry_name
    if not rows.any():
        raise ValueError(f"No DataFrame named '{geometry_name}' exists in the combined DataFrame.")

    recovered = combined_geometry_df[rows].reset_index(drop=True)

    # Check if 'Name' column exists and all its values are NaN
    if 'Name' in recovered.columns and recovered['Name'].isna().all():
        recovered = recovered.drop(columns=['Name'])

    # Restore original attributes exactly as they were
    recovered.attrs = copy.deepcopy(combined_geometry_df.attrs['original_attributes'][geometry_name])

    return recovered

def is_combined_geometry(df: pd.DataFrame) -> bool:
    r"""
    Check if the given DataFrame is a combined geometry DataFrame created by combine_geometry.

    Parameters
    ----------
    df : :obj:`pandas.DataFrame`
        The DataFrame to check.

    Returns
    -------
    bool
        True if the DataFrame is a combined one, False otherwise.
    """
    # Check for the special attribute
    if '_is_combined' in df.attrs and df.attrs['_is_combined']:
        return True
    
    # Check for the is_combined method
    if hasattr(df, 'is_combined') and callable(df.is_combined) and df.is_combined():
        return True

    return False

def get_station_indices_from_combined_geometry(combined_geometry_df: pd.DataFrame,
                                               geometry_name: str) -> np.ndarray:
    r"""
    Return the positions of the receivers of one geometry in a combined geometry.

    Parameters
    ----------
    combined_geometry_df : :obj:`pandas.DataFrame`
        Combined geometry DataFrame created by :func:`combine_geometry`.
    geometry_name : :obj:`str`
        Name of the geometry in the combined geometry.

    Returns
    -------
    indices : :obj:`numpy.ndarray`
        Positions (0, 1, ...) of the rows of the geometry in ``combined_geometry_df``,
        which are also the positions of its receivers in the magnitudes of the individual
        receivers that :func:`~pynetdesign.modelling.core.get_mag_sensitivity` computes
        for the combined geometry.

    Raises
    ------
    ValueError
        If ``combined_geometry_df`` is not a combined geometry, or if it has no geometry
        named ``geometry_name``.
    """
    if not is_combined_geometry(combined_geometry_df):
        raise ValueError("The geometry DataFrame is not a combined geometry.")
    mask = combined_geometry_df.index.get_level_values('source') == geometry_name
    if not mask.any():
        raise ValueError(f"No geometry named '{geometry_name}' exists in the combined geometry.")
    return np.flatnonzero(mask)

def set_parameters_geometry(geometry_df: pd.DataFrame,
                            min_stations_p: int = None,
                            min_stations_s: int = None) -> pd.DataFrame:
    r"""
    Set the own numbers of receivers of a geometry on which an event must be detected.

    The numbers go into the attributes ``min_stations_p`` and ``min_stations_s`` of the
    geometry, which :func:`combine_geometry` keeps. A geometry used alone detects an event
    with its own numbers instead of those of
    :class:`~pynetdesign.modelling.classes.DetectionParameters`, and so does each geometry
    of a combined geometry with the geometry detection mode ``'any'`` or ``'all'``. With
    ``'single'``, the receivers of all geometries form one network with the numbers of
    :class:`~pynetdesign.modelling.classes.DetectionParameters`. See Section
    :ref:`network_detectability` of the methodology.

    Parameters
    ----------
    geometry_df : :obj:`pandas.DataFrame`
        Geometry DataFrame, not combined. Its attributes change in place.
    min_stations_p : :obj:`int`, optional, default: None
        Number of receivers of the geometry on which an event must be detected with P
        waves, from 1 to the number of receivers of the geometry. If ``None``, the
        number does not change.
    min_stations_s : :obj:`int`, optional, default: None
        Number of receivers of the geometry on which an event must be detected with S
        waves, see ``min_stations_p``.

    Returns
    -------
    geometry_df : :obj:`pandas.DataFrame`
        The same geometry DataFrame.

    Raises
    ------
    ValueError
        If ``geometry_df`` is a combined geometry, or if a number is not an integer from 1
        to the number of receivers of the geometry.

    Examples
    --------
    >>> stations_df = set_parameters_geometry(stations_df, min_stations_p=3, min_stations_s=3)
    >>> das_df = set_parameters_geometry(das_df, min_stations_p=10, min_stations_s=10)
    >>> combined_df = combine_geometry(stations_df, das_df, names=['Stations', 'DAS'])
    """
    if is_combined_geometry(geometry_df):
        raise ValueError("set_parameters_geometry takes a single geometry. Set the numbers of each "
                         "geometry before combine_geometry.")
    for value, wave in ((min_stations_p, 'P'), (min_stations_s, 'S')):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 1 <= value <= len(geometry_df):
            raise ValueError(f"The number of receivers on which an event must be detected with {wave} waves must "
                             f"be an integer from 1 to the number of receivers of the geometry "
                             f"({len(geometry_df)}), not {value!r}.")
    if min_stations_p is not None:
        geometry_df.attrs['min_stations_p'] = int(min_stations_p)
    if min_stations_s is not None:
        geometry_df.attrs['min_stations_s'] = int(min_stations_s)
    return geometry_df

def global2local(latY: np.ndarray,
                 lonX: np.ndarray, 
                 refLat: float=None, 
                 refLon: float=None):
    """
    Converts global latitude and longitude coordinates to Cartesian coordinates 
    under a simple spherical Earth approximation.

    Parameters
    ----------
    latY : :obj:`numpy.ndarray`
        An array of latitude coordinates in degrees.
    lonX : :obj:`numpy.ndarray`
        An array of longitude coordinates in degrees.
    refLat : :obj:`float`, optional
        The reference latitude for the local coordinate system. If not provided, 
        the average of the input latitude coordinates will be used.
    refLon : :obj:`float`, optional
        The reference longitude for the local coordinate system. If not provided, 
        the average of the input longitude coordinates will be used.

    Returns
    -------
    x_local_coords : :obj:`list`
        A list of local x coordinates in meters.
    y_local_coords : :obj:`list`
        A list of local y coordinates in meters.
    refLat : :obj:`float`   
        The reference latitude used for the local coordinate system.
    refLon : :obj:`float`
        The reference longitude used for the local coordinate system.

    Examples
    --------    
    >>> latY = np.array([37.7749, 34.0522, 40.7128])
    >>> lonX = np.array([-122.4194, -118.2437, -74.0060])
    >>> x_local_coords, y_local_coords, refLat, refLon = global2local(latY, lonX)
    """

    x_local_coords = []
    y_local_coords = []
    EarthD = 12756320  # Earth diameter in meters
    
    if refLat is None or refLon is None:
        refLon = sum(lonX) / len(lonX)
        refLat = sum(latY) / len(latY)
    
    for x in lonX:
        x_local_coord = (x - refLon) * EarthD * np.pi * np.cos(refLat / 180 * np.pi) / 360
        x_local_coords.append(x_local_coord)
    
    for y in latY:
        y_local_coord = (y - refLat) * EarthD * np.pi / 360
        y_local_coords.append(y_local_coord)
    
    return x_local_coords, y_local_coords, refLat, refLon

def read_geometry(file_path: str) -> pd.DataFrame:
    r"""
    Read geometry data from a whitespace-delimited CSV (ASCII) file and return a DataFrame.

    This function reads a CSV (ASCII) file containing geometry information, ensuring
    that coordinate columns (Latitude/Northing, Longitude/Easting, Elevation) and
    NoiseLevel column are present. The 'Name', 'Surface' and 'Components' columns
    are optional.
    The resulting DataFrame has columns renamed and units converted as necessary.
    If header has 'GaugeLength=', the appropriate gauge length is read and stored in the attributes.
    Every row must have one value for each column of the header, ``NaN`` for a missing one, so a
    name must not be empty or contain spaces.

    Parameters
    ----------
    file_path : :obj:`str`
        The path to the input CSV (ASCII) file containing the geometry data.    

    Returns
    -------
    pd.DataFrame
        A DataFrame containing the renamed columns:

        - 'Name' for Name (if present in the input file)
        - 'Y' for Latitude or Northing (converted to meters)
        - 'X' for Longitude or Easting (converted to meters)
        - 'Z' for Depth (negative of Elevation, converted to meters)
        - 'NoiseLevel' for Noise Level
        - 'Surface' for the free surface indicator (if present in the input file)
        - 'Components' for the recorded station components (if present in the input file)

        The DataFrame also includes metadata:
        
        - ``df.attrs['file_path']``: Path of the file that was read
        - ``df.attrs['original_coord_units']``: Original units of coordinate columns
        - ``df.attrs['reference_latitude']``, ``df.attrs['reference_longitude']``: Origin of the
          local coordinates, if the file has latitudes and longitudes
        - ``df.attrs['noise_type']``: Type of noise measurement
        - ``df.attrs['noise_unit']``: Original unit of noise measurement
        - ``df.attrs['gauge_length']``: Gauge length (if specified in the header)
        - ``df.attrs['_is_combined']``: Combined status (False)

    Raises
    ------
    ValueError :
        If required columns are missing, unknown columns are present, inconsistent units 
        are found for coordinate columns, or if an unrecognized unit is encountered for 
        the coordinate columns, the NoiseLevel column or GaugeLength; if a row has more or
        fewer values than the header has columns; or if a noise level or the gauge length is
        not positive.

    Notes
    -----
    - The function handles whitespace and tabs as delimiters. The encoding of the file is UTF-8.
    - It recognizes and converts units for coordinate columns (m, km, cm, mm, ft, in).
    - For the NoiseLevel column, it recognizes units: m (displacement), m/s (velocity),
      m/s^2 (acceleration), 1/s (strain rate), and strain, 1, units, none or ε (strain).
    - A receiver without a noise level (``NaN``), such as a dead channel of a DAS cable,
      records nothing. The function warns about such receivers.
    - The 'Z' column is converted to represent depth (negative of elevation).
    - The rows of a DAS cable must follow the cable, because the direction of the fiber at a
      channel comes from the channels next to it.
    - The 'Name' column, if present, is interpreted as strings.
    - The 'Surface' column, if present, is a weight in [0, 1] marking receivers at the
      free surface, where a fractional value blends between no amplification and full
      free surface amplification.
    - The 'Components' column, if present, must be '3C' or 'Z' and is only allowed for
      station geometries, not for DAS geometries.
    - Only known columns ('Name', 'Latitude', 'Northing', 'Longitude', 'Easting',
      'Elevation', 'NoiseLevel', 'Surface', 'Components') or combinations like
      'Latitude/Northing' or
      'Latitude(WGS84)/Northing(m)' are read from the file. These combined columns are read
      as meters, and the function warns if their values look like degrees.
    - 'Latitude(WGS84)' and 'Longitude(WGS84)' are converted to local coordinates in meters
      relative to their mean position, with :func:`global2local`.
    - The function will raise an error if any unknown columns are present in the input file.


    Examples
    --------
    >>> df = read_geometry("data/geometry.csv")
    >>> print(df.head())
    >>> print(df.attrs)  # To view metadata
    """
    # Read the first line of the file to get the header, and the lines with the values
    with open(file_path, 'r', encoding='utf-8-sig') as f:
        header_line = f.readline().strip()
        lines = f.readlines()

    # Check for GaugeLength in the header
    gauge_length = None
    gauge_length_pattern = r'GaugeLength=(\d+(?:\.\d+)?)?(?:\((\w+)\))?'
    gauge_length_match = re.search(gauge_length_pattern, header_line)
    
    if gauge_length_match:
        gauge_value_str = gauge_length_match.group(1)
        gauge_unit = gauge_length_match.group(2)

        if gauge_value_str is None:
            raise ValueError("GaugeLength= found in header but no value provided")
        
        gauge_value = float(gauge_value_str)
        
        # If no unit is specified, assume meters
        if gauge_unit is None:
            gauge_length = gauge_value
        else:
            # Convert to meters
            if gauge_unit == 'cm':
                gauge_length = gauge_value / 100
            elif gauge_unit == 'mm':
                gauge_length = gauge_value / 1000
            elif gauge_unit == 'km':
                gauge_length = gauge_value * 1000
            elif gauge_unit == 'ft':
                gauge_length = gauge_value * 0.3048
            elif gauge_unit == 'in':
                gauge_length = gauge_value * 0.0254
            elif gauge_unit == 'm':
                gauge_length = gauge_value
            else:
                raise ValueError(f"Unrecognized unit for GaugeLength: {gauge_unit}")
        
        if gauge_length <= 0:
            raise ValueError("GaugeLength must be positive")

        # Remove GaugeLength part from the header
        gauge_column = len(header_line[:gauge_length_match.start()].split())
        header_line = re.sub(gauge_length_pattern, '', header_line).strip()
    
    # Split the header into columns
    header = header_line.split()

    def extract_unit(col_name):
        match = re.search(r'\(([^()]*)\)$', col_name)
        if match:
            unit = match.group(1)
            base_name = col_name[:match.start()].rstrip('/')
            base_name = re.sub(r'\([^()]*\)', '', base_name).strip()
            return base_name, unit
        return col_name, None

    # Extract base names and units for each column
    column_info = {col: extract_unit(col) for col in header}

    # Check for required columns, known and unknown columns
    required_columns = {'Y': False, 'X': False, 'Z': False, 'NoiseLevel': False}
    # Define known columns
    known_columns = ['Name', 'Latitude', 'Northing', 'Longitude', 'Easting', 'Elevation', 'NoiseLevel', 'Surface', 'Components']
    # Define unknown columns
    unknown_columns = []
    # Default lat/lon flags
    has_lat = False
    has_lon = False    

    # Create a list to store the columns to be read
    columns_to_read = []
    
    for col, (base_name, _) in column_info.items():
        if any(known_col in base_name for known_col in known_columns):
            columns_to_read.append(col)
            if 'Latitude' in base_name or 'Northing' in base_name:
                required_columns['Y'] = True
                if 'Northing' not in base_name:
                    has_lat = True            
            elif 'Longitude' in base_name or 'Easting' in base_name:
                required_columns['X'] = True
                if 'Easting' not in base_name:                    
                    has_lon = True            
            elif 'Elevation' in base_name:
                required_columns['Z'] = True
            elif 'NoiseLevel' in base_name:
                required_columns['NoiseLevel'] = True
        else:
            unknown_columns.append(col)

    # Raise an error if any required columns are missing
    missing_columns = [col for col, present in required_columns.items() if not present]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")
    # Raise errors if input is ambiguous    
    if has_lon and not has_lat:
        raise ValueError("Ambiguous input: Latitude column must be present if Longitude columns is present.")
    if has_lat and not has_lon:
        raise ValueError("Ambiguous input: Longitude column must be present if Latitude columns is present.")
    # Decide for coordinate system
    if has_lon and has_lat:
        is_global = True
    else:
        is_global = False

    # Raise an error if there are unknown columns
    if unknown_columns:
        raise ValueError(f"Unknown columns found: {', '.join(unknown_columns)}")

    # The rows with one value for each column of the header. A row can repeat the gauge length
    # below GaugeLength. Without the check, read_csv moves the columns of a row with another
    # number of values without a message
    rows = [header]
    for number, line in enumerate(lines, start=2):
        values = re.findall(r'(?:"[^"]*"|\S)+', line)
        if (gauge_length is not None and len(values) == len(header) + 1
                and pd.to_numeric(values[gauge_column], errors='coerce') == gauge_value):
            del values[gauge_column]
        if values and len(values) != len(header):
            raise ValueError(f"Line {number} of the geometry file has {len(values)} values, but the header has "
                             f"{len(header)} columns. A name must not be empty or contain spaces; write NaN for a "
                             "missing value.")
        rows.append(values)

    # Define data types for each column (float for all except 'Name' which is str)
    dtype_mapping = {col: str if ('Name' in col or 'Components' in col) else float for col in columns_to_read}

    # Read the CSV data, using only the known columns
    df = pd.read_csv(StringIO('\n'.join('\t'.join(values) for values in rows)), delimiter='\t',
                     dtype=dtype_mapping, usecols=columns_to_read)

    # Create a mapping to rename columns
    column_mapping = {}
    for col, (base_name, _) in column_info.items():
        if 'Latitude' in base_name or 'Northing' in base_name:
            column_mapping[col] = 'Y'
        elif 'Longitude' in base_name or 'Easting' in base_name:
            column_mapping[col] = 'X'
        elif 'Elevation' in base_name:
            column_mapping[col] = 'Z'
        elif 'NoiseLevel' in base_name:
            column_mapping[col] = 'NoiseLevel'
        elif 'Name' in base_name:
            column_mapping[col] = 'Name'
        elif 'Surface' in base_name:
            column_mapping[col] = 'Surface'
        elif 'Components' in base_name:
            column_mapping[col] = 'Components'

    # Rename the columns
    df = df.rename(columns=column_mapping)

    # Degrees below the combined headers of the example files would give a network of a few meters
    if any('Latitude' in base_name and 'Northing' in base_name for base_name, _ in column_info.values()):
        if (df['Y'].abs().le(90).all() and df['X'].abs().le(180).all()
                and (df[['Y', 'X']] % 1 != 0).any(axis=None)):
            warnings.warn("The coordinates look like degrees, but the columns Latitude/Northing and "
                          "Longitude/Easting are read as meters. For degrees, use the columns Latitude(WGS84) "
                          "and Longitude(WGS84); for meters, Northing(m) and Easting(m).")

    # Process coordinate columns    
    coord_units = set()
    for col in ['Y', 'X', 'Z']:
        original_col = [k for k, v in column_mapping.items() if v == col][0]
        if col not in ['Y', 'X'] or not is_global:
            _, unit = column_info[original_col]
            if unit:
                coord_units.add(unit)
                # Convert to meters if necessary
                if unit == 'km':
                    df[col] *= 1000
                elif unit == 'cm':
                    df[col] *= 0.01
                elif unit == 'mm':
                    df[col] *= 0.001
                elif unit == 'ft':
                    df[col] *= 0.3048
                elif unit == 'in':
                    df[col] *= 0.0254
                elif unit != 'm':
                    raise ValueError(f"Unrecognized unit for coordinate columns: {unit}. Use m, km, cm, mm, "
                                     "ft or in.")

    # Transform coordinates
    if is_global:
        df['X'], df['Y'], refLat, refLon = global2local(df['Y'].to_numpy(), df['X'].to_numpy())
        df.attrs['reference_latitude'] = refLat
        df.attrs['reference_longitude'] = refLon

    # Check for consistency in coordinate units
    if len(coord_units) > 1:
        raise ValueError("Inconsistent units for coordinate columns")

    # Convert elevation to depth
    df['Z'] = -df['Z']

    # Process NoiseLevel column
    noise_col = [k for k, v in column_mapping.items() if v == 'NoiseLevel'][0]
    _, noise_unit = column_info[noise_col]

    # Determine noise type based on unit
    noise_types = {
        'm': 'displacement',
        'm/s': 'velocity',
        'm/s^2': 'acceleration',
        '1/s': 'strain rate',
        'none': 'strain',
        'strain': 'strain',
        '1': 'strain',
        'units': 'strain',
        'ε': 'strain'
    }

    if noise_unit in noise_types:
        noise_type = noise_types[noise_unit]
        if noise_type == 'strain':
            noise_unit = 'ε'
    else:
        raise ValueError(f"Unrecognized unit for NoiseLevel: {noise_unit}")

    # A receiver without a noise level records nothing
    if not df['NoiseLevel'].dropna().between(0, np.inf, inclusive='neither').all():
        raise ValueError("NoiseLevel values must be positive")
    n_missing = int(df['NoiseLevel'].isna().sum())
    if n_missing:
        warnings.warn(f"{n_missing} of {len(df)} receivers have no noise level (NaN): they record nothing.")

    # Check that the surface indicator is a weight between 0 and 1
    if 'Surface' in df.columns:
        if not df['Surface'].between(0, 1).all():
            raise ValueError("Surface values must be in the range of 0 to 1")

    # Check the recorded components of station geometries
    if 'Components' in df.columns:
        if gauge_length is not None and df['Components'].notna().any():
            raise ValueError("Components column is only allowed for station geometries, not DAS geometries.")
        _validate_geometry_components(df['Components'])

    # Edit DataFrame attributes:
    # Store the path of the file that was read
    df.attrs['file_path'] = file_path
    # Store original coordinate units in DataFrame attributes
    df.attrs['original_coord_units'] = list(coord_units)[0] if coord_units else None

    # Store coordainte sstem
    if is_global:
        df.attrs['coordinate_system'] = 'global'
    else:
        df.attrs['coordinate_system'] = 'local'

    # Store noise type and unit in DataFrame attributes
    df.attrs['noise_type'] = noise_type
    df.attrs['noise_unit'] = noise_unit

    # Add gauge_length to DataFrame attributes if found
    if gauge_length is not None:
        df.attrs['gauge_length'] = gauge_length

    # Add a special attribute to identify this as DataFrame that was not combined
    df.attrs['_is_combined'] = False

    return df

def _format_geometry_header_value(value: float) -> str:
    r"""Format header values without introducing unnecessary decimals."""
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:g}"


def _get_noise_header_unit(geometry_df: pd.DataFrame) -> str:
    r"""
    Infer a writable noise unit for a geometry DataFrame.

    Parameters
    ----------
    geometry_df : :obj:`pandas.DataFrame`
        Geometry DataFrame carrying ``attrs['noise_type']`` or ``attrs['noise_unit']``.

    Returns
    -------
    noise_unit : :obj:`str`
        Unit string to write into the header.

    Raises
    ------
    ValueError
        If neither the noise type nor the noise unit is available.
    """
    noise_type = geometry_df.attrs.get('noise_type')
    if noise_type == 'displacement':
        return 'm'
    if noise_type == 'velocity':
        return 'm/s'
    if noise_type == 'acceleration':
        return 'm/s^2'
    if noise_type == 'strain rate':
        return '1/s'
    if noise_type == 'strain':
        return 'strain'

    noise_unit = geometry_df.attrs.get('noise_unit')
    if noise_unit is None:
        raise ValueError(
            "Geometry DataFrame must define either attrs['noise_type'] or "
            "attrs['noise_unit'] to be written."
        )
    return noise_unit


def _validate_geometry_components(components):
    r"""Validate that recorded components are either ``'3C'`` or ``'Z'``."""
    component_values = pd.Series(components).dropna()
    invalid_components = sorted(set(component_values).difference({'3C', 'Z'}))
    if invalid_components:
        invalid_text = ', '.join(str(value) for value in invalid_components)
        raise ValueError(
            "Components values must be either '3C' or 'Z'. "
            f"Invalid values: {invalid_text}"
        )


def _geometry_dataframe_to_lines(geometry_df: pd.DataFrame) -> List[str]:
    r"""
    Convert a geometry DataFrame into lines that :func:`read_geometry` can read back.

    Parameters
    ----------
    geometry_df : :obj:`pandas.DataFrame`
        Non-combined geometry DataFrame.

    Returns
    -------
    lines : :obj:`list` of :obj:`str`
        Header line followed by one line per station.

    Raises
    ------
    ValueError
        If the geometry is combined, required columns are missing, a name is empty or
        contains a space, or a ``Components`` column is present on a DAS geometry.

    Notes
    -----
    ``Z`` is written back as an elevation, that is with the opposite sign, so that a
    round trip through :func:`read_geometry` reproduces the original coordinates.
    """
    if is_combined_geometry(geometry_df):
        raise ValueError("Geometry must not be combined to save it to a single file.")

    required_columns = {'Y', 'X', 'Z', 'NoiseLevel'}
    missing_columns = required_columns.difference(geometry_df.columns)
    if missing_columns:
        missing = ', '.join(sorted(missing_columns))
        raise ValueError(f"Geometry DataFrame is missing required columns: {missing}")

    export_columns = {}
    if 'Name' in geometry_df.columns and not geometry_df['Name'].isna().all():
        names = geometry_df['Name'].dropna().astype(str)
        invalid_names = names[names.str.split().str.len() != 1].tolist()
        if invalid_names:
            raise ValueError(f"The names of the receivers must not be empty or contain spaces, got {invalid_names}.")
        export_columns['Name'] = geometry_df['Name']

    export_columns['Northing(m)'] = geometry_df['Y']
    export_columns['Easting(m)'] = geometry_df['X']
    export_columns['Elevation(m)'] = -geometry_df['Z']
    export_columns[f"NoiseLevel({_get_noise_header_unit(geometry_df)})"] = (
        geometry_df['NoiseLevel']
    )

    if 'Surface' in geometry_df.columns and not geometry_df['Surface'].isna().all():
        export_columns['Surface'] = geometry_df['Surface']

    if 'Components' in geometry_df.columns and not geometry_df['Components'].isna().all():
        if geometry_df.attrs.get('gauge_length') is not None:
            raise ValueError("Components column is only allowed for station geometries, not DAS geometries.")
        _validate_geometry_components(geometry_df['Components'])
        export_columns['Components'] = geometry_df['Components']

    export_df = pd.DataFrame(export_columns, index=geometry_df.index)

    header = '\t'.join(export_df.columns.tolist())
    gauge_length = geometry_df.attrs.get('gauge_length')
    if gauge_length is not None:
        header += f"\tGaugeLength={_format_geometry_header_value(gauge_length)}(m)"

    if export_df.empty:
        return [header]

    data_text = export_df.to_csv(
        sep='\t',
        index=False,
        header=False,
        lineterminator='\n',
        float_format='%.12g',
        na_rep='NaN',
    )
    return [header, *data_text.rstrip('\n').splitlines()]


def save_geometry(geometry: Union[List[str], pd.DataFrame], file_path: Union[str, PathLike]):
    r"""
    Save geometry to disk in a format compatible with :func:`read_geometry`.

    Accepts either the geometry text lines returned by the generators in
    :mod:`pynetdesign.modelling.geometry` or a geometry :obj:`pandas.DataFrame`
    previously read by :func:`read_geometry`. The file has the encoding UTF-8, and a missing
    value is written as ``NaN``.

    Parameters
    ----------
    geometry : :obj:`list` of :obj:`str` or :obj:`pandas.DataFrame`
        Geometry content to write.
    file_path : :obj:`str` or path-like
        Output file path.

    Returns
    -------
    file_path : :obj:`str` or path-like
        The output path, returned for convenience.

    Raises
    ------
    ValueError
        If the geometry content is empty or invalid for writing, for example a name that is
        empty or contains a space.
    TypeError
        If ``geometry`` is neither a list of strings nor a geometry DataFrame.
    """
    if isinstance(geometry, pd.DataFrame):
        geometry_lines = _geometry_dataframe_to_lines(geometry)
    elif isinstance(geometry, list):
        geometry_lines = geometry
        if not geometry_lines:
            raise ValueError("geometry lines must not be empty.")
        if not all(isinstance(line, str) for line in geometry_lines):
            raise TypeError("geometry lines must contain only strings.")
    else:
        raise TypeError(
            "geometry must be either a list of strings or a pandas DataFrame."
        )

    with open(file_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(geometry_lines))

    return file_path


def decimate_geometry(geometry_df: pd.DataFrame, step: int) -> pd.DataFrame:
    r"""
    Decimate a non-combined geometry by keeping every ``step``-th station.

    This is useful for checking how the channel spacing of a dense DAS array
    affects sensitivity, by thinning an existing geometry rather than regenerating it.

    Parameters
    ----------
    geometry_df : :obj:`pandas.DataFrame`
        The input geometry, with one row per station and metadata in ``attrs``.
    step : :obj:`int`
        Decimation factor, so that ``step=5`` keeps rows 0, 5, 10 and so on.

    Returns
    -------
    decimated_geometry_df : :obj:`pandas.DataFrame`
        New geometry with every ``step``-th station, the index reset and all
        original ``attrs`` preserved.

    Raises
    ------
    ValueError
        If ``step`` is not a positive integer, or if the geometry is combined.
    """
    if not isinstance(step, int) or isinstance(step, bool) or step < 1:
        raise ValueError(f"Decimation step must be a positive integer, got {step!r}")

    if is_combined_geometry(geometry_df):
        raise ValueError("The input DataFrame is a combined one. Decimation is not supported for combined DataFrames.")

    # Select every step-th row
    decimated_geometry_df = geometry_df.iloc[::step].reset_index(drop=True).copy()

    # Preserve metadata
    decimated_geometry_df.attrs = geometry_df.attrs.copy()

    return decimated_geometry_df


def read_velocity(file_path: str):
    r"""
    Read velocity model data from a whitespace-delimited CSV (ASCII) file and return a DataFrame.
    This function reads a CSV (ASCII) file containing velocity information, checks if the
    columns match the expected format, and renames the columns according to a predefined
    mapping for easier analysis.

    Parameters
    ----------
    file_path : :obj:`str`
        The path to the input CSV (ASCII) file containing the velocity data.

    Returns
    -------
    df : :obj:`pandas.DataFrame`
        A DataFrame containing the renamed columns:

        - 'Depth' for Depth;
        - 'Vp' for P-wave velocity;
        - 'VpVsRatio' for Vp/Vs ratio;
        - 'Qp' for P-wave quality factor;
        - 'Qs' for S-wave quality factor;
        - 'Rho' for density (kg/m³);
        - 'Ep' for anisotropy parameter Ep (Thomsen epsilon parameter for VTI medium, P-SV waves)
        - 'Dt' for anisotropy parameter Dt (Thomsen delta parameter for VTI medium, P-SV waves)
        - 'Gm' for anisotropy parameter Gm (Thomsen gamma parameter for VTI medium, SH waves)
        - 'Vs' for S-wave velocity, computed as Vp / VpVsRatio

        The DataFrame will also have the following attributes:

        - 'model_type' : :obj:`str`
            The type of model, either "homo" (homogeneous, single layer) or "layered" (multiple layers).
        - 'model_anisotropy' : :obj:`str`
            The anisotropy type, either "isotropic" (if all anisotropy parameters are zero) or "vti" (if any are non-zero).

    Raises
    ------
    ValueError
        If the input file columns do not match the expected format, or if a row has more or
        fewer values than the header has columns.

    Notes
    -----
    The function handles whitespace and tabs as delimiters.

    Examples
    --------
    >>> df = read_velocity("data/velocity.csv")
    >>> print(df.head())
    """
   
    # read_csv moves the columns of a row with another number of values without a message
    with open(file_path, 'r', encoding='utf-8-sig') as f:
        n_values = [len(line.split()) for line in f]
    for number, n in enumerate(n_values, start=1):
        if n not in (0, n_values[0]):
            raise ValueError(f"Line {number} of the velocity file has {n} values, but the header has "
                             f"{n_values[0]} columns.")

    # Read the file while handling spaces and tabs
    df = pd.read_csv(file_path, delimiter=r"\s+")

    # Define the expected column names
    expected_columns = [
        'Depth(m)', 'Vp(m/s)', 'Vp/Vs', 'Qp', 'Qs', 'density(kg/m^3)',
        'Ep(anisotropy)', 'Dt(anisotropy)', 'Gm(anisotropy)'
    ]

    # Check if the input file columns match the expected format
    if list(df.columns) != expected_columns:
        raise ValueError(
            "Input file columns do not match the expected format. "
            f"Expected: {expected_columns}, "
            f"Got: {list(df.columns)}"
        )

    # Define the column mapping
    column_mapping = {
        'Depth(m)': 'Depth',
        'Vp(m/s)': 'Vp',
        'Vp/Vs': 'VpVsRatio',
        'Qp': 'Qp',
        'Qs': 'Qs',
        'density(kg/m^3)': 'Rho',
        'Ep(anisotropy)': 'Ep',
        'Dt(anisotropy)': 'Dt',
        'Gm(anisotropy)': 'Gm'
    }

    # Rename columns as per the mapping
    df = df.rename(columns=column_mapping)

    # Add the S-wave velocity
    df['Vs'] = df['Vp'] / df['VpVsRatio']

    # Determine the model type: "homo" if there is only one depth, "layered" if more
    if df['Depth'].nunique() == 1:
        model_type = "homo"
    else:
        #model_type = "layered"
        raise ValueError("Velocity model is not homogeneous!")

    # Determine the anisotropy type: "isotropic" if all anisotropy parameters are zero, "vti" otherwise
    if (df[['Ep', 'Dt', 'Gm']] == 0).all().all():
        model_anisotropy = "isotropic"
    else:
        model_anisotropy = "vti"

    # Store model_type and model_anisotropy in DataFrame attributes
    df.attrs['model_type'] = model_type
    df.attrs['model_anisotropy'] = model_anisotropy

    # Store description of parameters in DataFrame attributes
    parameter_descriptions = {
        'Depth': 'Depth',
        'Vp': 'P-wave velocity',
        'Vs': 'S-wave velocity',
        'VpVsRatio': 'Vp/Vs',
        'Qp': 'P-wave quality factor',
        'Qs': 'S-wave quality factor',
        'Rho': 'density',
        'Ep': 'Thomsen epsilon parameter',
        'Dt': 'Thomsen delta parameter',
        'Gm': 'Thomsen gamma parameter'
    }
    df.attrs['parameter_descriptions'] = parameter_descriptions

     # Store units of parameters in DataFrame attributes
    parameter_units = {
        'Depth': 'm',
        'Vp': 'm/s',
        'Vs': 'm/s',
        'VpVsRatio': '',
        'Qp': '',
        'Qs': '',
        'Rho': 'kg/m^3',
        'Ep': '',
        'Dt': '',
        'Gm': ''
    }
    df.attrs['parameter_units'] = parameter_units
    

    return df