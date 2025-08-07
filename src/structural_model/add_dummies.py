import pandas as pd

def add_dummies(df, dummies):
    """
    Add dummy variables to a DataFrame based on month and year combinations.

    The function checks if the 'date' column exists in the DataFrame and adds dummy variables 
    for specified month/year combinations. If the 'date' column doesn't exist, it checks if 
    the DataFrame index is of Timestamp type and uses it to create the dummy variables.

    Parameters:
    -----------
    df : pandas.DataFrame
        The original DataFrame to which dummy variables will be added.
    
    dummies : list of tuples
        A list of tuples where each tuple contains a month (int) and a year (int) 
        for which a dummy variable should be created.
        
    Returns:
    --------
    transformed_df : pandas.DataFrame
        A new DataFrame with added dummy variables.

    dum_names : list
        A list of the names of the dummy variables that were added to the DataFrame.
    
    Raises:
    -------
    ValueError:
        If a specified month and year combination is not present in the 'date' column or index,
        or if both the 'date' column and Timestamp indexed are missing when trying to construct 
        dummies.

    Example:
    --------
    >>> df = pd.DataFrame({
    ...     'date': pd.to_datetime(['2021-01-01', '2021-02-01', '2022-01-01']),
    ...     'value': [1, 2, 3]
    ... })
    >>> add_dummies(df, [(1, 2021)])
    (        date  value  dum_1-2021
     0 2021-01-01      1           1
     1 2021-02-01      2           0
     2 2022-01-01      3           0, ['dum_1-2021'])
    """
    # Make a copy of the original DataFrame to avoid modifying the original data
    transformed_df = df.copy()
    
    dum_names = []

    # Add dummy variables for specified month/year combinations if 'date' column exists
    if dummies is not None and 'date' in transformed_df.columns:
        for month, year in dummies:
            if sum(((transformed_df['date'].dt.month == month) & (transformed_df['date'].dt.year == year)).astype(int)) == 0:
                raise ValueError(f"Date ({month}, {year}) not present in the 'date' column.")
            dum_name = f"dum_{month}-{year}"
            transformed_df[dum_name] = ((transformed_df['date'].dt.month == month) & (transformed_df['date'].dt.year == year)).astype(int)
            dum_names += [dum_name]
    # Add dummy variables for specified month/year combinations if 'date' column exists
    elif dummies is not None and isinstance(transformed_df.index[0], pd._libs.tslibs.timestamps.Timestamp):
        for month, year in dummies:
            if sum(((transformed_df.index.month == month) & (transformed_df.index.year == year)).astype(int)) == 0:
                raise ValueError(f"Date ({month}, {year}) not present in the index.")
            dum_name = f"dum_{month}-{year}"
            transformed_df[dum_name] = ((transformed_df.index.month == month) & (transformed_df.index.year == year)).astype(int)
            dum_names += [dum_name]
    else:
        raise ValueError('Date column or date indexation is missing when trying to construct dummies.')
    
    # Return the new DataFrame with the dummies
    return transformed_df, dum_names