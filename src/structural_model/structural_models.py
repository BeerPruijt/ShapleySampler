from src.structural_model.add_dummies import add_dummies
from src.structural_model.variable_spec import VariableSpec
from src.structural_model.linear_predictor import LinearPredictor
from src.common import extend_with_growthrates
import numpy as np
import pandas as pd
import statsmodels.api as sm
from src.structural_model.variable_transformer import transform_column
from src.common import cees_aggregation
from statsmodels.tsa.x13 import x13_arima_analysis

# Standard Library
import os
import io
import sys

def seasonally_adjust(df_input, colname, last_month, verbose: bool = True):

    df_output = df_input.copy()
    df = np.log(df_input[[colname]][~df_input[colname].isna()])

    # Exclude the last line of df if that's a flash number, it should not be part of the seasonal adjustment
    df = df[:last_month]

    # Perform X13-ARIMA analysis
    our_directory = os.getcwd()

    # Capute output
    text_trap  = io.StringIO()
    sys.stdout = text_trap

    result = x13_arima_analysis(df, 
                                x12path=os.chdir("G:/EBO/ECMO/Hooijenga/General/winx13_V2.5/WinX13/x13as"),
                                outlier=False,
                                trading=False, 
                                maxdiff=None,
                                diff=(1,1), 
                                maxorder=(0,1),
                                retspec=True, 
                                log=False)
    
    # Restore stdout
    sys.stdout = sys.__stdout__

    # Print the output
    if verbose:
        print(text_trap.getvalue())

    # Change back to our original directory
    os.chdir(our_directory)

    # Access the seasonally adjusted data
    seasonally_adjusted_data = np.exp(result.seasadj.values)

    # Add the seasonally adjusted data to the DataFrame
    df[colname+'_seasonally_adjusted'] = seasonally_adjusted_data

    # Compute the seasonal component #
    seasonal_component = np.exp(df[colname])/seasonally_adjusted_data  

    # Add the seasonal component to the DataFrame 
    df[colname+'_seasonal_component'] = seasonal_component

    # Construct a dataframe with the most recent seasonal components per month (this will be used across the forecast horizon)
    predicted_seasonal_components = pd.DataFrame(data = {'seasonal_component': [df.loc[idx, colname+'_seasonal_component'] for idx in df.tail(12).index]}, index=[idx.month for idx in df.tail(12).index]).sort_index()

    # Save final index for which we have an observation
    last_idx = df.index[-1]

    # Reindex such that it matches the input dataframe again
    df = df.reindex(df_input.index)

    # Add relevant columns
    df_output[[colname+'_seasonally_adjusted', colname+'_seasonal_component']] = df[[colname+'_seasonally_adjusted', colname+'_seasonal_component']] 

    # Extend seasonal component across the forecast horizon using the latest observations
    for idx_temp in df_output.loc[df_output.index > last_idx].index:
        df_output.loc[idx_temp, colname+'_seasonal_component'] = predicted_seasonal_components.loc[idx_temp.month].values[0]
    
    return df_output

def forecast_electricity(df_input, last_month, first_month='2019-01-01'):

    # We don't want to overwrite the input DataFrame
    df_output = df_input.copy()

    # Add dummies TODO: think of a better way to do this, feels a bit hacky
    df_output, dummy_names = add_dummies(df_output, [(1, 2009), (1, 2010), (11, 2021), (3, 2022)])

    # Endogenous variable
    y = VariableSpec(name='C045100_ct', diff_order=1, log_transform=True, lag_order=0)      # log(C045100_ct)(d1)

    # Exogenous variables
    X = [
        VariableSpec(name='C045100_ct', diff_order=1, log_transform=True, lag_order=1),     # log(C045100_ct)(d1)(-1)
        VariableSpec(name='elec_ecb', diff_order=1, log_transform=True, lag_order=3),       # log(elec_ecb)(d1)(-3)
        *[VariableSpec(name=dummy, diff_order=0, log_transform=False, lag_order=0)          # dummies
        for dummy in dummy_names]
    ]

    # Fit the model
    predictor = LinearPredictor(df=df_output)
    predictor.fit(
        endogenous_specification=y,
        exogenous_specification=X, 
        last_month=last_month,
        first_month=first_month,
        include_constant=False
    )

    # Make predictions for the months in the dataframe beyond the last month
    n_predictions = len(df_output.loc[df_output.index > last_month])
    predictions = predictor.predict(steps_ahead=n_predictions)

    # Update the dataframe with the predictions
    df_output.update(predictions)

    # Convert to growth rates such that they can be applied to the price series with taxes
    growth_rates = df_output['C045100_ct'].pct_change(1).loc[predictions.index]

    # Apply the forecasted growth rates to the price series with taxes to get the actual forecasts
    df_output = extend_with_growthrates(
        dataframe=df_output, 
        growthrate_series=growth_rates, 
        column_name='C045100',
        overwrite=True
    )

    return df_output

def forecast_gas(df_input, last_month, first_month='2019-01-01'):

    # We don't want to overwrite the input DataFrame
    df_output = df_input.copy()

    # Add dummies TODO: think of a better way to do this, feels a bit hacky
    df_output, dummy_names = add_dummies(df_output, [(7, 2009), (11, 2021), (3, 2022)])

    # Endogenous variable
    y = VariableSpec(name='C045200_ct', diff_order=1, log_transform=True, lag_order=0)      # log(C045100_ct)(d1)

    # Exogenous variables
    X = [
        VariableSpec(name='C045200_ct', diff_order=1, log_transform=True, lag_order=1),     # log(C045100_ct)(d1)(-1)
        VariableSpec(name='gas_ecb', diff_order=1, log_transform=True, lag_order=3),        # log(elec_ecb)(d1)(-3)
        *[VariableSpec(name=dummy, diff_order=0, log_transform=False, lag_order=0)          # dummies
        for dummy in dummy_names]
    ]

    # Fit the model
    predictor = LinearPredictor(df=df_output)
    predictor.fit(
        endogenous_specification=y,
        exogenous_specification=X, 
        last_month=last_month,
        first_month=first_month,
        include_constant=False
    )

    # Make predictions for the months in the dataframe beyond the last month
    n_predictions = len(df_output.loc[df_output.index > last_month])
    predictions = predictor.predict(steps_ahead=n_predictions)

    # Update the dataframe with the predictions
    df_output.update(predictions)

    # Convert to growth rates such that they can be applied to the price series with taxes
    growth_rates = df_output['C045200_ct'].pct_change(1).loc[predictions.index]

    # Apply the forecasted growth rates to the price series with taxes to get the actual forecasts
    for col in ['C045200', 'C045210']: # In this case C045210 for some reason needs to be updated as well TODO: ask Ide why precisely
        df_output = extend_with_growthrates(
            dataframe=df_output, 
            growthrate_series=growth_rates, 
            column_name=col,
            overwrite=True
        )

    return df_output

def forecast_neig(df_input, last_month, first_month='2001-12-01'):

    # We don't want to overwrite the input DataFrame
    df_output = df_input.copy()

    # Seasonally adjust 
    df_output = seasonally_adjust(df_input=df_output, colname='SA03', last_month=last_month)

    # Endogenous variable
    y = VariableSpec(name='SA03_seasonally_adjusted', diff_order=1, log_transform=True, lag_order=0)       # log(SA03_seasonally_adjusted)(d1)

    # Exogenous variables 
    X = [
        VariableSpec(name='SA03_seasonally_adjusted', diff_order=1, log_transform=True, lag_order=1),      # log(SA03_seasonally_adjusted)(d1)(-1)
        VariableSpec(name='SA03_seasonally_adjusted', diff_order=1, log_transform=True, lag_order=11),     # log(SA03_seasonally_adjusted)(d1)(-11)
        VariableSpec(name='cao', diff_order=1, log_transform=True, lag_order=3),                           # log(cao)(d1)(-3)
        VariableSpec(name='cao', diff_order=1, log_transform=True, lag_order=7),                           # log(cao)(d1)(-7)
        VariableSpec(name='eer', diff_order=1, log_transform=True, lag_order=8),                           # log(eer)(d1)(-8)
        VariableSpec(name='btw', diff_order=1, log_transform=True, lag_order=0),                           # log(btw)(d1)
        VariableSpec(name='btw', diff_order=1, log_transform=True, lag_order=3)                            # log(btw)(d1)(-3)
    ]

    # Fit the model
    predictor = LinearPredictor(df=df_output)
    predictor.fit(
        endogenous_specification=y,
        exogenous_specification=X, 
        last_month=last_month,
        first_month=first_month,
        include_constant=True
    )

    # Make predictions for the months in the dataframe beyond the last month
    n_predictions = len(df_output.loc[df_output.index > last_month])
    predictions = predictor.predict(steps_ahead=n_predictions)

    # Update the dataframe with the predictions
    df_output.update(predictions)

    # We combine the data again because the implementation of seasonal adjustment doesn't work perfectly whereby combining the two elements doesn't replicate the original fully (if it did we could just add back the seasonal component and extend using those growthrates)
    growth_rates = (np.exp(np.log(df_output.loc[:, 'SA03_seasonally_adjusted']) + df_output.loc[:, 'SA03_seasonal_component']-1)).pct_change(12).loc[predictions.index]

    # Apply the forecasted growth rates to the observed price series (with and without taxes) to get the actual forecasts
    for col in ['SA03']: # TODO: simply add 'SA03_ct' here, what we are doing below is a replication of what I'm pretty sure was a replication of something even more ancient but probably has no particular reason
        df_output = extend_with_growthrates(
            dataframe=df_output, 
            growthrate_series=growth_rates, 
            column_name=col,
            overwrite=True,
            offset_to_use=12
        )
    
    # No bespoke calculations related to taxes so we forecast _ct using the same growthrates
    forecasted_growthrates = df_output.pct_change(1).loc[predictions.index, 'SA03']
    df_output = extend_with_growthrates(dataframe=df_output, growthrate_series=forecasted_growthrates, overwrite=True, column_name='SA03_ct', offset_to_use=1)
    
    return df_output

def forecast_neig_peter(df_input, last_month, first_month='2008-12-01'):

    # We don't want to overwrite the input DataFrame
    df_output = df_input.copy()

    # Add auxiliary explanatory variables
    df_output['@MOVAV(DLOG(CAO(-1)), 4)'] = np.log(df_output.cao.shift(1)).diff().rolling(window=4).mean()
    df_output['@MOVAV(DLOG(EER(-4)), 6)'] = np.log(df_output.eer.shift(4)).diff().rolling(window=6).mean()
    df_output['@MOVAV(DLOG(GAS_ECB(-3)), 4)'] = np.log(df_output.gas_ecb.shift(3)).diff().rolling(window=4).mean()
    df_output['BTW_NEIG'] = 1 + (0.9 * df_output.btw + 0.1 * df_output.btw_laag)

    # Seasonally adjust 
    df_output = seasonally_adjust(df_input=df_output, colname='SA03', last_month=last_month)

    # Endogenous variable
    y = VariableSpec(name='SA03_seasonally_adjusted', diff_order=1, log_transform=True, lag_order=0)       # log(SA03_seasonally_adjusted)(d1)

    # Exogenous variables 
    X = [
        VariableSpec(name='@MOVAV(DLOG(CAO(-1)), 4)', diff_order=0, log_transform=False, lag_order=0),     
        VariableSpec(name='BTW_NEIG', diff_order=1, log_transform=True, lag_order=1),
        VariableSpec(name='@MOVAV(DLOG(EER(-4)), 6)', diff_order=0, log_transform=False, lag_order=0),     
        VariableSpec(name='@MOVAV(DLOG(GAS_ECB(-3)), 4)', diff_order=0, log_transform=False, lag_order=0),     
        VariableSpec(name='SA03_seasonally_adjusted', diff_order=1, log_transform=True, lag_order=3)     
    ]

    # Fit the model
    predictor = LinearPredictor(df=df_output)
    predictor.fit(
        endogenous_specification=y,
        exogenous_specification=X, 
        last_month=last_month,
        first_month=first_month,
        include_constant=True
    )

    # Make predictions for the months in the dataframe beyond the last month
    n_predictions = len(df_output.loc[df_output.index > last_month])
    predictions = predictor.predict(steps_ahead=n_predictions)

    # Update the dataframe with the predictions
    df_output.update(predictions)

    # We combine the data again because the implementation of seasonal adjustment doesn't work perfectly whereby combining the two elements doesn't replicate the original fully (if it did we could just add back the seasonal component and extend using those growthrates)
    growth_rates = (np.exp(np.log(df_output.loc[:, 'SA03_seasonally_adjusted']) + df_output.loc[:, 'SA03_seasonal_component']-1)).pct_change(12).loc[predictions.index]

    # Apply the forecasted growth rates to the observed price series (with and without taxes) to get the actual forecasts
    for col in ['SA03']: # TODO: simply add 'SA03_ct' here, what we are doing below is a replication of what I'm pretty sure was a replication of something even more ancient but probably has no particular reason
        df_output = extend_with_growthrates(
            dataframe=df_output, 
            growthrate_series=growth_rates, 
            column_name=col,
            overwrite=True,
            offset_to_use=12
        )
    
    # No bespoke calculations related to taxes so we forecast _ct using the same growthrates
    forecasted_growthrates = df_output.pct_change(1).loc[predictions.index, 'SA03']
    df_output = extend_with_growthrates(dataframe=df_output, growthrate_series=forecasted_growthrates, overwrite=True, column_name='SA03_ct', offset_to_use=1)
    
    return df_output

def forecast_benzine(df_input, last_month):
    """
    Constructs forecasts for wholesale gasoline prices in euros using the new LinearPredictor class.
    This replicates the functionality of the old code but with a cleaner implementation.
    """
    # Define the recursive function that will be passed to the LinearPredictor
    def recursive_fun_benzine(current_idx, df, coef_1, coef_2):
        """Custom recursive function for benzine predictions"""
        # Add the predicted log difference to the log of the previous month and take exponent
        prev_month = current_idx - pd.offsets.MonthBegin(1)
        
        # Get the predicted log-difference value from the transformed column
        log_diff_value = df.loc[current_idx, 'log(benzine_euro)(d1)']
        
        # Add it to the log of the previous month and take exponent
        temp_val = np.log(df.loc[prev_month, 'benzine_euro']) + log_diff_value
        df.loc[current_idx, 'benzine_euro'] = np.exp(temp_val)
                
        # Update the 'series_benzine' column for the next index
        df.loc[current_idx + pd.offsets.MonthBegin(1), 'series_benzine'] = (
            np.log(df.loc[current_idx, 'benzine_euro']) - 
            coef_1 - 
            coef_2 * np.log(df.loc[current_idx, 'olie_euro'])
        )
    
    def get_long_term_equation(df_input):

        # Create a copy of the input data
        df_transformed = df_input.copy()
        
        # Construct the necessary columns for the first OLS step
        df_transformed, colname_X_step_1 = transform_column(
            df=df_transformed, 
            col_name='olie_euro', 
            diff_order=0, 
            take_log=True, 
            lag_order=0
        )
        
        df_transformed, colname_y_step_1 = transform_column(
            df=df_transformed, 
            col_name='benzine_euro', 
            diff_order=0, 
            take_log=True, 
            lag_order=0
        )
        
        # Perform the first OLS to get coefficients
        X_step_1 = sm.add_constant(df_transformed.loc['2000-12-01':last_month, [colname_X_step_1]])
        y_step_1 = df_transformed.loc['2000-12-01':last_month, [colname_y_step_1]]
        model = sm.OLS(y_step_1, X_step_1).fit()
        c1, c2 = model.params
        
        # Construct the explanatory variable used in the second step
        df_transformed['series_benzine'] = (
            df_transformed[colname_y_step_1] - c1 - c2*df_transformed[colname_X_step_1]
        ).shift(1)

        return df_transformed, c1, c2

    # Step 1: Perform initial OLS to get coefficients for the recursive function
    df_transformed, c1, c2 = get_long_term_equation(df_input=df_input)
    
    # Step 2: Use the LinearPredictor for the main forecasting
    endogenous_spec = VariableSpec(name='benzine_euro', diff_order=1, log_transform=True, lag_order=0)    
    exogenous_specs = [
        VariableSpec(name='olie_euro', diff_order=1, log_transform=True, lag_order=0),
        VariableSpec(name='series_benzine', diff_order=0, log_transform=False, lag_order=0)
    ]
    
    # Initialize the LinearPredictor with the recursive function
    predictor = LinearPredictor(
        df=df_transformed,
        recursive_func=recursive_fun_benzine,  
        coef_1=c1,
        coef_2=c2
    )
    
    # Fit the model
    predictor.fit(
        endogenous_specification=endogenous_spec,
        exogenous_specification=exogenous_specs,
        last_month=last_month,
        first_month='2001-01-01',
        include_constant=True
    )
    
    # Make predictions, passing the coefficients needed by the recursive function
    n_predictions = len(df_input.loc[df_input.index > last_month])
    forecasts = predictor.predict(steps_ahead=n_predictions)
    
    # Update the input dataframe with forecasts
    df_output = df_input.copy()
    df_output.update(forecasts, overwrite=True)
    
    return df_output

def forecast_fuels(df_input, last_month):
    """
    Constructs forecasts for fuel prices using the LinearPredictor class.
    This replicates the functionality of the old code with a cleaner implementation.
    """
    # Define the first month for estimation
    START_MONTH = '2002-02-01'
    
    # We don't want to overwrite the input DataFrame
    df_output = df_input.copy()
    
    # Add dummies
    df_output, dummy_names = add_dummies(df_output, [(4, 2022), (6, 2022)])
    
    # Endogenous variable
    y = VariableSpec(name='C072200', diff_order=1, log_transform=False, lag_order=0)
    
    # Exogenous variables
    X = [
        VariableSpec(name='benzine_euro', diff_order=1, log_transform=False, lag_order=0),
        VariableSpec(name='accijns', diff_order=1, log_transform=False, lag_order=0),
        VariableSpec(name='C072200', diff_order=0, log_transform=False, lag_order=1),
        VariableSpec(name='benzine_euro', diff_order=0, log_transform=False, lag_order=1),
        VariableSpec(name='accijns', diff_order=0, log_transform=False, lag_order=1),
        *[VariableSpec(name=dummy, diff_order=0, log_transform=False, lag_order=0)
          for dummy in dummy_names]
    ]
    
    # Initialize the LinearPredictor with the recursive function
    predictor = LinearPredictor(df=df_output)
    
    # Fit the model
    predictor.fit(
        endogenous_specification=y,
        exogenous_specification=X,
        last_month=last_month,
        first_month=START_MONTH,
        include_constant=True
    )
    
    # Make predictions for the months in the dataframe beyond the last month
    n_predictions = len(df_output.loc[df_output.index > last_month])
    forecasts = predictor.predict(steps_ahead=n_predictions)
    
    # Update the dataframe with the predictions
    df_output.update(forecasts)
    
    # Calculate growth rates and apply to the constant tax series
    growth_rates = df_output['C072200'].pct_change(1).loc[forecasts.index]
    
    # Apply the forecasted growth rates to the price series with constant taxes
    df_output = extend_with_growthrates(
        dataframe=df_output,
        growthrate_series=growth_rates,
        column_name='C072200_ct',
        overwrite=True
    )
    
    return df_output

def forecast_unprocessed_foods(df_input, last_month, first_month='2009-01-01'):
    """
    Forecast unprocessed food prices using a linear model.
    
    Parameters:
    -----------
    df_input : pd.DataFrame
        Input dataframe with datetime index
    last_month : datetime
        Last month for which observations are used to estimate parameters
    first_month : str or datetime, optional
        First month to use in estimation (default is '2009-01-01')
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with forecasts
    """
    # We don't want to overwrite the input DataFrame
    df_output = df_input.copy()
    
    # Endogenous variable
    y = VariableSpec(name='SA09', diff_order=1, log_transform=True, lag_order=0)
    
    # Exogenous variables
    X = [
        VariableSpec(name='futures_food', diff_order=1, log_transform=True, lag_order=7),
        VariableSpec(name='euro', diff_order=1, log_transform=True, lag_order=5),
        VariableSpec(name='btw_laag', diff_order=1, log_transform=True, lag_order=0),
        VariableSpec(name='p_oil', diff_order=1, log_transform=True, lag_order=12),
        VariableSpec(name='easter_dum', diff_order=1, log_transform=False, lag_order=0),
        VariableSpec(name='dum_january', diff_order=0, log_transform=False, lag_order=0),
        VariableSpec(name='dum_february', diff_order=0, log_transform=False, lag_order=0),
        VariableSpec(name='dum_march', diff_order=0, log_transform=False, lag_order=0),
        VariableSpec(name='dum_april', diff_order=0, log_transform=False, lag_order=0),
        VariableSpec(name='dum_may', diff_order=0, log_transform=False, lag_order=0),
        VariableSpec(name='dum_june', diff_order=0, log_transform=False, lag_order=0),
        VariableSpec(name='dum_july', diff_order=0, log_transform=False, lag_order=0),
        VariableSpec(name='dum_august', diff_order=0, log_transform=False, lag_order=0),
        VariableSpec(name='dum_september', diff_order=0, log_transform=False, lag_order=0),
        VariableSpec(name='dum_october', diff_order=0, log_transform=False, lag_order=0),
        VariableSpec(name='dum_november', diff_order=0, log_transform=False, lag_order=0)
    ]
    
    # Fit the model
    predictor = LinearPredictor(df=df_output)
    predictor.fit(
        endogenous_specification=y,
        exogenous_specification=X, 
        last_month=last_month,
        first_month=first_month,
        include_constant=True
    )
    
    # Make predictions for the months in the dataframe beyond the last month
    n_predictions = len(df_output.loc[df_output.index > last_month])
    predictions = predictor.predict(steps_ahead=n_predictions)
    
    # Update the dataframe with the predictions
    df_output.update(predictions)
    
    # Apply the forecasted growth rates to the price series with constant taxes (_ct)   
    forecasted_growthrates = df_output.pct_change(1).loc[predictions.index, 'SA09']
    df_output = extend_with_growthrates(
        dataframe=df_output, 
        growthrate_series=forecasted_growthrates, 
        overwrite=True, 
        column_name='SA09_ct', 
        offset_to_use=1
    )
    
    return df_output

def forecast_processed_foods(df_input, last_month, first_month='2009-01-01'):
    """
    Constructs forecasts for processed foods prices using the LinearPredictor class.
    """
    # We don't want to overwrite the input DataFrame
    df_output = df_input.copy()
    
    # To replicate the old calculations we add a weighted average of BTW rates
    df_output['btw_pf'] = (0.2*df_output['btw'] + 0.8*df_output['btw_laag'])
    
    # Add dummies for specific month-year combinations
    df_output, dummy_names = add_dummies(df_output, [(5, 2020), (6, 2024), (7, 2024)])
    
    # Endogenous variable
    y = VariableSpec(name='SA10', diff_order=1, log_transform=True, lag_order=0)
    
    # Exogenous variables including month-specific dummies assumed to be in the DataFrame
    X = [
        VariableSpec(name='SA10', diff_order=1, log_transform=True, lag_order=12),
        VariableSpec(name='euro', diff_order=1, log_transform=True, lag_order=5),
        VariableSpec(name='cao', diff_order=1, log_transform=True, lag_order=4),
        VariableSpec(name='btw_pf', diff_order=1, log_transform=False, lag_order=0),
        VariableSpec(name='dum_february', diff_order=0, log_transform=False, lag_order=0),
        VariableSpec(name='dum_july', diff_order=0, log_transform=False, lag_order=0),
        VariableSpec(name='dum_november', diff_order=0, log_transform=False, lag_order=0),
        VariableSpec(name='easter_dum', diff_order=1, log_transform=False, lag_order=0),
        VariableSpec(name='elec_ecb', diff_order=1, log_transform=True, lag_order=7),
        VariableSpec(name='futures_food', diff_order=1, log_transform=True, lag_order=3),
        VariableSpec(name='futures_food', diff_order=1, log_transform=True, lag_order=8),
        VariableSpec(name='futures_food', diff_order=1, log_transform=True, lag_order=10),
        VariableSpec(name='SA09', diff_order=1, log_transform=True, lag_order=0),
        VariableSpec(name='SA09', diff_order=1, log_transform=True, lag_order=1),
        VariableSpec(name='SA09', diff_order=1, log_transform=True, lag_order=6),
        *[VariableSpec(name=dummy, diff_order=0, log_transform=False, lag_order=0)
          for dummy in dummy_names]
    ]
    
    # Fit the model
    predictor = LinearPredictor(df=df_output)
    predictor.fit(
        endogenous_specification=y,
        exogenous_specification=X,
        last_month=last_month,
        first_month=first_month,
        include_constant=True  # Default in the original function
    )
    
    # Make predictions for the months in the dataframe beyond the last month
    n_predictions = len(df_output.loc[df_output.index > last_month])
    predictions = predictor.predict(steps_ahead=n_predictions)
    
    # Update the dataframe with the predictions
    df_output.update(predictions)
    
    # Apply the forecasted growth rates to the price series with constant taxes (_ct)
    forecasted_growthrates = df_output.pct_change(1).loc[predictions.index, 'SA10']
    df_output = extend_with_growthrates(
        dataframe=df_output,
        growthrate_series=forecasted_growthrates,
        column_name='SA10_ct',
        overwrite=True,
        offset_to_use=1
    )
    
    return df_output

def forecast_services(df_input, last_month, first_month='2010-01-01'):
    """
    Constructs forecasts for services prices using the LinearPredictor class.
    """
    # We don't want to overwrite the input DataFrame
    df_output = df_input.copy()
    
    # Helper function to calculate series_services
    def calculate_series_services(idx, df):
        return (
            np.log(df.loc[idx, 'market_services_seasonally_adjusted'] / (1 + df.loc[idx, 'btw_serv'])) +
            0.04 -
            0.86 * np.log(df.loc[idx, 'cao']) -
            0.23 * np.log(df.loc[idx, 'SA10']) -
            0.004 * np.log(df.loc[idx, 'elec_ecb']) +
            0.094 * np.log(df.loc[idx, 'eer'])
        )
    
    # Define a custom recursive function to update the series_services variable
    def recursive_services(current_idx, df):
        """Custom recursive function for services predictions to update the series_services variable"""
        # Update the series_services for the next prediction step using the same calculation function
        next_idx = current_idx + pd.DateOffset(months=1)
        if next_idx in df.index:
            df.loc[next_idx, 'series_services'] = calculate_series_services(current_idx, df)
   
    # Seasonal adjustment
    df_output = seasonally_adjust(df_input=df_output, colname='market_services', last_month=last_month)
    
    # Construct the btw_serv variable (weighted combination of btw and btw_laag)
    # ECM estimated with data up to April24 in Sep24 by Peter v Els
    # 7 per cent of prices have no btw
    df_output['btw_serv'] = (0.52 * df_output['btw'] + 0.41 * df_output['btw_laag'])
    
    # Initialize series_services column
    df_output['series_services'] = np.nan
    
    # Calculate series_services for all historical data points
    for idx in df_output.index[1:]:  # Skip the first row since we need lagged values
        prev_idx = idx - pd.DateOffset(months=1)
        if prev_idx in df_output.index:
            df_output.loc[idx, 'series_services'] = calculate_series_services(prev_idx, df_output)
    
    # Write series_services to Excel file (kept from original function)
    df_output['series_services'].to_excel(r'G:\EBO\ECMO\Hooijenga\test.xlsx')
    
    # Calculate moving averages
    df_output['cao_ma4'] = df_output.loc[:, 'cao'].rolling(4).mean()
    df_output['elec_ecb_ma4'] = df_output.loc[:, 'elec_ecb'].rolling(4).mean()
    
    # Endogenous variable
    y = VariableSpec(name='market_services_seasonally_adjusted', diff_order=1, log_transform=True, lag_order=0)
    
    # Exogenous variables
    X = [
        VariableSpec(name='market_services_seasonally_adjusted', diff_order=1, log_transform=True, lag_order=1),
        VariableSpec(name='series_services', diff_order=0, log_transform=False, lag_order=0),
        VariableSpec(name='cao', diff_order=1, log_transform=True, lag_order=0),
        VariableSpec(name='cao_ma4', diff_order=1, log_transform=True, lag_order=1),
        VariableSpec(name='easter_dum', diff_order=1, log_transform=False, lag_order=0),
        VariableSpec(name='SA10', diff_order=1, log_transform=True, lag_order=1),
        VariableSpec(name='elec_ecb', diff_order=1, log_transform=True, lag_order=5)
    ]
    
    # Fit the model
    predictor = LinearPredictor(df=df_output, recursive_func=recursive_services)
    predictor.fit(
        endogenous_specification=y,
        exogenous_specification=X,
        last_month=last_month,
        first_month=first_month,
        include_constant=True
    )
    
    # Make predictions for the months beyond the last month
    n_predictions = len(df_output.loc[df_output.index > last_month])
    predictions = predictor.predict(steps_ahead=n_predictions)
    
    # Update the dataframe with the predictions
    df_output.update(predictions)
    
    # After prediction, add back the seasonality and calculate SA11
    forecast_idxs = predictions.index
    for idx_temp in forecast_idxs:
        df_output.loc[idx_temp, 'market_services'] = (
            df_output.loc[idx_temp, 'market_services_seasonally_adjusted'] * 
            df_output.loc[idx_temp, 'market_services_seasonal_component']
        )
        df_output.loc[idx_temp, 'SA11'] = cees_aggregation(
            index=idx_temp,
            df_input=df_output,
            aggregate_name='SA11',
            constitutive_elements=['market_services', 'administered_services'],
            last_observation=pd.to_datetime(last_month)
        )
    
    # Forecast SA11_ct using the growth rates from SA11
    forecasted_growthrates = df_output.pct_change(1).loc[forecast_idxs, 'SA11']
    df_output = extend_with_growthrates(
        dataframe=df_output,
        growthrate_series=forecasted_growthrates,
        overwrite=True,
        column_name='SA11_ct',
        offset_to_use=1
    )
    
    return df_output

def make_linear_forecasts(df_input, last_month):

    # We don't want to make any adjustments inplace
    df_output = df_input.copy()

    # Make electricity forecasts
    df_output = forecast_electricity(df_input=df_output, last_month=last_month)

    # Make gas forecasts
    df_output = forecast_gas(df_input=df_output, last_month=last_month)

    # Make wholesale gasoline price forecasts
    df_output = forecast_benzine(df_input=df_output, last_month=last_month)

    # Make fuels forecasts
    df_output = forecast_fuels(df_input=df_output, last_month=last_month)

    # Make unprocessed foods forecast
    df_output = forecast_unprocessed_foods(df_input=df_output, last_month=last_month)

    # Make processed foods forecast 
    df_output = forecast_processed_foods(df_input=df_output, last_month=last_month)

    # Make non-energy industrial goods forecast
    df_output = forecast_neig_peter(df_input=df_output, last_month=last_month)

    # Make services forecast
    df_output = forecast_services(df_input=df_output, last_month=last_month)

    return df_output