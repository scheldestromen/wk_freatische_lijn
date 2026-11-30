import pandas as pd
import logging


def select_surfacelevelprofile(dp_center, df_profiles, delta_dp=1, region='Os'):
    """
    Select the closest available surface level profile in a region.

    Args:
        dp_center: Central dike pole number.
        df_profiles: DataFrame with surface level profile coordinates.
        delta_dp: Search range around the central dike pole.
        region: Region name.

    Returns:
        Tuple ``(x_vals, y_vals, closest_dp_profile)`` where coordinates can be
        ``None`` when insufficient data is available.
    """

    # select data
    df_profiles_subset = df_profiles[
        df_profiles.dp.between(dp_center - delta_dp, dp_center + delta_dp) &
        (df_profiles.region == region)
    ]
    # find closest dp in df_profiles
    closest_dp_profile = df_profiles_subset.dp.iloc[(
        df_profiles_subset.dp - dp_center).abs().argsort()[:1]].values[0]
    logging.debug(
        f'Closest dp with surface level profile to {dp_center} is {closest_dp_profile}')

    # prepare plotting
    lst_plot_profiel = ['mv.bin', 'sloot.1a', 'sloot.1c', 'sloot.1d', 'sloot.1b', 'weg.1', 'teen.1', 'berm.1a',
                        'berm.1b', 'kruin.1', 'kruin.2', 'berm.2a', 'berm.2b', 'teen.2', 'weg.2', 'sloot.2', 'mvb.bui']
    lst_plot_profiel_x = ['x' + s for s in lst_plot_profiel]
    lst_plot_profiel_y = ['y' + s for s in lst_plot_profiel]
    lst_plot_profiel_y[-1] = 'ymv.bui'
    lst_plot_profiel_y[3] = 'ysloot.1d'

    if len(df_profiles_subset) > 0:
        for index, row in df_profiles_subset.iterrows():
            # Plot the profile line in the figure
            x_vals = [row[x]
                      for x in lst_plot_profiel_x if x in row and pd.notnull(row[x])]
            y_vals = [row[y]
                      for y in lst_plot_profiel_y if y in row and pd.notnull(row[y])]
            if len(x_vals) > 1 and len(y_vals) > 1:
                return x_vals, y_vals, closest_dp_profile
            else:
                logging.debug(
                    f"Not enough data to get profile for dp{row['dp']:.1f}")
                return None, None, closest_dp_profile
    else:
        logging.debug(
            f"No surface level profile found for dp{dp_center:.1f} in region {region}")
        return None, None, closest_dp_profile
