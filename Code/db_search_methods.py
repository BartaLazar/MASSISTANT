import os

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm
import re


from Code.util_methods import NNUtils

current_dir = os.path.dirname(os.path.abspath(__file__))
base = NNUtils.find_project_root(current_dir)
load_dotenv(f'{base}/.env')

embedding_rows = [f'bit_{i}' for i in range(int(os.getenv("EMBEDDING_SIZE")))]



jcamp_path = f'{base}/Jcamp_spectra'

def import_jcamp_spectra(filename, path=jcamp_path, threshold=2):
    '''
    Imports the JCAMP-DX spectra from a file and returns a DataFrame with the mz values and intensities.
    :param filename: The name of the file to import. (str)
    :param path: The path to the file. (str)
    :param threshold: The threshold for the intensities above Mz600. If the threshold is exceeded, the measurement is discarded. (int)
    :return: A DataFrame with the mz values and intensities and a list of the measurement numbers. This list contains the position of the spectrum in the .JDX file. (Pandas DataFrame, list)
    '''

    measurement_numbers = [] # list of the measurement numbers. The index of the number corresponds to the index of the measurement in the DataFrame, and the number corresponds to the number of the measurement in the JCAMP file. It is useful when some spectra from the jcamp gets removed and the measurement numbers are not continuous anymore.

    streamer = None

    max_mz = int(os.getenv('MAX_MASS'))

    file_path = f'{path}/{filename}'

    # create a list of column names from 'mz1' to 'mz600'
    columns = [f'mz{i}' for i in range(1, max_mz + 1)]

    # create an empty DataFrame with these columns
    df = pd.DataFrame(columns=columns)

    try:
        with open(file_path, 'r') as file:
            content = ' '.join(file.readlines())
    except FileNotFoundError:
        print(f"The file {file_path} was not found.")

    measurements = content.split('##TITLE')

    c = 1  # general counter
    d = 1  # counter for the DataFrame
    for measurement in tqdm(measurements, desc='Processing measurements'):

        spectrum_ok = True

        values = [0] * len(columns)

        lines = measurement.split('\n')

        if measurement == ' ' or measurement == '':
            continue

        if '##XYDATA=(XY..XY)' not in measurement:
            if streamer:
                streamer.write_state(f'The measurement no {c} is not a mass spectrum.')
            else:
                print(f'The measurement no {c} is not a mass spectrum.')
            continue

        for line in lines:
            if line.startswith('##DATA TYPE='):
                if line.split('=')[1] != 'MASS SPECTRUM':
                    streamer.write_state(f'The measurement no {c} is not a mass spectrum.') if streamer else print(f'The measurement no {c} is not a mass spectrum.')
                    spectrum_ok = False
                    break
            elif line.startswith(('##', '=', ' ##')) or line == '' or line == ' ':
                continue

            # create a list of 2 elements: mz and intensity
            val = re.sub(r'\s+', ' ', line).strip().split(' ')

            # check if the mz value is above the maximum mz
            if int(val[0]) > max_mz:
                # if the intensity is above the threshold, discard the measurement
                if int(val[1]) > threshold:
                    streamer.write_state(f'Mz{val[0]} ({val[1]}) is above the threshold. Measure no {c} is discarded.') if streamer else print(f'Mz{val[0]} ({val[1]}) is above the threshold. Measure no {c} is discarded.')
                    spectrum_ok = False
                    break
                # if the intensity is below the threshold, continue to the next line, it is not taken into account
                else:
                    continue
            # write the mz values to the spectrum values list
            else:
                values[int(val[0]) - 1] = int(val[1])

        # append the spectrum values to the DataFrame if the spectrum is ok
        if spectrum_ok:
            df.loc[len(df)] = values
            d += 1
            measurement_numbers.append(c)
        c += 1

    return df, measurement_numbers
