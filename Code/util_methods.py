import os

from IPython.core.display_functions import display
from dotenv import load_dotenv
from matplotlib import pyplot as plt
from rdkit import Chem
from rdkit.Chem import Draw, rdFingerprintGenerator
from selfies import EncoderError
from tqdm.notebook import tqdm
import selfies as sf
import requests



class NNUtils:

    current_dir = os.path.dirname(os.path.abspath(__file__))
    load_dotenv(f'{current_dir}/../.env')


    @staticmethod
    def visualize_spectra(spectra_data, unknown_spectra=False, title='Mass Spectra for multiple SMILES'):
        ''''
        Display the spectra
        :param spectra_data: A pandas DataFrame containing the spectra data. It should contain the following columns: SMILES, Mw, mz1, mz2, ..., mzN
        :param unknown_spectra: Boolean to indicate if the SMILES is unknown. SMILES and Mw columns are not required if True.
        :param title: The title of the plot
        '''
        # create figure and axis
        fig, ax = plt.subplots()

        molecular_weights = []

        for row in spectra_data.itertuples(index=False):

            try:
                smiles = row.SMILES
                print(f'{smiles} :')
            except AttributeError:
                smiles = None

            spectra = [getattr(row, f'mz{x}') for x in range(1, int(os.getenv('MAX_MASS')) + 1)]

            try:
                molecular_weight = getattr(row, 'Mw')
            except AttributeError:
                molecular_weight = None

            molecular_weights.append(molecular_weight)

            # plot bar chart with different colors for each row
            if unknown_spectra:
                bars = ax.bar(range(1, len(spectra) + 1), spectra, label='Unknown spectrum')
            else:
                bars = ax.bar(range(1, len(spectra) + 1), spectra, label=f'{row.SMILES} Mw: {molecular_weight}')
                # add vertical line for molecular weight
                color = bars[0].get_facecolor()
                ax.axvline(x=molecular_weight, color=color, linestyle='--')

        ax.set_xlabel('Mass/Charge (m/z)')
        ax.set_ylabel('Intensity')
        ax.set_title(title)
        if not unknown_spectra:
            x_max = max(
                max(i for row in spectra_data.itertuples(index=False) for i, val in enumerate([getattr(row, f'mz{x}') for x in range(1, int(os.getenv('MAX_MASS')) + 1)], start=1) if val > 0),
                max(molecular_weights)
            )
        else:
            x_max = max(i for row in spectra_data.itertuples(index=False) for i, val in enumerate([getattr(row, f'mz{x}') for x in range(1, int(os.getenv('MAX_MASS')) + 1)], start=1) if val > 0)
        ax.set_xlim(1, x_max)
        ax.legend()
        plt.show()


    @staticmethod
    def draw_molecule(smiles):
        """
        Draw a molecule from a SMILES string
        :param smiles: Smiles string of the molecule
        :return:
        """
        # Convert the SMILES string to an RDKit molecule object
        molecule = Chem.MolFromSmiles(smiles)

        # Draw the molecule and display it
        image = Draw.MolToImage(molecule)

        # Display the image
        display(image)

    


    @staticmethod
    def draw_morgan_bits(embedding, all_morgan_bits, original_predicted_emb=None, bits_per_row=4):
        '''
        Draws the Morgan bits for a given embedding.
        :param embedding: Embedding to visualize. Contains bits bit_0, bit_1, ... bit_n and (Pandas Series (row of a dataframe))
        :param all_morgan_bits: Dictionary with the visual Morgan bits. The keys are bit_n and the values are the morgan bit image (Dict)
        :param original_predicted_emb: The original predicted embeddings, without threshold. Used to show the confidence of the prediction of the bits. (Pandas Series (row of a dataframe))
        :param bits_per_row: Number of bits to show per row (int)
        :return: Figure object
        '''

        embeddings = embedding[[f'bit_{i}' for i in range(int(os.getenv('EMBEDDING_SIZE')))]]

        one_bits = embeddings[embeddings == 1].index.tolist()
        morgan_bits = [all_morgan_bits[i] for i in one_bits]

        w = 20
        h = w
        columns = bits_per_row
        rows = (len(morgan_bits) // columns) + 1

        fig = plt.figure(figsize=(15, rows * 4.5))

        # setting the spacing between subplots
        fig.subplots_adjust(hspace=0, wspace=0.2)  # add vertical and horizontal spacing

        # iterate through the grid positions and only add subplots for available images
        for i in range(1, columns * rows + 1):
            ax = fig.add_subplot(rows, columns, i)

            # check if there's an image to plot
            if i - 1 < len(morgan_bits):
                img = morgan_bits[i - 1]
                # ax.size = (w, h)
                ax.imshow(img)
                if original_predicted_emb is not None:
                    # adding a confidence below the image
                    subtitle = f'Confidence: {original_predicted_emb[one_bits[i - 1]] * 100:.2f}%'
                    ax.text(0.5, -0.1, subtitle, ha='center', va='top', transform=ax.transAxes, fontsize=10)
                ax.set_title(one_bits[i - 1])  # set title for available images
            ax.axis('off')  # turning off the axis for a cleaner look

        # plt.tight_layout()
        plt.show()

        return fig

    @staticmethod
    def get_morgan_bits(df, priority_index=None, show_morgan_bits=0, bits_per_row=4):
        '''
        Get all the morgan bits from a DataFrame containing the SMILES
        :param df: DataFrame with the SMILES (Pandas DataFrame)
        :param priority_index: Index of the molecule to create the morgan bits from first. If None, it will show the morgan bits for the first molecule (int)
        :param show_morgan_bits: 0 not to show the morgan bits, 1 to show the final morgan bits, 2 to show the morgan bits for the priority index molecule (int)
        :param bits_per_row: Number of bits to show per row if the morgan bits are displayed (int)
        :return: dictionary with the graphical morgan bits. The key is the bit number (bit_n) and the value is the image
        '''

        print('Extracting Morgan bits')

        morgan_generator = rdFingerprintGenerator.GetMorganGenerator(radius=int(os.getenv('RADIUS')), fpSize=int(os.getenv('EMBEDDING_SIZE')))
        all_morgan_bits = {}
        priority_done = True
        if priority_index is not None:
            priority_done = False


        # wrap tqdm around the length
        pbar = tqdm(total=int(os.getenv('EMBEDDING_SIZE')), desc=f'Extracting Morgan bits')


        for i in range(df.shape[0]):

            if not priority_done:
                k = i
                i = priority_index

            ao = rdFingerprintGenerator.AdditionalOutput()
            ao.AllocateAtomCounts()
            ao.AllocateAtomToBits()
            ao.AllocateBitInfoMap()

            mol = Chem.MolFromSmiles(df.iloc[i]['SMILES'])
            fp = morgan_generator.GetFingerprint(mol, additionalOutput=ao)
            bi = ao.GetBitInfoMap()


            for key in bi:
                if f'bit_{key}' not in all_morgan_bits:
                    len_dict = len(all_morgan_bits)
                    all_morgan_bits[f'bit_{key}'] = Draw.DrawMorganBit(mol, key, bi)

                    #print(f'{len(all_morgan_bits)} / {os.getenv("EMBEDDING_SIZE")} bits extracted')
                    pbar.update(1)

                    if len_dict == os.getenv('EMBEDDING_SIZE'):
                        print('All Morgan bits succesfully extracted')
                        return all_morgan_bits

            if not priority_done:
                priority_done = True
                i = k
         
        pbar.close()

        print(f'{len(all_morgan_bits)} / {os.getenv("EMBEDDING_SIZE")} Morgan bits extracted')

        if show_morgan_bits > 0:

            emb_cols = [f'bit_{i}' for i in range(int(os.getenv('EMBEDDING_SIZE')))]

            if show_morgan_bits == 2:
                NNUtils.draw_morgan_bits(df.iloc[priority_index][emb_cols], all_morgan_bits, bits_per_row=bits_per_row)
            else:
                for i in range(df.shape[0]):
                    print(f'Row {i}')
                    NNUtils.draw_morgan_bits(df.iloc[i][emb_cols], all_morgan_bits, bits_per_row=bits_per_row)

        return all_morgan_bits

    @staticmethod
    def get_morgan_bits_from_smiles(smiles):
        morgan_generator = rdFingerprintGenerator.GetMorganGenerator(radius=int(os.getenv('RADIUS')),
                                                                     fpSize=int(os.getenv('EMBEDDING_SIZE')))
        morgan_bits = {}
        ao = rdFingerprintGenerator.AdditionalOutput()
        ao.AllocateAtomCounts()
        ao.AllocateAtomToBits()
        ao.AllocateBitInfoMap()

        mol = Chem.MolFromSmiles(smiles)
        fp = morgan_generator.GetFingerprint(mol, additionalOutput=ao)
        bi = ao.GetBitInfoMap()

        for key in bi:
            morgan_bits[f'bit_{key}'] = Draw.DrawMorganBit(mol, key, bi)

        return morgan_bits

    @staticmethod
    def call_pubchem_api(url):
        # make the GET request
        response = requests.get(url)

        # check if request was successful
        if response.status_code == 200:
            data = response.json()
        else:
            print(f"Request failed with status code {response.status_code}")
            return None

        # check if the response contains the expected data
        if data['PropertyTable']['Properties'][0]['CID'] == 0:
            print("No additional information can be provided.")
            return None

        return data




    @staticmethod
    def find_project_root(current_file, marker=".rootfolder"):
        """
        Find the project root directory containing a specific marker file.
        :param current_file: Path to the current file or directory. Use os.getcwd() if unsure. (str)
        :param marker: File or directory name in the root folder that indicates the project root. Default is ".rootfolder" (str)
        :return: The path to the project root directory. (str)
        """
        # start with the given directory itself, or the directory containing the given file
        current_dir = os.path.abspath(current_file)
        if not os.path.isdir(current_dir):
            current_dir = os.path.dirname(current_dir)

        while current_dir != os.path.dirname(current_dir):  # stop when at filesystem root
            if marker in os.listdir(current_dir):
                return current_dir
            current_dir = os.path.dirname(current_dir)  # move one directory up

        raise FileNotFoundError(f"Project root with marker '{marker}' not found.")

    @staticmethod
    def add_selfies_to_df(df_input, smiles_col='SMILES', selfies_col='SELFIES', invalid="Invalid"):
        '''
        Add a new column to the dataframe with the SELFIES representation of the SMILES strings.
        :param df_input: input dataframe
        :param smiles_col: column name with SMILES strings
        :param selfies_col: column name for the new SELFIES column
        :param invalid: value for invalid SMILES strings
        :return: new dataframe with the SELFIES column added
        '''
        df = df_input.copy()
        selfies = []
        inv = 0
        for smiles in tqdm(df[smiles_col], desc='Adding SELFIES to the dataframe'):
            # selfies.append(sf.encoder(smiles))
            try:
                selfies.append(sf.encoder(smiles))
            except EncoderError as e:
                # handle the invalid SMILES case
                selfies.append(invalid)
                inv += 1

        df[selfies_col] = selfies
        print(f'Number of invalid SMILES: {inv}')

        return df