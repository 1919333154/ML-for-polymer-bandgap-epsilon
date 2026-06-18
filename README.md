## Data Distribution & Access Instructions
To mitigate potential risks of unauthorized secondary redistribution of proprietary raw data, the complete original datasets are not packaged together with the source code. Two empty placeholder files, `smiles_eps.csv` and `smiles_bandgap.csv`, are retained in the repository to maintain code file structure integrity.

All datasets adopted in this research can be downloaded from two public open repositories:
1. PolyInfo: https://polymer.nims.go.jp/
2. Khazana: https://khazana.gatech.edu/dataset/

After completing dataset download, fill the retrieved raw data into `smiles_eps.csv` and `smiles_bandgap.csv` respectively. Once data filling is finished, execute the scripts sequentially following the numerical naming order of subfolders.

The notebook `Certificate_of_No_Data_Breach.ipynb` is provided for dataset domain validation, which verifies zero overlap between external evaluation data and the training dataset to eliminate data leakage risks.

In addition, large-size CSV raw data files are excluded from this repository to comply with GitHub file storage constraints (100 MB single-file size limit).