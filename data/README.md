# Data

Put the two UNSW-NB15 partitioned CSV files in this folder, with these exact names:

- `UNSW_NB15_training-set.csv` (175,341 rows)
- `UNSW_NB15_testing-set.csv` (82,332 rows)

Where to get them:

1. Official: the UNSW-NB15 page at https://research.unsw.edu.au/projects/unsw-nb15-dataset, then the download link, then the folder named "Training and Testing Sets".
2. Mirror: Kaggle has copies (search "UNSW-NB15"). Some mirrors swap the two file names. The training set is the one with 175,341 rows; `python -m src.train` warns you if they look swapped.

The CSVs are not committed to GitHub (see `.gitignore`).

Citation (the dataset's authors ask for it):
N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)," Military Communications and Information Systems Conference (MilCIS), IEEE, 2015.
