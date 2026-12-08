# Bank Marketing Data Cleaner

## What this project does

Think of the program as a small cleaning machine:

1. It opens the original customer file.
2. It checks that the column names are correct.
3. It tidies text and checks number columns.
4. It removes one column that would give away information from the future.
5. It saves a clean copy in a new folder.

It does **not** train a model, make charts, or split the data into `X` and `y`.
The answer column, `y`, stays in the same table as the other columns.

## What happens to the columns?

The original file has 21 columns. The cleaned file has 20 because `duration`
is removed. All other columns stay.

| Column | Simple meaning | What the cleaner does |
| --- | --- | --- |
| `age` | Customer's age | Keeps it as a number |
| `job` | Customer's job type | Removes extra spaces and uses lowercase |
| `marital` | Marital status | Removes extra spaces and uses lowercase |
| `education` | Education level | Removes extra spaces and uses lowercase |
| `default` | Whether the customer has credit in default | Keeps values such as `yes`, `no`, and `unknown` |
| `housing` | Whether the customer has a housing loan | Keeps values such as `yes`, `no`, and `unknown` |
| `loan` | Whether the customer has a personal loan | Keeps values such as `yes`, `no`, and `unknown` |
| `contact` | How the customer was contacted | Removes extra spaces and uses lowercase |
| `month` | Month of contact | Removes extra spaces and uses lowercase |
| `day_of_week` | Day of contact | Removes extra spaces and uses lowercase |
| `duration` | Length of the call, in seconds | **Removed** because it is only known after the call |
| `campaign` | Contacts made during this campaign | Keeps it as a number |
| `pdays` | Days since contact in an earlier campaign | Keeps it as a number; `999` stays as the dataset's special value |
| `previous` | Contacts made before this campaign | Keeps it as a number |
| `poutcome` | Result of an earlier campaign | Removes extra spaces and uses lowercase |
| `emp.var.rate` | Employment-change measure | Keeps it as a number |
| `cons.price.idx` | Consumer price measure | Keeps it as a number |
| `cons.conf.idx` | Consumer confidence measure | Keeps it as a number |
| `euribor3m` | Three-month interest-rate measure | Keeps it as a number |
| `nr.employed` | Employment-level measure | Keeps it as a number |
| `y` | Whether the customer subscribed: `yes` or `no` | Keeps it in the table; checks that it is `yes` or `no` |

### Why is `duration` removed?

The goal is to make a prediction before making a call. At that time, nobody
knows how long the call will last. Using `duration` would be like peeking at
the answer before taking a test. The cleaner removes it to avoid that
information leak.

## What else gets cleaned?

- Text is trimmed, so extra spaces at the beginning or end are removed.
- Text is made lowercase, so `Admin.` and ` admin. ` become `admin.`.
- Empty text and `?` are marked as missing values.
- The word `unknown` stays as `unknown`; it is not erased.
- Number columns are checked and converted to numbers. If a value cannot be
  understood as a number, the program stops and records an error.
- The cleaner does not guess missing values, turn categories into codes, or
  scale numbers. Those steps must be fitted using training data later, after a
  train/test split, to avoid leakage.
- The original file is not changed.

## Where are the files?

- Original data: `data/raw/bank.csv`
- Cleaned data: `data/processed/bank_clean.csv`
- Error-only log: `logs/errors.log`
- Column names and file paths: `src/config.py`
- Reading and checking the CSV: `src/data_loader.py`
- Cleaning and saving the CSV: `src/preprocessing.py`
- Program starting point: `main.py`
- Small checks for the cleaner: `tests/test_preprocessing.py`

The cleaner reads and writes semicolon-separated CSV files. The cleaned file
contains the original 41,188 rows, the `y` column, and 20 columns in total.

## How to run it on Windows

Open PowerShell and run:

```powershell
cd D:\titanic\bank_marketing_ml_project
python -m pip install pandas
python main.py
```

When it finishes, look for `data\processed\bank_clean.csv`.

To run the small tests:

```powershell
python -m unittest discover -s tests -p "test_preprocessing.py"
```

## What gets written to the log?

Only errors are written to `logs/errors.log`. The log does not contain customer
rows or the customer's data. A successful run does not add a success message
to the log.