# TCRdenoise-1.0
An unsupervised similarity-based approach for denoising TCR-pMHC specificity data

Currently, this contains the data used in constructing and validating TCRdenoise.
TCRdenoise can be found as a web service at https://services.healthtech.dtu.dk/services/TCRdenoise-1.0/

This Python tool performs clustering of T-cell receptors (TCRs) using two precomputed distance matrices.

The tool allows users to:
- Denoise TCR sequences based on two distance matrices.
- Evaluate clustering across multiple thresholds.
- Optionally include binary validation labels.
- Generate figures showing silhouette scores and the final clustering.

## Installation

Clone the repository:

1. Download or clone this repository.
2. Install the required Python dependencies.
3. Run the clustering script from the command line.

**Requirements:**
- Python 3
- NumPy
- pandas
- Additional dependencies used by the clustering algorithm

## Input files

The tool requires three input files:

### 1. Input dataset (`--input`)

A CSV file containing the TCRs to be clustered.

Example:

| name | validation |
|---|---|
| TCR_001 | 1 |
| TCR_002 | 0 |
| TCR_003 | 1 |
| background_001 | 0 |

**Requirements:**
- Each TCR must have a unique identifier.
- TCR identifiers cannot be missing or empty.
- Identifiers must not contain leading or trailing whitespace, tabs, or newline characters.
- If provided, the validation column must contain binary values (0 or 1).

### 2. Distance matrices (`--matrix1`, `--matrix2`)

Two precomputed distance matrices are required.

For example, these could represent distances calculated using TCRbase and TCRdist3.

Example:

| | TCR_001 | TCR_002 | TCR_003 |
|---|---|---|---|
| TCR_001 | 0 | 12 | 25 |
| TCR_002 | 12 | 0 | 18 |
| TCR_003 | 25 | 18 | 0 |

**Requirements:**
- Matrices must be square.
- Row and column identifiers must correspond to the same TCRs.
- Matrices must contain numerical distance values.
- Distances must be nonnegative.
- Diagonal values must be zero.
- Matrices must be symmetric.
- The two matrices must contain matching TCR identifiers.

**Important:** The order of TCR identifiers must be consistent with the corresponding distance values.

## Usage

Run the tool from the command line:

`python clustering.py -i input.csv -m1 matrix1.csv -m2 matrix2.csv -o results.csv -id name`

Replace `clustering.py` with the actual script name.

### Command-line arguments

| Argument | Required | Description | Default |
|---|---|---|---|
| `-i`, `--input` | Yes | Input CSV containing TCR data | |
| `-m1`, `--matrix1` | Yes | First distance matrix | |
| `-m2`, `--matrix2` | Yes | Second distance matrix | |
| `-o`, `--output_path` | Yes | Output path for clustered dataset | |
| `-id`, `--tcr_id` | Yes | Column containing unique TCR identifiers | |
| `-v`, `--validation` | No | Column containing binary validation labels | None |
| `-bg`, `--background_pre` | No | Prefix identifying background TCRs | None |
| `-f`, `--figures` | No | Generate clustering figures | False |
| `-n`, `--thresholds` | No | Number of clustering thresholds | 200 |

### Example with optional arguments

`python clustering.py -i input.csv -m1 matrix1.csv -m2 matrix2.csv -o results.csv -id name -v validation -bg background_ -f -n 200`

This example:
1. Loads the input TCR dataset.
2. Loads two distance matrices.
3. Uses the `name` column to identify TCRs.
4. Uses the `validation` column for validation.
5. Identifies background TCRs using the prefix `background_`.
6. Evaluates 200 clustering thresholds.
7. Generates clustering figures.

## Output

The tool generates a clustered TCR dataset at the specified output path.

When `--figures` is enabled, additional visualizations are generated, including:
- Silhouette score visualization.
- Graph representation of the final clustering.

## Input validation

The tool checks input data to prevent common errors.

Examples include:
- Missing input files.
- Missing required columns.
- Duplicate TCR identifiers.
- Missing TCR identifiers.
- Invalid whitespace or newline characters in identifiers.
- Invalid binary validation labels.
- Incorrectly formatted distance matrices.
- Mismatched TCR identifiers between distance matrices.

If invalid input is detected, the tool stops and provides an error message describing the problem.

## Help

To see all available command-line options, run:

`python clustering.py --help`

## Citation

If you use this tool in your research, please cite:

[Add publication or repository citation when available.]

## Contact

For questions, issues, or feature requests, please open an issue in this GitHub repository.
