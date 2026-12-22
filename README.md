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

git clone https://github.com/mnielLab/TCRdenoise-1.0

cd TCRdenoise-1.0

pip install -r requirements.txt

**Requirements:**
- Python 3
- NumPy
- pandas
- Additional dependencies used by the clustering algorithm

## Input files

The tool requires three input files:

### 1. Input dataset (`--input`)

A CSV file containing the TCRs to be clustered.

Will be returned with the clustering results and binary labels for denoising (pred. binder = 1, pred. noise = 0 ) 

Example:

| name | validation |
|---|---|
| TCR_001 | 1 |
| TCR_002 | 0 |
| TCR_003 | 1 |
| background_001 | 0 |

**Requirements:**
- Each TCR must have a unique identifier.
- The TCR ID column cannot be missing or empty.
- If provided, the validation column must contain binary values (0 or 1).

### 2. Distance matrices (`--matrix1`, `--matrix2`)

Two precomputed distance matrices are required.

For example, these could represent distances calculated using TCRbase and TCRdist3.

### Example distance matrix

The distance matrices should be square and symmetric, with values normalized between 0 and 1 and zeros on the diagonal.

| | TCR_001 | TCR_002 | TCR_003 | background_001 | background_002 | background_003 |
|---|---|---|---|---|---|---|
| **TCR_001** | 0.00 | 0.23 | 0.67 | 0.81 | 0.42 | 0.95 |
| **TCR_002** | 0.23 | 0.00 | 0.38 | 0.74 | 0.56 | 0.89 |
| **TCR_003** | 0.67 | 0.38 | 0.00 | 0.91 | 0.63 | 0.77 |
| **background_001** | 0.81 | 0.74 | 0.91 | 0.00 | 0.35 | 0.58 |
| **background_002** | 0.42 | 0.56 | 0.63 | 0.35 | 0.00 | 0.46 |
| **background_003** | 0.95 | 0.89 | 0.77 | 0.58 | 0.46 | 0.00 |


**Requirements:**
- Matrices must be square.
- Row and column identifiers must correspond to the same TCRs.
- Matrices must contain numerical distance values.
- Distances must be nonnegative.
- Diagonal values must be zero.
- Matrices must be symmetric.
- The two matrices must contain matching TCR IDs.

**Important:** The order of TCR IDs must be consistent with the corresponding distance values and the input file.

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
| `-id`, `--tcr_id` | Yes | Column containing unique TCR IDs | |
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

This is the --input file with additional columns:
- "consensus" intersection of the two clustering solutions for each matrix (Binary)
- "matrix1" binary labels for matrix1's clustering solution 
- "matrix2" binary labels for matrix2's clustering solution 
- "matrix1_cluster_id" cluster labels for matrix1's clustering solution (-1 is pseudo cluster / pred noise ) 
- "matrix2_cluster_id" cluster labels for matrix2's clustering solution (-1 is pseudo cluster / pred noise ) 

When `--figures` is enabled, visualizations are generated, including:
- Silhouette score visualization.
- Graph representation of the final clustering.
- Venn diagram of consensus clustering

## Help

To see all available command-line options, run:

`python scp/clustering.py --help`

## Citation

If you use this tool in your research, please cite:

https://www.biorxiv.org/content/10.64898/2026.09.03.749070v1.article-info

## Contact

For questions, issues, or feature requests, please open an issue in this GitHub repository.
