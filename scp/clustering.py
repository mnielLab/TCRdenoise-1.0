import pandas as pd
import numpy as np
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, MaxNLocator
from sklearn.metrics import silhouette_samples
#from sklearn.cluster import AgglomerativeClustering
import networkx as nx
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib_venn import venn2
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
import warnings

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i", "--input", type=Path, required=True, help="Input CSV file."
    )
    parser.add_argument(
        "-m1", "--matrix1", type=Path, required=True, help="First distance matrix (.csv or .npz)."
    )
    parser.add_argument(
        "-m2", "--matrix2", type=Path, required=True, help="Second distance matrix (.csv or .npz)."
    )
    parser.add_argument(
        "-o", "--output_path", type=Path, required=True, help="Output path for clustered dataset."
    )
    parser.add_argument(
        "-v", "--validation", type=str,  required=False,
        help="Name of column with validation metric (binary), e.g. 'validation'."
    )
    parser.add_argument(
        "-id", "--tcr_id", type=str,  required=True,
        help="Name of column with each TCRs unique id e.g. 'name'."
    )
    parser.add_argument(
        "-bg", "--background_pre", type=str,  required=False,
        help="the prefix of the backgroun TCRs in the 'tcr_id' column e.g. 'background_' "
    )
    parser.add_argument(
        "-f", "--figures", action="store_true",
        help="Pass this flag if you want to generate figures of the silhouette score and a graph representation of the final clustering."
    )
    parser.add_argument(
        "-n", "--thresholds", type=int, default=200,
        help="number of clustering threshold, default is 200."
    )
    return parser.parse_args()

# clustering and Silhouette functions:

def plot_metrics(threshold_information, threshold, silhouette, accumulation, input_stem, output_dir, mcc=None, pearson_r=None): #, pearson_rOP=None
    """Used to plot silhouette curve over the different distance thresholds, and if validation column is provided adds a matthew correlation coeffincientcy."""
    norm = Normalize(vmin=threshold_information[accumulation].min(), vmax=threshold_information[accumulation].max())
    colors = list(plt.cm.tab10.colors)
    fig, ax1 = plt.subplots(figsize=(10, 6), constrained_layout=True)
    fig.set_constrained_layout_pads(hspace=0.05, wspace=0.02)

    # --- Primary Axis (Silhouette & Singletons) ---
    ax1.plot(threshold_information[threshold], threshold_information[silhouette], 
             linestyle='--', color=colors[0], label="Silhouette")
    
    sc = ax1.scatter(threshold_information[threshold], threshold_information[silhouette], 
                     c=threshold_information[accumulation], cmap="viridis", norm=norm,
                     marker='s', label="Singleton size")

    ax1.set_xlabel("Distance threshold", fontsize=20)
    ax1.tick_params(axis="x", labelsize=20)

    ax1.set_ylabel('Silhouette', color=colors[0] if mcc else 'black', fontsize=20)
    #ax1.yaxis.set_major_locator(MultipleLocator(0.1))
    ax1.tick_params(axis="y", labelcolor=colors[0] if mcc else 'black', labelsize=20)
    
    cbar = fig.colorbar(sc, ax=ax1, pad=0.02)
    cbar.set_label("Singleton size", fontsize=20)
    cbar.ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    cbar.ax.tick_params(labelsize=20)
    # --- Secondary Axis (Conditional MCC Curve) ---
    if mcc is not None:
        ax2 = ax1.twinx()
        ax2.plot(threshold_information[threshold], threshold_information[mcc], 
                 linestyle='--', color=colors[1], label="MCC")
        #ax2.plot(threshold_information['threshold'], threshold_information['mcc_optimal'], 
        #                         linestyle='--', color=colors[3], label="MCC optimal")
        
        ax2.set_ylabel('MCC', color=colors[1], fontsize=20)
        ax2.yaxis.set_major_locator(MultipleLocator(0.1))
        ax2.tick_params(axis="y", labelcolor=colors[1], labelsize=20)
        
        # Combine legends from both axes
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        all_lines, all_labels = lines1 + lines2, labels1 + labels2

        title_str = f"r = {pearson_r:.3f}" #, r = {pearson_rOP:.3f}
        filename = f"{input_stem}_silhouette.png"
    else:
        # Only use ax1 legend
        all_lines, all_labels = ax1.get_legend_handles_labels()
        title_str = f""
        filename = f"{input_stem}_silhouette.png"

    # --- Universal Styling ---
    ax1.legend(all_lines, all_labels, loc="upper center", bbox_to_anchor=(0.5, -0.2), 
               ncol=min(len(all_labels), 3), frameon=False, fontsize=20)
    
    plt.title(title_str, fontsize=20, fontweight="bold")
    plt.grid(True)
    
    # Save and Cleanup
    plt.savefig(output_dir / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

def silhouette(labels, distances):
    """Calculates the silhouette score but by taking the accumalative score of the nodes in the cluster and leaving out the pseudocluster of singletons and/or background tcrs."""

    #silhouette score
    if np.unique(labels).size < 2:
        return 0.0
    
    silhouette_cluster = silhouette_samples(distances, labels, metric="precomputed")

    return silhouette_cluster[labels != -1].sum()

def cluster_sizes1(labels):
    """calculates the number and sizes of unique clusters generated"""
    # Remove singletons (-1)
    valid_labels = labels[labels != -1]
    if valid_labels.size == 0:
        return np.array([1])

    # Count frequencies per cluster ID / amount of TCRs in a cluster
    counts = np.bincount(valid_labels)
    cluster_sizes = counts[counts > 0]

    # Unique cluster sizes
    unique_sizes = np.sort(np.unique(cluster_sizes))
    if unique_sizes.size > 1:
        return unique_sizes[:-1]

    return np.array([1])

def get_graph(df, matrix, threshold, cluster_col = "clustering_solution", validation_col=None):
    
    """Makes a graph from the distance matrix at a certain threshold, used for illustrating the clustering solution"""
    G = nx.Graph()
    
    df[cluster_col] = df[cluster_col].astype(int)

    # Add nodes
    for node in matrix.index:
        cluster = df.loc[node, cluster_col]

        if validation_col is not None and validation_col in df.columns:
            
            validation = int(df.loc[node, validation_col])

            G.add_node(
                node,
                cluster=cluster,
                validation=validation,
            )
        else:
            G.add_node(
                node,
                cluster=cluster,
            )

    # Add edges where distance < threshold
    mat_values = matrix.values
    nodes = list(matrix.index)
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if mat_values[i, j] < threshold:
                G.add_edge(nodes[i], nodes[j])


    return G

def plot_graph(G, output, input_stem, threshold, singleton_size, cluster_col="clustering_solution", validation=None, df_final=None, prefix=None):
    """plot the graph generated with colourings from agglomerative clusterings solutions and with the option of having the node lines that illustated wethere or not the tcr is a validated binder."""
    
    # Remove "background" TCRs if prefix is provided
    if prefix is not None:
        nodes_to_remove = [n for n in G.nodes() if str(n).startswith(prefix)]
        G.remove_nodes_from(nodes_to_remove)
    
    # Safty check for empty graph after removing background nodes
    if G.number_of_nodes() == 0:
        print(f"Warning: All nodes filtered out by prefix '{prefix}' for {input_stem}.")
        return
    

    # Compute positions and assign cluster colors (Common to both)
    pos = nx.spring_layout(G, seed=11)
    clusters = nx.get_node_attributes(G, "cluster")    

    if df_final is not None and cluster_col in df_final.columns:
        unique_clusters = sorted(df_final[cluster_col].unique())
    else:
        unique_clusters = sorted(set(clusters.values()))
    
    cmap = plt.cm.tab20b
    cluster_to_color = {
        c: "lightgray" if c == -1 else cmap(i % 20)
        for i, c in enumerate(unique_clusters)
    }
    node_colors = [cluster_to_color[clusters[n]] for n in G.nodes()]

    # Build cluster size dictionary if df_final is provided (Function 2 style)
    cluster_sizes_dict = {}
    if df_final is not None and prefix is not None:
        
        mask = ~df_final.index.str.startswith(prefix)
        if cluster_col in df_final.columns:
            cluster_sizes_dict = df_final.loc[mask, cluster_col].value_counts().to_dict()

    node_sizes = [80] * G.number_of_nodes()
    

    # Initialize the plot
    plt.figure(figsize=(7, 7))
    nx.draw_networkx_edges(G, pos, alpha=0.3, width=0.5)


    if validation is not None:
        # --- FUNCTION 1 PATHWAY (Validation active) ---

        validated = nx.get_node_attributes(G, 'validation')
        node_borders = ["black" if validated.get(n) in [1, 1.0] else "none" for n in G.nodes()]
        
        # Draw nodes with conditional validation borders
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, edgecolors=node_borders, linewidths=0.5) #label=labels_to_show,

        # Build legend with Binder/Non-binder markers
        cluster_legend = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=cluster_to_color[c], markersize=6, label=f"Cluster {c} (n={cluster_sizes_dict.get(c, 0)})")
            for c in unique_clusters
        ]
        validation_legend = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="black", markersize=6, label="Binder"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="none", markersize=6, label="Non-binder"),
        ]
        legend_handles = cluster_legend + validation_legend
        
        # Title and Filename styling for validation
        mcc_score = mcc(df_final, cluster_col, "validation")


        plt.title(f"Threshold={threshold:.4f}, singleton size: {singleton_size}, mcc: {mcc_score}")
        save_path = output / f"{input_stem}_graph.png"

    else:
        # --- FUNCTION 2 PATHWAY (No validation) ---
        # Solid uniform borders
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, edgecolors='k', linewidths=0.3) #label=labels_to_show,

        # Build legend with sample counts (n=X)
        legend_handles = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=cluster_to_color[c], markersize=6, label=f"Cluster {c} (n={cluster_sizes_dict.get(c, 0)})")
            for c in unique_clusters
        ]
        
        # Title and Filename styling for standard clusters
       
        plt.title(f"Threshold: {threshold:.4f}, singleton size: {singleton_size}")
        save_path = output / f"{input_stem}_graph.png"

    # 5. Finalize and save layout (Common to both)
    plt.legend(
        handles=legend_handles,
        bbox_to_anchor=(1.05, 1),
        loc="upper left",
        frameon=False
    )
    plt.axis('off')
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def compute_mcc(labels, actual_pos, actual_neg, eval_mask):
    """Calculates MCC"""
    # Slice cluster labels to match the pre-filtered evaluation set
    eval_labels = labels[eval_mask]

    # Predictions
    pred_pos = eval_labels != -1
    pred_neg = eval_labels == -1

    # Confusion matrix components (fast bitwise AND counts)
    tp = np.count_nonzero(actual_pos & pred_pos)
    tn = np.count_nonzero(actual_neg & pred_neg)
    fp = np.count_nonzero(actual_neg & pred_pos)
    fn = np.count_nonzero(actual_pos & pred_neg)

    # Matthews Correlation Coefficient
    num = (tp * tn) - (fp * fn)
    den = np.sqrt(
        float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    )  # float cast prevents integer overflow

    return num / den if den > 0 else 0.0

def mcc(df_meta, cluster_col, val_col, prefix=None):
    """MCC calculation components
     val_col == 1: Ground Truth Positive
     val_col == 0: Ground Truth Negative
     cluster_col != -1: Predicted Positive
     cluster_col == -1: Predicted Negative"""

    if prefix is not None:
        mask = ~df_meta.index.str.startswith(prefix)
        df_meta = df_meta.loc[mask]

    actual_pos = (df_meta[val_col] == 1)
    actual_neg = (df_meta[val_col] == 0)
    pred_pos   = (df_meta[cluster_col] != -1)
    pred_neg   = (df_meta[cluster_col] == -1)

    tp = (actual_pos & pred_pos).sum()
    tn = (actual_neg & pred_neg).sum()
    fp = (actual_neg & pred_pos).sum()
    fn = (actual_pos & pred_neg).sum()

    mcc_num = (tp * tn) - (fp * fn)
    mcc_deno = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))**0.5
    
    return mcc_num / mcc_deno if mcc_deno > 0 else 0

#Consensus functions
def get_singletons_identifiers(df, cluster_col, identifier):
    mask = df[cluster_col].fillna(-1) == -1
    return set(df.loc[mask, identifier])

def build_annotation_table(df, TCRbase_column, TCRdist_column, identifier):

    singleton_ids = {
        "matrix1":   get_singletons_identifiers(df,   TCRbase_column, identifier),
        "matrix2":    get_singletons_identifiers(df,    TCRdist_column, identifier),
    }

    for method, ids in singleton_ids.items():
        # True if clustered, False if singleton
        df[f"{method}"] = ~df[identifier].isin(ids) 


    # Assign to df by aligning on identifier
    df["Consensus"] = ((df["matrix1"] + df["matrix2"]) > 1).astype(int)
    df["matrix1"] = df["matrix1"].astype(int)
    df["matrix2"] = df["matrix2"].astype(int)
    return df

VENN_REGIONS_cluster = {
    "10": {"matrix2": True,  "matrix1": False},
    "01": {"matrix2": False, "matrix1": True},
    "11": {"matrix2": True,  "matrix1": True},
}

VENN_REGIONS_singleton = {
    "10": {"matrix2": False,   "matrix1": True},
    "01": {"matrix2": True,    "matrix1": False},
    "11": {"matrix2": False,   "matrix1": False},
}

def plot_venn_generic(df, region_definitions, title, filename, output):
    values = {}

    for region_id, conditions in region_definitions.items():
        subset = df.copy()
        for col, val in conditions.items():
            subset = subset[subset[col] == val]
        values[region_id] = len(subset)

    plt.figure(figsize=(8, 6))
    v = venn2(
        subsets=(1, 1, 1,),
        set_labels=("TCRdist", "TCRbase"),
        alpha=0.5
    )

    for region_id, value in values.items():
        label = v.get_label_by_id(region_id)
        if label is not None:
            label.set_text(str(int(value)))


    plt.title(title)
    plt.tight_layout()
    plt.savefig(output / filename)
    plt.close()

#Asserting inpupt:
def load_matrix(path):
    path = Path(path)

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, index_col=0)

        ids = df.index.to_numpy(dtype=str)
        column_ids = df.columns.to_numpy(dtype=str)

        if not np.array_equal(ids, column_ids):
            raise ValueError(
                f"{path}: Row and column IDs must match "
                "and appear in the same order."
            )

        matrix = df.to_numpy(dtype=float)

    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            matrix = data["distances"]
            ids = data["ids"].astype(str)

    else:
        raise ValueError(
            f"Unsupported matrix format: {path.suffix}. "
            "Use .csv or .npz."
        )

    return matrix, ids

def validate_matrix(matrix, ids, name):

    if matrix.ndim != 2:
        raise ValueError(f"{name}: Matrix must be 2D.")

    if matrix.shape != (len(ids), len(ids)):
        raise ValueError(
            f"{name}: Matrix dimensions do not match IDs."
        )

    if len(np.unique(ids)) != len(ids):
        raise ValueError(
            f"{name}: Duplicate TCR IDs detected."
        )

    if not np.issubdtype(matrix.dtype, np.number):
        raise ValueError(
            f"{name}: Matrix must contain numeric values."
        )

    if not np.isfinite(matrix).all():
        raise ValueError(
            f"{name}: Matrix contains NaN or infinity."
        )

    if np.any(matrix < 0):
        raise ValueError(
            f"{name}: Negative distances detected."
        )

    if not np.allclose(matrix, matrix.T):
        raise ValueError(
            f"{name}: Distance matrix is not symmetric."
        )

    if not np.allclose(np.diag(matrix), 0):
        raise ValueError(
            f"{name}: Diagonal must contain zeros."
        )

def validate_input(df, args):

    # Check TCR ID column
    if args.tcr_id not in df.columns:
        raise ValueError(
            f"TCR ID column '{args.tcr_id}' not found."
        )

    # Check missing IDs
    if df[args.tcr_id].isna().any():
        raise ValueError(
            "TCR ID column contains missing values."
        )

    # Check duplicate IDs
    if df[args.tcr_id].duplicated().any():
        raise ValueError(
            "TCR ID column contains duplicate values."
        )

    ids = df[args.tcr_id]
    invalid = ~ids.astype(str).str.fullmatch(
        r"[A-Za-z0-9_.-]+"
    )
    if invalid.any():
        examples = ids[invalid].head(5).tolist()

        raise ValueError(
            f"Invalid TCR IDs in column '{args.tcr_id}'. "
            "IDs may only contain letters, numbers, "
            "underscores, hyphens, and periods. "
            f"Examples: {examples}"
        )
    if ids.str.strip().eq("").any():
        raise ValueError(
            f"Column '{args.tcr_id}' contains empty TCR IDs."
        )

    invalid_whitespace = ids.ne(ids.str.strip())

    # Check tabs and newline characters anywhere in IDs
    invalid_control = ids.str.contains(r"[\t\n\r]", regex=True)

    invalid = invalid_whitespace | invalid_control

    if invalid.any():
        examples = ids[invalid].head(5).tolist()

        raise ValueError(
            f"Invalid TCR IDs in column '{args.tcr_id}'. "
            "IDs must not contain leading/trailing whitespace, "
            "tabs, or newline characters. "
            f"Invalid IDs: {examples}"
        )
    
    # Check validation column
    if args.validation is not None:

        if args.validation not in df.columns:
            raise ValueError(
                f"Validation column '{args.validation}' not found."
            )

        if not df[args.validation].isin([0, 1, -1]).all():
            raise ValueError(
                "Validation column must contain only 0 and 1."
            )

    # Check background prefix
    if args.background_pre is not None:

        matches = (
            df[args.tcr_id]
            .astype(str)
            .str.startswith(args.background_pre)
        )

        if not matches.any():
            raise ValueError(
                f"No TCR IDs start with "
                f"'{args.background_pre}'."
            )


def main():
    args = parse_args()
    # Parameters that is file type dependet.
    # Adjust these based on your data and TCRAlign settings
    identifier = args.tcr_id
    val = args.validation
    thresholds = args.thresholds
    background_prefix = args.background_pre
    peptide = args.input.stem.split("_")[0] # For naming outputs should be epitope name
    information = []
    method_cols = ["matrix1", "matrix2"]

    if args.thresholds > 1000:
        warnings.warn(
            "A large number of thresholds may increase runtime."
        )

    if args.validation is None:
        warnings.warn(
            "No validation column provided. "
            "Validation-based analyses will be skipped."
        )

    ##############################################
    # Output directories
    ##############################################
    output_dir = args.output_path
    output_dir.mkdir(parents=True, exist_ok=True)
    output_consensus = output_dir / "solution"
    output_consensus.mkdir(parents=True, exist_ok=True)

    if args.figures:
        output_plots = output_dir / "silhouette"
        output_plots.mkdir(parents=True, exist_ok=True)
        output_graph = output_dir / f"graph"
        output_graph.mkdir(parents=True, exist_ok=True)
        output_figures = output_dir / "venn_diagrams"  
        output_figures.mkdir(parents=True, exist_ok=True)





    # Load original dataframe
    df = pd.read_csv(args.input)
    validate_input(df, args)
    df = df.set_index(identifier)

    ##############################################
    # TCRbase
    ##############################################

    base_distances, ids1 = load_matrix(args.matrix1)
    print("Matrix type:", type(base_distances))
    print("Matrix shape:", base_distances.shape)
    validate_matrix(base_distances, ids1, args.matrix1)

    # Scale the distance matrix to 0-1 range
    #scaling values
    global_min = base_distances.min()
    global_max = base_distances.max()

    # Normalize globally (this preserves the relative structure and symmetry)
    base_distances = (base_distances - global_min) / (global_max - global_min)
    base_distances = pd.DataFrame(base_distances, index=df.index, columns=df.index).copy()

    ##############################################
    # TCRdist3
    ##############################################

    dist_distances, ids2 = load_matrix(args.matrix2)
    validate_matrix(dist_distances, ids2, args.matrix2)

    #scaling values
    global_min = dist_distances.min()
    global_max = dist_distances.max()

    # Normalize globally (this preserves the relative structure and symmetry)
    dist_distances = (dist_distances - global_min) / (global_max - global_min)
    dist_distances = pd.DataFrame(dist_distances, index=df.index, columns=df.index).copy()


    if set(base_distances.index) != set(dist_distances.index):
        raise ValueError(
            "Distance matrices contain different TCR IDs."
        )

    dist_distances = dist_distances.loc[base_distances.index, base_distances.index]

    ##############################################
    # validation check
    ##############################################
    has_val_col = val in df.columns

    # validation column for quick calculation (numpy):
    if has_val_col:
        valid_mask = df[val].notna().values

        if background_prefix is not None:
            non_bg_mask = ~df.index.str.startswith(background_prefix)
            eval_mask = valid_mask & non_bg_mask
        else:
            eval_mask = valid_mask


        actual_pos = (df.loc[eval_mask, val] == 1).values
        actual_neg = ~actual_pos

    ##############################################
    # Clustering
    ##############################################
    
    # Filter background sequences, so they don't interfere witht the clustering.
    dist_distances = dist_distances.loc[df.index, df.index]
    base_distances = base_distances.loc[df.index, df.index]
    if background_prefix: 
        mask_base = ~base_distances.index.str.startswith(background_prefix) 
        base_distances_filtered = base_distances.loc[mask_base, mask_base] 

        mask_dist = ~dist_distances.index.str.startswith(background_prefix)
        dist_distances_filtered = dist_distances.loc[mask_dist, mask_dist] 
    else: 
        base_distances_filtered = base_distances
        dist_distances_filtered = dist_distances

    filtered_index_base = base_distances_filtered.index 
    filtered_index_dist = dist_distances_filtered.index 

    # single-linkage hierarchy 
    base_hierarchy = linkage(
        squareform(base_distances_filtered.values, checks=False),
        method="single"
    )

    dist_hierarchy = linkage(
        squareform(dist_distances_filtered.values, checks=False),
        method="single"
    )

    ##############################################
    # thresholds
    ##############################################
    # keep only 200 thresholds:
    log_percentiles = np.geomspace(1e-4, 1, thresholds)

    # Extract upper triangular values (pairwise distances)
    base_upper = base_distances_filtered.values[np.triu_indices_from(base_distances_filtered, k=1)]
    dist_upper = dist_distances_filtered.values[np.triu_indices_from(dist_distances_filtered, k=1)]

    # Compute quantile thresholds
    base_thresholds = np.quantile(base_upper, log_percentiles)
    dist_thresholds = np.quantile(dist_upper, log_percentiles)

    ##############################################
    # preparation before silhouette.
    ##############################################
    
    # Convert reference indices/keys to boolean masks or flat array references
    N_base = len(base_distances.index)
    N_dist = len(dist_distances.index)

    # Create index mapping arrays for base and dist matrices
    base_filtered_mask = base_distances.index.isin(filtered_index_base)
    dist_filtered_mask = dist_distances.index.isin(filtered_index_dist)

    # Filling array with -1 
    b_arr_template = np.full(N_base, -1, dtype=np.int32)
    d_arr_template = np.full(N_dist, -1, dtype=np.int32)

    #storage of clustering labels:
    base_clusters_by_thresh = {}
    dist_clusters_by_thresh = {}

    ##############################################
    # Silhouette
    ##############################################

    for b_threshold, d_threshold in zip(base_thresholds, dist_thresholds):
        b_cluster_col = f"cluster_{b_threshold}"
        d_cluster_col = f"cluster_{d_threshold}"

        # Generate raw labels as 1D numpy arrays
        base_labels = fcluster(base_hierarchy, t=b_threshold- 1e-12, criterion="distance")
        dist_labels = fcluster(dist_hierarchy, t=d_threshold- 1e-12, criterion="distance")

        # Pre-fill base label arrays (-1 default for background)
        base_arr = b_arr_template.copy()
        dist_arr = d_arr_template.copy()

        #assigning clustering labels
        base_arr[base_filtered_mask] = base_labels
        dist_arr[dist_filtered_mask] = dist_labels

        base_valid_mask = base_arr > 0
        dist_valid_mask = dist_arr > 0

        base_counts = np.bincount(base_arr[base_valid_mask])
        dist_counts = np.bincount(dist_arr[dist_valid_mask])

        # Find singleton cluster IDs (size <= 1)
        base_singletons = np.where((base_counts <= 1) & (base_counts > 0))[0]
        dist_singletons = np.where((dist_counts <= 1) & (dist_counts > 0))[0]

        # Mask singletons out to -1 - pseudo cluster
        if base_singletons.size > 0:
            base_arr[np.isin(base_arr, base_singletons)] = -1
        if dist_singletons.size > 0:
            dist_arr[np.isin(dist_arr, dist_singletons)] = -1

        # Store integer arrays in dict
        base_clusters_by_thresh[b_threshold] = base_arr.copy()
        dist_clusters_by_thresh[d_threshold] = dist_arr.copy()

        base_silhouette_init = silhouette(base_arr, base_distances)
        dist_silhouette_init = silhouette(dist_arr, dist_distances)

        base_mcc_score = (compute_mcc(base_arr, actual_pos, actual_neg, eval_mask) if has_val_col else None)
        dist_mcc_score = (compute_mcc(dist_arr, actual_pos, actual_neg, eval_mask) if has_val_col else None)
        
        coverage = []
        coverage.append({'b_threshold':b_threshold,
                        'd_threshold':d_threshold,
                        'singleton_s': 1,
                        'b_silhouette_cov': base_silhouette_init,
                        'b_mcc': base_mcc_score,
                        'd_silhouette_cov': dist_silhouette_init,
                        'd_mcc': dist_mcc_score,
                        })

        ##############################################
        # cluster size search for optimal silhouette
        ##############################################

        # Find the size of clusters
        base_sizes = cluster_sizes1(base_arr)
        dist_sizes = cluster_sizes1(dist_arr)

        sizes = np.sort(np.unique(np.concatenate([base_sizes, dist_sizes])))
    
       
        # Finding the optimal silhouette dependet on the cluster sized assigend to the pseudo cluster -1
        for s in sizes:
            b_temp = base_arr.copy()
            d_temp = dist_arr.copy()

            # Identify clusters under size limit 's'
            b_sing_s = np.where((base_counts <= s) & (base_counts > 0))[0]
            d_sing_s = np.where((dist_counts <= s) & (dist_counts > 0))[0]

            # move clusters to pseudo cluster
            if b_sing_s.size > 0:
                b_temp[np.isin(b_temp, b_sing_s)] = -1
            if d_sing_s.size > 0:
                d_temp[np.isin(d_temp, d_sing_s)] = -1

            # calculate silhouette
            base_silhouette_tmp = silhouette(b_temp, base_distances)
            dist_silhouette_tmp = silhouette(d_temp, dist_distances)
            
            # calculate mcc
            base_mcc_tmp = (compute_mcc(b_temp, actual_pos, actual_neg, eval_mask) if has_val_col else None)
            dist_mcc_tmp = (compute_mcc(d_temp, actual_pos, actual_neg, eval_mask) if has_val_col else None)
            
            # store values  
            coverage.append({'b_threshold':b_threshold,
                            'd_threshold':d_threshold,
                            'singleton_s': s,
                            'b_silhouette_cov': base_silhouette_tmp,
                            'b_mcc': base_mcc_tmp,
                            'd_silhouette_cov': dist_silhouette_tmp,
                            'd_mcc': dist_mcc_tmp,
                            })


        # Silhouette and singleton size arrays:
        b_sil_arr = np.array([c["b_silhouette_cov"] for c in coverage])
        d_sil_arr = np.array([c["d_silhouette_cov"] for c in coverage])
        s_arr = np.array([c["singleton_s"] for c in coverage])

        # index for the best/highest silhouette
        best_b_idx = np.argmax(b_sil_arr)
        best_d_idx = np.argmax(d_sil_arr)

        ##############################################
        # finding the silhouette scores close to the highest score but with less data removed:
        ##############################################

        # finding the threhold for minimum silhouette score as the best:
        b_thresh_val = 0.95 * b_sil_arr[best_b_idx]
        d_thresh_val = 0.95 * d_sil_arr[best_d_idx]

        # mask of which silhouette score are within the minimum.
        b_robust_mask = b_sil_arr >= b_thresh_val
        d_robust_mask = d_sil_arr >= d_thresh_val

        # Min singleton size within robust mask
        best_b_robust_idx = (
            np.argmin(np.where(b_robust_mask, s_arr, np.inf))
            if np.any(b_robust_mask)
            else best_b_idx
        )
        best_d_robust_idx = (
            np.argmin(np.where(d_robust_mask, s_arr, np.inf))
            if np.any(d_robust_mask)
            else best_d_idx
        )
        
        # store information. 
        information.append({"b_threshold":b_threshold,
                        "b_cluster_column": b_cluster_col,
                        "b_silhouette": b_sil_arr[best_b_idx],
                        "b_singleton_size": s_arr[best_b_idx],
                        "b_mcc": coverage[best_b_idx]["b_mcc"],
                        "b_singleton_size95": s_arr[best_b_robust_idx],
                        
                        "d_threshold":d_threshold,
                        "d_cluster_column": d_cluster_col,
                        "d_silhouette": d_sil_arr[best_d_idx],
                        "d_singleton_size": s_arr[best_d_idx],
                        "d_mcc": coverage[best_d_idx]["d_mcc"],
                        "d_singleton_size95": s_arr[best_d_robust_idx],
                        })

    information_df = pd.DataFrame(information) 

    #finding the optimal clustering solution
    b_best_silhoutte_solution = information_df.loc[information_df['b_silhouette'].idxmax()]  #finding optimal soultion per silhouette score
    d_best_silhoutte_solution = information_df.loc[information_df['d_silhouette'].idxmax()]

    # assigning optimal clustering solution column and its corresponding singleton size.
    b_opt_threshold = b_best_silhoutte_solution["b_threshold"]
    d_opt_threshold = d_best_silhoutte_solution["d_threshold"]
    b_size95 = b_best_silhoutte_solution["b_singleton_size95"]
    d_size95 = d_best_silhoutte_solution["d_singleton_size95"]

    # optimal clustering solution:
    opt_b_arr = base_clusters_by_thresh[b_opt_threshold]
    opt_d_arr = dist_clusters_by_thresh[d_opt_threshold]

    # clusters:
    b_clusters = pd.Series(-1, index=df.index, dtype=np.int32)
    d_clusters = pd.Series(-1, index=df.index, dtype=np.int32)

    b_clusters.loc[base_distances.index] = opt_b_arr
    d_clusters.loc[dist_distances.index] = opt_d_arr

    # assigne to final df
    b_df_final = df.copy()
    d_df_final = df.copy()
    b_df_final["matrix1_cluster_id"] = b_clusters
    d_df_final["matrix2_cluster_id"] = d_clusters
        
    # singleton filtering:
    b_cluster_sizes = b_df_final["matrix1_cluster_id"].value_counts()
    d_cluster_sizes = d_df_final["matrix2_cluster_id"].value_counts()

    b_singletons95 = b_cluster_sizes[b_cluster_sizes <= b_size95].index
    d_singletons95 = d_cluster_sizes[d_cluster_sizes <= d_size95].index

    b_df_final.loc[b_df_final["matrix1_cluster_id"].isin(b_singletons95), "matrix1_cluster_id"] = -1
    d_df_final.loc[d_df_final["matrix2_cluster_id"].isin(d_singletons95),"matrix2_cluster_id"] = -1
        
    if background_prefix is not None:
       #remove background sequences from the dataframe
       b_df_final = b_df_final[~b_df_final.index.str.startswith(background_prefix)] 
       d_df_final = d_df_final[~d_df_final.index.str.startswith(background_prefix)] 

    #Generate plot of the optimal clustering solution
    if args.figures:
        if has_val_col:
            #TCRbase figures:
            g = get_graph(b_df_final, base_distances_filtered, b_best_silhoutte_solution['b_threshold'], cluster_col="matrix1_cluster_id",validation_col=val)
            plot_graph(g, output_graph, f"{peptide}_matrix1", b_best_silhoutte_solution['b_threshold'], b_size95,  cluster_col="matrix1_cluster_id", validation=val, df_final=b_df_final, prefix=background_prefix if background_prefix else None)
            pearson_r = np.corrcoef(information_df['b_silhouette'], information_df['b_mcc'])[0,1]
            plot_metrics(threshold_information=information_df, threshold="b_threshold", silhouette="b_silhouette", accumulation="b_singleton_size", input_stem=f"{peptide}_matrix1", output_dir=output_plots, mcc="b_mcc", pearson_r=pearson_r) #, pearson_rOP=pearson_rOP
            #TCRdist3 figures:
            g = get_graph(d_df_final, dist_distances_filtered, d_best_silhoutte_solution['d_threshold'], cluster_col="matrix2_cluster_id", validation_col=val)
            plot_graph(g, output_graph, f"{peptide}_matrix2", d_best_silhoutte_solution['d_threshold'], d_size95, cluster_col="matrix2_cluster_id", validation=val, df_final=d_df_final, prefix=background_prefix if background_prefix else None)
            pearson_r = np.corrcoef(information_df['d_silhouette'], information_df['d_mcc'])[0,1]
            plot_metrics(threshold_information=information_df, threshold="d_threshold",  silhouette="d_silhouette", accumulation="d_singleton_size", input_stem=f"{peptide}_matrix2", output_dir=output_plots, mcc="d_mcc", pearson_r=pearson_r) #, pearson_rOP=pearson_rOP
        
        else:
            #TCRbase figures:
            g = get_graph(b_df_final, base_distances_filtered, b_best_silhoutte_solution['b_threshold'], cluster_col="matrix1_cluster_id")
            plot_graph(g, output_graph, f"{peptide}_matrix1", b_best_silhoutte_solution['b_threshold'], b_size95, cluster_col="matrix1_cluster_id", df_final=b_df_final, prefix=background_prefix if background_prefix else None)
            plot_metrics(information_df, "b_threshold", "b_silhouette", "b_singleton_size", f"{peptide}_matrix1", output_plots)
            #TCRdist3 figures:
            g = get_graph(d_df_final, dist_distances_filtered, d_best_silhoutte_solution['d_threshold'], cluster_col="matrix2_cluster_id")
            plot_graph(g, output_graph, f"{peptide}_matrix2", d_best_silhoutte_solution['d_threshold'], d_size95, cluster_col="matrix2_cluster_id", df_final=d_df_final, prefix=background_prefix if background_prefix else None)
            plot_metrics(information_df, "d_threshold", "d_silhouette", "d_singleton_size", f"{peptide}_matrix2", output_plots)

    # Merging the two clustering solutions into one dataframe
    merged_df = b_df_final.merge(d_df_final[['matrix2_cluster_id']], left_index=True, right_index=True)
    merged_df = merged_df.reset_index(names=identifier)

    # Calculate the consensus between the two methods TCRbase and TCRdist
    df_consensus = build_annotation_table(merged_df, "matrix1_cluster_id", "matrix2_cluster_id", identifier)


    # subsetting by whether the TCR is a singleton or not for venn diagram plotting
    nonsingleton_df = df_consensus[df_consensus[method_cols].any(axis=1)].copy()
    singleton_df = df_consensus[~df_consensus[method_cols].all(axis=1)].copy()

    #plotting venn diagrams
    if args.figures:
        plot_venn_generic( singleton_df, VENN_REGIONS_singleton, f"{peptide}: Noise Consensus", f"{peptide}_noise_counts.png", output_figures)
        plot_venn_generic( nonsingleton_df, VENN_REGIONS_cluster, f"{peptide}: clustered Consensus", f"{peptide}_nonsingleton_counts.png", output_figures)

    # saving the consensus dataframe
    df_consensus.to_csv(output_consensus / f"{peptide}_consensus.csv", index=False)





if __name__ == "__main__":
    main()
