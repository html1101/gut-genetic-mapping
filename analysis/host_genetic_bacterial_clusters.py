"""Cluster OTUs by shared significant host-associated genomic regions."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform


TAXONOMIC_RANKS = ("Genus", "Family", "Order", "Class", "Phylum")
TAXONOMY_FILE = "otu_tax_table_f2_core.csv"
SIGNIFICANT_HITS_FILE = "figure_2_significant_snps.csv"
DEFAULT_PERMUTATIONS = 10_000
RANDOM_SEED = 20_261_201


def load_inputs(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load association hits and the OTU-to-taxonomy lookup table."""
    root = Path(root)
    hits_path = root / "results" / SIGNIFICANT_HITS_FILE
    taxonomy_path = root / "reference_code" / "Data" / "phenotypes" / TAXONOMY_FILE
    if not hits_path.is_file():
        raise FileNotFoundError(f"Association results not found: {hits_path}")
    if not taxonomy_path.is_file():
        raise FileNotFoundError(f"OTU taxonomy table not found: {taxonomy_path}")

    hits = pd.read_csv(hits_path)
    taxonomy = pd.read_csv(taxonomy_path, sep=";", index_col=0)
    taxonomy.index = taxonomy.index.astype(str)
    taxonomy = taxonomy.loc[:, list(TAXONOMIC_RANKS)]
    if not taxonomy.index.is_unique:
        raise ValueError("OTU taxonomy table has duplicate feature IDs.")
    if hits.empty:
        raise ValueError("No significant association rows are available for clustering.")
    required = {"assay", "level", "trait", "chr", "marker", "position_mb", "P.type", "p_value"}
    missing = required.difference(hits.columns)
    if missing:
        raise ValueError(f"Association table is missing required columns: {sorted(missing)}")
    return hits, taxonomy


def make_region_profiles(
    hits: pd.DataFrame,
    taxonomy: pd.DataFrame,
    assay: str,
    *,
    window_mb: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build OTU-by-region binary signatures from significant association hits.

    Repeated test types for a marker are collapsed, and significant markers in the
    same fixed genomic window are represented by one feature. This reduces the
    influence of correlated neighboring SNPs without claiming LD-based intervals.
    """
    if window_mb <= 0:
        raise ValueError("window_mb must be positive.")
    selected = hits.loc[
        hits["assay"].eq(assay) & hits["level"].eq("otu") & hits["p_value"].notna()
    ].copy()
    if selected.empty:
        raise ValueError(f"No OTU association rows are available for assay {assay}.")
    selected["chr"] = selected["chr"].astype(str).str.replace(r"\.0$", "", regex=True)
    selected["position_mb"] = pd.to_numeric(selected["position_mb"], errors="raise")
    if not np.isfinite(selected["position_mb"]).all():
        raise ValueError(f"Non-finite SNP positions found for assay {assay}.")
    selected["region"] = (
        selected["chr"]
        + ":"
        + (np.floor(selected["position_mb"] / window_mb) * window_mb)
        .astype(int)
        .astype(str)
        + "-"
        + (np.floor(selected["position_mb"] / window_mb) * window_mb + window_mb)
        .astype(int)
        .astype(str)
        + "Mb"
    )
    region_hits = selected.drop_duplicates(["trait", "region"])
    profiles = pd.crosstab(region_hits["trait"], region_hits["region"]).clip(upper=1)
    profiles = profiles.astype(np.uint8).sort_index()
    missing_taxa = profiles.index.difference(taxonomy.index)
    if len(missing_taxa):
        raise ValueError(f"Taxonomy is missing OTUs: {missing_taxa[:10].tolist()}")
    return profiles, taxonomy.loc[profiles.index].copy()


def _silhouette_from_distances(distance: np.ndarray, labels: np.ndarray) -> float:
    """Calculate mean silhouette score from a precomputed distance matrix."""
    scores = []
    for index, own_cluster in enumerate(labels):
        own = labels == own_cluster
        own[index] = False
        if not own.any():
            scores.append(0.0)
            continue
        within = float(distance[index, own].mean())
        between = min(
            float(distance[index, labels == other].mean())
            for other in np.unique(labels)
            if other != own_cluster
        )
        denominator = max(within, between)
        scores.append((between - within) / denominator if denominator > 0 else 0.0)
    return float(np.mean(scores))


def cluster_profiles(
    profiles: pd.DataFrame,
    *,
    max_clusters: int = 10,
) -> tuple[pd.Series, np.ndarray, pd.DataFrame]:
    """Cluster binary genomic-region signatures using Jaccard distance.

    Average-linkage hierarchical clustering is used. The cluster count is selected
    by the highest mean silhouette score among 2 through ``max_clusters`` clusters;
    ties prefer the smaller cluster count. The upper bound is a practical
    interpretability choice, not evidence that the data have a natural number
    of clusters; a best score at the upper bound should be treated cautiously.
    """
    if profiles.shape[0] < 3 or profiles.shape[1] == 0:
        raise ValueError("At least three OTUs and one host-associated region are required.")
    values = profiles.to_numpy(dtype=bool)
    if (~values.any(axis=1)).any():
        raise ValueError("Every clustered OTU must have at least one significant region.")
    condensed = pdist(values, metric="jaccard")
    distance = squareform(condensed)
    tree = linkage(condensed, method="average", optimal_ordering=True)
    scores = []
    for requested_k in range(2, min(max_clusters, len(profiles) - 1) + 1):
        labels = fcluster(tree, t=requested_k, criterion="maxclust")
        observed_k = len(np.unique(labels))
        if 2 <= observed_k < len(profiles):
            scores.append({
                "requested_clusters": requested_k,
                "observed_clusters": observed_k,
                "silhouette": _silhouette_from_distances(distance, labels),
                "labels": labels,
            })
    if not scores:
        raise ValueError("Could not find a valid multi-cluster solution.")
    best = max(scores, key=lambda result: (result["silhouette"], -result["observed_clusters"]))
    labels = pd.Series(best["labels"], index=profiles.index, name="cluster")
    score_table = pd.DataFrame([
        {key: value for key, value in score.items() if key != "labels"}
        for score in scores
    ])
    return labels, tree, score_table


def pca_region_profiles(
    profiles: pd.DataFrame,
    taxonomy: pd.DataFrame,
    clusters: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Project binary OTU-by-region signatures onto centered PCA components.

    The region indicators are centered but not variance-scaled. Thus common
    genomic windows are not inflated to the same weight as rare windows. PCA
    uses Euclidean geometry on these signatures, unlike the Jaccard metric used
    for hierarchical clustering.
    """
    if profiles.shape[0] < 2 or profiles.shape[1] == 0:
        raise ValueError("PCA requires at least two OTUs and one host-associated region.")
    if not profiles.index.is_unique:
        raise ValueError("PCA input has duplicate OTU identifiers.")
    if not profiles.index.equals(taxonomy.index) or not profiles.index.equals(clusters.index):
        raise ValueError("PCA profiles, taxonomy and cluster labels must have identical OTU order.")

    values = profiles.to_numpy(dtype=np.float64)
    centered = values - values.mean(axis=0, keepdims=True)
    variable = centered.var(axis=0) > 0
    centered = centered[:, variable]
    if centered.shape[1] == 0 or np.allclose(centered, 0):
        raise ValueError("All host-associated region features are constant; PCA is undefined.")

    left_vectors, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    coordinates = left_vectors * singular_values
    component_count = coordinates.shape[1]
    total_variance = float(np.square(singular_values).sum())
    explained = np.square(singular_values) / total_variance
    component_names = [f"PC{index + 1}" for index in range(component_count)]
    score_frame = pd.DataFrame(coordinates, index=profiles.index, columns=component_names)
    score_frame.index.name = "trait"
    score_frame = score_frame.join(taxonomy)
    score_frame["cluster"] = clusters.astype(int)
    variance_frame = pd.DataFrame({
        "component": component_names,
        "explained_variance_ratio": explained,
        "cumulative_variance_ratio": np.cumsum(explained),
    })
    variance_frame["explained_variance"] = np.square(singular_values) / (len(profiles) - 1)
    variance_frame["n_regions_used"] = int(variable.sum())
    return score_frame, variance_frame


def _same_taxon_pairs_in_clusters(cluster_codes: np.ndarray, taxon_codes: np.ndarray, n_taxa: int) -> int:
    """Count unordered pairs sharing both a cluster and a taxon."""
    n_clusters = int(cluster_codes.max()) + 1
    cell_codes = cluster_codes * n_taxa + taxon_codes
    counts = np.bincount(cell_codes, minlength=n_clusters * n_taxa)
    return int(np.sum(counts * (counts - 1) // 2))


def taxonomy_permutation_test(
    clusters: pd.Series,
    taxonomy: pd.DataFrame,
    *,
    ranks: Iterable[str] = TAXONOMIC_RANKS,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Test whether same-taxon OTUs co-cluster more than shuffled labels predict.

    The taxonomic labels are permuted across OTUs while cluster assignments and
    the observed label frequencies are held fixed. The one-sided Monte Carlo
    p-value tests enrichment of same-taxon pairs within the chosen clusters.
    """
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least one.")
    common = clusters.index.intersection(taxonomy.index)
    if len(common) != len(clusters):
        raise ValueError("Cluster labels and taxonomy rows are not aligned.")
    cluster_codes, _ = pd.factorize(clusters.loc[common], sort=True)
    rng = np.random.default_rng(seed)
    results = []
    for rank_index, rank in enumerate(ranks):
        if rank not in taxonomy.columns:
            raise KeyError(f"Taxonomic rank {rank!r} is missing from the taxonomy table.")
        labels = taxonomy.loc[common, rank]
        valid = labels.notna() & labels.astype(str).str.strip().ne("")
        rank_labels = labels.loc[valid].astype(str)
        rank_clusters = cluster_codes[valid.to_numpy()]
        taxon_codes, taxon_names = pd.factorize(rank_labels, sort=True)
        if len(taxon_names) < 2:
            results.append({
                "rank": rank, "n_otus": len(rank_labels), "n_taxa": len(taxon_names),
                "same_taxon_pairs": 0, "observed_cocluster_pairs": 0,
                "expected_cocluster_pairs": np.nan, "enrichment": np.nan,
                "p_value": np.nan,
            })
            continue
        taxon_counts = np.bincount(taxon_codes, minlength=len(taxon_names))
        same_taxon_pairs = int(np.sum(taxon_counts * (taxon_counts - 1) // 2))
        observed = _same_taxon_pairs_in_clusters(rank_clusters, taxon_codes, len(taxon_names))
        null = np.empty(n_permutations, dtype=np.int64)
        for permutation in range(n_permutations):
            shuffled = rng.permutation(taxon_codes)
            null[permutation] = _same_taxon_pairs_in_clusters(
                rank_clusters, shuffled, len(taxon_names),
            )
        expected = float(null.mean())
        results.append({
            "rank": rank,
            "n_otus": len(rank_labels),
            "n_taxa": len(taxon_names),
            "same_taxon_pairs": same_taxon_pairs,
            "observed_cocluster_pairs": observed,
            "expected_cocluster_pairs": expected,
            "observed_fraction": observed / same_taxon_pairs if same_taxon_pairs else np.nan,
            "expected_fraction": expected / same_taxon_pairs if same_taxon_pairs else np.nan,
            "enrichment": observed / expected if expected > 0 else np.nan,
            "p_value": (1 + int(np.count_nonzero(null >= observed))) / (n_permutations + 1),
        })
    results_frame = pd.DataFrame(results)
    valid_p = results_frame["p_value"].notna()
    p_values = results_frame.loc[valid_p, "p_value"].to_numpy()
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running_min = 1.0
    for rank_index in range(len(order) - 1, -1, -1):
        original_index = order[rank_index]
        running_min = min(running_min, p_values[original_index] * len(order) / (rank_index + 1))
        adjusted[original_index] = min(running_min, 1.0)
    results_frame.loc[valid_p, "q_value"] = adjusted
    return results_frame


def run_analysis(
    root: Path,
    *,
    n_permutations: int = DEFAULT_PERMUTATIONS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Cluster DNA and RNA OTUs and export memberships and taxonomy tests."""
    root = Path(root)
    hits, taxonomy = load_inputs(root)
    memberships = []
    taxonomy_tests = []
    silhouette_tables = {}
    for assay_index, assay in enumerate(("DNA", "RNA")):
        profiles, taxon_rows = make_region_profiles(hits, taxonomy, assay)
        clusters, _, silhouettes = cluster_profiles(profiles)
        silhouette_tables[assay] = silhouettes
        membership = taxon_rows.copy()
        membership.insert(0, "cluster", clusters)
        membership.insert(0, "assay", assay)
        membership.insert(2, "trait", membership.index)
        membership["significant_regions"] = profiles.sum(axis=1).to_numpy()
        membership["significant_snps"] = (
            hits.loc[
                hits["assay"].eq(assay)
                & hits["level"].eq("otu")
                & hits["trait"].isin(profiles.index)
            ].drop_duplicates(["trait", "marker"])
            .groupby("trait")["marker"].nunique()
            .reindex(profiles.index, fill_value=0)
            .to_numpy()
        )
        memberships.append(membership.reset_index(drop=True))

        tests = taxonomy_permutation_test(
            clusters,
            taxon_rows,
            n_permutations=n_permutations,
            seed=RANDOM_SEED + assay_index,
        )
        tests.insert(0, "assay", assay)
        tests["selected_clusters"] = clusters.nunique()
        tests["selected_silhouette"] = silhouettes.loc[
            silhouettes["observed_clusters"].eq(clusters.nunique()), "silhouette"
        ].max()
        taxonomy_tests.append(tests)

    membership_frame = pd.concat(memberships, ignore_index=True)
    test_frame = pd.concat(taxonomy_tests, ignore_index=True)
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    membership_frame.to_csv(results_dir / "bacterial_host_response_clusters.csv", index=False)
    test_frame.to_csv(results_dir / "bacterial_host_response_taxonomy_test.csv", index=False)
    return membership_frame, test_frame, silhouette_tables
