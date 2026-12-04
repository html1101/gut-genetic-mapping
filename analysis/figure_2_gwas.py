"""Pure-Python LOCO mixed-model scan used to build Figure 2."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2
from threadpoolctl import threadpool_limits


N_TESTED_SNPS = 32_625
N_EFFECTIVE_TESTS = 118.2177
STUDY_WIDE_THRESHOLD = 0.05 / (N_TESTED_SNPS * N_EFFECTIVE_TESTS)
PAPER_BONFERRONI_THRESHOLD = 0.05 / N_TESTED_SNPS
SCAN_VERSION = "python-loco-conditional-lrt-v1"
TAXONOMIC_LEVELS = ("otu", "genus", "family", "order", "class", "phylum")
ASSAYS = ("DNA", "RNA")
CHROMOSOME_LENGTHS_BP = {
    "1": 195_471_971, "2": 182_113_224, "3": 160_039_680, "4": 156_508_116,
    "5": 151_834_684, "6": 149_736_546, "7": 145_441_459, "8": 129_401_213,
    "9": 124_595_110, "10": 130_694_993, "11": 122_082_543, "12": 120_129_022,
    "13": 120_421_639, "14": 124_902_244, "15": 104_043_685, "16": 98_207_768,
    "17": 94_987_271, "18": 90_702_639, "19": 61_431_566, "X": 171_031_299,
}
CHROMOSOMES = list(CHROMOSOME_LENGTHS_BP)
HIT_COLUMNS = [
    "assay", "level", "trait", "chr", "marker", "position_mb", "P.type",
    "p_value", "lrt", "df", "n_mice",
]
STATUS_COLUMNS = [
    "version", "assay", "level", "trait", "status", "n_mice",
    "markers_tested", "significant_P", "significant_add", "significant_dom",
    "lambda_P", "lambda_add", "lambda_dom", "elapsed_seconds",
]


def decode_plink_bed(path: Path, n_samples: int, n_snps: int) -> np.ndarray:
    """Decode a variant-major PLINK 1 BED file into 0/1/2 dosage calls."""
    raw = np.fromfile(path, dtype=np.uint8)
    if raw[:3].tolist() != [0x6C, 0x1B, 0x01]:
        raise ValueError(f"Unexpected PLINK BED header or encoding in {path}.")
    stride = (n_samples + 3) // 4
    if raw.size != 3 + stride * n_snps:
        raise ValueError(f"BED dimensions do not match the FAM/BIM files: {path}.")
    packed = raw[3:].reshape(n_snps, stride)
    bits = ((packed[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3)
    bits = bits.reshape(n_snps, stride * 4)[:, :n_samples]
    return np.array([2.0, np.nan, 1.0, 0.0])[bits]


def load_genotypes(data_root: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load genotypes, normalized mouse IDs, and a high-resolution SNP map."""
    prefix = data_root / "genotypes" / "clean_f2"
    fam = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None, dtype=str)
    ids = fam.iloc[:, 1].str.replace("/", ".", regex=False).to_numpy()
    bim = pd.read_csv(prefix.with_suffix(".bim"), sep=r"\s+", header=None, dtype=str)
    bim.columns = ["chr", "marker", "cm", "position_mb_rounded", "a1", "a2"]
    bim["chr"] = bim["chr"].str.replace(r"\.0$", "", regex=True)
    genotypes = decode_plink_bed(prefix.with_suffix(".bed"), len(ids), len(bim))

    rdata_path = data_root / "genotypes" / "preLDpruneSNPs.Rdata"
    objects = pyreadr.read_r(str(rdata_path))
    if "preLDpruneSNPs" not in objects:
        raise KeyError(f"preLDpruneSNPs is absent from {rdata_path}.")
    positions = objects["preLDpruneSNPs"][["chr", "marker", "pos"]].copy()
    positions["chr"] = positions["chr"].astype(str).str.removeprefix("chr")
    positions["marker"] = positions["marker"].astype(str)
    bim = bim.merge(
        positions.rename(columns={"pos": "position_mb"}),
        on=["chr", "marker"], how="left", validate="one_to_one",
    )
    missing_positions = bim["position_mb"].isna() & bim["chr"].isin(CHROMOSOMES)
    if missing_positions.any():
        missing = bim.loc[missing_positions, "marker"].head(10).tolist()
        raise ValueError(f"Precise map positions are missing for markers: {missing}")
    return genotypes, ids, bim


def load_phenotypes(data_root: Path, assay: str, level: str, sample_ids: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Load logit-scale source abundances in genotype sample order."""
    path = data_root / "phenotypes" / f"{level}_table_f2_core.csv"
    table = pd.read_csv(path, index_col=0)
    table = table.loc[table.index.str.endswith(f"_{assay}")].copy()
    table.index = table.index.str.removesuffix(f"_{assay}")
    if not table.index.is_unique:
        raise ValueError(f"Duplicate {assay}/{level} phenotype sample IDs.")
    keep = np.isin(sample_ids, table.index)
    ids = sample_ids[keep]
    if len(ids) != len(table):
        raise ValueError(f"Genotype/phenotype sample mismatch for {assay}/{level}.")
    values = table.loc[ids].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite phenotype in {assay}/{level}; missingness must be handled explicitly.")
    return values.apply(expit), keep


def make_loco_kinship(genotypes: np.ndarray, snp_info: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build centered GEMMA-style leave-one-chromosome-out relationship matrices."""
    chromosomes = snp_info["chr"].to_numpy()
    included = np.isin(chromosomes, CHROMOSOMES)
    total = np.zeros((genotypes.shape[1], genotypes.shape[1]), dtype=np.float64)
    contributions: dict[str, np.ndarray] = {}
    marker_counts: dict[str, int] = {}
    for chromosome in CHROMOSOMES:
        select = chromosomes == chromosome
        marker_counts[chromosome] = int(select.sum())
        if not marker_counts[chromosome]:
            raise ValueError(f"No markers found for chromosome {chromosome}.")
        calls = genotypes[select].astype(np.float64, copy=True)
        means = np.nanmean(calls, axis=1)
        if not np.isfinite(means).all():
            raise ValueError(f"At least one marker on chromosome {chromosome} has no genotype calls.")
        calls = np.where(np.isnan(calls), means[:, None], calls)
        calls -= means[:, None]
        contribution = calls.T @ calls
        contributions[chromosome] = contribution
        total += contribution

    n_total = int(included.sum())
    loco = {}
    for chromosome in CHROMOSOMES:
        n_other = n_total - marker_counts[chromosome]
        if n_other <= 0:
            raise ValueError(f"No non-{chromosome} markers available for LOCO kinship.")
        matrix = (total - contributions[chromosome]) / n_other
        loco[chromosome] = (matrix + matrix.T) / 2
    return loco


def mating_pair_covariance(sample_ids: np.ndarray) -> np.ndarray:
    """Encode the agreed first-10-character mouse-ID mating-pair labels."""
    pair_ids = pd.Series(sample_ids).str[:10].to_numpy()
    if pd.Series(pair_ids).nunique() < 2:
        raise ValueError("Mating-pair IDs must contain at least two groups.")
    return (pair_ids[:, None] == pair_ids[None, :]).astype(np.float64)


def fit_null_covariance(y: np.ndarray, kinship: np.ndarray, pair: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit the intercept-only REML covariance: g*K + m*pair + e*I."""
    n = len(y)
    identity = np.eye(n)
    intercept = np.ones((n, 1))
    components = (kinship, pair, identity)

    def likelihood(log_variances: np.ndarray) -> tuple[float, np.ndarray]:
        variances = np.exp(log_variances)
        covariance = sum(var * component for var, component in zip(variances, components))
        try:
            factor = cho_factor(covariance, lower=True, check_finite=False)
            inverse = cho_solve(factor, identity, check_finite=False)
        except np.linalg.LinAlgError:
            return np.inf, np.zeros(3)

        inverse_x = inverse @ intercept
        x_inverse_x = (intercept.T @ inverse_x).item()
        inverse_y = inverse @ y
        py = inverse_y - inverse_x[:, 0] * (intercept.T @ inverse_y).item() / x_inverse_x
        projection = inverse - inverse_x @ inverse_x.T / x_inverse_x
        logdet_v = 2 * np.log(np.diag(factor[0])).sum()
        value = 0.5 * (
            logdet_v + np.log(x_inverse_x) + y @ py + (n - 1) * np.log(2 * np.pi)
        )
        gradient = np.array([
            0.5 * var * (np.einsum("ij,ji->", projection, component) - py @ component @ py)
            for var, component in zip(variances, components)
        ])
        return float(value), gradient

    starts = ([1.0, 0.2, 0.8], [0.1, 0.5, 0.8])
    fits = [
        minimize(
            likelihood, np.log(start), jac=True, method="L-BFGS-B",
            bounds=[(-18, 8)] * 3,
            options={"maxiter": 100, "ftol": 1e-8, "gtol": 1e-5},
        )
        for start in starts
    ]
    successful = [fit for fit in fits if fit.success and np.isfinite(fit.fun)]
    if not successful:
        messages = "; ".join(str(fit.message) for fit in fits)
        raise RuntimeError(f"Null REML variance-component optimization failed: {messages}")
    best = min(successful, key=lambda fit: fit.fun)
    variances = np.exp(best.x)
    covariance = sum(var * component for var, component in zip(variances, components))
    factor = cho_factor(covariance, lower=True, check_finite=False)
    inverse = cho_solve(factor, identity, check_finite=False)
    inverse_x = inverse @ intercept
    x_inverse_x = (intercept.T @ inverse_x).item()
    projection = inverse - inverse_x @ inverse_x.T / x_inverse_x
    projection = (projection + projection.T) / 2
    q_y = projection @ y
    rss_null = float(y @ q_y)
    if not np.isfinite(rss_null) or rss_null <= 0:
        raise ValueError("Invalid projected residual sum of squares in the null model.")
    return projection, q_y, rss_null


def _conditional_lrt_scan(
    y: np.ndarray,
    calls: np.ndarray,
    marker_info: pd.DataFrame,
    projection: np.ndarray,
    q_y: np.ndarray,
    rss_null: float,
    assay: str,
    level: str,
    trait: str,
    chromosome: str,
    threshold: float,
    batch_size: int = 384,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Scan SNP fixed effects using a likelihood ratio conditional on null covariance."""
    additive_all = 1.0 - calls
    if chromosome == "X":
        additive_all[calls == 1] = np.nan
    allele_frequency = np.nanmean(additive_all, axis=1) / 2
    tested = (
        np.isfinite(allele_frequency)
        & (allele_frequency > 0.025)
        & (allele_frequency < 0.975)
    )
    row_indices = np.flatnonzero(tested)
    if row_indices.size == 0:
        raise ValueError(f"No polymorphic variants passed the MAF filter on chromosome {chromosome}.")

    n = len(y)
    records: list[pd.DataFrame] = []
    statistics = {"P": [], "add.P": [], "dom.P": []}
    significant = {"P": 0, "add.P": 0, "dom.P": 0}
    degrees = {"P": 1 if chromosome == "X" else 2, "add.P": 1, "dom.P": 1}
    for start in range(0, len(row_indices), batch_size):
        indices = row_indices[start:start + batch_size]
        raw_calls = calls[indices].astype(np.float64, copy=True)
        additive = 1.0 - raw_calls
        if chromosome == "X":
            additive[raw_calls == 1] = np.nan
        additive_means = np.nanmean(additive, axis=1)
        additive = np.where(np.isnan(additive), additive_means[:, None], additive)

        projected_add = projection @ additive.T
        score_add = additive @ q_y
        info_add = np.einsum("ij,ji->i", additive, projected_add)
        safe_add = info_add > 1e-10
        rss_add = np.full(len(indices), np.nan)
        rss_add[safe_add] = rss_null - score_add[safe_add] ** 2 / info_add[safe_add]
        rss_add[safe_add] = np.maximum(rss_add[safe_add], rss_null * 1e-12)
        lrt_add_only = np.full(len(indices), np.nan)
        lrt_add_only[safe_add] = n * np.log(rss_null / rss_add[safe_add])

        if chromosome == "X":
            lrt_total = lrt_add_only.copy()
            p_total = chi2.sf(np.maximum(lrt_total, 0), 1)
            p_add = np.full(len(indices), np.nan)
            p_dom = np.full(len(indices), np.nan)
            lrt_add_conditional = np.full(len(indices), np.nan)
            lrt_dom_conditional = np.full(len(indices), np.nan)
        else:
            dominance = (raw_calls == 1).astype(np.float64)
            dominance[np.isnan(raw_calls)] = np.nan
            dominance_means = np.nanmean(dominance, axis=1)
            dominance = np.where(np.isnan(dominance), dominance_means[:, None], dominance)
            projected_dom = projection @ dominance.T
            score_dom = dominance @ q_y
            info_dom = np.einsum("ij,ji->i", dominance, projected_dom)
            cross_info = np.einsum("ij,ji->i", additive, projected_dom)
            determinant = info_add * info_dom - cross_info**2
            valid = (info_add > 1e-10) & (info_dom > 1e-10) & (determinant > 1e-10)
            improvement = np.zeros(len(indices))
            improvement[valid] = (
                info_dom[valid] * score_add[valid] ** 2
                + info_add[valid] * score_dom[valid] ** 2
                - 2 * cross_info[valid] * score_add[valid] * score_dom[valid]
            ) / determinant[valid]
            rss_full = np.full(len(indices), np.nan)
            rss_full[valid] = np.maximum(rss_null - np.maximum(improvement[valid], 0), rss_null * 1e-12)
            rss_dom = np.full(len(indices), np.nan)
            rss_dom[valid] = np.maximum(
                rss_null - score_dom[valid] ** 2 / info_dom[valid], rss_null * 1e-12
            )
            rss_add_valid = np.maximum(rss_add[valid], rss_null * 1e-12)
            lrt_total = np.full(len(indices), np.nan)
            lrt_add_conditional = np.full(len(indices), np.nan)
            lrt_dom_conditional = np.full(len(indices), np.nan)
            lrt_total[valid] = n * np.log(rss_null / rss_full[valid])
            lrt_add_conditional[valid] = n * np.log(rss_dom[valid] / rss_full[valid])
            lrt_dom_conditional[valid] = n * np.log(rss_add_valid / rss_full[valid])
            p_total = chi2.sf(np.maximum(lrt_total, 0), 2)
            p_add = chi2.sf(np.maximum(lrt_add_conditional, 0), 1)
            p_dom = chi2.sf(np.maximum(lrt_dom_conditional, 0), 1)

        p_values = {"P": p_total, "add.P": p_add, "dom.P": p_dom}
        lrt_values = {
            "P": lrt_total,
            "add.P": lrt_add_only if chromosome == "X" else lrt_add_conditional,
            "dom.P": lrt_dom_conditional,
        }
        for name, p_values_for_name in p_values.items():
            valid_values = np.isfinite(lrt_values[name])
            if valid_values.any():
                statistics[name].append(np.maximum(lrt_values[name][valid_values], 0))
            hits = np.isfinite(p_values_for_name) & (p_values_for_name < threshold)
            significant[name] += int(hits.sum())
            if not hits.any():
                continue
            hit_info = marker_info.iloc[indices[hits]]
            records.append(pd.DataFrame({
                "assay": assay,
                "level": level,
                "trait": trait,
                "chr": chromosome,
                "marker": hit_info["marker"].to_numpy(),
                "position_mb": hit_info["position_mb"].to_numpy(),
                "P.type": name,
                "p_value": p_values_for_name[hits],
                "lrt": lrt_values[name][hits],
                "df": degrees[name],
                "n_mice": n,
            }))

    hits_frame = pd.concat(records, ignore_index=True) if records else pd.DataFrame(columns=HIT_COLUMNS)
    lambda_gc = {}
    for name in ("P", "add.P", "dom.P"):
        vals = np.concatenate(statistics[name]) if statistics[name] else np.array([])
        lambda_gc[name] = (
            float(np.median(vals) / chi2.ppf(0.5, degrees[name]))
            if vals.size else np.nan
        )
    return hits_frame, {
        "markers_tested": int(len(row_indices)),
        "significant_P": significant["P"],
        "significant_add": significant["add.P"],
        "significant_dom": significant["dom.P"],
        "lambda_P": lambda_gc["P"],
        "lambda_add": lambda_gc["add.P"],
        "lambda_dom": lambda_gc["dom.P"],
    }


def build_loci(hits: pd.DataFrame, max_gap_mb: float = 10.0) -> pd.DataFrame:
    """Group significant SNPs within 10 Mb before LD boundary expansion."""
    columns = [
        "assay", "level", "trait", "P.type", "chr", "start.LD.pos", "stop.LD.pos",
        "sig.snps", "peak.marker", "peak.pos", "peak.P.type", "markers",
        "start.snp", "stop.snp",
    ]
    if hits.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    group_columns = ["assay", "level", "trait", "P.type", "chr"]
    for keys, group in hits.groupby(group_columns, sort=False):
        group = group.sort_values("position_mb").copy()
        group["bin"] = (group["position_mb"].diff().fillna(0) > max_gap_mb).cumsum()
        for _, interval in group.groupby("bin", sort=False):
            peak = interval.sort_values("p_value").iloc[0]
            interval = interval.sort_values("position_mb")
            rows.append({
                **dict(zip(group_columns, keys)),
                "start.LD.pos": int(round(interval["position_mb"].min() * 1_000_000)),
                "stop.LD.pos": int(round(interval["position_mb"].max() * 1_000_000)),
                "sig.snps": int(interval["marker"].nunique()),
                "peak.marker": peak["marker"],
                "peak.pos": int(round(peak["position_mb"] * 1_000_000)),
                "peak.P.type": float(peak["p_value"]),
                "markers": ", ".join(sorted(interval["marker"].unique())),
                "start.snp": interval.iloc[0]["marker"],
                "stop.snp": interval.iloc[-1]["marker"],
            })
    return pd.DataFrame(rows, columns=columns)


def expand_loci_by_ld(
    loci: pd.DataFrame,
    data_root: Path,
    *,
    max_gap_mb: float = 10.0,
    min_r_squared: float = 0.9,
) -> pd.DataFrame:
    """Extend locus boundaries using nearby SNPs with pairwise genotype r² above threshold."""
    if loci.empty:
        return loci.copy()
    if not {"start.snp", "stop.snp"}.issubset(loci.columns):
        raise ValueError("Locus boundaries need start.snp and stop.snp marker IDs.")

    prefix = Path(data_root) / "genotypes" / "hybrid_f2_5"
    fam = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None)
    bim = pd.read_csv(
        prefix.with_suffix(".bim"), sep=r"\s+", header=None,
        names=["chr", "marker", "cm", "position_bp", "a1", "a2"],
        dtype={"chr": str, "marker": str},
    )
    bim["chr"] = bim["chr"].str.removeprefix("chr")
    bim["chr"] = bim["chr"].replace({"23": "X"})
    bim["position_bp"] = pd.to_numeric(bim["position_bp"], errors="raise").astype(np.int64)
    if bim["marker"].duplicated().any():
        raise ValueError("The LD genotype map contains duplicate marker IDs.")
    genotypes = decode_plink_bed(
        prefix.with_suffix(".bed"), len(fam), len(bim),
    )
    marker_rows = pd.Series(np.arange(len(bim)), index=bim["marker"])
    chromosome_rows = {
        chromosome: group.sort_values("position_bp")
        for chromosome, group in bim.groupby("chr", sort=False)
    }
    genotype_by_marker: dict[str, tuple[int, int]] = {}
    marker_to_row = marker_rows.to_dict()
    for marker in loci[["start.snp", "stop.snp"]].to_numpy().ravel():
        if marker not in marker_to_row:
            raise ValueError(f"Locus boundary marker {marker} is absent from hybrid_f2_5.")
        index = marker_to_row[marker]
        genotype_by_marker[marker] = (index, int(bim.iloc[index]["position_bp"]))

    ld_bounds: dict[str, tuple[int, int]] = {}
    window_bp = int(round(max_gap_mb * 1_000_000))
    for marker, (index, position_bp) in genotype_by_marker.items():
        chromosome = bim.iloc[index]["chr"]
        chromosome_map = chromosome_rows.get(chromosome)
        if chromosome_map is None:
            raise ValueError(f"No LD markers found on chromosome {chromosome}.")
        candidates = chromosome_map.loc[
            chromosome_map["position_bp"].between(
                position_bp - window_bp, position_bp + window_bp,
            )
        ]
        candidate_indices = marker_rows.loc[candidates["marker"]].to_numpy(dtype=int)
        target = genotypes[index]
        candidate_calls = genotypes[candidate_indices]
        valid = np.isfinite(candidate_calls) & np.isfinite(target)[None, :]
        n = valid.sum(axis=1)
        safe_n = np.maximum(n, 1)
        x = np.where(valid, target[None, :], 0.0)
        y = np.where(valid, candidate_calls, 0.0)
        sum_x = x.sum(axis=1)
        sum_y = y.sum(axis=1)
        covariance = (x * y).sum(axis=1) - (sum_x * sum_y / safe_n)
        variance_x = (x * x).sum(axis=1) - (sum_x * sum_x / safe_n)
        variance_y = (y * y).sum(axis=1) - (sum_y * sum_y / safe_n)
        denominator = variance_x * variance_y
        r_squared = np.divide(
            covariance * covariance, denominator,
            out=np.zeros_like(covariance), where=(n >= 2) & (denominator > 0),
        )
        linked_positions = candidates.loc[r_squared >= min_r_squared, "position_bp"]
        if linked_positions.empty:
            linked_positions = pd.Series([position_bp])
        ld_bounds[marker] = (
            min(position_bp, int(linked_positions.min())),
            max(position_bp, int(linked_positions.max())),
        )

    expanded = loci.copy()
    expanded["chr"] = expanded["chr"].astype(str).str.removeprefix("chr")
    for endpoint in ("start", "stop"):
        bounds = expanded[f"{endpoint}.snp"].map(ld_bounds)
        expanded[f"{endpoint}.LD.pos"] = bounds.map(
            lambda value: value[0] if endpoint == "start" else value[1]
        )
    expected_chromosomes = expanded["start.snp"].map(
        lambda marker: bim.iloc[marker_to_row[marker]]["chr"]
    )
    if not expected_chromosomes.eq(expanded["chr"]).all():
        raise ValueError("An LD boundary marker is assigned to the wrong chromosome.")

    group_columns = ["assay", "level", "trait", "P.type", "chr"]
    merged_rows = []
    merge_gap_bp = window_bp
    for _, group in expanded.groupby(group_columns, sort=False):
        group = group.sort_values("start.LD.pos")
        current = None
        for row in group.to_dict("records"):
            if current is None or row["start.LD.pos"] - current["stop.LD.pos"] > merge_gap_bp:
                if current is not None:
                    merged_rows.append(current)
                current = row.copy()
                continue
            current["stop.LD.pos"] = max(current["stop.LD.pos"], row["stop.LD.pos"])
            merged_markers = set(current["markers"].split(", ")) | set(row["markers"].split(", "))
            current["sig.snps"] = len(merged_markers)
            current["markers"] = ", ".join(sorted(merged_markers))
            if row["peak.P.type"] < current["peak.P.type"]:
                current["peak.marker"] = row["peak.marker"]
                current["peak.pos"] = row["peak.pos"]
                current["peak.P.type"] = row["peak.P.type"]
            if row["stop.LD.pos"] >= current["stop.LD.pos"]:
                current["stop.snp"] = row["stop.snp"]
        if current is not None:
            merged_rows.append(current)
    return pd.DataFrame(merged_rows, columns=expanded.columns).reset_index(drop=True)


def run_mapping(
    root: Path,
    *,
    threshold: float = STUDY_WIDE_THRESHOLD,
    run_tag: str = "studywide",
    resume: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform the LOCO scan for every available assay and taxonomic rank."""
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError(f"Association threshold must be between 0 and 1; received {threshold}.")
    if run_tag not in {"studywide", "paper_bonferroni"}:
        raise ValueError(f"Unsupported mapping run tag: {run_tag}")
    root = Path(root)
    data_root = root / "reference_code" / "Data"
    analysis_root = root / "analysis"
    analysis_root.mkdir(parents=True, exist_ok=True)
    suffix = "" if run_tag == "studywide" else f"_{run_tag}"
    hits_path = analysis_root / f"figure_2_significant_snps{suffix}.csv"
    status_path = analysis_root / f"figure_2_mapping_status{suffix}.csv"

    if status_path.exists() and resume:
        existing_status = pd.read_csv(status_path)
        versions = set(existing_status["version"].dropna())
        if versions and versions != {SCAN_VERSION}:
            raise ValueError(f"Existing mapping outputs use a different model version: {versions}")
        if not hits_path.is_file():
            raise FileNotFoundError(f"Mapping checkpoint exists but its SNP results are missing: {hits_path}")
    else:
        existing_status = pd.DataFrame(columns=STATUS_COLUMNS)
        existing_status.to_csv(status_path, index=False)
        pd.DataFrame(columns=HIT_COLUMNS).to_csv(hits_path, index=False)

    completed = set()
    if not existing_status.empty:
        completed = set(zip(existing_status["assay"], existing_status["level"], existing_status["trait"]))

    genotypes, sample_ids, snp_info = load_genotypes(data_root)
    expected_scans = 0
    with threadpool_limits(limits=1):
        for assay in ASSAYS:
            assay_ids = None
            phenotype_tables = {}
            for level in TAXONOMIC_LEVELS:
                phenotypes, keep = load_phenotypes(data_root, assay, level, sample_ids)
                ids = sample_ids[keep]
                if assay_ids is not None and not np.array_equal(assay_ids, ids):
                    raise ValueError(f"Assay sample sets differ across taxonomic ranks for {assay}.")
                assay_ids = ids
                phenotype_tables[level] = phenotypes
                expected_scans += len(phenotypes.columns)

            if assay_ids is None:
                raise ValueError(f"No samples available for assay {assay}.")
            keep = np.isin(sample_ids, assay_ids)
            assay_genotypes = genotypes[:, keep]
            assay_snp_info = snp_info.copy()
            pair = mating_pair_covariance(assay_ids)
            loco = make_loco_kinship(assay_genotypes, assay_snp_info)
            marker_mask = assay_snp_info["chr"].isin(CHROMOSOMES).to_numpy()
            assay_snp_info = assay_snp_info.loc[marker_mask].reset_index(drop=True)
            assay_genotypes = assay_genotypes[marker_mask]

            for level, phenotypes in phenotype_tables.items():
                for trait in phenotypes.columns:
                    key = (assay, level, trait)
                    if resume and key in completed:
                        continue
                    started = time.monotonic()
                    y = phenotypes[trait].to_numpy(dtype=float)
                    spread = float(np.std(y))
                    if not np.isfinite(y).all():
                        raise ValueError(f"Phenotype {assay}/{level}/{trait} contains non-finite values.")
                    if spread == 0:
                        status = {
                            "version": SCAN_VERSION,
                            "assay": assay,
                            "level": level,
                            "trait": trait,
                            "status": "skipped_constant_phenotype",
                            "n_mice": len(y),
                            "markers_tested": 0,
                            "significant_P": 0,
                            "significant_add": 0,
                            "significant_dom": 0,
                            "lambda_P": np.nan,
                            "lambda_add": np.nan,
                            "lambda_dom": np.nan,
                            "elapsed_seconds": time.monotonic() - started,
                        }
                        pd.DataFrame([status], columns=STATUS_COLUMNS).to_csv(
                            status_path, mode="a", header=False, index=False,
                        )
                        print(
                            f"{assay}/{level}/{trait}: skipped; constant phenotype",
                            flush=True,
                        )
                        continue
                    if not np.isfinite(spread):
                        raise ValueError(f"Phenotype {assay}/{level}/{trait} is constant or invalid.")
                    y = (y - np.mean(y)) / spread
                    trait_hits = []
                    chromosome_summaries = []
                    for chromosome in CHROMOSOMES:
                        mask = assay_snp_info["chr"].eq(chromosome).to_numpy()
                        projection, q_y, rss_null = fit_null_covariance(y, loco[chromosome], pair)
                        chromosome_hits, summary = _conditional_lrt_scan(
                            y, assay_genotypes[mask], assay_snp_info.loc[mask].reset_index(drop=True),
                            projection, q_y, rss_null, assay, level, trait, chromosome,
                            threshold,
                        )
                        if not chromosome_hits.empty:
                            trait_hits.append(chromosome_hits)
                        chromosome_summaries.append(summary)

                    hit_frame = pd.concat(trait_hits, ignore_index=True) if trait_hits else pd.DataFrame(columns=HIT_COLUMNS)
                    if not hit_frame.empty:
                        hit_frame.to_csv(hits_path, mode="a", header=False, index=False)
                    status = {
                        "version": SCAN_VERSION,
                        "assay": assay,
                        "level": level,
                        "trait": trait,
                        "status": "complete",
                        "n_mice": len(y),
                        "markers_tested": sum(item["markers_tested"] for item in chromosome_summaries),
                        "significant_P": sum(item["significant_P"] for item in chromosome_summaries),
                        "significant_add": sum(item["significant_add"] for item in chromosome_summaries),
                        "significant_dom": sum(item["significant_dom"] for item in chromosome_summaries),
                        "lambda_P": float(np.mean([item["lambda_P"] for item in chromosome_summaries if np.isfinite(item["lambda_P"])])),
                        "lambda_add": float(np.mean([item["lambda_add"] for item in chromosome_summaries if np.isfinite(item["lambda_add"])])),
                        "lambda_dom": float(np.mean([item["lambda_dom"] for item in chromosome_summaries if np.isfinite(item["lambda_dom"])])),
                        "elapsed_seconds": time.monotonic() - started,
                    }
                    pd.DataFrame([status], columns=STATUS_COLUMNS).to_csv(
                        status_path, mode="a", header=False, index=False,
                    )
                    print(
                        f"{assay}/{level}/{trait}: {len(hit_frame)} significant SNP-test rows "
                        f"({status['elapsed_seconds']:.1f}s)",
                        flush=True,
                    )

    status_frame = pd.read_csv(status_path)
    if status_frame.empty:
        raise RuntimeError("The LOCO mapping did not finish any phenotype scans.")
    if set(status_frame["version"].dropna()) != {SCAN_VERSION}:
        raise ValueError("The mapping checkpoint contains mixed scan versions.")
    completed_scans = set(zip(status_frame["assay"], status_frame["level"], status_frame["trait"]))
    if len(completed_scans) < expected_scans:
        raise RuntimeError(
            f"Mapping incomplete: {len(completed_scans)} of {expected_scans} phenotype scans are checkpointed; "
            "rerun this cell to resume."
        )

    hits = pd.read_csv(hits_path)
    if not hits.empty:
        hits = hits.drop_duplicates(
            ["assay", "level", "trait", "chr", "marker", "P.type"], keep="last"
        )
        hits.to_csv(hits_path, index=False)
    loci = expand_loci_by_ld(build_loci(hits), data_root)
    loci.to_csv(analysis_root / f"figure_2_loci{suffix}.csv", index=False)
    marker_counts = (
        hits.drop_duplicates(["marker", "trait", "assay", "level"])
        .groupby("marker").size().rename("count").reset_index()
        .merge(
            snp_info[["marker", "chr", "position_mb"]],
            on="marker", how="left", validate="one_to_one",
        )
    )
    if marker_counts["position_mb"].isna().any():
        raise ValueError("A significant SNP is missing its full-resolution map coordinate.")
    return hits, loci, marker_counts, status_frame
