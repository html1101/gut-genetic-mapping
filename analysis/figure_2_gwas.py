"""Fast approximate Figure 2 scan; per-SNP refitting is an optional slow mode."""

from __future__ import annotations

import time
import hashlib
import json
import os
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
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
SCAN_VERSION = "python-loco-v4"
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
    "p_value", "lrt", "df", "n_mice", "raw_p_value", "lambda_gc", "statistic_type",
]
STATUS_COLUMNS = [
    "version", "assay", "level", "trait", "status", "n_mice",
    "markers_tested", "significant_P", "significant_add", "significant_dom",
    "lambda_P", "lambda_add", "lambda_dom", "elapsed_seconds",
]


@dataclass(frozen=True)
class StudyData:
    """Genotype data shared across every assay and bacterial trait."""

    data_root: Path
    genotypes: np.ndarray
    sample_ids: np.ndarray
    snp_info: pd.DataFrame
    threshold: float
    filter_mode: str = "reference"
    method: str = "fast"


@dataclass(frozen=True)
class AssayScan:
    """Shared genotype and covariance inputs for one assay."""

    assay: str
    genotypes: np.ndarray
    snp_info: pd.DataFrame
    pair: np.ndarray
    loco: dict[str, np.ndarray]
    threshold: float
    filter_mode: str = "reference"
    method: str = "fast"


@dataclass(frozen=True)
class ScanTarget:
    """Labels and cutoff for one trait, optionally narrowed to one chromosome."""

    assay: str
    level: str
    trait: str
    threshold: float
    chromosome: str | None = None
    filter_mode: str = "reference"
    method: str = "fast"


# Input loading and sample alignment
def decode_plink_bed(path: Path, n_samples: int, n_snps: int) -> np.ndarray:
    """Decode a variant-major PLINK 1 BED file into 0/1/2 dosage calls."""
    raw = np.fromfile(path, dtype=np.uint8)
    if raw[:3].tolist() != [0x6C, 0x1B, 0x01]:
        raise ValueError(f"Unexpected PLINK BED header or encoding in {path}.")
    stride = (n_samples + 3) // 4
    if raw.size != 3 + stride * n_snps:
        raise ValueError(f"BED dimensions do not match the FAM/BIM files: {path}.")
    packed = raw[3:].reshape(n_snps, stride)
    # BED stores four 2-bit calls per byte; code 01 means missing.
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

    # Use the R object for precise positions; the BIM positions are rounded.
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


def load_phenotypes(
    data_root: Path,
    assay: str,
    level: str,
    sample_ids: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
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
    # Source abundances are on the logit scale; expit restores relative abundance.
    values = table.loc[ids].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(
            f"Non-finite phenotype in {assay}/{level}; "
            "missingness must be handled explicitly."
        )
    return values.apply(expit), keep


# Kinship and SNP association tests
def make_loco_kinship(genotypes: np.ndarray, snp_info: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build centered GEMMA-style leave-one-chromosome-out relationship matrices."""
    chromosomes = snp_info["chr"].to_numpy()
    included = np.isin(chromosomes, CHROMOSOMES[:-1])
    total = np.zeros((genotypes.shape[1], genotypes.shape[1]), dtype=np.float64)
    contributions: dict[str, np.ndarray] = {}
    marker_counts: dict[str, int] = {}
    # Keep one centered cross-product per chromosome so it can be subtracted
    # from the genome-wide total to form each leave-one-chromosome-out matrix.
    for chromosome in CHROMOSOMES:
        if chromosome == "X":
            marker_counts[chromosome] = 0
            contributions[chromosome] = np.zeros_like(total)
            continue
        select = chromosomes == chromosome
        marker_counts[chromosome] = int(select.sum())
        if not marker_counts[chromosome]:
            raise ValueError(f"No markers found for chromosome {chromosome}.")
        calls = genotypes[select].astype(np.float64, copy=True)
        means = np.nanmean(calls, axis=1)
        if not np.isfinite(means).all():
            raise ValueError(
                f"At least one marker on chromosome {chromosome} "
                "has no genotype calls."
            )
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
    """Encode the assumed mating pairs from the first 10 characters of each ID."""
    pair_ids = pd.Series(sample_ids).str[:10].to_numpy()
    if pd.Series(pair_ids).nunique() < 2:
        raise ValueError("Mating-pair IDs must contain at least two groups.")
    return (pair_ids[:, None] == pair_ids[None, :]).astype(np.float64)


def minor_allele_frequency(calls: np.ndarray, chromosome: str) -> np.ndarray:
    """Allele-invariant MAF from 0/1/2 calls; exclude X heterozygotes."""
    calls = calls.astype(float, copy=True)
    if chromosome == "X":
        calls[calls == 1] = np.nan
    counts = np.isfinite(calls).sum(axis=1)
    frequency = np.divide(np.nansum(calls, axis=1), 2 * counts,
                          out=np.full(len(calls), np.nan), where=counts > 0)
    return np.minimum(frequency, 1 - frequency)


def marker_filter(calls, chromosome, mode="reference"):
    """Reference reproduces the supplied R expression; maf is a sensitivity run."""
    if mode == "maf":
        return minor_allele_frequency(calls, chromosome) > .025
    if mode != "reference":
        raise ValueError(f"Unknown filter mode: {mode}")
    additive = 1. - calls.astype(float, copy=True)
    if chromosome == "X":
        additive[calls == 1] = np.nan
    n = np.isfinite(additive).sum(axis=1)
    frequency = np.divide(np.nansum(additive, axis=1), 2*n,
                          out=np.full(len(calls), np.nan), where=n > 0)
    return np.isfinite(frequency) & (frequency > .025) & (frequency < .975)


@dataclass(frozen=True)
class MixedFit:
    nll: float
    beta: np.ndarray
    beta_covariance: np.ndarray
    log_variances: np.ndarray


@dataclass(frozen=True)
class CovarianceWorkspace:
    """Exact spectral/low-rank representation, shared by SNP sample subsets."""

    eigenvalues: np.ndarray
    rotation: np.ndarray
    pair_factor: np.ndarray

    @classmethod
    def prepare(cls, kinship, pair):
        eigenvalues, rotation = np.linalg.eigh(kinship)
        if eigenvalues.min() < -1e-8:
            raise ValueError("Kinship is not positive semidefinite.")
        eigenvalues = np.maximum(eigenvalues, 0.)
        # Indicator covariance has one rank per mating pair. Eigendecomposition
        # also supports arbitrary PSD covariance inputs used by numerical tests.
        pair_values, pair_vectors = np.linalg.eigh(pair)
        if pair_values.min() < -1e-8:
            raise ValueError("Pair covariance is not positive semidefinite.")
        keep = pair_values > 1e-10
        factor = pair_vectors[:, keep] * np.sqrt(pair_values[keep])
        return cls(eigenvalues, rotation, rotation.T @ factor)


def fit_mixed_model(y, design, kinship, pair, *, reml, initial=None, workspace=None):
    """Exact ML/REML using Woodbury solves instead of dense per-iteration inverses.

    The covariance, objective, analytic gradients, bounds, multistart policy,
    and per-SNP variance refitting are unchanged. A sample-subset workspace
    caches the spectral transformation across SNPs and ML/REML fits.
    """
    n, p = design.shape
    if n <= p or np.linalg.matrix_rank(design) != p:
        raise ValueError("Mixed-model design is rank deficient or has no residual df.")
    if workspace is None:
        workspace = CovarianceWorkspace.prepare(kinship, pair)
    eigenvalues = workspace.eigenvalues
    u = workspace.pair_factor
    x = workspace.rotation.T @ design
    response = workspace.rotation.T @ y
    small_identity = np.eye(u.shape[1])

    def evaluate(log_variances, details=False):
        genetic, maternal, residual_variance = np.exp(log_variances)
        diagonal = genetic * eigenvalues + residual_variance
        d_inv = 1. / diagonal
        weighted_u = d_inv[:, None] * u
        core = small_identity + maternal * (u.T @ weighted_u)
        factor = cho_factor(core, lower=True, check_finite=False)
        correction = cho_solve(factor, weighted_u.T, check_finite=False)

        def solve(rhs):
            weighted = d_inv[:, None] * rhs
            return weighted - maternal * weighted_u @ (correction @ rhs)

        inverse_x = solve(x)
        information = x.T @ inverse_x
        beta_cov = np.linalg.inv(information)
        beta = beta_cov @ (inverse_x.T @ response)
        residual = response - x @ beta
        alpha = solve(residual[:, None])[:, 0]
        logdet = np.log(diagonal).sum() + 2*np.log(np.diag(factor[0])).sum()
        value = logdet + residual @ alpha + (n-p if reml else n)*np.log(2*np.pi)
        inv_diagonal = d_inv - maternal*np.einsum('ij,ji->i', weighted_u, correction)
        inverse_u = solve(u)
        traces = np.array([inv_diagonal @ eigenvalues,
                           np.einsum('ij,ij->', u, inverse_u), inv_diagonal.sum()])
        if reml:
            value += np.linalg.slogdet(information)[1]
            ux = u.T @ inverse_x
            trace_adjustments = [
                inverse_x.T @ (eigenvalues[:, None]*inverse_x),
                ux.T @ ux,
                inverse_x.T @ inverse_x,
            ]
            traces -= np.array([np.einsum('ij,ji->', beta_cov, term)
                                for term in trace_adjustments])
        u_alpha = u.T @ alpha
        quadratic = np.array([np.dot(eigenvalues, alpha**2),
                              u_alpha @ u_alpha, alpha @ alpha])
        gradient = .5*np.exp(log_variances)*(traces-quadratic)
        if details:
            return MixedFit(float(value/2), beta, beta_cov, log_variances)
        return float(value/2), gradient

    starts = [np.log([.3, .2, .5]), np.log([.01, .01, 1.])]
    if initial is not None:
        starts.insert(0, initial)
    fits = []
    for start in starts:
        fit = minimize(evaluate, start, jac=True, method="L-BFGS-B",
                       bounds=[(-20, 8)] * 3,
                       options={"maxiter": 250, "ftol": 1e-10, "gtol": 1e-5})
        if fit.success and np.isfinite(fit.fun):
            fits.append(fit)
    if not fits:
        raise RuntimeError("Per-SNP variance-component optimization failed.")
    return evaluate(min(fits, key=lambda f: f.fun).x, details=True)


def refit_chromosome(y, calls, marker_info, kinship, pair, target):
    """Refit each SNP on complete cases; return ALL tests for genome-wide GC."""
    rows = []
    null_cache = {}
    workspace_cache = {}
    fit_cache = {}
    selected = np.flatnonzero(marker_filter(calls, target.chromosome, target.filter_mode))
    for ordinal, index in enumerate(selected):
        if ordinal % 100 == 0:
            print(f"  {target.assay}/{target.level}/{target.trait}/chr{target.chromosome}: SNP {ordinal+1}/{len(selected)}", flush=True)
        dosage = calls[index]
        keep = np.isfinite(dosage)
        if target.chromosome == "X":
            keep &= dosage != 1
        key = keep.tobytes()
        response = y[keep]
        k = kinship[np.ix_(keep, keep)]
        b = pair[np.ix_(keep, keep)]
        intercept = np.ones((keep.sum(), 1))
        ad = 1 - dosage[keep]
        design = np.column_stack([intercept, ad])
        if target.chromosome != "X":
            design = np.column_stack([design, dosage[keep] == 1])
        names = ["intercept", "add.P"] + ([] if target.chromosome == "X" else ["dom.P"])
        # Like lme4, drop aliased fixed-effect columns in design order. The
        # joint test uses the actual rank difference; absent terms get no Wald row.
        retained = [0]
        for column in range(1, design.shape[1]):
            if np.linalg.matrix_rank(design[:, retained + [column]]) > len(retained):
                retained.append(column)
        if len(retained) == 1:
            continue  # no genotype contrast in the complete-case sample
        names = [names[i] for i in retained]
        design = design[:, retained]
        if key not in null_cache:
            workspace_cache[key] = CovarianceWorkspace.prepare(k, b)
            null_cache[key] = fit_mixed_model(response, intercept, k, b, reml=False,
                                               workspace=workspace_cache[key])
        null = null_cache[key]
        genotype_key = (key, ad.tobytes())
        if genotype_key not in fit_cache:
            full = fit_mixed_model(response, design, k, b, reml=False,
                                   initial=null.log_variances, workspace=workspace_cache[key])
            if full.nll > null.nll + 1e-5:
                raise RuntimeError("Alternative ML fit is worse than nested null.")
            restricted = fit_mixed_model(response, design, k, b, reml=True,
                                         initial=full.log_variances, workspace=workspace_cache[key])
            fit_cache[genotype_key] = (full, restricted)
        full, restricted = fit_cache[genotype_key]
        stats = [("P", max(0., 2 * (null.nll - full.nll)), design.shape[1]-1, "ML_LRT")]
        if target.chromosome != "X":
            for column, name in enumerate(names[1:], start=1):
                wald = restricted.beta[column]**2 / restricted.beta_covariance[column, column]
                stats.append((name, float(wald), 1, "REML_Wald"))
        for name, statistic, df, kind in stats:
            marker = marker_info.iloc[index]
            rows.append(dict(assay=target.assay, level=target.level, trait=target.trait,
                             chr=target.chromosome, marker=marker["marker"],
                             position_mb=marker["position_mb"], **{"P.type": name},
                             lrt=statistic, df=df, n_mice=int(keep.sum()),
                             raw_p_value=chi2.sf(statistic, df), statistic_type=kind))
    return pd.DataFrame(rows, columns=[c for c in HIT_COLUMNS if c not in {"p_value", "lambda_gc"}])


def fixed_covariance_scan(y, calls, marker_info, kinship, pair, target, variances):
    """Approximate GLS Wald tests with one genome-wide null fit per phenotype.

    LOCO matrices still exclude the tested chromosome, but variance components
    are reused from the genome-wide null. Missing covariates are mean-imputed.
    No alternative-model variance fit or per-SNP likelihood ratio is performed.
    """
    n = len(y)
    covariance = variances[0]*kinship + variances[1]*pair + variances[2]*np.eye(n)
    inverse = cho_solve(cho_factor(covariance, lower=True), np.eye(n))
    vi_one = inverse.sum(axis=1)
    projection = inverse - np.outer(vi_one, vi_one)/vi_one.sum()
    py = projection @ y
    selected = np.flatnonzero(marker_filter(calls, target.chromosome, target.filter_mode))
    rows = []
    for start in range(0, len(selected), 512):
        indices = selected[start:start+512]
        raw = calls[indices].copy()
        if target.chromosome == "X":
            raw[raw == 1] = np.nan
        additive = 1-raw
        additive = np.where(np.isnan(additive), np.nanmean(additive,axis=1)[:,None], additive)
        a = additive @ projection
        aa = np.einsum('ij,ij->i',a,additive)
        ay = additive @ py
        good_a = aa > 1e-10
        add_only = np.divide(ay**2, aa, out=np.full(len(indices),np.nan),where=good_a)
        joint = add_only.copy()
        degrees = np.ones(len(indices),dtype=int)
        tests = []
        if target.chromosome != "X":
            dominance = np.where(np.isnan(raw),np.nan,(raw==1).astype(float))
            dominance = np.where(np.isnan(dominance),np.nanmean(dominance,axis=1)[:,None],dominance)
            d = dominance @ projection
            dd = np.einsum('ij,ij->i',d,dominance)
            ad = np.einsum('ij,ij->i',a,dominance)
            dy = dominance @ py
            determinant = aa*dd-ad**2
            full_rank = good_a & (dd>1e-10) & (determinant>1e-10*np.maximum(aa*dd,1))
            add_stat = add_only.copy()
            dom_stat = np.full(len(indices),np.nan)
            # Inverse of the 2x2 GLS information matrix; conditional Wald tests.
            joint[full_rank] = (dd[full_rank]*ay[full_rank]**2 + aa[full_rank]*dy[full_rank]**2
                                - 2*ad[full_rank]*ay[full_rank]*dy[full_rank])/determinant[full_rank]
            add_stat[full_rank] = (dd[full_rank]*ay[full_rank]-ad[full_rank]*dy[full_rank])**2/(dd[full_rank]*determinant[full_rank])
            dom_stat[full_rank] = (aa[full_rank]*dy[full_rank]-ad[full_rank]*ay[full_rank])**2/(aa[full_rank]*determinant[full_rank])
            degrees[full_rank] = 2
            tests.extend([('add.P',add_stat,np.ones(len(indices),dtype=int)),
                          ('dom.P',dom_stat,np.ones(len(indices),dtype=int))])
        tests.insert(0,('P',joint,degrees))
        for name, statistic, df in tests:
            valid = np.isfinite(statistic)
            if not valid.any():
                continue
            statistic = np.maximum(statistic[valid],0)
            info = marker_info.iloc[indices[valid]]
            rows.append(pd.DataFrame(dict(assay=target.assay,level=target.level,trait=target.trait,
                chr=target.chromosome,marker=info.marker.to_numpy(),position_mb=info.position_mb.to_numpy(),
                **{'P.type':name},lrt=statistic,df=df[valid],n_mice=n,
                raw_p_value=chi2.sf(statistic,df[valid]),statistic_type='APPROX_fixed_covariance_Wald')))
    columns = [c for c in HIT_COLUMNS if c not in {'p_value','lambda_gc'}]
    return pd.concat(rows,ignore_index=True)[columns] if rows else pd.DataFrame(columns=columns)


def calibrate_tests(tests):
    """Genome-wide genomic control, applied before significance selection.

    Convert p-values to chi-square(1) so autosomal joint and X tests share a
    calibration scale. Select traits by joint-test lambda > 1.05, as the reference summary script does.
    The paper specifies p-to-chi-square(1) conversion and division by lambda.
    Each test family uses its own lambda; the absent correction script prevents
    independently checking that detail for the component tests.
    """
    tests = tests.copy()
    joint = tests.loc[tests["P.type"].eq("P"), "raw_p_value"]
    joint_scores = chi2.isf(np.clip(joint.to_numpy(), np.finfo(float).tiny, 1), 1)
    correct_trait = len(joint_scores) > 0 and np.median(joint_scores)/chi2.ppf(.5, 1) > 1.05
    for _, group in tests.groupby("P.type"):
        scores = chi2.isf(np.clip(group.raw_p_value.to_numpy(), np.finfo(float).tiny, 1), 1)
        inflation = float(np.median(scores) / chi2.ppf(.5, 1))
        corrected = chi2.sf(scores / inflation, 1) if correct_trait and inflation > 0 else group.raw_p_value
        tests.loc[group.index, "lambda_gc"] = inflation
        tests.loc[group.index, "p_value"] = corrected
    return tests


# Locus grouping and LD-based boundary extension
def build_loci(hits: pd.DataFrame, max_gap_mb: float = 10.0) -> pd.DataFrame:
    """Group nearby significant SNPs within each assay/trait/test/chromosome."""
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
        # A gap over max_gap_mb starts a new preliminary locus.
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
    """Extend preliminary loci to nearby SNPs in strong linkage disequilibrium."""
    if loci.empty:
        return loci.copy()
    if not {"start.snp", "stop.snp"}.issubset(loci.columns):
        raise ValueError("Locus boundaries need start.snp and stop.snp marker IDs.")

    # This genotype panel supplies the denser map used for LD-based boundaries.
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


# Prepare assay inputs and run/resume scans
def _prepare_assay_scan(
    assay: str,
    study: StudyData,
) -> tuple[dict[str, pd.DataFrame], AssayScan]:
    """Align one assay's phenotypes and prepare its kinship and SNP data."""
    phenotype_tables = {}
    trait_list = pd.read_csv(study.data_root / f"trait.list.{assay.lower()}.csv", sep=";")
    assay_ids = None
    for level in TAXONOMIC_LEVELS:
        phenotypes, keep = load_phenotypes(
            study.data_root, assay, level, study.sample_ids,
        )
        ids = study.sample_ids[keep]
        if assay_ids is not None and not np.array_equal(assay_ids, ids):
            raise ValueError(f"Assay sample sets differ across taxonomic ranks for {assay}.")
        assay_ids = ids
        traits = trait_list[level].dropna().astype(str).tolist()
        missing = set(traits).difference(phenotypes.columns)
        if missing:
            raise ValueError(f"Missing listed {assay}/{level} phenotypes: {sorted(missing)}")
        phenotype_tables[level] = phenotypes.loc[:, traits]

    if assay_ids is None:
        raise ValueError(f"No samples available for assay {assay}.")

    keep = np.isin(study.sample_ids, assay_ids)
    assay_genotypes = study.genotypes[:, keep]
    pair = mating_pair_covariance(assay_ids)
    loco = make_loco_kinship(assay_genotypes, study.snp_info)

    # Exclude markers outside the autosome/X scan after building kinship.
    marker_mask = study.snp_info["chr"].isin(CHROMOSOMES).to_numpy()
    assay_snp_info = study.snp_info.loc[marker_mask].reset_index(drop=True)
    assay_genotypes = assay_genotypes[marker_mask]
    assay_scan = AssayScan(
        assay, assay_genotypes, assay_snp_info, pair, loco, study.threshold, study.filter_mode, study.method,
    )
    return phenotype_tables, assay_scan


def _make_scan_status(
    target: ScanTarget,
    n_mice: int,
    elapsed_seconds: float,
    chromosome_summaries: list[dict[str, float | int]] | None = None,
) -> dict[str, str | int | float]:
    """Build the checkpoint row for a completed or skipped phenotype scan."""
    if chromosome_summaries is None:
        metrics = {
            "markers_tested": 0,
            "significant_P": 0,
            "significant_add": 0,
            "significant_dom": 0,
            "lambda_P": np.nan,
            "lambda_add": np.nan,
            "lambda_dom": np.nan,
        }
        scan_state = "skipped_constant_phenotype"
    else:
        metrics = {
            name: sum(summary[name] for summary in chromosome_summaries)
            for name in ("markers_tested", "significant_P", "significant_add", "significant_dom")
        }
        for name in ("lambda_P", "lambda_add", "lambda_dom"):
            values = [
                summary[name]
                for summary in chromosome_summaries
                if np.isfinite(summary[name])
            ]
            metrics[name] = float(np.mean(values)) if values else np.nan
        scan_state = "complete"

    return {
        "version": SCAN_VERSION,
        "assay": target.assay,
        "level": target.level,
        "trait": target.trait,
        "status": scan_state,
        "n_mice": n_mice,
        **metrics,
        "elapsed_seconds": elapsed_seconds,
    }


def _scan_chromosome_job(job):
    y, calls, marker_info, kinship, pair, target, cache_root = job[:7]
    variances = job[7] if len(job) > 7 else None
    digest = hashlib.sha256(SCAN_VERSION.encode())
    digest.update(json.dumps([target.assay, target.level, target.trait,
                              target.chromosome, target.filter_mode, target.method]).encode())
    digest.update(marker_info.to_csv(index=False).encode())
    for array in [y, calls, kinship, pair]:
        digest.update(np.ascontiguousarray(array).tobytes())
    cached = cache_root / f"{digest.hexdigest()}.csv" if cache_root else None
    if cached is not None and cached.exists():
        tests = pd.read_csv(cached, dtype={"chr": str})
    else:
        with threadpool_limits(limits=1):
            if target.method == "fast":
                tests = fixed_covariance_scan(y, calls, marker_info, kinship, pair, target, variances)
            else:
                tests = refit_chromosome(y, calls, marker_info, kinship, pair, target)
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            temporary = cached.with_suffix(".tmp")
            tests.to_csv(temporary, index=False)
            temporary.replace(cached)
    print(f"  {target.assay}/{target.level}/{target.trait}/chr{target.chromosome}: "
          f"{len(tests)} tests complete" + ("; checkpoint saved" if cached is not None else ""), flush=True)
    return tests


def _scan_phenotype(
    values: np.ndarray,
    level: str,
    trait: str,
    assay_scan: AssayScan,
    cache_root: Path | None = None,
    executor=None,
) -> tuple[pd.DataFrame, dict[str, str | int | float]]:
    """Scan one phenotype across chromosomes and summarize its checkpoint."""
    target = ScanTarget(
        assay_scan.assay, level, trait, assay_scan.threshold, filter_mode=assay_scan.filter_mode, method=assay_scan.method,
    )
    started = time.monotonic()
    spread = float(np.std(values))
    if not np.isfinite(values).all():
        raise ValueError(f"Phenotype {target.assay}/{level}/{trait} contains non-finite values.")
    if spread == 0:
        return (
            pd.DataFrame(columns=HIT_COLUMNS),
            _make_scan_status(target, len(values), time.monotonic() - started),
        )
    if not np.isfinite(spread):
        raise ValueError(f"Phenotype {target.assay}/{level}/{trait} is constant or invalid.")

    y = (values - np.mean(values)) / spread
    fixed_variances = None
    if target.method == "fast":
        # X's LOCO matrix contains all autosomes: a single genome-wide null fit.
        fit = fit_mixed_model(y, np.ones((len(y),1)), assay_scan.loco["X"],
                              assay_scan.pair, reml=True)
        fixed_variances = np.exp(fit.log_variances)
    jobs = []
    for chromosome in CHROMOSOMES:
        mask = assay_scan.snp_info["chr"].eq(chromosome).to_numpy()
        chromosome_target = ScanTarget(target.assay, level, trait, target.threshold,
                                       chromosome, target.filter_mode, target.method)
        jobs.append((y, assay_scan.genotypes[mask],
                     assay_scan.snp_info.loc[mask].reset_index(drop=True),
                     assay_scan.loco[chromosome], assay_scan.pair,
                     chromosome_target, cache_root if target.method == "refit" else None, fixed_variances))
    all_tests = list(executor.map(_scan_chromosome_job, jobs) if executor is not None
                     else map(_scan_chromosome_job, jobs))
    tests = calibrate_tests(pd.concat(all_tests, ignore_index=True))
    hit_frame = tests.loc[tests.p_value < target.threshold, HIT_COLUMNS].copy()
    summary = {"markers_tested": tests[["chr", "marker"]].drop_duplicates().shape[0]}
    for name, short in [("P", "P"), ("add.P", "add"), ("dom.P", "dom")]:
        group = tests.loc[tests["P.type"].eq(name)]
        summary[f"lambda_{short}"] = group.lambda_gc.iloc[0] if len(group) else np.nan
        summary[f"significant_{short}"] = int(hit_frame["P.type"].eq(name).sum())
    status = _make_scan_status(target, len(values), time.monotonic()-started, [summary])
    return hit_frame, status


# Run or resume scans and write Figure 2 result tables
def run_mapping(
    root: Path,
    *,
    threshold: float = STUDY_WIDE_THRESHOLD,
    run_tag: str = "studywide",
    resume: bool = True,
    filter_mode: str = "reference",
    workers: int | None = None,
    method: str = "fast",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run or resume all assay/taxon scans and save hits, checkpoints, and loci."""
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError(f"Association threshold must be between 0 and 1; received {threshold}.")
    if run_tag not in {"studywide", "paper_bonferroni"}:
        raise ValueError(f"Unsupported mapping run tag: {run_tag}")
    root = Path(root)
    data_root = root / "reference_code" / "Data"
    results_root = root / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    if filter_mode not in {"reference", "maf"}:
        raise ValueError("filter_mode must be reference or maf")
    if method not in {"fast", "refit"}:
        raise ValueError("method must be fast or refit")
    suffix = f"_{method}_v4_{filter_mode}_{run_tag}"
    hits_path = results_root / f"figure_2_significant_snps{suffix}.csv"
    status_path = results_root / f"figure_2_mapping_status{suffix}.csv"

    manifest_path = results_root / f"figure_2_manifest{suffix}.json"
    input_paths = sorted(p for p in data_root.rglob("*") if p.is_file()
                         and p.suffix in {".csv", ".bed", ".bim", ".fam", ".Rdata"})
    fingerprints = {str(p.relative_to(data_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in input_paths}
    manifest = {"version": SCAN_VERSION, "threshold": threshold, "filter_mode": filter_mode, "method": method, "inputs": fingerprints}
    if resume and status_path.exists():
        if not manifest_path.exists() or json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Checkpoint inputs/model/threshold differ; use resume=False for a fresh run.")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    # Keep completed traits as checkpoints so an interrupted run can resume.
    if status_path.exists() and resume:
        existing_status = pd.read_csv(status_path)
        versions = set(existing_status["version"].dropna())
        if versions and versions != {SCAN_VERSION}:
            raise ValueError(f"Existing mapping outputs use a different model version: {versions}")
        if not hits_path.is_file():
            raise FileNotFoundError(
                "Mapping checkpoint exists but its SNP results are missing: "
                f"{hits_path}"
            )
    else:
        existing_status = pd.DataFrame(columns=STATUS_COLUMNS)
        existing_status.to_csv(status_path, index=False)
        pd.DataFrame(columns=HIT_COLUMNS).to_csv(hits_path, index=False)

    completed = set()
    if not existing_status.empty:
        completed = set(zip(
            existing_status["assay"],
            existing_status["level"],
            existing_status["trait"],
        ))

    genotypes, sample_ids, snp_info = load_genotypes(data_root)
    study = StudyData(data_root, genotypes, sample_ids, snp_info, threshold, filter_mode, method)
    expected_scans = 0
    if workers is None:
        workers = int(os.environ.get("FIGURE2_WORKERS", min(4, os.cpu_count() or 1)))
    if workers < 1:
        raise ValueError("workers must be positive")
    pool = (ProcessPoolExecutor(max_workers=workers,
                               mp_context=multiprocessing.get_context("spawn"))
            if workers > 1 else nullcontext(None))
    print(f"Figure 2: {method} method; {workers} chromosome workers", flush=True)
    with threadpool_limits(limits=1), pool as executor:
        # Reuse each assay's aligned samples and kinship matrices across traits.
        for assay in ASSAYS:
            phenotype_tables, assay_scan = _prepare_assay_scan(assay, study)
            expected_scans += sum(len(table.columns) for table in phenotype_tables.values())

            for level, phenotypes in phenotype_tables.items():
                for trait in phenotypes.columns:
                    key = (assay, level, trait)
                    if resume and key in completed:
                        continue
                    values = phenotypes[trait].to_numpy(dtype=float)
                    hit_frame, status = _scan_phenotype(
                        values,
                        level,
                        trait,
                        assay_scan,
                        results_root / "figure_2_refit_chromosomes",
                        executor,
                    )
                    if not hit_frame.empty:
                        hit_frame.to_csv(hits_path, mode="a", header=False, index=False)
                    pd.DataFrame([status], columns=STATUS_COLUMNS).to_csv(
                        status_path, mode="a", header=False, index=False,
                    )
                    message = (
                        f"{assay}/{level}/{trait}: skipped; constant phenotype"
                        if status["status"] == "skipped_constant_phenotype"
                        else (
                            f"{assay}/{level}/{trait}: {len(hit_frame)} significant SNP-test rows "
                            f"({status['elapsed_seconds']:.1f}s)"
                        )
                    )
                    print(message, flush=True)

    # Only assemble loci after every expected trait has a checkpoint.
    status_frame = pd.read_csv(status_path)
    if status_frame.empty:
        raise RuntimeError("The LOCO mapping did not finish any phenotype scans.")
    if set(status_frame["version"].dropna()) != {SCAN_VERSION}:
        raise ValueError("The mapping checkpoint contains mixed scan versions.")
    completed_scans = set(zip(status_frame["assay"], status_frame["level"], status_frame["trait"]))
    if len(completed_scans) < expected_scans:
        raise RuntimeError(
            f"Mapping incomplete: {len(completed_scans)} of {expected_scans} "
            "phenotype scans are checkpointed; "
            "rerun this cell to resume."
        )

    hits = pd.read_csv(hits_path)
    if not hits.empty:
        hits = hits.drop_duplicates(
            ["assay", "level", "trait", "chr", "marker", "P.type"], keep="last"
        )
        hits.to_csv(hits_path, index=False)
    loci = expand_loci_by_ld(build_loci(hits), data_root)
    loci.to_csv(results_root / f"figure_2_loci{suffix}.csv", index=False)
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


if __name__ == "__main__":
    run_mapping(Path(__file__).resolve().parents[1])
