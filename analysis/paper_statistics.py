"""Load published statistics used as overlays in the reproduction figures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


FIGURE_1_COLUMNS = (
    "h2",
    "chip",
    "pve_additive",
    "pve_additive_dominance",
)
FIGURE_2_COLUMNS = (
    "assay",
    "level",
    "trait",
    "chr",
    "start.LD.pos",
    "stop.LD.pos",
    "position_bp",
    "p_value",
    "P.type",
    "markers",
)


def load_published_figure1_estimates(supplement_path: Path) -> pd.DataFrame:
    """Return the paper's DNA/RNA estimates in tidy taxon-by-measure form."""
    raw = pd.read_excel(supplement_path, sheet_name="Heritability estimates", header=None)
    if raw.shape[1] < 9 or raw.shape[0] < 4:
        raise ValueError("The published Figure 1 supplement has an unexpected layout.")

    columns = [
        "taxon",
        "h2_DNA",
        "h2_RNA",
        "chip_DNA",
        "chip_RNA",
        "pve_additive_DNA",
        "pve_additive_RNA",
        "pve_additive_dominance_DNA",
        "pve_additive_dominance_RNA",
    ]
    estimates = raw.iloc[3:, :9].copy()
    estimates.columns = columns
    estimates = estimates.dropna(subset=["taxon"])
    estimates["taxon"] = estimates["taxon"].astype(str).str.strip()

    assays = []
    for assay in ("DNA", "RNA"):
        selected = pd.DataFrame({
            "assay": assay,
            "taxon": estimates["taxon"],
            "label": estimates["taxon"].str.replace(r"^SV(\d+)$", r"ASV\1", regex=True),
        })
        for measure in FIGURE_1_COLUMNS:
            selected[measure] = pd.to_numeric(
                estimates[f"{measure}_{assay}"], errors="coerce",
            )
        assays.append(selected)

    published = pd.concat(assays, ignore_index=True)
    if published.duplicated(["assay", "label"]).any():
        raise ValueError("The published Figure 1 supplement contains duplicate taxon labels.")
    return published


def load_published_figure2_loci(supplement_path: Path, *, collapse_tests: bool = False) -> pd.DataFrame:
    """Return published study-wide locus/test rows, preserving interval multiplicity."""
    loci = pd.read_excel(
        supplement_path,
        sheet_name="Study-wide significant loci",
    )
    required = {
        "sig.type", "dna.rna", "tax_level", "trait", "chr", "start.LD.pos",
        "stop.LD.pos", "peak.pos", "peak.P.type", "P.type",
    }
    missing = required.difference(loci.columns)
    if missing:
        raise ValueError(f"The published Figure 2 supplement is missing columns: {sorted(missing)}")

    loci = loci.loc[loci["sig.type"].eq("bon")].copy()
    if loci.empty:
        raise ValueError("The published Figure 2 supplement contains no Bonferroni loci.")
    loci["chr"] = loci["chr"].astype(str).str.removeprefix("chr")
    for column in ("start.LD.pos", "stop.LD.pos", "peak.pos", "peak.P.type"):
        loci[column] = pd.to_numeric(loci[column], errors="raise")

    interval_keys = [
        "dna.rna", "tax_level", "trait", "chr", "start.LD.pos", "stop.LD.pos",
    ]
    if collapse_tests:
        loci = loci.sort_values("peak.P.type").drop_duplicates(interval_keys, keep="first")
    loci = loci.rename(columns={
        "dna.rna": "assay",
        "tax_level": "level",
        "peak.pos": "position_bp",
        "peak.P.type": "p_value",
    })
    return loci.loc[:, FIGURE_2_COLUMNS].reset_index(drop=True)

def published_marker_counts(loci: pd.DataFrame, snp_info: pd.DataFrame) -> pd.DataFrame:
    """Recover marker recurrence from full supplement marker lists, not peaks."""
    rows = loci.assign(marker=loci["markers"].str.split(r",\s*")).explode("marker")
    rows["marker"] = rows["marker"].str.strip()
    if rows["marker"].isna().any() or rows["marker"].eq("").any():
        raise ValueError("Missing published marker list.")
    counts = (rows.drop_duplicates(["assay", "level", "trait", "marker"])
              .groupby("marker").size().rename("count").reset_index())
    counts = counts.merge(snp_info[["marker", "chr", "position_mb"]],
                          on="marker", how="left", validate="one_to_one")
    if counts.position_mb.isna().any():
        raise ValueError("Published significant markers missing from the genotype map.")
    return counts
