# Figure 2 and bacterial clustering: equations and interpretation

This note summarizes the equations used by the current Figure 2 and bacterial clustering workflows. The implementations are in [`figure_2_gwas.py`](./figure_2_gwas.py) and [`host_genetic_bacterial_clusters.py`](./host_genetic_bacterial_clusters.py). These equations describe the current implementation; they are not a claim that every modeling choice exactly reproduces the paper's original analysis.

## Figure 2: fast approximate independent scan (current default)

The user requested a faster approximate calculation after the full per-SNP
refitting proved too slow. `figure_2.ipynb` now defaults to `SOURCE = "fast"`;
`run_mapping()` defaults to `method="fast"`. Run
`.venv/bin/python scripts/run_figure_2.py` to calculate and render it.

This figure is calculated from the supplied genotypes and phenotype tables.
It does **not** substitute published associations for calculated associations.
The main image is `results/figure_2.png`, explicitly titled “Approximate
independent scan — fixed covariance”. A separate comparison is saved to
`results/overlays/figure_2_fast_paper_overlay.png`. Results and checkpoints use
`_fast_v4_reference_studywide.csv`, separate from all previous runs.

### Completed fast-run results

All 239 listed assay/trait entries completed successfully. The sum of mapping
times was 9.92 minutes (excluding input preparation,
LD expansion, and rendering); median time was 2.45 seconds per trait.
The scan produced **1,640 significant SNP-test rows**, **789 LD-expanded
locus/test rows**, and **467 unique significant markers**. Maximum
marker recurrence was 10 assay/level/trait combinations.
Both the main figure and published-comparison overlay were regenerated from
these approximate results. These counts are not counts of unique biological loci.

### What is approximated to make it fast

For each assay/trait, the program fits one intercept-only REML null model using
the centered genome-wide **autosomal** kinship matrix and mating-pair covariance:

$$V = \sigma_g^2 K + \sigma_b^2 B + \sigma_e^2 I.$$

The fitted three variance components are reused for every chromosome and SNP of
that phenotype. For chromosome c, it constructs

$$\widehat V_c = \widehat\sigma_g^2 K_{-c} + \widehat\sigma_b^2 B
+ \widehat\sigma_e^2 I.$$

Autosomal LOCO matrices omit the tested chromosome and exclude X/Y/M; X uses
all autosomes, following the reference kinship script. The covariance matrix
therefore changes across chromosomes, but the variance coefficients do not.

After projecting out the intercept, the code solves the additive/dominance GLS
regression in vectorized batches. It uses a joint Wald statistic
$\widehat\beta^T\operatorname{Cov}(\widehat\beta)^{-1}\widehat\beta$ and conditional
one-df component Wald statistics. Joint df is the number of estimable SNP terms;
X gets an additive-only test. The `lrt` output column is a historical name:
**in this fast run it contains Wald statistics, not likelihood ratios**.
`statistic_type=APPROX_fixed_covariance_Wald` identifies them explicitly.

Missing additive and dominance covariates are mean-imputed separately for each
marker. X heterozygotes are treated as missing before imputation. `n_mice` is
the full phenotype sample count used after imputation, not the number of
observed genotype calls. These choices avoid per-SNP sample-subset refits.

### Problems and interpretation limits

- **No per-SNP covariance refitting:** a true association can affect estimated
  variance components. Holding them fixed can change p-values, effect precision,
  and which markers and loci are significant, especially for strong effects.
- **Only one variance fit per phenotype:** coefficients fitted using all
  autosomes can absorb signal from the tested chromosome. Substituting a LOCO
  matrix afterward does not fully undo this proximal-contamination issue.
- **Different hypothesis-test calculation:** joint Wald tests replace the
  paper's refitted ML likelihood-ratio test; component tests also reuse the null
  covariance rather than a full-model REML covariance. Finite-sample calibration
  and extreme p-values can differ from the paper.
- **Imputation rather than complete-case fitting:** missing-call and X
  heterozygote handling differ from the reference. Imputation uncertainty is
  ignored, so standard errors and significance can be distorted.
- **Genomic control is not a repair for all these issues:** it rescales the
  overall statistic distribution but cannot guarantee correct tail probabilities
  or restore the paper's association set. Counts may be higher or lower; close
  visual agreement is not proof of numerical replication.

Use this output as an exploratory reproduction of the broad genomic pattern,
not an exact replication or a validated final list of significant associations.
The previous slow model remains available with `SOURCE = "refit"` or
`run_mapping(..., method="refit")`; it is **not** run by default.

### Choices retained from the reference workflow

The assay-specific trait lists contain 99 DNA and 140 RNA entries; constant
phenotypes are explicitly skipped. Abundances are inverse-logit transformed and
standardized. The default `filter_mode="reference"` retains the supplied R
script's coding-dependent `mean(1-dosage)/2` filter for comparison. This is **not
conventional MAF**, can change when allele labels reverse, and is an additional
limitation. `filter_mode="maf"` selects the corrected allele-invariant filter
for a separate sensitivity run; it is not the current default.

All chromosome test statistics are collected before genomic calibration.
Raw p-values are transformed to chi-square(1) quantiles. Lambda is the median
observed quantile divided by its null median. The reference summary script
selects corrected traits using joint-test lambda > 1.05; this implementation
follows that gate and divides each test family's quantiles by its own lambda.
The paper describes genomic control, but the original correction script is
missing, leaving the component-test details unverified. Raw and corrected
p-values and lambda are retained in significant-hit outputs.

The study-wide cutoff is `0.05 / (32625 * 118.2177)` (about 1.30e-8).
Significant markers are grouped within 10 Mb and extended using the supplied
pre-LD genotype panel at r² >= 0.9; nearby expanded intervals are merged.
Panel A counts interval/test records, retaining separate joint/additive/dominance
rows. Panel B deduplicates each marker within assay/level/trait. A's color scale
is fixed at 0–30 and B's at 0–20. Panel A uses exact coverage rather than the
reference R plot's approximate 1-Mb sampling; B uses 0.5-Mb display strokes.

### Why there is no separate subcross effect

The [author response, Reviewer 1 comment 3](https://elifesciences.org/articles/75419/peer-reviews)
compares the GWAS model with added genotype PCs or nested subcross/mating-pair
effects on 27 RNA genus traits. They retained kinship plus mating pair because
it had the lowest BIC except for Odoribacter and the lowest inflation diagnostics.
They added subcross to the **heritability** model instead. Thus its absence here
matches the Figure 2 model, rather than being a new speed approximation.

Mating pairs remain inferred from the first ten characters of normalized mouse
IDs; original metadata confirming that interpretation are absent.

### Computation and comparisons

Chromosomes run on four worker processes by default (`FIGURE2_WORKERS` overrides
this). Completed phenotypes are checkpointed; a partial fast phenotype is
recomputed on restart. Input hashes, method, threshold, and version prevent
reuse of incompatible output. Per-chromosome raw CSV caching is disabled in
fast mode to avoid writing millions of unnecessary rows.

Eight regression tests pass, including fixed-covariance GLS against a direct
matrix calculation and exact-mode checks against an independent dense likelihood.
Those tests verify implementation, **not statistical equivalence to the paper**.
The earlier 13.38x speed measurement in `figure_2_speed_benchmark.json` concerns
the optimized exact solver, not this much faster approximate method.

`SOURCE = "published"` provides a supplement-derived comparison image only.
Published intervals/marker lists are not substituted into the independent scan.
Historical full-refit and legacy approximate outputs remain separate and should
not be confused with the current fast-v4 results.

## Figure 1: heritability and SNP PVE

Figure 1 presents three related but distinct quantities: model-based heritability from a genome-wide relationship matrix, chip heritability from a per-SNP standardized relationship matrix, and PVE from a selected set of significant SNPs treated as fixed predictors.

### Heritability from the centered GRM

The centered GRM is constructed from genotype dosages centered at each SNP's sample mean, then divided by the number of SNPs and normalized so its mean diagonal is 1:

$$
K_{\mathrm{centered}}
=\frac{Z^{\mathsf T}Z}{M},
\qquad
K=\frac{K_{\mathrm{centered}}}
{\operatorname{mean}(\operatorname{diag}(K_{\mathrm{centered}}))}.
$$

For each bacterial trait, the REML model is

$$
V_{\mathrm{h2}}
=\sigma_g^2K+\sigma_s^2F+\sigma_b^2B+\sigma_e^2I,
$$

where $F$ groups mice within subcrosses and $B$ groups mice within the assumed mating pairs. The fixed effect is an intercept. Since the mean diagonals of $K$, $F$, $B$, and $I$ are all 1, the reported genetic coefficient is also the genetic component's share of average modeled marginal variance:

$$
h^2
=\frac{\sigma_g^2}
{\sigma_g^2+\sigma_s^2+\sigma_b^2+\sigma_e^2}.
$$

This is the fitted contribution of the centered genome-wide GRM under this model; it is not the fraction explained by one bacterial strain's significant loci.

### Chip heritability

Chip heritability uses a different GRM, $K_{\mathrm{std}}$, formed by standardizing SNPs individually before constructing the relationship matrix, then normalizing the resulting matrix to mean diagonal 1. Its covariance model is

$$
V_{\mathrm{chip}}
=\sigma_{g,\mathrm{chip}}^2K_{\mathrm{std}}
+\sigma_s^2F+\sigma_b^2B+\sigma_e^2I.
$$

With the same unit-mean-diagonal convention, the chip estimate is

$$
h_{\mathrm{chip}}
=\frac{\sigma_{g,\mathrm{chip}}^2}
{\sigma_{g,\mathrm{chip}}^2+\sigma_s^2+\sigma_b^2+\sigma_e^2}.
$$

It is a genome-wide random-effect estimate based on the standardized SNP relationship matrix, not a sum of single-SNP effects. Per-SNP standardization changes how variants contribute to the GRM, so chip heritability can differ from the centered-GRM $h^2$.

### PVE from significant SNPs

For each trait, the Figure 1 PVE analysis combines the selected significant markers and fits them jointly as fixed effects. In the additive-only fit,

$$
y=\mu\mathbf{1}+X_A\beta_A+\varepsilon,
\qquad
\operatorname{Cov}(\varepsilon)
=\sigma_g^2K+\sigma_s^2F+\sigma_b^2B+\sigma_e^2I.
$$

The additive-plus-dominance fit adds dominance-coded predictors:

$$
y=\mu\mathbf{1}+X_A\beta_A+X_D\beta_D+\varepsilon.
$$

In this notebook's PVE implementation, the random covariance retains both $F$ and $B$ for consistency with its heritability fit; the paper's original PVE script used the mating-pair term without a separate subcross term.

The code computes the fitted genetic signal from the fixed SNP predictors and divides its sample variance by that variance plus the average diagonal contribution from the fitted random covariance:

$$
\mathrm{PVE}
=\frac{\operatorname{Var}(X\widehat{\beta})}
{\operatorname{Var}(X\widehat{\beta})
+\sigma_g^2\operatorname{mean}(\operatorname{diag}(K))
+\sigma_s^2\operatorname{mean}(\operatorname{diag}(F))
+\sigma_b^2\operatorname{mean}(\operatorname{diag}(B))
+\sigma_e^2}.
$$

The additive-plus-dominance PVE is **not** dominance-only PVE: it is the variance explained by the same selected SNP set when both predictor types are fitted together. These are in-sample estimates for markers selected as significant, so they can be optimistic and are not out-of-sample validation.

### How to compare the three Figure 1 quantities

| Quantity | Genetic signal represented | Main interpretation |
|---|---|---|
| Centered-GRM $h^2$ | Random effect from the centered, unit-mean-diagonal GRM | Genome-wide relatedness-associated variance under the model |
| Chip heritability | Random effect from the per-SNP standardized, unit-mean-diagonal GRM | Genome-wide relationship signal with different SNP weighting |
| Additive / additive-plus-dominance PVE | Fixed effects of selected significant SNPs, fitted jointly | In-sample variance explained by that selected marker set |

The heritability estimates use all included SNPs through a random relationship matrix; the PVE estimates use selected markers directly as fixed predictors. Their values are therefore not expected to match, nor should an individual SNP's association p-value be read as its PVE.

## Bacterial clustering by shared host-associated regions

For each OTU $i$ and fixed 10-Mb host-genome window $k$, the analysis forms a binary profile:

$$
X_{ik} =
\begin{cases}
1,&\text{if OTU }i\text{ has at least one significant SNP in window }k,\\
0,&\text{otherwise.}
\end{cases}
$$

Similarity between OTUs is measured by Jaccard similarity,

$$
J(i,j)=\frac{\sum_k X_{ik}X_{jk}}
{\sum_k \mathbf{1}(X_{ik}+X_{jk}>0)},
\qquad d_J(i,j)=1-J(i,j),
$$

then hierarchical clustering uses average linkage on $d_J$. The number of clusters is selected by the highest mean silhouette score among 2–10 candidate clusters. This groups OTUs by **where they have significant associations**, not by effect direction or effect size.

To test taxonomic enrichment, the code counts same-taxon pairs within the selected clusters:

$$
T=\sum_{c,t}\binom{n_{ct}}{2},
$$

where $n_{ct}$ is the number of OTUs of taxon $t$ in cluster $c$. Taxonomy labels are shuffled across OTUs to form a null distribution; the reported one-sided permutation $p$-value is the fraction of shuffled counts at least as large as observed, with a small-sample correction. The analysis then applies Benjamini–Hochberg correction across taxonomy ranks within each assay.

**Important:** this clustering script currently reads the earlier study-wide hit file, `figure_2_significant_snps.csv`, not the newer per-phenotype Bonferroni Figure 2 results. Its cluster memberships are therefore based on a different significance cutoff.

## Abundance similarity heatmap

For the abundance heatmap, let $a_{si}$ be the relative abundance of SV $i$ in sample $s$. The code ranks each SV's abundances across samples (using average ranks for ties), then calculates pairwise Spearman correlations:

$$
\rho_{ij}=\operatorname{corr}\big(\operatorname{rank}(a_{\cdot i}),
                                  \operatorname{rank}(a_{\cdot j})\big).
$$

For display ordering, it converts correlations to distances,

$$
d_{ij}=\frac{1-\rho_{ij}}{2},
$$

and uses average-linkage hierarchical clustering. The heatmap color is still $\rho_{ij}$: red is positive co-variation, blue is negative association, and the diagonal is 1. This is descriptive correlation—not a test of direct interaction or causation—and negative correlations can be affected by the compositional nature of relative abundance.

