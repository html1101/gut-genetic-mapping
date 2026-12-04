# Figure 2 and bacterial clustering: equations and interpretation

This note summarizes the equations used by the current Figure 2 and bacterial clustering workflows. The implementations are in [`figure_2_gwas.py`](./figure_2_gwas.py) and [`host_genetic_bacterial_clusters.py`](./host_genetic_bacterial_clusters.py). These equations describe the current implementation; they are not a claim that every modeling choice exactly reproduces the paper's original analysis.

## Figure 2: association scan and plotted counts

### Mixed-model null

For each bacterial trait $y$ and chromosome $c$, the scan builds a leave-one-chromosome-out kinship matrix from mean-centered, mean-imputed genotype dosages:

$$
K_{-c} = \frac{Z_{-c}^{\mathsf T}Z_{-c}}{m_{-c}}
$$

where $Z_{-c}$ contains genotype markers outside chromosome $c$, and $m_{-c}$ is their number. The kinship matrix is **not standardized to mean diagonal 1**.

The null-model covariance is

$$
V_c = \sigma_g^2 K_{-c} + \sigma_b^2 B + \sigma_e^2 I
$$

where $B_{ij}=1$ if mice $i$ and $j$ share the same first-10-character mating-pair label, and $I$ is the identity matrix. This is the same mating-pair matrix called $B$ in the Figure 1 notebook; Figure 2's code calls it `pair`. Variance components are estimated by REML under an intercept-only model, then held fixed while SNPs on chromosome $c$ are tested.

Figure 1 also includes a subcross covariance matrix $F$:

$$
V_{\mathrm{Fig.\ 1}} = \sigma_g^2 K + \sigma_f^2 F + \sigma_b^2 B + \sigma_e^2 I.
$$

Figure 2 does **not** include $F$. Its null covariance has the LOCO kinship term, the mating-pair term $B$, and residual variance, but no separate subcross random effect. This is an implementation simplification, not a result showing that subcross effects are absent or unnecessary. Because mating pairs are nested within subcrosses in the ID-derived grouping, the two covariance terms could also be correlated and would need to be evaluated together in a model comparison.

### SNP tests

For a SNP, the alternative model adds an additive genotype term, a heterozygote/dominance term, or both:

$$
y = \mu\mathbf{1} + x_A\beta_A + x_D\beta_D + \varepsilon,
\qquad \varepsilon\sim N(0,V_c)
$$

Here $x_A$ is the additive genotype coding and $x_D$ indicates heterozygotes. Let $P$ denote the generalized least-squares projection that accounts for $V_c$ and the intercept. The null residual sum of squares is

$$
RSS_0 = y^{\mathsf T}Py.
$$

For a tested SNP, the code computes the corresponding $RSS_1$ after adding its effect term(s), then uses

$$
LRT = n\log\left(\frac{RSS_0}{RSS_1}\right).
$$

Joint additive-plus-dominance tests use a $\chi^2_2$ reference distribution; conditional additive and dominance tests use $\chi^2_1$. Chromosome X is tested additively only. These are approximate tests because the covariance is fitted under the null and not re-estimated for each SNP.

The Figure 2 notebook uses the per-phenotype Bonferroni threshold

$$
p < \frac{0.05}{32{,}625} \approx 1.53\times10^{-6}
$$

It does **not** apply an additional correction across all bacterial traits or taxonomic levels.

### How the null model is used for each SNP test

For one assay and one bacterial trait, the input phenotype is a vector $y$ with one abundance value per mouse, aligned to the genotype samples. The source values are transformed with the inverse-logit function and then standardized to mean 0 and standard deviation 1.

For each chromosome $c$, the null model contains an intercept but no tested SNP:

$$
y = \mu\mathbf{1}+\varepsilon,\qquad
\operatorname{Cov}(\varepsilon)=V_c
=\sigma_g^2K_{-c}+\sigma_b^2B+\sigma_e^2I.
$$

Here $K_{-c}$ accounts for genome-wide relatedness using markers outside the chromosome being tested, and $B$ accounts for the assumed mating-pair grouping. REML estimates the three variance components for this trait and chromosome. The fitted covariance is then used to construct the generalized least-squares projection

$$
P=V_c^{-1}
-V_c^{-1}\mathbf{1}
(\mathbf{1}^{\mathsf T}V_c^{-1}\mathbf{1})^{-1}
\mathbf{1}^{\mathsf T}V_c^{-1}.
$$

This projection accounts for both the intercept and the non-independent errors implied by $V_c$. The null residual sum of squares is $RSS_0=y^{\mathsf T}Py$.

For each autosomal SNP, the code constructs an additive genotype column $x_A$ and a dominance column $x_D$ that indicates heterozygotes. It compares the null to three alternatives:

- **Joint test:** add both $x_A$ and $x_D$, testing whether the SNP has an association through either modeled component.
- **Additive conditional test:** test the additive term after including dominance.
- **Dominance conditional test:** test dominance after including the additive term.

For example, the joint alternative is

$$
y=\mu\mathbf{1}+x_A\beta_A+x_D\beta_D+\varepsilon,
\qquad \operatorname{Cov}(\varepsilon)=V_c.
$$

The code estimates the SNP-effect coefficients by generalized least squares with the fitted covariance held fixed, and calculates the alternative residual sum of squares $RSS_1$. It summarizes the improvement over the null with

$$
LRT=n\log\left(\frac{RSS_0}{RSS_1}\right).
$$

A larger LRT indicates a larger improvement relative to the null. The p-value is obtained from a chi-square reference distribution: 2 degrees of freedom for the joint autosomal test and 1 degree of freedom for each conditional test. Chromosome X is tested additively only.

The word *conditional* here means the SNP is tested after accounting for the fitted kinship and mating-pair covariance; the conditional additive and dominance tests additionally account for the other genotype term. This is not a comparison of raw abundance values by genotype.

The null covariance is fitted once for each trait and chromosome, then **held fixed while SNPs on that chromosome are tested**. The variance components are not re-estimated for each SNP. This makes the genome scan computationally feasible, but these are approximate plug-in likelihood-ratio tests rather than full alternative-model REML fits.

The significant-hit output contains the bacterial trait, assay, chromosome, SNP marker and position, test type, p-value, and sample size. Those rows feed Panel A (overlapping, LD-expanded intervals) and Panel B (recurrence of significant markers). The output does not retain SNP effect estimates, so the plotted results identify association locations but do not show whether an allele raises or lowers abundance or the size of that effect.

### Panel A and B

Panel A's color at genomic position $x$ is based on the number of plotted interval records covering that position:

$$
C_A(x)=\sum_j \mathbf{1}\{L_j \le x \le R_j\}
$$

where each record is associated with an assay, bacterial trait, taxonomic level, and test type. Intervals are extended using nearby SNPs with $r^2\ge 0.9$ and then nearby intervals are merged. The color scale is capped at 30, so higher overlaps share the darkest color.

Panel B counts how many distinct assay/trait/level combinations flagged a marker:

$$
C_B(m)=\left|\{(\text{assay},\text{trait},\text{level}) : m\text{ is significant}\}\right|
$$

Repeated $P$, additive, and dominance tests for the same marker and combination are collapsed. The plotted 0.5-Mb width is only for visibility; it does not mean the association spans that distance.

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

## Implementation caveat

One detail worth checking before treating the exact Figure 2 SNP set as final: the current scan's frequency filter computes `mean(1 - genotype_calls)/2` and filters that value, rather than calculating conventional minor-allele frequency $\min(p,1-p)$. That is not generally equivalent to a standard MAF filter and may make SNP inclusion depend on allele coding. This filter should be corrected and the scan rerun for a fully reliable final association set.
