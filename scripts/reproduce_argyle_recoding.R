# Run from the project root: Rscript scripts/reproduce_argyle_recoding.R
# Compares original argyle source with a one-expression fix in memory.
# No Python recoding rewrite or heritability model is involved.
# Source revision: fce37d1a7d5bc627afc74ad80308b066af7186a4 (2017-10-12)
# https://github.com/andrewparkermorgan/argyle/tree/fce37d1a7d5bc627afc74ad80308b066af7186a4/R
source_dir <- "data/external/argyle_recoding_source"
argyle_source <- new.env()
sys.source(file.path(source_dir, "util.R"), envir = argyle_source)
sys.source(file.path(source_dir, "geno.R"), envir = argyle_source)

# One SNP, five mice. Genotype 2 is the more common homozygote.
calls <- c(0, 1, 2, 2, 2)
g <- matrix(calls, nrow = 1)
class(g) <- c("genotypes", "matrix", "array")
# This attribute is important: read.plink() sets "01", not "relative".
attr(g, "alleles") <- "01"

# Execute the library's actual public recoding function.
observed <- as.numeric(argyle_source$recode.genotypes(g, "relative"))
expected <- 2 - calls  # Reverse allele counts; homozygotes remain different.
print(data.frame(input = calls, expected = expected, library_output = observed))

# Isolate the faulty index calculation, exactly as written in the library.
homozygote_counts <- tabulate(calls + 1, nbins = 3)[c(1, 3)]
maj <- which.max(homozygote_counts) - 1
cat("\nHomozygote counts (genotype 0, genotype 2):", homozygote_counts, "\n")
cat("Library maj:", maj, "-- but the common homozygote is genotype 2.\n")
cat("Both homozygotes collapsed:", observed[1] == observed[3], "\n")
stopifnot(identical(observed, c(0, 1, 0, 0, 0)))

# Control: when genotype 0 is more common, this particular error is not triggered.
control <- g
control[] <- c(0, 0, 0, 1, 2)
control_output <- as.numeric(argyle_source$recode.genotypes(control, "relative"))
cat("Control output:", control_output, "\n")
stopifnot(identical(control_output, c(0, 0, 0, 1, 2)))
