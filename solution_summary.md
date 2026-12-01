# Project 2: Solution Summary

- **Kaggle team name:** The Genome R&D Division
- **Selected submission:** TODO (timestamp), public score **0.142** (commit `868764c`, `results/submission.csv`)

## Theory questions

**a) Differences in data collection lead to differences in the scRNA-seq data. This can include library size differences, ambient RNA contamination, altered gene expression due to patient heterogenitiy or conditions under which the experiment was performed. To correct batch effects you can use various data integration techniques e.g. scVI which includes a batch covariate in the model.

**b) 

- Reference-based:
  - Pros: directly interpretable
  - Cons: bias when bulk differs from reference e.g. platform differences
- Reference-free (unsupervised):
  - Pros: completely unbiased, may include uncharacterized cell types (e.g. unique gene expression profile of some novel cancer subpopulation)
  - Cons: additional labelling and interpretation is required for clusters

## Approach

**Validation.** All choices were made with leave-one-patient-out cross-validation over the 5 training patients. Settings were compared with a paired one-SE rule: per held-out patient we took the difference in Brier score between the new setting and the current one. A new setting was adopted only if its mean improvement exceeded one standard error of these differences.

**Preprocessing.** Counts were normalised with log1p(counts per 10k). 

**Cell-type annotation.**
- Marker genes: we picked the top 100 per cell type (~765 genes) with scanpy `rank_genes_groups` (default t-test) on the training cells. Inside cross-validation they were re-selected on each training fold.
- Classifier: a multinomial logistic regression on per-gene scaled marker expression, with strong regularisation (C = 0.003).

**Bulk deconvolution.** We used reference-based NNLS. For each replicate:
1. Build a signature (marker genes × cell types) from the cells of its own sample: mean raw counts per cell of each type, with cells weighted by their predicted probabilities.
2. Shrink this signature towards the signature of all training cells by α = 50 pseudo-cells.
3. Fit the bulk counts with NNLS, scaling each gene by 1 / its mean signature value.
4. Normalise the coefficients to proportions.


## Contributions

TODO: state which parts you did yourself.
