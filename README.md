We predict full poverty CDFs for surveys where the true distribution is not observed.
First, PCA is applied to historical survey CDFs to learn a low-dimensional representation of distribution shapes.
Second, survey-level summary statistics (mean, median, dispersion, quantiles, inequality measures) are regressed onto the PCA components.
For an unseen survey, its statistics are used to predict latent PCA coordinates, which are then inverse-transformed to reconstruct the full CDF.
Validation is done with leave-one-out cross-validation, where the held-out survey CDF is never used during training.
