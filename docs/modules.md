# Modules

- The namespace is flat: `pyst.<module>.<name>`. Modules are grouped by topic into layers.
- A layer may depend only on lower layers; a test enforces this for C++ includes and Python
  imports.
- Inside L0 the modules are ordered too: base, array, strings, random, special, linalg, fft,
  sparse; each may depend only on those before it. `pyst.tqdm`, `pyst.warnings` and the internal
  probe module stand with base.
- Code that several modules share (double-double arithmetic, polynomial approximation) lives in
  base.

## L0 Foundation

| Module | Content |
|---|---|
| `pyst` | `ndarray`, dtypes, creation, indexing, views, broadcasting, element-wise mathematics, reductions, sorting and searching, set operations, cumulative operations and differences, `einsum`, basic descriptive statistics (`mean`, `var`, `std`, `median`, `quantile`) |
| `pyst.strings` | functions on `string` arrays |
| `pyst.strings.results` | the named-tuple results of `pyst.strings` (`Split`) |
| `pyst.random` | the Philox generator, basic sampling (uniform, integers, shuffling, choice), quasi-random sequences (Sobol, Halton, Latin hypercube) |
| `pyst.special` | gamma, beta, error functions, incomplete functions, Bessel, hypergeometric and related functions; combinatorial and integer functions |
| `pyst.special.results` | the named-tuple results of `pyst.special` (`Fresnel`, `JacobiElliptic`, `LogGamma`) |
| `pyst.linalg` | solving, factorizations (LU, QR, Cholesky, SVD, eigenvalues), truncated decompositions (partial eigenvalues and singular values of dense and sparse matrices), norms, condition numbers, matrix functions, least squares, structured matrices (banded, Toeplitz, circulant) |
| `pyst.linalg.results` | the named-tuple results of `pyst.linalg` |
| `pyst.fft` | complex and real FFT, DCT, DST |
| `pyst.sparse` | CSR and CSC matrices, operations, direct and iterative solvers, matrix-free linear operators, the action of the matrix exponential |
| `pyst.sparse.results` | the results of `pyst.sparse`: named tuples (`Coordinates`, iterative methods) and the `Factor` of a factorization |
| `pyst.tqdm` | progress bars (the basis of `verbose=1`) |
| `pyst.warnings` | warning classes and helpers |

## L1 Data

| Module | Content |
|---|---|
| `pyst.DataFrame`, `pyst.Series`, `pyst.frame` | frames; grouping, joining, reshaping, missing values, categorical, datetime, windows |
| `pyst.io` | tables, arrays, images, audio and saved objects ([conventions](conventions.md) sections 11 and 12) |

## L2 Numerical analysis

| Module | Content |
|---|---|
| `pyst.poly` | polynomials in power and orthogonal bases, roots, fitting, differentiation and integration, function approximation (Chebyshev, rational) |
| `pyst.interp` | one-dimensional, gridded and scattered interpolation, splines |
| `pyst.calculus` | numerical differentiation (derivative, Jacobian, Hessian), integration (adaptive, multiple, sampled, quasi-Monte Carlo and Monte Carlo), series summation |
| `pyst.ode` | initial value problems (explicit and implicit methods, mass matrices, events, dense output), boundary value problems |
| `pyst.optim` | scalar roots and minima, multivariate minimization, least squares, nonlinear systems, constrained optimization, linear programming (simplex and interior point), global optimization |
| `pyst.graph` | traversal, shortest paths, spanning trees, flows, matching, centrality |
| `pyst.spatial` | distances, k-d tree neighbour search, convex hulls, Delaunay triangulation, Voronoi diagrams |
| `pyst.signal` | convolution and correlation, filter design and application, windows, spectral estimation, peak finding, resampling |
| `pyst.image` | n-dimensional filters, morphology, labelling and measurement, distance transforms, geometric transforms, orientation |

## L3 Statistics

| Module | Content |
|---|---|
| `pyst.dist` | distribution objects (density, distribution, quantile and survival functions, sampling, fitting); continuous, discrete and multivariate; extreme value distributions |
| `pyst.stats` | descriptive statistics beyond the basic ones (skewness, kurtosis, moments, ranks, correlation matrices, entropy, summaries), canonical correlation, correspondence analysis |
| `pyst.test` | t tests, nonparametric tests, goodness of fit, contingency tables, proportions, correlation tests, one-way and two-way ANOVA, MANOVA, multiple-comparison corrections, bootstrap and permutation, effect sizes, power and sample size |
| `pyst.regress` | linear, generalized linear, penalized, robust, quantile and nonlinear regression, mixed models, GEE, instrumental variables, model-based ANOVA tables, diagnostics |
| `pyst.smooth` | kernel density estimation, local regression, smoothing splines |
| `pyst.ts` | autocorrelation, ARIMA family, exponential smoothing, state space and Kalman filtering, decomposition, unit-root tests, VAR, GARCH |
| `pyst.survival` | Kaplan–Meier, log-rank, Cox, accelerated failure time models |
| `pyst.bayes` | MCMC samplers with convergence diagnostics, conjugate priors |

## L4 Learning

| Module | Content |
|---|---|
| `pyst.cluster` | hierarchical, k-means family, density-based, mixture models |
| `pyst.embed` | PCA, truncated SVD, factor analysis, ICA, NMF, MDS, manifold learning, t-SNE, UMAP |
| `pyst.learn` | supervised learning (linear, discriminant analysis, naive Bayes, k-NN, SVM, trees, forests, boosting, Gaussian processes), outlier detection, metrics, cross-validation and tuning, preprocessing, feature selection, permutation importance, calibration |
| `pyst.text` | the Korean and English analyzer, counting, TF-IDF, hashing, string distances, topic models, co-occurrence |

## Beside the layers

| Module | Content |
|---|---|
| `pyst.plot` | 2D and 3D figures, statistical plots; SVG written directly, PNG drawn with CoreGraphics and CoreText; `show()` opens the file in the system viewer |

## Out of scope

Deep learning, symbolic computation, PDE and finite elements, DAE, delay and stochastic
differential equations, wavelets, interval and arbitrary-precision arithmetic, physical constants,
experimental design, multiple imputation, causal inference, meta-analysis, copulas, spatial
statistics, quality control, item response theory, association rules, recommender systems,
writing a morphological analyzer, training a part-of-speech tagger, video, Parquet, SPSS, Stata
and SAS files, SQL databases, HDF5, writing Excel files, financial mathematics.
