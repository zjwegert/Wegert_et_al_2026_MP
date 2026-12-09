Scripts for the paper "Shape calculus and automatic differentiation for multi-phase level-set topology optimisation with unfitted finite elements" by Z Wegert, M Berggren, and V Challis:

> Zachary J. Wegert, Martin Berggren, and Vivien J. Challis (2026). "Shape calculus and automatic differentiation for multi-phase level-set topology optimisation with unfitted finite elements". [arXiv:2609.15084 [math.NA]](https://arxiv.org/abs/2609.15084).

When running the examples, ensure that Julia is in the correct environment (e.g., start Julia with the `--project`).

## Contents
In `scripts/`, we include the following files:
- `scripts/create_figs.jl`: Scripts for generating Figure 1, 8, 9, 10, 11, 12
- `scripts/paper_impl_snippet.jl`: Listing 1 from the paper, plus finite difference validation.
- `scripts/benchmarks.jl`: Scalability benchmarks in Section 4.5 (Figure 14)
- `scripts/benchmark_ad_vs_exact.jl`: Serial run-time benchmarks in Section 4.5
- `scripts/anisodiff.jl`: two-dimensional anisotropic diffusion problem formulated in Section 6.1 (Figure 15)
- `scripts/anisodiff_obstacle.jl`: two-dimensional anisotropic diffusion problem with obstacles formulated in Section 6.1 (Figure 16)
- `scripts/anisodiff_3d.jl`: three-dimensional anisotropic diffusion problem formulated in Section 6.1 (Figure 17)
- `scripts/anisodiff_imperfect.jl`: two-dimensional, imperfect-interface anisotropic diffusion problem formulated in Section 6.2 (Figure 18)
- `scripts/cantilever.jl`:two-dimensional cantilever problem formulated in Section 6.3 (Figure 19)
- `scripts/fsi.jl`: two-dimensional FSI problem formulated in Section 6.4 (Figure 20)

## How to run (This step only needs to be done once)
To load the source code used for the above manuscript, activate this package and add `GridapTopOpT#Wegert_et_al_2026_MP` in the package manager.

Alternatively, the most recent version of GridapTopOpt can be used by activating this package and instantiating it in the package manager. This will automatically load dependencies.

Please note that results related to Table 1 are generated from the test suite in [GridapTopOpt](https://github.com/zjwegert/GridapTopOpt.jl/tree/Wegert_et_al_2026_MP/test/seq/PolytopalCuttersTests).
