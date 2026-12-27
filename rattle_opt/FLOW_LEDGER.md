# MFEM Rattlecage Flow Ledger (`rattle_opt/FLOW_LEDGER.md`)

- **Upstream:** `mfem/mfem` (`4cd8e52`, MFEM `4.10.1`, `BSD-3-Clause`, permissive)
- **Host:** Linux x86-64 (Zen 4, AVX2/FMA/AVX-512), GCC 16.2.1 (`-O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off`), Rattle + AnTT (`x86_64-linux`), `@rattle_dsp_proofs` (`3721009d4`, 2026-12-27)
- **Proved Crate:** `//mfem_kernels:mfem_kernels` (`#![total]`, `proved = True`, **0 axioms**, **0 `postulate`/`sorry`**, **0 `unproved`**, **0 `unsafe`**, **0 `dup_scan` duplicates** standalone and paired with `linalg_hpc/dealii`)
- **Shared Library:** `build/libmfem_rattle.so` (`//:libmfem_rattle.so`, `o3 = True, whole_program = True`)
  - **8/8 C ABI symbols exported (`nm -D`):** `mfem_rattle_pa_mass_3d_q4_{base,opt}`, `mfem_rattle_pa_diffusion_3d_q4_{base,opt}`, `mfem_rattle_vec_axpy_f64_{base,opt}`, `mfem_rattle_vec_dot_f64_{base,opt}`
  - **`ud2` audit:** **0 `ud2`** traps across all 8 exported `mfem_rattle_*` symbols and all internal `mfem_kernels::*` and `mfem_bridge::*` symbols
  - **SIMD vectorization (`objdump -d`):** **1,927 `%ymm` references**, **1,279 `vfmadd*` instructions**
- **Rattle Planted-Bug Rejections (pass 2 — new even-odd + 8× dot code):**
  - `mfem_eo_anti_raw` (`mfem_kernels/src/lib.rt:296`): flipping `(ye0 + yo0, ye1 + yo1, yo1 - ye1, yo0 - ye0)` → `(..., ye1 - yo1, ...)` was rejected **RED** (exit 1) by `bazel test //mfem_kernels:mfem_kernels` at `mfem_kernels/proofs/Lib.antt:736:88` (`expected zip_with (sub binary64) known.mul_add-yo1.result known.mul_add-ye1.result`, found `ye1 - yo1`); reverted cleanly and verified **GREEN** (exit 0).
  - `mfem_mass_eo_s34` (`mfem_kernels/src/lib.rt:899`): corrupting `buf[4 + qy]` → `buf[8 + qy]` was rejected **RED** (exit 1) by `bazel test //mfem_kernels:mfem_kernels` at `mfem_kernels/proofs/Lib.antt:1676:119` (`two types differ only where one has 4 (expected) and the other has 8 (found)`); reverted cleanly and verified **GREEN** (exit 0).
  - `vec_dot_f64_opt` (`mfem_kernels/src/lib.rt:1904`): corrupting `load_f64x4(x, i + 28)` → `load_f64x4(x, i + 24)` was rejected **RED** (exit 1) by `bazel test //mfem_kernels:mfem_kernels` at `mfem_kernels/proofs/Lib.antt:2978:286` (`omega` counterexample at `i = 0, n = 32`); reverted cleanly and verified **GREEN** (exit 0).
- **Prior Rattle Planted-Bug Rejections (pass 1):**
  - `vec_axpy_f64_opt`, `mass_opt_mid`, and `lin4_near` all rejected **RED** and reverted cleanly.

## Proof Inventory (`mfem_kernels/` + `@rattle_dsp_proofs//dsp_core` Reuse)

Zero `dsp_core` duplicates and zero cross-crate name collisions (`dup_scan.py --min 2 --extra .../mfem/rattle_opt` and `--extra .../linalg_hpc/dealii --extra .../mfem/rattle_opt` both report 0 `DUPLICATE` lines and 0 name collisions):
- `mfem_kernels/src/lib.rt` imports `load_f64x4`, `store_f64x4`, `dot3_fma_f64x4`, `dot4_fma64`, `fir_mac64`, `fir_mac_f64x4`, `fir_mac_fma_f64x4`, `dot_seq64`, and `hsum4_f64x4` directly from `dsp_core` (eliminating all local `mul_f64x4` / `fma_acc_f64x4` / `axpy_f64x4` / `dot4_fma` duplicates).
- `mfem_kernels/specs/Lib.antt` re-exports `clane_f64`, `lane_f64`, `zero64` from `Rattle.dsp_core.specs.Lanes`, `dot_lane4_q`, `dot_seq_q`, `dot_seq64`, `hsum4_f64` from `Rattle.dsp_core.specs.Dot`, `dot3_fma64`, `dot4_fma64`, `fir_mac64` from `Rattle.dsp_core.specs.Lib`, and `symm3_quad_q` from `Rattle.dsp_core.specs.MatrixAlgebra`.
- `mfem_kernels/proofs/Lib.antt` reuses `Rattle.dsp_core.specs.Lemmas.SimdLanes64` (`elem_lane_f64`, `lane_f64_set_same`, `lane_f64_set_other`, `simd_add64_cc`, `simd_sub64_cc`, `simd_mul64_cc`, `simd_mul_add64_ccc`, `simd_add64_rc`, `simd_mul64`), re-exports `dot_4way_assoc_q`, `dot_4way_eq_seq_q` from `Rattle.dsp_core.specs.Lemmas.DotAlgebra`, `dot4_fma64_near`, `fir_mac64_near` from `Rattle.dsp_core.specs.Lemmas.ErrorExamples`, `symm3_bilinear_sym_q` from `Rattle.dsp_core.specs.Lemmas.MatrixAlgebra`, and `q_half`, `two_mul_q_half` from `Rattle.dsp_core.specs.Lemmas.R2cFftAlgebra`.

| Kernel / Theorem | Contract Proved | Specs / Invariants / Lemmas | Axioms |
|---|---|---|---|
| `pa_mass_3d_q4_base` | `#![total]`, `length y.new ≡ length y.old`, exact 6-stage IEEE-754 binary64 element-wise functional contract (`mass_q3_elem_spec`) using `dsp_core::dot4_fma64` | Specs: `b_at`, `v4_lane`, `v4_clane`, `mass_s1..mass_s6`, `mass_q3_elem_spec`. Proofs: `mass_base_{fwd_xy,z_and_bwd_x,bwd_yz}-*`, `pa_mass_3d_q4_base-*` | 0 |
| `pa_mass_3d_q4_opt` | `#![total]`, `length y.new ≡ length y.old`, **verified runtime centrosymmetry guard** (`mfem_is_centrosym_4x4`, NaN/Inf-safe) dispatching to **even-odd centrosymmetric sum-factorization** (`pa_mass_3d_q4_eo` with `[f64x4; 16]` buffer, `deinterleave` 4×4 transpose, fused `Z-fwd -> D -> Z-bwd`, `mass_eo_elem_spec`) OR exact general fallback (`mass_q3_elem_spec`, 0 ULP vs `base`) | Specs: `mfem_centrosym_guard`, `mfem_eo_sym_fwd`, `mfem_eo_sym_tr`, `mass_eo_s1..s5`, `mass_eo_elem_spec`. Proofs: `mfem_is_centrosym_4x4-returns`, `mfem_transpose_4x4-returns`, `mfem_eo_sym_*`, `mfem_mass_eo_{s12,s34,s56}-*`, `pa_mass_3d_q4_{eo,opt}-*` | 0 |
| `pa_diffusion_3d_q4_base` | `#![total]`, `length y.new ≡ length y.old`, exact 6-stage IEEE-754 binary64 element-wise functional contract (`diff_q3_elem_spec`) using `dsp_core::{dot3_fma64, dot4_fma64}` | Specs: `diff_dqq0..2`, `diff_gx/gy/gz`, `diff_qqq0..2`, `diff_qqd0..2`, `diff_qdd01`, `diff_qdd2`, `diff_s6`, `diff_q3_elem_spec`. Proofs: `diff_base_*`, `pa_diffusion_3d_q4_base-*` | 0 |
| `pa_diffusion_3d_q4_opt` | `#![total]`, `length y.new ≡ length y.old`, **verified runtime centrosymmetry(`B`) + anti-centrosymmetry(`G`) guards** dispatching to **even-odd 3D sum-factorization** (`pa_diffusion_3d_q4_eo` with `[f64x4; 16]` × 3, `dsp_core::dot3_fma_f64x4` symmetric 3×3 metric fused with `Z-fwd` & `Z-bwd`, merged `Y^T` pass `G_y^T z1 + B_y^T z2`, fused final 4×4 transpose, `diff_eo_elem_spec`) OR exact general fallback (`diff_q3_elem_spec`, 0 ULP vs `base`) | Specs: `mfem_anticentrosym_guard`, `mfem_eo_anti_fwd`, `mfem_eo_anti_tr`, `diff_eo_*`, `diff_eo_elem_spec`. Proofs: `mfem_is_anticentrosym_4x4-returns`, `mfem_eo_anti_*`, `mfem_diff_eo_{s12,s34,s56}-*`, `pa_diffusion_3d_q4_{eo,opt}-*` | 0 |
| `vec_axpy_f64_{base,opt}` | `#![total]`, `length y.new ≡ length y.old`, **lane-for-lane bit-exact IEEE-754 equivalence** (`clane_f64 y.new k ≡ fir_mac64 (lane_f64 y.old k) alpha (lane_f64 x.now k)`): `opt` uses 4× unrolled (`16 f64/iter`) `dsp_core::fir_mac_f64x4` + 4-wide main + scalar `dsp_core::fir_mac64` tail | `vec_axpy_f64_opt-axpy_opt_{u4,main,tail}-preserved`, `vec_axpy_f64_base-axpy_base-preserved` | 0 |
| `vec_dot_f64_{base,opt}` | `#![total]`, exact IEEE-754 binary64 contracts: `base` delegates directly to `dsp_core::dot_seq64`; `opt` proves 8× `f64x4` unrolled (`32 f64/iter`) `dsp_core::fir_mac_fma_f64x4` + pairwise tree combine + 4-wide main + `dsp_core::hsum4_f64x4` + scalar `dsp_core::fir_mac64` tail (`mfem_dot_opt32_f64`) | Specs: `mfem_dot_lane32_fma`, `mfem_dot_combine8_fma`, `mfem_dot_lane4_fma`, `mfem_dot_tail_nofma`, `mfem_dot_opt32_f64`. Proofs: `vec_dot_f64_opt-dot_opt_{u8,main,tail}-preserved` | 0 |
| Exact `ℚ` Algebraic & Regime C `ℝ` Theorems | 100% 0-axiom rational & real theorems: `mfem_eo_centrosym_eq_general_q` (even-odd == general `B`), `mfem_eo_anticentrosym_eq_general_q` (even-odd == general `G`), `mfem_transpose_preserves_centrosym_q`, `mfem_transpose_preserves_anticentrosym_q`, `mfem_y_bwd_merge_q` (linearity of merged `Y^T`), `mfem_dot_32way_eq_seq_q` (32-wide dot == sequential dot), plus re-exported `symm3_bilinear_sym_q`, `dot_4way_eq_seq_q`, `dot4_fma64_near`, `fir_mac64_near` | `RattleFloats.Solve.Rat.ring` + `dsp_core` `DotAlgebra`, `MatrixAlgebra`, `ErrorExamples`, `R2cFftAlgebra` | 0 |

## Pinned CPU-0 4-Arm Parity & Benchmark Table (`taskset -c 0`, 25 rounds, lower is better)

- PA Mass & Diffusion: `NE = 512`, `D1D = 4`, `Q1D = 4` (`64` DOFs/elem, `32,768` total DOFs)
- Vector AXPY & Dot: `N = 65,536` `f64` elements
- Measured in one combined 4-arm binary (`bench_4arm`, 3 consecutive 25-round runs on `taskset -c 0`, GCC 16.2.1 `-O3 -std=c++17 -march=znver4 -fno-fast-math`, quiet host `load average: 1.70–1.76`; note earlier Rattle-only runs under multi-agent load `14–15` showed ~15% scheduling overhead).

| Kernel | Shipped C++ (`master` `4cd8e52`) | Native Backport (`perf/rattle-opt` `7720a37`) | Rattle-Base FFI | Rattle-Opt FFI (`libmfem_rattle.so`) | Parity (Native vs Oracle / Rattle-Opt) |
|---|---:|---:|---:|---:|---|
| `pa_mass_3d_q4` | 43.70–43.73 us (85.36–85.41 ns/el) | **30.71–32.06 us (59.97–62.62 ns/el, 1.36–1.42×)** | 146.53–149.54 us (286.2–292.1 ns/el) | **35.92–39.24 us (70.15–76.65 ns/el, 1.11–1.22×)** | PASS (`max_rel=1.110e-15` vs oracle, `8.640e-16` vs rattle-opt; asym fallback **0 ULP** in Rattle) |
| `pa_diffusion_3d_q4` | 133.14–137.77 us (260.0–269.1 ns/el) | **83.07–89.94 us (162.2–175.7 ns/el, 1.53–1.60×)** | 226.57–255.88 us (442.5–499.8 ns/el) | **94.47–109.53 us (184.5–213.9 ns/el, 1.26–1.41×)** | PASS (`max_rel=4.219e-15` vs oracle, `2.887e-15` vs rattle-opt; asym fallback **0 ULP** in Rattle) |
| `vec_axpy_f64` | 10.32–12.27 us (0.16–0.19 ns/e) | 10.36–12.25 us (0.16–0.19 ns/e, 1.00×; unmodified) | 11.01–13.16 us (0.17–0.20 ns/e) | 10.99–12.96 us (0.17–0.20 ns/e) | PASS (**0 ULP bit-exact** in Rattle; `max_rel=2.220e-16` native vs oracle) |
| `vec_dot_f64` | 38.33–39.28 us (0.58–0.60 ns/e) | **7.92–8.16 us (0.12 ns/e, 4.81–4.84×)** | 38.28–38.47 us (0.58–0.59 ns/e) | **8.00–8.28 us (0.12–0.13 ns/e, 4.63–4.83×)** | PASS (`rel=7.663e-15` vs oracle, `1.474e-16` vs rattle-opt) |

## Native C++ Backport Summary (`perf/rattle-opt` @ `7720a37`, off `master` `4cd8e52`)

> **Scope note:** Formal verification (`proved = True`, 0 axioms, 0 `unsafe`) applies strictly to the Rattle crate under `rattle_opt/mfem_kernels/`. The native C++ backport on `perf/rattle-opt` has zero Rattle dependencies and is validated empirically by MFEM unit tests, planted-bug checks, sanitizers, stack-usage audit, two-reference comparison, and cross-arch QEMU testing.

- **Bucket-A Backported Changes (4 files, zero `rattle_opt/` files):**
  - `fem/integ/bilininteg_mass_kernels.hpp`: Host CPU fast path in `SmemPAMassApply3D` (`!Device::Allows(Backend::DEVICE_MASK)`): hoisted NaN/Inf-safe centrosymmetry check + half-basis tables; architecture-agnostic 4-wide `vector_size` even-odd + butterfly 4×4 transpose path for `D1D=Q1D=4` on GCC/Clang host (`59.97 ns/el`), portable ISO C++17 Z-Y-X even-odd path for all other `(T_D1D, T_Q1D)` (`1..9`), and general fallback for asymmetric bases. GPU/device paths untouched.
  - `fem/integ/bilininteg_diffusion_kernels.hpp`: Host CPU fast path in `SmemPADiffusionApply3D` (`T_D1D > 0 && T_Q1D > 0`, `!DEVICE_MASK`): hoisted centrosymmetry (`B`) + anti-centrosymmetry (`G`) check, fused Z-fwd / 3×3 metric (both `symmetric = true` 6-comp and `symmetric = false` 9-comp) / Z-bwd, merged Y-bwd (`G_y^T z1 + B_y^T z2`), 4-wide `vector_size` path for `D1D=Q1D=4` (`162.2 ns/el`), portable ISO C++17 path for general `(T_D1D, T_Q1D)`, and asymmetric fallback.
  - `linalg/vector.cpp`: `DotUnrolledHost` (32-way independent accumulator unroll + pairwise reduction) for CPU serial and deterministic OpenMP paths in `Vector::operator*` (`4.84×`). `Vector::Add` already hits memory bandwidth (~10.3 us, aliasing-safe) and was left untouched.
  - `linalg/densemat.cpp` audit: Inspected `DenseMatrix::Mult`, `MultTranspose`, `Det` (4×4), `Invert`, and `operator*`. No hot-path PA overlap; left untouched to keep `perf/rattle-opt` focused on the verified PA + Vector CG hot paths.
  - `tests/unit/fem/test_pa_kernels.cpp`: Added `TEST_CASE("PA 3D Host Sum-Factorization Paths", "[PartialAssembly]")` (11 assertions) covering `D1D=Q1D=4` centrosymmetric, asymmetric-quadrature fallback, odd-order `D1D=Q1D=3`, and both symmetric and non-symmetric matrix diffusion against Full Assembly.
- **Bucket-B (Rattle-only, not backported):** Machine-code refinement / proof-discharged bounds-check elimination (`0 ud2` traps) and zero-axiom formal theorems.
- **MFEM Native Test Suite (`build-native`, Release):**
  - `[Vector]`: PASS (`87 assertions in 7 test cases`)
  - `[PartialAssembly]~[MFEMData]~[Slow]~[Parallel]`: PASS (`1,735 assertions in 35 test cases`) + new `"PA 3D Host Sum-Factorization Paths"`: PASS (`11 assertions in 1 test case`)
  - `"PA Mass"` (8 assertions), `"PA Diffusion"` (8 assertions), `"H1 PA Coefficient"` (168 assertions), `"Mass Kernel Specializations"`, `"Diffusion Kernel Specializations"`: all PASS
  - Single-precision (`MFEM_PRECISION=single` / `float`): all 3 modified TUs compiled cleanly with 0 errors
  - ASan + UBSan (`-fsanitize=address,undefined`): 0 errors across all 14 order/symmetry/metric/edge-size/oracle test cases
- **Native Planted-Bug Rejections (4/4 caught RED by MFEM `unit_tests`, restored GREEN):**
  1. `bilininteg_diffusion_kernels.hpp` (`eo4_anti` sign flip `yo1 - ye1` → `ye1 - yo1`): `EXIT=1` at `test_pa_kernels.cpp:1106`
  2. `bilininteg_diffusion_kernels.hpp` (non-symmetric 9-comp metric `o21` offset `192` → `64`): `EXIT=1` at `test_pa_kernels.cpp:1106`
  3. `bilininteg_mass_kernels.hpp` (`eo4` Z-slice `buf[4 + qy]` → `buf[8 + qy]`): `EXIT=1` at `test_pa_kernels.cpp:1078`
  4. `linalg/vector.cpp` (`DotUnrolledHost` tail off-by-one `i < n` → `i + 1 < n`): `EXIT=1` at `test_vector.cpp:169`
- **Two-Reference Output-by-Output Accuracy (`NE = 512`, 32,768 DOFs vs frozen oracle & independent `long double`):**
  - `pa_mass_3d_q4`: `diff=20,029`, `closer=6,033`, `farther=13,990`, `max_rel(nat, ld)=9.128e-16` (shipped `6.454e-16`), `max_rel(nat, ship)=1.110e-15`
  - `pa_diff_3d_q4`: `diff=26,345`, `closer=8,317`, `farther=18,021`, `max_rel(nat, ld)=3.716e-15` (shipped `1.746e-15`), `max_rel(nat, ship)=4.219e-15`
- **Stack Frame Audit (`g++ -O3 -std=c++17 -march=znver4 -fstack-usage`, `BASE` → `FINAL`):**
  - `SmemPAMassApply3D<4,4,2>` wrapper: `112 B` → `112 B` (+0 B); `HostPAMassApply3D<4,4>` `448 B`; `HostPAMassApply3D_EO<4,4>` `768 + 672 = 1,440 B` (vs baseline body `1,184 B`)
  - `SmemPAMassApply3D<8,9,1>` / `<9,9,1>` body: `15,808 B` → `11,392 B` (**-4,416 B**) / `17,664 B` → `14,656 B` (**-3,008 B**)
  - `SmemPADiffusionApply3D<4,4>` wrapper: `464 B` → `464 B` (+0 B); `HostPADiffusionApply3D<4,4>` `960 B`; `HostPADiffusionApply3D_EO<4,4,true>` `1,280 + 2,176 = 3,456 B` (vs baseline body `4,352 B`, **-896 B**)
  - `SmemPADiffusionApply3D<8,9>` body: `37,120 B` → `ApplyElemDiffEO<8,9>` `42,944 B` (`+5,824 B`, within `< 8 KB` warn / `< 32 KB` hard fail budget)
  - `Vector::operator*`: `208 B` → `528 B` (`+320 B`, well under `4 KB`)
- **Cross-Compiler & ARM64 FP-Contraction Verification (correctness only on QEMU — no ARM timing claims):**
  - x86-64 GCC 16.2.1 (default & `-ffp-contract=off`), x86-64 Clang 23.1.5 (default), and QEMU `qemu-aarch64-static` (`zig c++ 0.17.1 -target aarch64-linux-musl -O3 -std=c++17 -fno-fast-math`, both default contraction and `-ffp-contract=off`): **0 failures** across all 14 cases (`1×1`, `1×2`, `2×3`, `3×3`, `3×4`, `4×4` sym/asym × sym/nonsym, `5×5`, 16 dot edge sizes `0..1025`, and all 3 frozen oracles; `max_rel <= 4.219e-15` PA, `<= 7.663e-15` dot).
