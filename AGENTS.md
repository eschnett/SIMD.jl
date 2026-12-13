# AGENTS.md

Guidance for AI coding agents working on SIMD.jl.

## What this package is

SIMD.jl provides explicit SIMD vector types for Julia. `Vec{N,T}` wraps an
`NTuple{N,VecElement{T}}`, and operations on it are lowered directly to LLVM
vector instructions and intrinsics via `Base.llvmcall`. It also provides
vectorized array access (`vload`, `vstore`, `vgather`, `vscatter`, masked and
non-temporal variants), shuffles, reductions, overflow and saturating
arithmetic, and fast-math support. The code must also work inside GPU kernels
(tested via OpenCL/KernelAbstractions), so pointers may be `Ptr` or
`Core.LLVMPtr`.

The only runtime dependency is PrecompileTools. Supported Julia versions start
at 1.6 (see `[compat]` in `Project.toml`).

## Layout

- `src/SIMD.jl` — module entry point: exports and the element-type unions
  (`IntTypes`, `UIntTypes`, `FloatingTypes`, `VecTypes`, …).
- `src/LLVM_intrinsics.jl` — submodule `SIMD.Intrinsics`: thin `@generated`
  wrappers that emit LLVM IR (`llvmcall`) for operators, intrinsics,
  conversions, loads/stores, shuffles and reductions. Operates on
  `LVec{N,T} = NTuple{N,VecElement{T}}`, not on `Vec`.
- `src/simdvec.jl` — the `Vec` type and its `Base` methods (constructors,
  `show`, indexing, unary/binary operators, comparisons, reductions, …), built
  on `SIMD.Intrinsics`.
- `src/arrayops.jl` — `VecRange`, `vload`/`vstore` and friends,
  gather/scatter, `valloc`.
- `src/precompile.jl` — PrecompileTools workload.
- `test/runtests.jl` — main test suite; includes `test/opencl.jl` at the end.
- `test/opencl.jl` — GPU-path tests run on the CPU via pocl.

## Implementation overview

- **Representation.** `Vec{N,T}` has a single field `data::LVec{N,T}`, where
  `LVec{N,T} = NTuple{N,VecElement{T}}`. Julia passes such tuples to LLVM as
  `<N x T>` vectors, so `llvmcall` can operate on them directly.
- **Two layers.** Everything in `SIMD.Intrinsics` takes and returns `LVec`s
  (or scalars) and knows nothing about `Vec`. The `Vec` methods in
  `simdvec.jl` and `arrayops.jl` unwrap `.data`, call an intrinsic, and wrap
  the result: e.g. `+` on two float vectors is
  `Vec(Intrinsics.fadd(x.data, y.data))`.
- **Generating the IR.** Intrinsics are `@generated` so that the LLVM IR
  string can be built from `N`, `T`, flags and alignment at compile time; the
  generated body is marked inline. There are three styles:
  - `ccall("llvm.<name>.<suffix>", llvmcall, …)` for named LLVM intrinsics
    whose signature Julia can express (`llvm_name`/`suffix` build the name,
    e.g. `llvm.fma.v4f64`);
  - `Base.llvmcall(ir_string, …)` with a function body for plain instructions
    (`fadd`, `icmp`, `shufflevector`, `load`, …);
  - `Base.llvmcall((module_string, "entry"), …)` with a full module that
    declares an intrinsic and defines an `entry` wrapper, when arguments need
    converting first (e.g. `Bool` masks arrive as `<N x i8>` and are
    truncated to `<N x i1>`).
- **Operator tables.** `simdvec.jl` lists `(Base function, element-type
  constraint, intrinsic)` triples in tables such as `UNARY_OPS` and
  `BINARY_OPS`, and a `for … @eval` loop defines the `Vec` methods.
  `LLVM_intrinsics.jl` similarly generates its wrappers from lists of
  instruction or intrinsic names.
- **Fast math.** Float intrinsics take an optional trailing
  `FastMathFlags{bits}` argument (default `nothing`); `fp_str` turns the type
  parameter into LLVM flags like `nnan nsz` at generation time. The
  `Base.FastMath.*_fast` methods pass `FASTMATH` (all flags), and `sum`/`prod`
  pass `reassoc` so reductions can be reordered.
- **Pointers.** `vload`/`vstore` and gather/scatter accept `AnyPtr{T} =
  Union{Ptr{T}, LLVMPtr{T}}`. There are separate intrinsic methods for `Ptr`
  (address space 0, passed as `i64` before Julia 1.12) and for
  `Core.LLVMPtr{T,AS}` (GPU pointers, any address space; `llvm_ptr` writes
  the pointer type). Alignment and non-temporal hints are passed as
  `Val{Bool}` type parameters so they are known when the IR is generated.

## Running tests

```sh
julia --project -e 'using Pkg; Pkg.test()'
```

- Set `TEST_OPENCL=false` to skip the OpenCL tests (they need pocl and are
  slow to set up). CI disables them on Windows and 32-bit x86.
- `Pkg.test` runs with bounds checking on; some tests branch on
  `Core.Compiler.inbounds_option()`. CI uses `check_bounds: auto`.
- Many tests inspect generated LLVM IR via the `llvm_ir` helper in
  `runtests.jl`; IR text differs between Julia/LLVM versions, so keep such
  checks robust (match on instruction names, not exact IR).

CI (`.github/workflows/ci.yml`) tests every supported Julia version, from the
oldest allowed by `[compat]` up. One recent release runs on Linux, macOS and
Windows (x64, arm64 and x86); the other versions run only on Linux x64. A
separate workflow (`ci_julia_nightly.yml`) runs Julia nightly.

## Conventions and pitfalls

- **Julia version differences.** Julia ≥ 1.12 (LLVM ≥ 17) passes `Ptr` to LLVM
  as `ptr`; older versions pass `i64`. Use the existing helpers and
  `@static if VERSION >= v"1.12-DEV"` gates in `LLVM_intrinsics.jl` rather
  than hard-coding either form. Code must still load and work on Julia 1.6.
- **Bools in LLVM.** Julia passes `Bool` as `i8` but requires only the lowest
  bit to be set. Truncate/extend correctly when generating IR, or results like
  `false !== false` can appear.
- **Signedness.** LLVM does not distinguish signed and unsigned integers;
  callers must pick the right intrinsic (`sdiv`/`udiv`, `sitofp`/`uitofp`, …).
- **Operator tables.** Operators and intrinsics are declared in tables (e.g.
  `BINARY_OPS`, `UNARY_INTRINSICS_FLOAT`) and methods are generated with
  `for … @eval` loops. Write table literals as comma-separated vectors
  (`[a, b, c]`), not one entry per line without commas: the latter becomes a
  `vcat` and bloats precompilation and the package image.
- **Load time and invalidations.** SIMD is a low-level dependency of many
  packages, so avoid adding methods to `Base` functions unnecessarily. In
  particular, do not define `Vec` methods for `>`, `>=` or `!=` (Base's
  generic fallbacks suffice; a test enforces this), and prefer one
  scalar-broadcasting method pair per operator over one per element-type
  constraint. Measure precompile time and `using SIMD` time when changing how
  methods are generated.
- Mark small functions `@inline` and propagate `@inbounds` with
  `@propagate_inbounds`, following the surrounding code.
- New public functionality should be exported from `src/SIMD.jl` (if public),
  documented in `README.md`, and tested in `test/runtests.jl` — and in
  `test/opencl.jl` if it is meant to work in GPU kernels.

## Releases

Version bumps are separate commits that only change `version` in
`Project.toml` ("Bump version from X to Y"). Registration and tagging are done
by the maintainers (TagBot); do not bump the version or register unless asked.
