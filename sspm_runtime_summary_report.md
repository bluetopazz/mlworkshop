# SSPM Runtime Full-System Summary Report

Generated at: `2026-06-14T19:42:10`

## 1. Environment

- **generated_at**: `2026-06-14T19:42:10`
- **python**: `3.11.13`
- **platform**: `Linux-6.12.57+deb12-amd64-x86_64-with-glibc2.36`
- **torch_version**: `2.5.1`
- **cuda_available**: `1`
- **cuda_device_name**: `NVIDIA RTX A6000`
- **cuda_capability**: `[8, 6]`
- **cuda_allocated_MB**: `174.957`
- **cuda_reserved_MB**: `541.065`
- **mps_available**: `0`
- **DEVICE**: `cuda`
- **NUMBA_AVAILABLE**: `1`
- **TRITON_AVAILABLE**: `1`

## 2. Control Panel

- **seed**: `42`
- **N_VALUES**: `[1000, 5000, 10000, 50000, 100000, 500000, 1000000]`
- **GENERIC_D_STATE**: `16`
- **GENERIC_D_INPUT**: `8`
- **CUSTOM_D_STATE**: `16`
- **CUSTOM_D_INPUT**: `8`
- **GENERIC_LEVELS**: `[0, 1, 2, 3]`
- **warmup**: `3`
- **repeats**: `10`
- **run_generic_family**: `1`
- **run_custom_family**: `1`
- **run_numba**: `1`
- **run_triton**: `1`
- **run_transfer**: `1`
- **run_planner**: `1`
- **run_graph**: `0`
- **run_masked**: `0`
- **run_incremental**: `0`
- **generic_tolerance**: `1.000000e-05`
- **custom_tolerance**: `5.000000e-05`
- **plot**: `1`
- **display_tables**: `1`

## 3. Object Inventory

| object | shape |
| --- | --- |
| impl_df | [20, 6] |
| generic_correctness_df | [12, 11] |
| custom_correctness_df | [5, 11] |
| graph_correctness_df | [3, 10] |
| incremental_correctness_df | [3, 11] |
| triton_incremental_delta_correctness_df | [1, 11] |
| generic_benchmark_df | [84, 19] |
| custom_benchmark_df | [35, 19] |
| graph_benchmark_df | [76, 19] |
| graph_overhead_df | [76, 21] |
| incremental_benchmark_df | [343, 19] |
| incremental_only_df | [147, 19] |
| full_recompute_baseline_df | [196, 19] |
| incremental_speedup_df | [196, 7] |
| incremental_policy_df | [49, 9] |
| incremental_break_even_df | [7, 4] |
| delta_only_incremental_df | [147, 10] |
| all_benchmark_df | [594, 25] |
| transfer_df | [7, 6] |
| planner_sweep_df | [126, 9] |
| graph_planner_df | [56, 9] |
| graph_crossover_df | [8, 4] |

## 4. Legacy Artifact Check

No legacy artifacts detected.

## 5. Implementation Registry

- Number of implementations: `20`
- Families: `[custom_sspm_d16_k8, generic_level, graph_coupled_d16_k8, incremental_delta_d16_k8]`
- Backends: `[numba_fused_cpu, numpy_cpu, numpy_full_recompute_cpu, numpy_incremental_cpu, torch_cpu, torch_cuda, torch_full_recompute_cpu, torch_full_recompute_cuda, torch_incremental_cpu, torch_incremental_cuda, triton_full_recompute_cuda, triton_fused_cuda, ...]`

| backend | family | device_kind | supports_d_state | supports_d_input | notes |
| --- | --- | --- | --- | --- | --- |
| numpy_cpu | generic_level | cpu |  |  | dimension-flexible NumPy generic transition |
| torch_cpu | generic_level | cpu |  |  | dimension-flexible Torch CPU generic transition |
| torch_cuda | generic_level | cuda |  |  | dimension-flexible Torch accelerator generic transition |
| numpy_cpu | custom_sspm_d16_k8 | cpu | 16 | 8 | NumPy reference for custom SSPM d16/k8 |
| torch_cpu | custom_sspm_d16_k8 | cpu | 16 | 8 | Torch CPU reference for custom SSPM d16/k8 |
| torch_cuda | custom_sspm_d16_k8 | cuda | 16 | 8 | Torch accelerator reference for custom SSPM d16/k8 |
| numba_fused_cpu | custom_sspm_d16_k8 | cpu | 16 | 8 | Numba fused CPU implementation for custom SSPM d16/k8 |
| triton_fused_cuda | custom_sspm_d16_k8 | cuda | 16 | 8 | Custom fused Triton CUDA implementation for SSPM d16/k8 |
| numpy_cpu | graph_coupled_d16_k8 | cpu | 16 | 8 | NumPy edge-list reference for graph_coupled_d16_k8 |
| torch_cpu | graph_coupled_d16_k8 | cpu | 16 | 8 | Torch sparse.mm CPU implementation for graph_coupled_d16_k8 |
| torch_cuda | graph_coupled_d16_k8 | cuda | 16 | 8 | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| numpy_incremental_cpu | incremental_delta_d16_k8 | cpu | 16 | 8 | NumPy changed-row incremental update for incremental_delta_d16_k8 |
| torch_incremental_cpu | incremental_delta_d16_k8 | cpu | 16 | 8 | Torch CPU changed-row incremental update for incremental_delta_d16_k8 |
| torch_incremental_cuda | incremental_delta_d16_k8 | cuda | 16 | 8 | Torch CUDA changed-row incremental update for incremental_delta_d16_k8 |
| numpy_full_recompute_cpu | incremental_delta_d16_k8 | cpu | 16 | 8 | NumPy full recompute baseline inside incremental family |
| torch_full_recompute_cpu | incremental_delta_d16_k8 | cpu | 16 | 8 | Torch CPU full recompute baseline inside incremental family |
| torch_full_recompute_cuda | incremental_delta_d16_k8 | cuda | 16 | 8 | Torch CUDA full recompute baseline inside incremental family |
| triton_full_recompute_cuda | incremental_delta_d16_k8 | cuda | 16 | 8 | Triton full recompute baseline inside incremental family |
| triton_incremental_delta_cuda | incremental_delta_d16_k8 | cuda | 16 | 8 | Correct Triton delta-only changed-row incremental update for incremental_delta_d16_k8 |
| triton_graph_fused_cuda | graph_coupled_d16_k8 | cuda | 16 | 8 | Fused Triton graph aggregation + custom SSPM transition for graph_coupled_d16_k8 |

## 6. Correctness Summary

| dataframe | shape | num_rows | pass_rate | worst_max_err | mean_max_err | failed_count |
| --- | --- | --- | --- | --- | --- | --- |
| generic_correctness_df | [12, 11] | 12 | 1 | 5.960464e-08 | 2.980232e-08 | 0 |
| custom_correctness_df | [5, 11] | 5 | 1 | 5.960464e-08 | 4.768372e-08 | 0 |
| graph_correctness_df | [3, 10] | 3 | 1 | 5.960464e-08 | 3.973643e-08 | 0 |
| incremental_correctness_df | [3, 11] | 3 | 1 | 5.960464e-08 | 3.973643e-08 | 0 |
| triton_incremental_delta_correctness_df | [1, 11] | 1 | 1 | 5.960464e-08 | 5.960464e-08 | 0 |

## 7. Benchmark Summary

| dataframe | shape | families | backends | workload_kinds | N_min | N_max |
| --- | --- | --- | --- | --- | --- | --- |
| generic_benchmark_df | [84, 19] | [generic_level] | [numpy_cpu, torch_cpu, torch_cuda] | [bounded_nonlinear, linear_affine] | 1000 | 1000000 |
| custom_benchmark_df | [35, 19] | [custom_sspm_d16_k8] | [numba_fused_cpu, numpy_cpu, torch_cpu, torch_cuda, triton_fused_cuda] | [high_nonlinear] | 1000 | 1000000 |
| graph_benchmark_df | [76, 19] | [graph_coupled_d16_k8] | [numpy_cpu, torch_cpu, torch_cuda] | [graph_coupled] | 1000 | 1000000 |
| incremental_benchmark_df | [343, 19] | [incremental_delta_d16_k8] | [numpy_full_recompute_cpu, numpy_incremental_cpu, torch_full_recompute_cpu, torch_full_recompute_cuda, torch_incremental_cpu, torch_incremental_cuda, triton_full_recompute_cuda] | [incremental_delta] | 1000 | 1000000 |
| delta_only_incremental_df | [147, 10] | [incremental_delta_d16_k8] | [numpy_delta_only_cpu, torch_delta_only_cuda, triton_delta_only_cuda] | [] | 1000 | 1000000 |
| all_benchmark_df | [594, 25] | [custom_sspm_d16_k8, generic_level, graph_coupled_d16_k8, incremental_delta_d16_k8] | [numba_fused_cpu, numpy_cpu, numpy_full_recompute_cpu, numpy_incremental_cpu, torch_cpu, torch_cuda, torch_full_recompute_cpu, torch_full_recompute_cuda, torch_incremental_cpu, torch_incremental_cuda, torch_sparse_cuda_reference, triton_full_recompute_cuda, ...] | [bounded_nonlinear, graph_coupled, graph_coupled_fused, high_nonlinear, incremental_delta, linear_affine] | 1000 | 1000000 |

### Best rows: generic_benchmark_df

| family | transition_name | workload_kind | changed_fraction | graph_degree | N | backend | median_s | rows_per_s | approx_gb_s | data_location | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| generic_level | generic_level_0 | linear_affine | 1 | 0 | 1000 | numpy_cpu | 0.00031362 | 3.188571e+06 | 0.510171 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_0 | linear_affine | 1 | 0 | 5000 | numpy_cpu | 0.000724222 | 6.903964e+06 | 1.10463 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_0 | linear_affine | 1 | 0 | 10000 | numpy_cpu | 0.00153324 | 6.522116e+06 | 1.04354 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_0 | linear_affine | 1 | 0 | 50000 | torch_cuda | 0.00231866 | 2.156414e+07 | 3.45026 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_0 | linear_affine | 1 | 0 | 100000 | torch_cuda | 0.00264012 | 3.787714e+07 | 6.06034 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_0 | linear_affine | 1 | 0 | 500000 | torch_cuda | 0.00652172 | 7.666690e+07 | 12.2667 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_0 | linear_affine | 1 | 0 | 1000000 | torch_cuda | 0.0137462 | 7.274757e+07 | 11.6396 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_1 | bounded_nonlinear | 1 | 0 | 1000 | numpy_cpu | 0.000328645 | 3.042796e+06 | 0.486847 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_1 | bounded_nonlinear | 1 | 0 | 5000 | numpy_cpu | 0.000770273 | 6.491208e+06 | 1.03859 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_1 | bounded_nonlinear | 1 | 0 | 10000 | numpy_cpu | 0.00214005 | 4.672786e+06 | 0.747646 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_1 | bounded_nonlinear | 1 | 0 | 50000 | torch_cuda | 0.00328188 | 1.523516e+07 | 2.43763 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_1 | bounded_nonlinear | 1 | 0 | 100000 | torch_cuda | 0.00363606 | 2.750227e+07 | 4.40036 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_1 | bounded_nonlinear | 1 | 0 | 500000 | torch_cuda | 0.00697329 | 7.170214e+07 | 11.4723 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_1 | bounded_nonlinear | 1 | 0 | 1000000 | torch_cuda | 0.0151274 | 6.610528e+07 | 10.5768 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_2 | bounded_nonlinear | 1 | 0 | 1000 | numpy_cpu | 0.000473063 | 2.113881e+06 | 0.338221 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_2 | bounded_nonlinear | 1 | 0 | 5000 | numpy_cpu | 0.0010419 | 4.798928e+06 | 0.767828 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_2 | bounded_nonlinear | 1 | 0 | 10000 | numpy_cpu | 0.00280264 | 3.568069e+06 | 0.570891 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_2 | bounded_nonlinear | 1 | 0 | 50000 | torch_cuda | 0.00419881 | 1.190815e+07 | 1.9053 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_2 | bounded_nonlinear | 1 | 0 | 100000 | torch_cuda | 0.00452647 | 2.209225e+07 | 3.53476 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_2 | bounded_nonlinear | 1 | 0 | 500000 | torch_cuda | 0.00777199 | 6.433359e+07 | 10.2934 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_2 | bounded_nonlinear | 1 | 0 | 1000000 | torch_cuda | 0.016699 | 5.988380e+07 | 9.58141 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_3 | bounded_nonlinear | 1 | 0 | 1000 | numpy_cpu | 0.000708767 | 1.410900e+06 | 0.225744 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_3 | bounded_nonlinear | 1 | 0 | 5000 | numpy_cpu | 0.00157177 | 3.181135e+06 | 0.508982 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_3 | bounded_nonlinear | 1 | 0 | 10000 | numpy_cpu | 0.00413014 | 2.421225e+06 | 0.387396 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_3 | bounded_nonlinear | 1 | 0 | 50000 | torch_cuda | 0.00626661 | 7.978798e+06 | 1.27661 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_3 | bounded_nonlinear | 1 | 0 | 100000 | torch_cuda | 0.00661024 | 1.512804e+07 | 2.42049 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_3 | bounded_nonlinear | 1 | 0 | 500000 | torch_cuda | 0.00994029 | 5.030033e+07 | 8.04805 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_3 | bounded_nonlinear | 1 | 0 | 1000000 | torch_cuda | 0.0208704 | 4.791464e+07 | 7.66634 | cpu | dimension-flexible Torch accelerator generic transition |

### Best rows: custom_benchmark_df

| family | transition_name | workload_kind | changed_fraction | graph_degree | N | backend | median_s | rows_per_s | approx_gb_s | data_location | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| custom_sspm_d16_k8 | custom_sspm_d16_k8 | high_nonlinear | 1 | 0 | 1000 | triton_fused_cuda | 0.000102203 | 9.784416e+06 | 1.56551 | cpu | Custom fused Triton CUDA implementation for SSPM d16/k8 |
| custom_sspm_d16_k8 | custom_sspm_d16_k8 | high_nonlinear | 1 | 0 | 5000 | triton_fused_cuda | 0.000163087 | 3.065854e+07 | 4.90537 | cpu | Custom fused Triton CUDA implementation for SSPM d16/k8 |
| custom_sspm_d16_k8 | custom_sspm_d16_k8 | high_nonlinear | 1 | 0 | 10000 | triton_fused_cuda | 0.000226184 | 4.421183e+07 | 7.07389 | cpu | Custom fused Triton CUDA implementation for SSPM d16/k8 |
| custom_sspm_d16_k8 | custom_sspm_d16_k8 | high_nonlinear | 1 | 0 | 50000 | triton_fused_cuda | 0.000514393 | 9.720199e+07 | 15.5523 | cpu | Custom fused Triton CUDA implementation for SSPM d16/k8 |
| custom_sspm_d16_k8 | custom_sspm_d16_k8 | high_nonlinear | 1 | 0 | 100000 | triton_fused_cuda | 0.000835672 | 1.196642e+08 | 19.1463 | cpu | Custom fused Triton CUDA implementation for SSPM d16/k8 |
| custom_sspm_d16_k8 | custom_sspm_d16_k8 | high_nonlinear | 1 | 0 | 500000 | triton_fused_cuda | 0.00390497 | 1.280420e+08 | 20.4867 | cpu | Custom fused Triton CUDA implementation for SSPM d16/k8 |
| custom_sspm_d16_k8 | custom_sspm_d16_k8 | high_nonlinear | 1 | 0 | 1000000 | triton_fused_cuda | 0.00890878 | 1.122488e+08 | 17.9598 | cpu | Custom fused Triton CUDA implementation for SSPM d16/k8 |

### Best rows: graph_benchmark_df

| family | transition_name | workload_kind | changed_fraction | graph_degree | N | backend | median_s | rows_per_s | approx_gb_s | data_location | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg16 | graph_coupled | 1 | 16 | 1000 | numpy_cpu | 0.000731491 | 1.367072e+06 | 0.83118 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg16 | graph_coupled | 1 | 16 | 5000 | numpy_cpu | 0.00257913 | 1.938637e+06 | 1.17869 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg16 | graph_coupled | 1 | 16 | 10000 | torch_cuda | 0.00315602 | 3.168543e+06 | 1.92647 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg16 | graph_coupled | 1 | 16 | 50000 | torch_cuda | 0.0031748 | 1.574900e+07 | 9.57539 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg16 | graph_coupled | 1 | 16 | 100000 | torch_cuda | 0.00318523 | 3.139489e+07 | 19.0881 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg16 | graph_coupled | 1 | 16 | 500000 | torch_cuda | 0.00445153 | 1.123208e+08 | 68.2911 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg16 | graph_coupled | 1 | 16 | 1000000 | torch_cuda | 0.0094395 | 1.059378e+08 | 64.4102 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg2 | graph_coupled | 1 | 2 | 1000 | numpy_cpu | 0.000669714 | 1.493175e+06 | 0.322526 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg2 | graph_coupled | 1 | 2 | 5000 | numpy_cpu | 0.00113336 | 4.411665e+06 | 0.95292 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg2 | graph_coupled | 1 | 2 | 10000 | numpy_cpu | 0.00286706 | 3.487892e+06 | 0.753385 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg2 | graph_coupled | 1 | 2 | 50000 | torch_cuda | 0.00317415 | 1.575223e+07 | 3.40248 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg2 | graph_coupled | 1 | 2 | 100000 | torch_cuda | 0.00318826 | 3.136505e+07 | 6.77485 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg2 | graph_coupled | 1 | 2 | 500000 | torch_cuda | 0.00386666 | 1.293106e+08 | 27.9311 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg2 | graph_coupled | 1 | 2 | 1000000 | torch_cuda | 0.00765619 | 1.306133e+08 | 28.2125 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg4 | graph_coupled | 1 | 4 | 1000 | numpy_cpu | 0.000489184 | 2.044222e+06 | 0.556028 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg4 | graph_coupled | 1 | 4 | 5000 | numpy_cpu | 0.00130574 | 3.829253e+06 | 1.04156 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg4 | graph_coupled | 1 | 4 | 10000 | torch_cuda | 0.00316897 | 3.155604e+06 | 0.858324 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg4 | graph_coupled | 1 | 4 | 50000 | torch_cuda | 0.00316671 | 1.578927e+07 | 4.29468 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg4 | graph_coupled | 1 | 4 | 100000 | torch_cuda | 0.00318542 | 3.139307e+07 | 8.53891 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg4 | graph_coupled | 1 | 4 | 500000 | torch_cuda | 0.0039682 | 1.260017e+08 | 34.2725 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg4 | graph_coupled | 1 | 4 | 1000000 | torch_cuda | 0.00791689 | 1.263122e+08 | 34.3569 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg8 | graph_coupled | 1 | 8 | 1000 | numpy_cpu | 0.000564218 | 1.772366e+06 | 0.680589 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg8 | graph_coupled | 1 | 8 | 5000 | numpy_cpu | 0.00178887 | 2.795057e+06 | 1.0733 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg8 | graph_coupled | 1 | 8 | 10000 | torch_cuda | 0.00316709 | 3.157469e+06 | 1.21247 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg8 | graph_coupled | 1 | 8 | 50000 | torch_cuda | 0.00317571 | 1.574451e+07 | 6.04589 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg8 | graph_coupled | 1 | 8 | 100000 | torch_cuda | 0.00319157 | 3.133255e+07 | 12.0317 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg8 | graph_coupled | 1 | 8 | 500000 | torch_cuda | 0.0041154 | 1.214950e+08 | 46.6541 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg8 | graph_coupled | 1 | 8 | 1000000 | torch_cuda | 0.00842314 | 1.187206e+08 | 45.5887 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |

### Best rows: incremental_benchmark_df

| family | transition_name | workload_kind | changed_fraction | graph_degree | N | backend | median_s | rows_per_s | approx_gb_s | data_location | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.001 | incremental_delta | 0.001 | 0 | 1000 | triton_full_recompute_cuda | 5.334150e-05 | 1.874713e+04 | 2.40263 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.001 | incremental_delta | 0.001 | 0 | 5000 | triton_full_recompute_cuda | 5.465467e-05 | 9.148350e+04 | 11.7245 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.001 | incremental_delta | 0.001 | 0 | 10000 | triton_full_recompute_cuda | 5.453080e-05 | 1.833826e+05 | 23.5023 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.001 | incremental_delta | 0.001 | 0 | 50000 | triton_full_recompute_cuda | 6.662216e-05 | 7.505010e+05 | 96.1842 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.001 | incremental_delta | 0.001 | 0 | 100000 | triton_full_recompute_cuda | 9.326451e-05 | 1.072219e+06 | 137.416 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.001 | incremental_delta | 0.001 | 0 | 500000 | triton_full_recompute_cuda | 0.000236972 | 2.109952e+06 | 270.411 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.001 | incremental_delta | 0.001 | 0 | 1000000 | triton_full_recompute_cuda | 0.000415912 | 2.404355e+06 | 308.142 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.005 | incremental_delta | 0.005 | 0 | 1000 | triton_full_recompute_cuda | 4.079845e-05 | 1.225537e+05 | 3.15698 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.005 | incremental_delta | 0.005 | 0 | 5000 | triton_full_recompute_cuda | 5.396921e-05 | 4.632271e+05 | 11.9327 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.005 | incremental_delta | 0.005 | 0 | 10000 | triton_full_recompute_cuda | 5.319715e-05 | 9.399001e+05 | 24.2118 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.005 | incremental_delta | 0.005 | 0 | 50000 | triton_full_recompute_cuda | 6.729923e-05 | 3.714753e+06 | 95.692 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.005 | incremental_delta | 0.005 | 0 | 100000 | triton_full_recompute_cuda | 9.223446e-05 | 5.420967e+06 | 139.644 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.005 | incremental_delta | 0.005 | 0 | 500000 | triton_full_recompute_cuda | 0.000238183 | 1.049613e+07 | 270.38 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.005 | incremental_delta | 0.005 | 0 | 1000000 | triton_full_recompute_cuda | 0.000397235 | 1.258700e+07 | 324.241 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.01 | incremental_delta | 0.01 | 0 | 1000 | triton_full_recompute_cuda | 4.152488e-05 | 2.408195e+05 | 3.12102 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.01 | incremental_delta | 0.01 | 0 | 5000 | triton_full_recompute_cuda | 5.338248e-05 | 9.366369e+05 | 12.1388 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.01 | incremental_delta | 0.01 | 0 | 10000 | triton_full_recompute_cuda | 5.449448e-05 | 1.835048e+06 | 23.7822 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.01 | incremental_delta | 0.01 | 0 | 50000 | triton_full_recompute_cuda | 6.488618e-05 | 7.705802e+06 | 99.8672 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.01 | incremental_delta | 0.01 | 0 | 100000 | triton_full_recompute_cuda | 9.223074e-05 | 1.084237e+07 | 140.517 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.01 | incremental_delta | 0.01 | 0 | 500000 | triton_full_recompute_cuda | 0.000236394 | 2.115114e+07 | 274.119 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.01 | incremental_delta | 0.01 | 0 | 1000000 | triton_full_recompute_cuda | 0.000416463 | 2.401172e+07 | 311.192 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.05 | incremental_delta | 0.05 | 0 | 1000 | triton_full_recompute_cuda | 4.252512e-05 | 1.175776e+06 | 3.19811 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.05 | incremental_delta | 0.05 | 0 | 5000 | triton_full_recompute_cuda | 5.431101e-05 | 4.603118e+06 | 12.5205 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.05 | incremental_delta | 0.05 | 0 | 10000 | triton_full_recompute_cuda | 5.483162e-05 | 9.118827e+06 | 24.8032 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.05 | incremental_delta | 0.05 | 0 | 50000 | triton_full_recompute_cuda | 6.666500e-05 | 3.750094e+07 | 102.003 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.05 | incremental_delta | 0.05 | 0 | 100000 | triton_full_recompute_cuda | 9.261724e-05 | 5.398563e+07 | 146.841 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.05 | incremental_delta | 0.05 | 0 | 500000 | triton_full_recompute_cuda | 0.000239632 | 1.043266e+08 | 283.768 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.05 | incremental_delta | 0.05 | 0 | 1000000 | triton_full_recompute_cuda | 0.000395867 | 1.263050e+08 | 343.55 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.1 | incremental_delta | 0.1 | 0 | 1000 | triton_full_recompute_cuda | 4.168320e-05 | 2.399048e+06 | 3.45463 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.1 | incremental_delta | 0.1 | 0 | 5000 | triton_full_recompute_cuda | 5.426351e-05 | 9.214295e+06 | 13.2686 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.1 | incremental_delta | 0.1 | 0 | 10000 | triton_full_recompute_cuda | 5.471334e-05 | 1.827708e+07 | 26.319 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.1 | incremental_delta | 0.1 | 0 | 50000 | triton_full_recompute_cuda | 6.587058e-05 | 7.590642e+07 | 109.305 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.1 | incremental_delta | 0.1 | 0 | 100000 | triton_full_recompute_cuda | 9.242166e-05 | 1.081997e+08 | 155.808 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.1 | incremental_delta | 0.1 | 0 | 500000 | triton_full_recompute_cuda | 0.000237459 | 2.105624e+08 | 303.21 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.1 | incremental_delta | 0.1 | 0 | 1000000 | triton_full_recompute_cuda | 0.000395643 | 2.527534e+08 | 363.965 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.25 | incremental_delta | 0.25 | 0 | 1000 | triton_full_recompute_cuda | 4.078820e-05 | 6.129223e+06 | 4.11884 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.25 | incremental_delta | 0.25 | 0 | 5000 | triton_full_recompute_cuda | 5.418621e-05 | 2.306860e+07 | 15.5021 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.25 | incremental_delta | 0.25 | 0 | 10000 | triton_full_recompute_cuda | 5.407631e-05 | 4.623096e+07 | 31.0672 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.25 | incremental_delta | 0.25 | 0 | 50000 | triton_full_recompute_cuda | 6.499980e-05 | 1.923083e+08 | 129.231 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.25 | incremental_delta | 0.25 | 0 | 100000 | triton_full_recompute_cuda | 9.227917e-05 | 2.709171e+08 | 182.056 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.25 | incremental_delta | 0.25 | 0 | 500000 | triton_full_recompute_cuda | 0.000238635 | 5.238133e+08 | 352.003 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac0.25 | incremental_delta | 0.25 | 0 | 1000000 | triton_full_recompute_cuda | 0.000417074 | 5.994137e+08 | 402.806 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac1 | incremental_delta | 1 | 0 | 1000 | triton_full_recompute_cuda | 4.142523e-05 | 2.413988e+07 | 6.95229 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac1 | incremental_delta | 1 | 0 | 5000 | triton_full_recompute_cuda | 5.363114e-05 | 9.322942e+07 | 26.8501 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac1 | incremental_delta | 1 | 0 | 10000 | triton_full_recompute_cuda | 5.376805e-05 | 1.859841e+08 | 53.5634 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac1 | incremental_delta | 1 | 0 | 50000 | triton_full_recompute_cuda | 6.663240e-05 | 7.503856e+08 | 216.111 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac1 | incremental_delta | 1 | 0 | 100000 | triton_full_recompute_cuda | 9.157788e-05 | 1.091967e+09 | 314.486 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac1 | incremental_delta | 1 | 0 | 500000 | triton_full_recompute_cuda | 0.000235915 | 2.119406e+09 | 610.389 | cpu | Triton full recompute baseline inside incremental family |
| incremental_delta_d16_k8 | incremental_delta_d16_k8_frac1 | incremental_delta | 1 | 0 | 1000000 | triton_full_recompute_cuda | 0.000415779 | 2.405126e+09 | 692.676 | cpu | Triton full recompute baseline inside incremental family |

### Best rows: delta_only_incremental_df

| family | transition_name | mode | changed_fraction | N | changed_rows | backend | median_s | changed_rows_per_s | approx_gb_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.001 | delta_only | 0.001 | 1000 | 1 | triton_delta_only_cuda | 4.931912e-05 | 2.027611e+04 | 0.00324418 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.001 | delta_only | 0.001 | 5000 | 5 | triton_delta_only_cuda | 4.511513e-05 | 1.108276e+05 | 0.0177324 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.001 | delta_only | 0.001 | 10000 | 10 | triton_delta_only_cuda | 4.515704e-05 | 2.214494e+05 | 0.0354319 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.001 | delta_only | 0.001 | 50000 | 50 | triton_delta_only_cuda | 4.460849e-05 | 1.120863e+06 | 0.179338 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.001 | delta_only | 0.001 | 100000 | 100 | triton_delta_only_cuda | 4.449207e-05 | 2.247591e+06 | 0.359615 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.001 | delta_only | 0.001 | 500000 | 500 | triton_delta_only_cuda | 4.361290e-05 | 1.146450e+07 | 1.83432 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.001 | delta_only | 0.001 | 1000000 | 1000 | triton_delta_only_cuda | 4.484598e-05 | 2.229854e+07 | 3.56777 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.005 | delta_only | 0.005 | 1000 | 5 | triton_delta_only_cuda | 4.579313e-05 | 1.091867e+05 | 0.0174699 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.005 | delta_only | 0.005 | 5000 | 25 | triton_delta_only_cuda | 4.403479e-05 | 5.677329e+05 | 0.0908373 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.005 | delta_only | 0.005 | 10000 | 50 | triton_delta_only_cuda | 4.684832e-05 | 1.067274e+06 | 0.170764 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.005 | delta_only | 0.005 | 50000 | 250 | triton_delta_only_cuda | 4.392955e-05 | 5.690930e+06 | 0.910549 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.005 | delta_only | 0.005 | 100000 | 500 | triton_delta_only_cuda | 4.317053e-05 | 1.158198e+07 | 1.85312 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.005 | delta_only | 0.005 | 500000 | 2500 | triton_delta_only_cuda | 4.430860e-05 | 5.642245e+07 | 9.02759 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.005 | delta_only | 0.005 | 1000000 | 5000 | triton_delta_only_cuda | 4.446600e-05 | 1.124455e+08 | 17.9913 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.01 | delta_only | 0.01 | 1000 | 10 | triton_delta_only_cuda | 4.593562e-05 | 2.176960e+05 | 0.0348314 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.01 | delta_only | 0.01 | 5000 | 50 | triton_delta_only_cuda | 4.753005e-05 | 1.051966e+06 | 0.168315 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.01 | delta_only | 0.01 | 10000 | 100 | triton_delta_only_cuda | 4.672445e-05 | 2.140207e+06 | 0.342433 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.01 | delta_only | 0.01 | 50000 | 500 | triton_delta_only_cuda | 4.679337e-05 | 1.068527e+07 | 1.70964 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.01 | delta_only | 0.01 | 100000 | 1000 | triton_delta_only_cuda | 4.358590e-05 | 2.294320e+07 | 3.67091 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.01 | delta_only | 0.01 | 500000 | 5000 | triton_delta_only_cuda | 4.567392e-05 | 1.094717e+08 | 17.5155 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.01 | delta_only | 0.01 | 1000000 | 10000 | triton_delta_only_cuda | 4.458148e-05 | 2.243084e+08 | 35.8893 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.05 | delta_only | 0.05 | 1000 | 50 | triton_delta_only_cuda | 4.530046e-05 | 1.103742e+06 | 0.176599 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.05 | delta_only | 0.05 | 5000 | 250 | triton_delta_only_cuda | 4.692841e-05 | 5.327263e+06 | 0.852362 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.05 | delta_only | 0.05 | 10000 | 500 | triton_delta_only_cuda | 4.711654e-05 | 1.061198e+07 | 1.69792 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.05 | delta_only | 0.05 | 50000 | 2500 | triton_delta_only_cuda | 4.689116e-05 | 5.331495e+07 | 8.53039 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.05 | delta_only | 0.05 | 100000 | 5000 | triton_delta_only_cuda | 4.292559e-05 | 1.164806e+08 | 18.6369 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.05 | delta_only | 0.05 | 500000 | 25000 | triton_delta_only_cuda | 5.557667e-05 | 4.498290e+08 | 71.9726 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.05 | delta_only | 0.05 | 1000000 | 50000 | triton_delta_only_cuda | 7.688534e-05 | 6.503191e+08 | 104.051 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.1 | delta_only | 0.1 | 1000 | 100 | triton_delta_only_cuda | 4.519988e-05 | 2.212395e+06 | 0.353983 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.1 | delta_only | 0.1 | 5000 | 500 | triton_delta_only_cuda | 4.451443e-05 | 1.123231e+07 | 1.79717 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.1 | delta_only | 0.1 | 10000 | 1000 | triton_delta_only_cuda | 4.656054e-05 | 2.147741e+07 | 3.43639 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.1 | delta_only | 0.1 | 50000 | 5000 | triton_delta_only_cuda | 4.670024e-05 | 1.070658e+08 | 17.1305 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.1 | delta_only | 0.1 | 100000 | 10000 | triton_delta_only_cuda | 4.307181e-05 | 2.321704e+08 | 37.1473 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.1 | delta_only | 0.1 | 500000 | 50000 | triton_delta_only_cuda | 7.280800e-05 | 6.867377e+08 | 109.878 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.1 | delta_only | 0.1 | 1000000 | 100000 | triton_delta_only_cuda | 0.000138312 | 7.230049e+08 | 115.681 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.25 | delta_only | 0.25 | 1000 | 250 | triton_delta_only_cuda | 4.586764e-05 | 5.450466e+06 | 0.872075 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.25 | delta_only | 0.25 | 5000 | 1250 | triton_delta_only_cuda | 4.489720e-05 | 2.784138e+07 | 4.45462 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.25 | delta_only | 0.25 | 10000 | 2500 | triton_delta_only_cuda | 4.621875e-05 | 5.409061e+07 | 8.6545 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.25 | delta_only | 0.25 | 50000 | 12500 | triton_delta_only_cuda | 4.444085e-05 | 2.812727e+08 | 45.0036 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.25 | delta_only | 0.25 | 100000 | 25000 | triton_delta_only_cuda | 5.214103e-05 | 4.794689e+08 | 76.715 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.25 | delta_only | 0.25 | 500000 | 125000 | triton_delta_only_cuda | 0.000155516 | 8.037760e+08 | 128.604 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac0.25 | delta_only | 0.25 | 1000000 | 250000 | triton_delta_only_cuda | 0.000344179 | 7.263670e+08 | 116.219 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac1 | delta_only | 1 | 1000 | 1000 | triton_delta_only_cuda | 4.528929e-05 | 2.208028e+07 | 3.53284 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac1 | delta_only | 1 | 5000 | 5000 | triton_delta_only_cuda | 4.607439e-05 | 1.085202e+08 | 17.3632 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac1 | delta_only | 1 | 10000 | 10000 | triton_delta_only_cuda | 4.601106e-05 | 2.173390e+08 | 34.7742 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac1 | delta_only | 1 | 50000 | 50000 | triton_delta_only_cuda | 6.334856e-05 | 7.892839e+08 | 126.285 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac1 | delta_only | 1 | 100000 | 100000 | triton_delta_only_cuda | 0.000100621 | 9.938281e+08 | 159.012 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac1 | delta_only | 1 | 500000 | 500000 | triton_delta_only_cuda | 0.000481749 | 1.037885e+09 | 166.062 |
| incremental_delta_d16_k8 | incremental_delta_only_d16_k8_frac1 | delta_only | 1 | 1000000 | 1000000 | triton_delta_only_cuda | 0.000944163 | 1.059139e+09 | 169.462 |

### Best rows: all_benchmark_df

| family | transition_name | workload_kind | changed_fraction | graph_degree | N | backend | median_s | rows_per_s | approx_gb_s | data_location | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| custom_sspm_d16_k8 | custom_sspm_d16_k8 | high_nonlinear | 1 | 0 | 1000 | triton_fused_cuda | 0.000102203 | 9.784416e+06 | 1.56551 | cpu | Custom fused Triton CUDA implementation for SSPM d16/k8 |
| custom_sspm_d16_k8 | custom_sspm_d16_k8 | high_nonlinear | 1 | 0 | 5000 | triton_fused_cuda | 0.000163087 | 3.065854e+07 | 4.90537 | cpu | Custom fused Triton CUDA implementation for SSPM d16/k8 |
| custom_sspm_d16_k8 | custom_sspm_d16_k8 | high_nonlinear | 1 | 0 | 10000 | triton_fused_cuda | 0.000226184 | 4.421183e+07 | 7.07389 | cpu | Custom fused Triton CUDA implementation for SSPM d16/k8 |
| custom_sspm_d16_k8 | custom_sspm_d16_k8 | high_nonlinear | 1 | 0 | 50000 | triton_fused_cuda | 0.000514393 | 9.720199e+07 | 15.5523 | cpu | Custom fused Triton CUDA implementation for SSPM d16/k8 |
| custom_sspm_d16_k8 | custom_sspm_d16_k8 | high_nonlinear | 1 | 0 | 100000 | triton_fused_cuda | 0.000835672 | 1.196642e+08 | 19.1463 | cpu | Custom fused Triton CUDA implementation for SSPM d16/k8 |
| custom_sspm_d16_k8 | custom_sspm_d16_k8 | high_nonlinear | 1 | 0 | 500000 | triton_fused_cuda | 0.00390497 | 1.280420e+08 | 20.4867 | cpu | Custom fused Triton CUDA implementation for SSPM d16/k8 |
| custom_sspm_d16_k8 | custom_sspm_d16_k8 | high_nonlinear | 1 | 0 | 1000000 | triton_fused_cuda | 0.00890878 | 1.122488e+08 | 17.9598 | cpu | Custom fused Triton CUDA implementation for SSPM d16/k8 |
| generic_level | generic_level_0 | linear_affine | 1 | 0 | 1000 | numpy_cpu | 0.00031362 | 3.188571e+06 | 0.510171 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_0 | linear_affine | 1 | 0 | 5000 | numpy_cpu | 0.000724222 | 6.903964e+06 | 1.10463 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_0 | linear_affine | 1 | 0 | 10000 | numpy_cpu | 0.00153324 | 6.522116e+06 | 1.04354 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_0 | linear_affine | 1 | 0 | 50000 | torch_cuda | 0.00231866 | 2.156414e+07 | 3.45026 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_0 | linear_affine | 1 | 0 | 100000 | torch_cuda | 0.00264012 | 3.787714e+07 | 6.06034 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_0 | linear_affine | 1 | 0 | 500000 | torch_cuda | 0.00652172 | 7.666690e+07 | 12.2667 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_0 | linear_affine | 1 | 0 | 1000000 | torch_cuda | 0.0137462 | 7.274757e+07 | 11.6396 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_1 | bounded_nonlinear | 1 | 0 | 1000 | numpy_cpu | 0.000328645 | 3.042796e+06 | 0.486847 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_1 | bounded_nonlinear | 1 | 0 | 5000 | numpy_cpu | 0.000770273 | 6.491208e+06 | 1.03859 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_1 | bounded_nonlinear | 1 | 0 | 10000 | numpy_cpu | 0.00214005 | 4.672786e+06 | 0.747646 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_1 | bounded_nonlinear | 1 | 0 | 50000 | torch_cuda | 0.00328188 | 1.523516e+07 | 2.43763 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_1 | bounded_nonlinear | 1 | 0 | 100000 | torch_cuda | 0.00363606 | 2.750227e+07 | 4.40036 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_1 | bounded_nonlinear | 1 | 0 | 500000 | torch_cuda | 0.00697329 | 7.170214e+07 | 11.4723 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_1 | bounded_nonlinear | 1 | 0 | 1000000 | torch_cuda | 0.0151274 | 6.610528e+07 | 10.5768 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_2 | bounded_nonlinear | 1 | 0 | 1000 | numpy_cpu | 0.000473063 | 2.113881e+06 | 0.338221 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_2 | bounded_nonlinear | 1 | 0 | 5000 | numpy_cpu | 0.0010419 | 4.798928e+06 | 0.767828 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_2 | bounded_nonlinear | 1 | 0 | 10000 | numpy_cpu | 0.00280264 | 3.568069e+06 | 0.570891 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_2 | bounded_nonlinear | 1 | 0 | 50000 | torch_cuda | 0.00419881 | 1.190815e+07 | 1.9053 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_2 | bounded_nonlinear | 1 | 0 | 100000 | torch_cuda | 0.00452647 | 2.209225e+07 | 3.53476 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_2 | bounded_nonlinear | 1 | 0 | 500000 | torch_cuda | 0.00777199 | 6.433359e+07 | 10.2934 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_2 | bounded_nonlinear | 1 | 0 | 1000000 | torch_cuda | 0.016699 | 5.988380e+07 | 9.58141 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_3 | bounded_nonlinear | 1 | 0 | 1000 | numpy_cpu | 0.000708767 | 1.410900e+06 | 0.225744 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_3 | bounded_nonlinear | 1 | 0 | 5000 | numpy_cpu | 0.00157177 | 3.181135e+06 | 0.508982 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_3 | bounded_nonlinear | 1 | 0 | 10000 | numpy_cpu | 0.00413014 | 2.421225e+06 | 0.387396 | cpu | dimension-flexible NumPy generic transition |
| generic_level | generic_level_3 | bounded_nonlinear | 1 | 0 | 50000 | torch_cuda | 0.00626661 | 7.978798e+06 | 1.27661 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_3 | bounded_nonlinear | 1 | 0 | 100000 | torch_cuda | 0.00661024 | 1.512804e+07 | 2.42049 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_3 | bounded_nonlinear | 1 | 0 | 500000 | torch_cuda | 0.00994029 | 5.030033e+07 | 8.04805 | cpu | dimension-flexible Torch accelerator generic transition |
| generic_level | generic_level_3 | bounded_nonlinear | 1 | 0 | 1000000 | torch_cuda | 0.0208704 | 4.791464e+07 | 7.66634 | cpu | dimension-flexible Torch accelerator generic transition |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg16 | graph_coupled | 1 | 16 | 1000 | numpy_cpu | 0.000731491 | 1.367072e+06 | 0.83118 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg16 | graph_coupled | 1 | 16 | 5000 | numpy_cpu | 0.00257913 | 1.938637e+06 | 1.17869 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg16 | graph_coupled | 1 | 16 | 10000 | torch_cuda | 0.00315602 | 3.168543e+06 | 1.92647 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg16 | graph_coupled | 1 | 16 | 50000 | torch_cuda | 0.0031748 | 1.574900e+07 | 9.57539 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg16 | graph_coupled | 1 | 16 | 100000 | torch_cuda | 0.00318523 | 3.139489e+07 | 19.0881 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg16 | graph_coupled | 1 | 16 | 500000 | torch_cuda | 0.00445153 | 1.123208e+08 | 68.2911 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg16 | graph_coupled | 1 | 16 | 1000000 | torch_cuda | 0.0094395 | 1.059378e+08 | 64.4102 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg2 | graph_coupled | 1 | 2 | 1000 | numpy_cpu | 0.000669714 | 1.493175e+06 | 0.322526 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg2 | graph_coupled | 1 | 2 | 5000 | numpy_cpu | 0.00113336 | 4.411665e+06 | 0.95292 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg2 | graph_coupled | 1 | 2 | 10000 | numpy_cpu | 0.00286706 | 3.487892e+06 | 0.753385 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg2 | graph_coupled | 1 | 2 | 50000 | torch_cuda | 0.00317415 | 1.575223e+07 | 3.40248 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg2 | graph_coupled | 1 | 2 | 100000 | torch_cuda | 0.00318826 | 3.136505e+07 | 6.77485 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg2 | graph_coupled | 1 | 2 | 500000 | torch_cuda | 0.00386666 | 1.293106e+08 | 27.9311 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg2 | graph_coupled | 1 | 2 | 1000000 | torch_cuda | 0.00765619 | 1.306133e+08 | 28.2125 | cpu | Torch sparse.mm CUDA implementation for graph_coupled_d16_k8 |
| graph_coupled_d16_k8 | graph_coupled_d16_k8_deg4 | graph_coupled | 1 | 4 | 1000 | numpy_cpu | 0.000489184 | 2.044222e+06 | 0.556028 | cpu | NumPy edge-list reference for graph_coupled_d16_k8 |
| ... | 90 more rows omitted |  |  |  |  |  |  |  |  |  |  |

## 8. Transfer Summary

- Shape: `[7, 6]`
- N range: `1000 -> 1000000`
- Largest N row: `{'N': 1000000.0, 'h2d_s': 0.008530361577868462, 'd2h_s': 0.01809429842978716, 'total_transfer_s': 0.02662466000765562, 'h2d_GB_s': 11.253919206551167, 'd2h_GB_s': 3.5370257790510435}`

| N | h2d_s | d2h_s | total_transfer_s | h2d_GB_s | d2h_GB_s |
| --- | --- | --- | --- | --- | --- |
| 1000 | 5.991850e-05 | 3.313553e-05 | 9.305403e-05 | 1.60218 | 1.93146 |
| 5000 | 8.899253e-05 | 5.719624e-05 | 0.000146189 | 5.39371 | 5.59477 |
| 1.000000e+04 | 0.000147181 | 0.000102129 | 0.000249309 | 6.5226 | 6.26659 |
| 5.000000e+04 | 0.000453933 | 0.000295099 | 0.000749032 | 10.5742 | 10.8438 |
| 1.000000e+05 | 0.000734814 | 0.000513321 | 0.00124814 | 13.0645 | 12.4678 |
| 5.000000e+05 | 0.00389618 | 0.00215382 | 0.00605001 | 12.3198 | 14.8573 |
| 1.000000e+06 | 0.00853036 | 0.0180943 | 0.0266247 | 11.2539 | 3.53703 |

## 9. Planner Summary

- Shape: `[126, 9]`
- Families: `[custom_sspm_d16_k8, generic_level, graph_coupled_d16_k8]`
- Selected backends: `[numpy_cpu, torch_cuda, triton_fused_cuda]`

### Planner selection counts

| family | data_location | selected_backend | count |
| --- | --- | --- | --- |
| custom_sspm_d16_k8 | cpu | triton_fused_cuda | 7 |
| custom_sspm_d16_k8 | gpu | triton_fused_cuda | 7 |
| generic_level | cpu | numpy_cpu | 12 |
| generic_level | cpu | torch_cuda | 16 |
| generic_level | gpu | numpy_cpu | 12 |
| generic_level | gpu | torch_cuda | 16 |
| graph_coupled_d16_k8 | cpu | numpy_cpu | 9 |
| graph_coupled_d16_k8 | cpu | torch_cuda | 19 |
| graph_coupled_d16_k8 | gpu | numpy_cpu | 9 |
| graph_coupled_d16_k8 | gpu | torch_cuda | 19 |

## 10. Graph-Coupled Family Summary

| benchmark_shape | overhead_shape | planner_shape | crossover_shape | degrees |
| --- | --- | --- | --- | --- |
| [76, 19] | [76, 21] | [56, 9] | [8, 4] | [2, 4, 8, 16] |

### Graph planner selection counts

| data_location | selected_backend | count |
| --- | --- | --- |
| cpu | numpy_cpu | 9 |
| cpu | torch_cuda | 19 |
| gpu | numpy_cpu | 9 |
| gpu | torch_cuda | 19 |

### Graph CUDA crossover records

| graph_degree | data_location | first_cuda_selected_N | selection_sequence |
| --- | --- | --- | --- |
| 2 | cpu | 50000 | 1000:numpy_cpu -> 5000:numpy_cpu -> 10000:numpy_cpu -> 50000:torch_cuda -> 100000:torch_cuda -> 500000:torch_cuda -> 1000000:torch_cuda |
| 2 | gpu | 50000 | 1000:numpy_cpu -> 5000:numpy_cpu -> 10000:numpy_cpu -> 50000:torch_cuda -> 100000:torch_cuda -> 500000:torch_cuda -> 1000000:torch_cuda |
| 4 | cpu | 10000 | 1000:numpy_cpu -> 5000:numpy_cpu -> 10000:torch_cuda -> 50000:torch_cuda -> 100000:torch_cuda -> 500000:torch_cuda -> 1000000:torch_cuda |
| 4 | gpu | 10000 | 1000:numpy_cpu -> 5000:numpy_cpu -> 10000:torch_cuda -> 50000:torch_cuda -> 100000:torch_cuda -> 500000:torch_cuda -> 1000000:torch_cuda |
| 8 | cpu | 10000 | 1000:numpy_cpu -> 5000:numpy_cpu -> 10000:torch_cuda -> 50000:torch_cuda -> 100000:torch_cuda -> 500000:torch_cuda -> 1000000:torch_cuda |
| 8 | gpu | 10000 | 1000:numpy_cpu -> 5000:numpy_cpu -> 10000:torch_cuda -> 50000:torch_cuda -> 100000:torch_cuda -> 500000:torch_cuda -> 1000000:torch_cuda |
| 16 | cpu | 10000 | 1000:numpy_cpu -> 5000:numpy_cpu -> 10000:torch_cuda -> 50000:torch_cuda -> 100000:torch_cuda -> 500000:torch_cuda -> 1000000:torch_cuda |
| 16 | gpu | 10000 | 1000:numpy_cpu -> 5000:numpy_cpu -> 10000:torch_cuda -> 50000:torch_cuda -> 100000:torch_cuda -> 500000:torch_cuda -> 1000000:torch_cuda |

## 11. Incremental Delta Family Summary

| incremental_benchmark_shape | incremental_only_shape | full_recompute_baseline_shape | policy_shape | break_even_shape | delta_only_shape | changed_fractions |
| --- | --- | --- | --- | --- | --- | --- |
| [343, 19] | [147, 19] | [196, 19] | [49, 9] | [7, 4] | [147, 10] | [0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 1] |

### Incremental policy counts

| runtime_policy | count |
| --- | --- |
| full_recompute | 49 |

### Incremental break-even records

| N | max_fraction_incremental_wins | min_fraction_full_recompute_wins | policy_sequence |
| --- | --- | --- | --- |
| 1000 |  | 0.001 | 0.001:full_recompute -> 0.005:full_recompute -> 0.01:full_recompute -> 0.05:full_recompute -> 0.1:full_recompute -> 0.25:full_recompute -> 1:full_recompute |
| 5000 |  | 0.001 | 0.001:full_recompute -> 0.005:full_recompute -> 0.01:full_recompute -> 0.05:full_recompute -> 0.1:full_recompute -> 0.25:full_recompute -> 1:full_recompute |
| 10000 |  | 0.001 | 0.001:full_recompute -> 0.005:full_recompute -> 0.01:full_recompute -> 0.05:full_recompute -> 0.1:full_recompute -> 0.25:full_recompute -> 1:full_recompute |
| 50000 |  | 0.001 | 0.001:full_recompute -> 0.005:full_recompute -> 0.01:full_recompute -> 0.05:full_recompute -> 0.1:full_recompute -> 0.25:full_recompute -> 1:full_recompute |
| 100000 |  | 0.001 | 0.001:full_recompute -> 0.005:full_recompute -> 0.01:full_recompute -> 0.05:full_recompute -> 0.1:full_recompute -> 0.25:full_recompute -> 1:full_recompute |
| 500000 |  | 0.001 | 0.001:full_recompute -> 0.005:full_recompute -> 0.01:full_recompute -> 0.05:full_recompute -> 0.1:full_recompute -> 0.25:full_recompute -> 1:full_recompute |
| 1000000 |  | 0.001 | 0.001:full_recompute -> 0.005:full_recompute -> 0.01:full_recompute -> 0.05:full_recompute -> 0.1:full_recompute -> 0.25:full_recompute -> 1:full_recompute |

### Best true incremental backends

| changed_fraction | N | backend | median_s | rows_per_s |
| --- | --- | --- | --- | --- |
| 0.001 | 1000 | numpy_incremental_cpu | 0.000354575 | 2820.28 |
| 0.001 | 5000 | numpy_incremental_cpu | 0.000253832 | 1.969807e+04 |
| 0.001 | 10000 | numpy_incremental_cpu | 0.000442853 | 2.258085e+04 |
| 0.001 | 50000 | numpy_incremental_cpu | 0.000814475 | 6.138923e+04 |
| 0.001 | 100000 | numpy_incremental_cpu | 0.00127084 | 7.868817e+04 |
| 0.001 | 500000 | torch_incremental_cuda | 0.00217178 | 2.302257e+05 |
| 0.001 | 1000000 | torch_incremental_cuda | 0.00226694 | 4.411228e+05 |
| 0.005 | 1000 | numpy_incremental_cpu | 0.000224211 | 2.230040e+04 |
| 0.005 | 5000 | numpy_incremental_cpu | 0.000259933 | 9.617861e+04 |
| 0.005 | 10000 | numpy_incremental_cpu | 0.000457079 | 1.093902e+05 |
| 0.005 | 50000 | numpy_incremental_cpu | 0.000856844 | 2.917685e+05 |
| 0.005 | 100000 | numpy_incremental_cpu | 0.00141335 | 3.537682e+05 |
| 0.005 | 500000 | torch_incremental_cuda | 0.00217735 | 1.148184e+06 |
| 0.005 | 1000000 | torch_incremental_cuda | 0.00226849 | 2.204111e+06 |
| 0.01 | 1000 | numpy_incremental_cpu | 0.000227131 | 4.402747e+04 |
| 0.01 | 5000 | numpy_incremental_cpu | 0.000264117 | 1.893097e+05 |
| 0.01 | 10000 | numpy_incremental_cpu | 0.000469277 | 2.130939e+05 |
| 0.01 | 50000 | numpy_incremental_cpu | 0.000937918 | 5.330955e+05 |
| 0.01 | 100000 | numpy_incremental_cpu | 0.00154849 | 6.457887e+05 |
| 0.01 | 500000 | torch_incremental_cuda | 0.00217802 | 2.295658e+06 |
| 0.01 | 1000000 | torch_incremental_cuda | 0.00228223 | 4.381681e+06 |
| 0.05 | 1000 | numpy_incremental_cpu | 0.000234889 | 2.128666e+05 |
| 0.05 | 5000 | numpy_incremental_cpu | 0.000299322 | 8.352198e+05 |
| 0.05 | 10000 | numpy_incremental_cpu | 0.000587944 | 8.504212e+05 |
| 0.05 | 50000 | numpy_incremental_cpu | 0.001475 | 1.694919e+06 |
| 0.05 | 100000 | numpy_incremental_cpu | 0.00248637 | 2.010961e+06 |
| 0.05 | 500000 | torch_incremental_cuda | 0.00219612 | 1.138371e+07 |
| 0.05 | 1000000 | torch_incremental_cuda | 0.00228913 | 2.184237e+07 |
| 0.1 | 1000 | numpy_incremental_cpu | 0.000240481 | 4.158325e+05 |
| 0.1 | 5000 | numpy_incremental_cpu | 0.000360253 | 1.387912e+06 |
| 0.1 | 10000 | numpy_incremental_cpu | 0.000729171 | 1.371421e+06 |
| 0.1 | 50000 | numpy_incremental_cpu | 0.00200403 | 2.494969e+06 |
| 0.1 | 100000 | torch_incremental_cuda | 0.00278495 | 3.590730e+06 |
| 0.1 | 500000 | torch_incremental_cuda | 0.0021963 | 2.276555e+07 |
| 0.1 | 1000000 | torch_incremental_cuda | 0.00232009 | 4.310181e+07 |
| 0.25 | 1000 | numpy_incremental_cpu | 0.000262622 | 9.519393e+05 |
| 0.25 | 5000 | numpy_incremental_cpu | 0.000495812 | 2.521117e+06 |
| 0.25 | 10000 | numpy_incremental_cpu | 0.00103041 | 2.426213e+06 |
| 0.25 | 50000 | torch_incremental_cuda | 0.00278031 | 4.495906e+06 |
| 0.25 | 100000 | torch_incremental_cuda | 0.00279376 | 8.948520e+06 |
| 0.25 | 500000 | torch_incremental_cuda | 0.00224324 | 5.572303e+07 |
| 0.25 | 1000000 | torch_incremental_cuda | 0.00235153 | 1.063136e+08 |
| 1 | 1000 | numpy_incremental_cpu | 0.000411444 | 2.430462e+06 |
| 1 | 5000 | numpy_incremental_cpu | 0.00106134 | 4.711022e+06 |
| 1 | 10000 | torch_incremental_cuda | 0.00279149 | 3.582322e+06 |
| 1 | 50000 | torch_incremental_cuda | 0.00277961 | 1.798812e+07 |
| 1 | 100000 | torch_incremental_cuda | 0.00280403 | 3.566300e+07 |
| 1 | 500000 | torch_incremental_cuda | 0.00355115 | 1.407996e+08 |
| 1 | 1000000 | torch_incremental_cuda | 0.00698715 | 1.431199e+08 |

### Best full recompute baselines

| changed_fraction | N | backend | median_s | rows_per_s |
| --- | --- | --- | --- | --- |
| 0.001 | 1000 | triton_full_recompute_cuda | 5.334150e-05 | 1.874713e+04 |
| 0.001 | 5000 | triton_full_recompute_cuda | 5.465467e-05 | 9.148350e+04 |
| 0.001 | 10000 | triton_full_recompute_cuda | 5.453080e-05 | 1.833826e+05 |
| 0.001 | 50000 | triton_full_recompute_cuda | 6.662216e-05 | 7.505010e+05 |
| 0.001 | 100000 | triton_full_recompute_cuda | 9.326451e-05 | 1.072219e+06 |
| 0.001 | 500000 | triton_full_recompute_cuda | 0.000236972 | 2.109952e+06 |
| 0.001 | 1000000 | triton_full_recompute_cuda | 0.000415912 | 2.404355e+06 |
| 0.005 | 1000 | triton_full_recompute_cuda | 4.079845e-05 | 1.225537e+05 |
| 0.005 | 5000 | triton_full_recompute_cuda | 5.396921e-05 | 4.632271e+05 |
| 0.005 | 10000 | triton_full_recompute_cuda | 5.319715e-05 | 9.399001e+05 |
| 0.005 | 50000 | triton_full_recompute_cuda | 6.729923e-05 | 3.714753e+06 |
| 0.005 | 100000 | triton_full_recompute_cuda | 9.223446e-05 | 5.420967e+06 |
| 0.005 | 500000 | triton_full_recompute_cuda | 0.000238183 | 1.049613e+07 |
| 0.005 | 1000000 | triton_full_recompute_cuda | 0.000397235 | 1.258700e+07 |
| 0.01 | 1000 | triton_full_recompute_cuda | 4.152488e-05 | 2.408195e+05 |
| 0.01 | 5000 | triton_full_recompute_cuda | 5.338248e-05 | 9.366369e+05 |
| 0.01 | 10000 | triton_full_recompute_cuda | 5.449448e-05 | 1.835048e+06 |
| 0.01 | 50000 | triton_full_recompute_cuda | 6.488618e-05 | 7.705802e+06 |
| 0.01 | 100000 | triton_full_recompute_cuda | 9.223074e-05 | 1.084237e+07 |
| 0.01 | 500000 | triton_full_recompute_cuda | 0.000236394 | 2.115114e+07 |
| 0.01 | 1000000 | triton_full_recompute_cuda | 0.000416463 | 2.401172e+07 |
| 0.05 | 1000 | triton_full_recompute_cuda | 4.252512e-05 | 1.175776e+06 |
| 0.05 | 5000 | triton_full_recompute_cuda | 5.431101e-05 | 4.603118e+06 |
| 0.05 | 10000 | triton_full_recompute_cuda | 5.483162e-05 | 9.118827e+06 |
| 0.05 | 50000 | triton_full_recompute_cuda | 6.666500e-05 | 3.750094e+07 |
| 0.05 | 100000 | triton_full_recompute_cuda | 9.261724e-05 | 5.398563e+07 |
| 0.05 | 500000 | triton_full_recompute_cuda | 0.000239632 | 1.043266e+08 |
| 0.05 | 1000000 | triton_full_recompute_cuda | 0.000395867 | 1.263050e+08 |
| 0.1 | 1000 | triton_full_recompute_cuda | 4.168320e-05 | 2.399048e+06 |
| 0.1 | 5000 | triton_full_recompute_cuda | 5.426351e-05 | 9.214295e+06 |
| 0.1 | 10000 | triton_full_recompute_cuda | 5.471334e-05 | 1.827708e+07 |
| 0.1 | 50000 | triton_full_recompute_cuda | 6.587058e-05 | 7.590642e+07 |
| 0.1 | 100000 | triton_full_recompute_cuda | 9.242166e-05 | 1.081997e+08 |
| 0.1 | 500000 | triton_full_recompute_cuda | 0.000237459 | 2.105624e+08 |
| 0.1 | 1000000 | triton_full_recompute_cuda | 0.000395643 | 2.527534e+08 |
| 0.25 | 1000 | triton_full_recompute_cuda | 4.078820e-05 | 6.129223e+06 |
| 0.25 | 5000 | triton_full_recompute_cuda | 5.418621e-05 | 2.306860e+07 |
| 0.25 | 10000 | triton_full_recompute_cuda | 5.407631e-05 | 4.623096e+07 |
| 0.25 | 50000 | triton_full_recompute_cuda | 6.499980e-05 | 1.923083e+08 |
| 0.25 | 100000 | triton_full_recompute_cuda | 9.227917e-05 | 2.709171e+08 |
| 0.25 | 500000 | triton_full_recompute_cuda | 0.000238635 | 5.238133e+08 |
| 0.25 | 1000000 | triton_full_recompute_cuda | 0.000417074 | 5.994137e+08 |
| 1 | 1000 | triton_full_recompute_cuda | 4.142523e-05 | 2.413988e+07 |
| 1 | 5000 | triton_full_recompute_cuda | 5.363114e-05 | 9.322942e+07 |
| 1 | 10000 | triton_full_recompute_cuda | 5.376805e-05 | 1.859841e+08 |
| 1 | 50000 | triton_full_recompute_cuda | 6.663240e-05 | 7.503856e+08 |
| 1 | 100000 | triton_full_recompute_cuda | 9.157788e-05 | 1.091967e+09 |
| 1 | 500000 | triton_full_recompute_cuda | 0.000235915 | 2.119406e+09 |
| 1 | 1000000 | triton_full_recompute_cuda | 0.000415779 | 2.405126e+09 |

### Best delta-only incremental backends

| changed_fraction | N | backend | median_s | changed_rows_per_s | approx_gb_s |
| --- | --- | --- | --- | --- | --- |
| 0.001 | 1000 | triton_delta_only_cuda | 4.931912e-05 | 2.027611e+04 | 0.00324418 |
| 0.001 | 5000 | triton_delta_only_cuda | 4.511513e-05 | 1.108276e+05 | 0.0177324 |
| 0.001 | 10000 | triton_delta_only_cuda | 4.515704e-05 | 2.214494e+05 | 0.0354319 |
| 0.001 | 50000 | triton_delta_only_cuda | 4.460849e-05 | 1.120863e+06 | 0.179338 |
| 0.001 | 100000 | triton_delta_only_cuda | 4.449207e-05 | 2.247591e+06 | 0.359615 |
| 0.001 | 500000 | triton_delta_only_cuda | 4.361290e-05 | 1.146450e+07 | 1.83432 |
| 0.001 | 1000000 | triton_delta_only_cuda | 4.484598e-05 | 2.229854e+07 | 3.56777 |
| 0.005 | 1000 | triton_delta_only_cuda | 4.579313e-05 | 1.091867e+05 | 0.0174699 |
| 0.005 | 5000 | triton_delta_only_cuda | 4.403479e-05 | 5.677329e+05 | 0.0908373 |
| 0.005 | 10000 | triton_delta_only_cuda | 4.684832e-05 | 1.067274e+06 | 0.170764 |
| 0.005 | 50000 | triton_delta_only_cuda | 4.392955e-05 | 5.690930e+06 | 0.910549 |
| 0.005 | 100000 | triton_delta_only_cuda | 4.317053e-05 | 1.158198e+07 | 1.85312 |
| 0.005 | 500000 | triton_delta_only_cuda | 4.430860e-05 | 5.642245e+07 | 9.02759 |
| 0.005 | 1000000 | triton_delta_only_cuda | 4.446600e-05 | 1.124455e+08 | 17.9913 |
| 0.01 | 1000 | triton_delta_only_cuda | 4.593562e-05 | 2.176960e+05 | 0.0348314 |
| 0.01 | 5000 | triton_delta_only_cuda | 4.753005e-05 | 1.051966e+06 | 0.168315 |
| 0.01 | 10000 | triton_delta_only_cuda | 4.672445e-05 | 2.140207e+06 | 0.342433 |
| 0.01 | 50000 | triton_delta_only_cuda | 4.679337e-05 | 1.068527e+07 | 1.70964 |
| 0.01 | 100000 | triton_delta_only_cuda | 4.358590e-05 | 2.294320e+07 | 3.67091 |
| 0.01 | 500000 | triton_delta_only_cuda | 4.567392e-05 | 1.094717e+08 | 17.5155 |
| 0.01 | 1000000 | triton_delta_only_cuda | 4.458148e-05 | 2.243084e+08 | 35.8893 |
| 0.05 | 1000 | triton_delta_only_cuda | 4.530046e-05 | 1.103742e+06 | 0.176599 |
| 0.05 | 5000 | triton_delta_only_cuda | 4.692841e-05 | 5.327263e+06 | 0.852362 |
| 0.05 | 10000 | triton_delta_only_cuda | 4.711654e-05 | 1.061198e+07 | 1.69792 |
| 0.05 | 50000 | triton_delta_only_cuda | 4.689116e-05 | 5.331495e+07 | 8.53039 |
| 0.05 | 100000 | triton_delta_only_cuda | 4.292559e-05 | 1.164806e+08 | 18.6369 |
| 0.05 | 500000 | triton_delta_only_cuda | 5.557667e-05 | 4.498290e+08 | 71.9726 |
| 0.05 | 1000000 | triton_delta_only_cuda | 7.688534e-05 | 6.503191e+08 | 104.051 |
| 0.1 | 1000 | triton_delta_only_cuda | 4.519988e-05 | 2.212395e+06 | 0.353983 |
| 0.1 | 5000 | triton_delta_only_cuda | 4.451443e-05 | 1.123231e+07 | 1.79717 |
| 0.1 | 10000 | triton_delta_only_cuda | 4.656054e-05 | 2.147741e+07 | 3.43639 |
| 0.1 | 50000 | triton_delta_only_cuda | 4.670024e-05 | 1.070658e+08 | 17.1305 |
| 0.1 | 100000 | triton_delta_only_cuda | 4.307181e-05 | 2.321704e+08 | 37.1473 |
| 0.1 | 500000 | triton_delta_only_cuda | 7.280800e-05 | 6.867377e+08 | 109.878 |
| 0.1 | 1000000 | triton_delta_only_cuda | 0.000138312 | 7.230049e+08 | 115.681 |
| 0.25 | 1000 | triton_delta_only_cuda | 4.586764e-05 | 5.450466e+06 | 0.872075 |
| 0.25 | 5000 | triton_delta_only_cuda | 4.489720e-05 | 2.784138e+07 | 4.45462 |
| 0.25 | 10000 | triton_delta_only_cuda | 4.621875e-05 | 5.409061e+07 | 8.6545 |
| 0.25 | 50000 | triton_delta_only_cuda | 4.444085e-05 | 2.812727e+08 | 45.0036 |
| 0.25 | 100000 | triton_delta_only_cuda | 5.214103e-05 | 4.794689e+08 | 76.715 |
| 0.25 | 500000 | triton_delta_only_cuda | 0.000155516 | 8.037760e+08 | 128.604 |
| 0.25 | 1000000 | triton_delta_only_cuda | 0.000344179 | 7.263670e+08 | 116.219 |
| 1 | 1000 | triton_delta_only_cuda | 4.528929e-05 | 2.208028e+07 | 3.53284 |
| 1 | 5000 | triton_delta_only_cuda | 4.607439e-05 | 1.085202e+08 | 17.3632 |
| 1 | 10000 | triton_delta_only_cuda | 4.601106e-05 | 2.173390e+08 | 34.7742 |
| 1 | 50000 | triton_delta_only_cuda | 6.334856e-05 | 7.892839e+08 | 126.285 |
| 1 | 100000 | triton_delta_only_cuda | 0.000100621 | 9.938281e+08 | 159.012 |
| 1 | 500000 | triton_delta_only_cuda | 0.000481749 | 1.037885e+09 | 166.062 |
| 1 | 1000000 | triton_delta_only_cuda | 0.000944163 | 1.059139e+09 | 169.462 |

## 12. Warnings / Interpretation Notes

| type | severity | message |
| --- | --- | --- |
| incremental_policy_semantics | medium | Incremental materialized-snapshot policy is being compared against Triton full recompute. This is useful, but does not answer true delta-only incremental performance. Use delta_only_incremental_df for event-sourced runtime interpretation. |
| graph_overhead_ratio_below_one | low | Some graph-coupled rows are faster than row-local baseline. Interpret as low measured overhead relative to current baseline, not as graph coupling being inherently cheaper. |

## 13. Core Interpretation

### Runtime equation

```text
backend* = argmin_b [T_load + T_transfer + T_compute + T_writeback]
```

### Correctness rule

```text
Compare implementations only inside the same TransitionFamily.
```

### Key claim

> SSPM workloads can be organized into transition families with verified backend implementations, benchmarked across CPU/GPU/fused kernels, and routed through a transfer-aware runtime planner.

### Semantic distinctions

- compute_resident timing is not the same as CPU-to-GPU roundtrip timing.
- materialized_snapshot incremental is not the same as delta_only incremental.
- full recompute baselines should not be labeled as incremental winners.
- state residency is part of execution planning.

## 14. Recommended Next Steps

1. Standardize timing modes: `compute_resident`, `cpu_roundtrip`, `gpu_roundtrip`, `delta_only`, `materialized_snapshot`.
2. Keep full recompute baselines separate from true incremental backends.
3. Validate `triton_incremental_delta_cuda` against NumPy delta-only reference.
4. Add planner support for incremental policies: `delta_only`, `materialized_snapshot`, and `full_recompute`.
5. Add `graph_incremental_delta_d16_k8` after delta-only incremental is stable.
6. Add final report comparison tables for thesis-ready claims.