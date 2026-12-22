# LF-ATEX on Nebula — Tables XV and XVI

CPU batched / GPU lazy = 69.8026 / 31.1032 = **2.244×**.
GPU eager / GPU lazy = 40.2701 / 31.1032 = **1.295×**.

All 516 explanations matched on Nebula. Only the epoch count for node 1142 differed between CPU and GPU. Each run had 392 successes. Eager and lazy GPU records matched.

| Results | Source folder | Runs | Median wall (s) |
|---|---|---:|---:|
| [full_cpu](full_cpu/) | full_cpu | 3 | 69.8026 |
| [eager](eager/) | eager | 5 | 40.2701 |
| [lazy](lazy/) | lazy | 5 | 31.1032 |
| [b32_c256](b32_c256/) | full_gpu_b32 | 3 | 97.6752 |
| [b64_c256](b64_c256/) | full_gpu_b64 | 3 | 61.3029 |
| [b128_c256](b128_c256/) | full_gpu_b128 | 3 | 57.6887 |
| [b256_c256](b256_c256/) | full_gpu_b256 | 3 | 54.3018 |
| [b256_c516](b256_c516/) | full_gpu_b256_large | 3 | 38.7402 |
| [b384_c516](b384_c516/) | full_gpu_b384_large | 3 | 41.1255 |
| [b516_c516](b516_c516/) | full_gpu_b516_large | 3 | 37.6146 |

Sweep labels b and c denote the batch and chunk limits from Table XV. The eager/lazy experiment was run separately.
