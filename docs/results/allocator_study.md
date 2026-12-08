# Allocator study: output of scripts/measure_fragmentation.py

**The workload is invented** (prompt and output lengths each uniform in 1-128). A simulation of block
bookkeeping only: no tensors, no model, no timings.

Python 3.14.4 on Linux x86_64; pool 4096 slots; maximum length 256; 4000 steps, first 500 discarded; means over seeds [0, 1, 2, 3, 4]; admission headroom 0%, 5%, 10%, 20%.

| Headroom | Allocator | Completed | Goodput (tokens/step) | Evictions | Internal fragmentation | Utilisation | Running |
|---|---|---|---|---|---|---|---|
| 0% | paged, block 1 | 131.4 | 4.66 | 3304.6 | 0.0% | 98.2% | 43.7 |
| 0% | paged, block 4 | 511.4 | 18.84 | 2618.8 | 1.5% | 96.9% | 40.8 |
| 0% | paged, block 8 | 579.8 | 21.34 | 2382.6 | 3.3% | 95.2% | 39.0 |
| 0% | paged, block 16 | 619.0 | 22.88 | 2235.2 | 6.7% | 91.9% | 37.9 |
| 0% | paged, block 32 | 619.0 | 22.85 | 1983.0 | 12.3% | 86.5% | 35.3 |
| 0% | paged, block 64 | 573.8 | 21.17 | 1661.2 | 20.7% | 78.4% | 31.9 |
| 0% | paged, block 128 | 441.2 | 16.37 | 1185.4 | 32.9% | 66.5% | 28.9 |
| 0% | contiguous, 256 reserved | 867.6 | 32.06 | 0.0 | 57.5% | 42.5% | 16.0 |
| 5% | paged, block 1 | 1917.4 | 70.98 | 92.0 | 0.0% | 96.2% | 36.5 |
| 5% | paged, block 4 | 1892.6 | 70.06 | 82.8 | 1.4% | 94.8% | 35.9 |
| 5% | paged, block 8 | 1854.4 | 68.69 | 85.4 | 3.1% | 93.1% | 35.3 |
| 5% | paged, block 16 | 1795.0 | 66.40 | 90.8 | 6.5% | 89.9% | 34.1 |
| 5% | paged, block 32 | 1673.4 | 61.96 | 80.0 | 12.5% | 83.8% | 31.8 |
| 5% | paged, block 64 | 1483.2 | 54.84 | 57.8 | 22.4% | 73.9% | 28.0 |
| 5% | paged, block 128 | 1208.2 | 44.69 | 65.2 | 36.4% | 60.8% | 22.9 |
| 5% | contiguous, 256 reserved | 813.0 | 30.05 | 0.0 | 57.6% | 39.8% | 15.0 |
| 10% | paged, block 1 | 1865.4 | 69.14 | 5.6 | 0.0% | 91.5% | 34.6 |
| 10% | paged, block 4 | 1837.2 | 68.02 | 6.6 | 1.4% | 90.2% | 34.1 |
| 10% | paged, block 8 | 1807.6 | 66.89 | 5.0 | 3.1% | 88.5% | 33.5 |
| 10% | paged, block 16 | 1746.6 | 64.59 | 4.2 | 6.5% | 85.5% | 32.3 |
| 10% | paged, block 32 | 1633.6 | 60.47 | 9.6 | 12.5% | 80.1% | 30.3 |
| 10% | paged, block 64 | 1435.8 | 53.13 | 8.2 | 22.4% | 70.5% | 26.6 |
| 10% | paged, block 128 | 1156.4 | 42.83 | 7.6 | 36.7% | 56.8% | 21.4 |
| 10% | contiguous, 256 reserved | 761.2 | 28.10 | 0.0 | 57.5% | 37.2% | 14.0 |
| 20% | paged, block 1 | 1664.6 | 61.64 | 0.0 | 0.0% | 81.4% | 30.8 |
| 20% | paged, block 4 | 1643.4 | 60.85 | 0.0 | 1.4% | 80.3% | 30.3 |
| 20% | paged, block 8 | 1608.8 | 59.52 | 0.0 | 3.1% | 78.7% | 29.7 |
| 20% | paged, block 16 | 1555.2 | 57.49 | 0.0 | 6.5% | 75.9% | 28.7 |
| 20% | paged, block 32 | 1457.4 | 53.94 | 0.0 | 12.5% | 71.1% | 26.8 |
| 20% | paged, block 64 | 1296.6 | 47.92 | 0.0 | 22.4% | 63.2% | 23.8 |
| 20% | paged, block 128 | 1040.2 | 38.50 | 0.0 | 36.8% | 50.8% | 19.2 |
| 20% | contiguous, 256 reserved | 651.6 | 23.99 | 0.0 | 57.7% | 31.7% | 12.0 |
