# Hardware and software

## Main machine (measured with lscpu, nvidia-smi, dmidecode)

| Item | Value |
|---|---|
| CPU | 2 × Intel Xeon Platinum 8259CL, 24 cores / 48 threads each, 2.5 GHz, AVX-512 VNNI, 71.5 MiB L3 total |
| NUMA | 2 nodes |
| RAM | 14 × 32 GB DDR4-2666 = 448 GB. Node 0: 2 DIMMs (64 GB, 2 channels). Node 1: 12 DIMMs (384 GB, 6 channels, 2 per channel) |
| GPU | 2 × NVIDIA Tesla P40 (Pascal, sm_61), 24 GB GDDR5 each (23,040 MiB usable with ECC on) |
| GPU links | PCIe gen3 x16 each; GPU 0 on socket 0, GPU 1 on socket 1 (cross-socket, no P2P) |
| GPU clocks | 1531 MHz SM / 3615 MHz memory, no throttling observed |
| Driver / CUDA | 580.173.02 / CUDA 12.9 |
| OS | Debian 13 based (Proxmox VE) |
| Storage | rotational disk volume; the model was kept in RAM (tmpfs bound to NUMA node 1) |

## Theoretical limits (specification values; label: estimate)

| Resource | Value | Formula / assumption |
|---|---|---|
| P40 memory bandwidth | 346 GB/s per card, 692 GB/s for two | specification |
| P40 INT8 (dp4a) | ≈47 TOPS per card | specification |
| RAM bandwidth | node 0 ≈42.7 GB/s, node 1 ≈128 GB/s | 21.3 GB/s per DDR4-2666 channel × channels |

Measured single-card read-only kernel bandwidth was 251 GB/s (72.6% of specification) [reported].

## Additional machines (not used for the results above)
Three Mac Pro (2013) machines, each with 2 × AMD Radeon HD 7870 XT (Tahiti LE, GCN 1.0), reachable over 1 Gb Ethernet. OpenCL (Mesa Clover) sees all six GPUs. They are considered only for work that does not affect model outputs.
