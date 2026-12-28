# Strong and weak scaling: measure speedup and parallel efficiency, choose the number of nodes

**Strong scaling:** the problem stays the same, you add resources. With T(1) the time on 1 unit (core, GPU or node) and
T(N) the time on N units: speedup S = T(1) / T(N), efficiency E = S / N. Ideal: S = N, E = 100%.

**Weak scaling:** the problem grows with the resources, so the work per unit stays the same. Efficiency E = T(1) / T(N).
Ideal: the time stays constant.

**Amdahl's law** limits strong scaling: with serial share s, S = 1 / (s + (1 - s) / N), and never more than 1 / s.
Example: 5% serial and 64 cores give 1 / (0.05 + 0.95 / 64) = 15.4, not 64; the limit is 20.
**Gustafson's law** describes weak scaling: S = N - s (N - 1), with s measured in the parallel run.

**How to measure:**
1. Use a real problem, but a short run (a few minutes). Time the compute part without start-up and file output.
2. If the problem does not fit on one unit, start from the smallest number that works, for example 4 nodes, and use that
   as the base: E = 4 T(4) / (N T(N)).
3. Double the resources each time: 1, 2, 4, 8 nodes. Always use full nodes with the same binding.
4. Repeat each run at least 3 times and report the median: other jobs on the network change the times.
5. Make a table with nodes, time, speedup and efficiency.

**Choose** the largest size with an efficiency of at least about 70% (many centres ask for such a table in project
proposals; check their limit). More nodes than that finish little earlier but cost many more core-hours:
cost = nodes x time.

**Why scaling stops:** too little work per rank (the surface that is exchanged shrinks more slowly than the volume that
is computed), collective calls such as `MPI_Allreduce`, load imbalance, serial parts, file output from one rank, and
memory bandwidth inside a node. Measure inside one node and across nodes separately, because the causes differ.

A speedup above N is possible (superlinear): the data per core then fits into the cache. A speedup that looks too good
can also mean a bad base run, for example without thread pinning.
