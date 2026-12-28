# MPI programs that hang, deadlock or give wrong data: blocking sends, collectives, requests

**Works with small messages, hangs with large ones.** Two ranks both call `MPI_Send` first and `MPI_Recv` second. Small
messages are often buffered by the library, large ones wait for the receiver, so both ranks wait forever. The MPI
standard calls such a program unsafe. Fixes:

- `MPI_Sendrecv` for exchanges between neighbours (use `MPI_PROC_NULL` as partner at the border), or
- `MPI_Irecv` and `MPI_Isend` for all partners, then `MPI_Waitall`.

To find such places, replace `MPI_Send` by `MPI_Ssend` for a test: it never relies on buffering, so an unsafe exchange
hangs at any message size.

**Hangs in a collective call** (`MPI_Bcast`, `MPI_Reduce`, `MPI_Barrier`): every rank of the communicator must call the
same collectives in the same order. Typical mistake: the call stands inside `if (rank == 0)`, or one rank left the loop
early or stopped with an error.

**Wrong or changing data with `MPI_Isend`/`MPI_Irecv`**: do not change the send buffer or read the receive buffer
before `MPI_Wait` or `MPI_Waitall` has completed the request. Every request needs a wait or a successful test.

**`MPI_ERR_TRUNCATE` / message truncated**: the incoming message is longer than the receive buffer. Compare count and
datatype on both sides, and look for a wrong tag or source. With an unknown length use `MPI_Probe` and `MPI_Get_count`.

**Find where it hangs:** attach to a running rank on its node and print the stack:
`srun --jobid=<jobid> --overlap --pty bash`, then `gdb -p <pid>` and `thread apply all bt`. Compare two ranks: they
usually wait in different calls. For Python use `py-spy dump --pid <pid>`. Compile with `-g`.

By default an MPI error aborts all ranks (`MPI_ERRORS_ARE_FATAL`), so look for the first error in the output; the
"killed" messages of the other ranks only follow from it.

Source: MPI standard 4.1, chapters 3 (point-to-point), 6 (collectives) and 9 (error handling),
https://www.mpi-forum.org/docs/
