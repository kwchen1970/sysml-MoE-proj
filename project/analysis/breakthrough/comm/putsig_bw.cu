// BT-COMM-4 diagnostic: device-initiated put throughput under the FlashMoE kernel's real traffic pattern.
// Every PE sends M messages of B bytes to each PE of the *other* node(s) at once (as dispatch/return do).
// Modes: 0 putmem_signal_nbi (kernel today), 1 putmem_nbi only (no signal), 2 putmem_nbi + fence + signal_op,
//        3 putmem_signal_nbi issued by one thread per destination PE in a loop (single issuer).
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

__global__ void send_kernel(const char* __restrict__ src, char* dst, uint64_t* sig, const int* peers, int npeers,
                            int M, size_t B, int me, int mode, int iter) {
    // one block per (peer, message)
    const int id = blockIdx.x;
    const int pi = id / M, m = id % M;
    if (threadIdx.x != 0) return;
    if (mode == 3) {
        if (m != 0) return;
        for (int k = 0; k < M; ++k) {
            const size_t slot = static_cast<size_t>(me) * M + k;
            nvshmem_putmem_signal_nbi(dst + slot * B, src + slot * B, B, sig + slot, iter, NVSHMEM_SIGNAL_SET, peers[pi]);
        }
        return;
    }
    const size_t slot = static_cast<size_t>(me) * M + m;
    const int pe = peers[pi];
    if (mode == 0) {
        nvshmem_putmem_signal_nbi(dst + slot * B, src + slot * B, B, sig + slot, iter, NVSHMEM_SIGNAL_SET, pe);
    } else if (mode == 1) {
        nvshmem_putmem_nbi(dst + slot * B, src + slot * B, B, pe);
    } else {
        nvshmem_putmem_nbi(dst + slot * B, src + slot * B, B, pe);
        nvshmem_fence();
        nvshmemx_signal_op(sig + slot, iter, NVSHMEM_SIGNAL_SET, pe);
    }
}

int main(int argc, char** argv) {
    nvshmem_init();
    const int me = nvshmem_my_pe(), npes = nvshmem_n_pes();
    const int lpe = nvshmem_team_my_pe(NVSHMEMX_TEAM_NODE), lsz = nvshmem_team_n_pes(NVSHMEMX_TEAM_NODE);
    CK(cudaSetDevice(lpe));
    // remote peers ordered with the same-local-rank "mirror" first on each other node; argv[2] = fanout F (0 = all)
    std::vector<int> hp;
    const int nodes = npes / lsz, myNode = me / lsz;
    for (int d = 1; d < nodes; ++d) hp.push_back(((myNode + d) % nodes) * lsz + lpe);
    for (int d = 1; d < nodes; ++d)
        for (int l = 0; l < lsz; ++l) if (l != lpe) hp.push_back(((myNode + d) % nodes) * lsz + l);
    const int fan = argc > 2 ? atoi(argv[2]) : 0;
    if (fan > 0 && fan < static_cast<int>(hp.size())) hp.resize(fan);
    const int np = static_cast<int>(hp.size());
    int* dpeers; CK(cudaMalloc(&dpeers, np * sizeof(int)));
    CK(cudaMemcpy(dpeers, hp.data(), np * sizeof(int), cudaMemcpyHostToDevice));
    // total per-PE bytes: 16.8 MB (dispatch-like) or the 1 MB x 4 msgs per peer pattern at 2 nodes
    struct Cfg { int M; size_t B; const char* name; };
    const double totalPerPeer = (argc > 1 ? atof(argv[1]) : 4.0) * 1048576.0;
    std::vector<Cfg> cfgs;
    for (size_t B : {size_t(1) << 20, size_t(512) << 10, size_t(256) << 10, size_t(4) << 20}) {
        int M = static_cast<int>(totalPerPeer / static_cast<double>(B));
        if (M >= 1) cfgs.push_back({M, B, ""});
    }
    size_t maxBytes = 0;
    for (auto& c : cfgs) maxBytes = std::max(maxBytes, static_cast<size_t>(npes) * c.M * c.B);
    char* src = (char*)nvshmem_malloc(maxBytes);
    char* dst = (char*)nvshmem_malloc(maxBytes);
    size_t maxSig = 0;
    for (auto& c : cfgs) maxSig = std::max(maxSig, static_cast<size_t>(npes) * c.M);
    uint64_t* sig = (uint64_t*)nvshmem_calloc(maxSig, sizeof(uint64_t));
    CK(cudaMemset(src, 1, maxBytes));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    if (!me) printf("npes=%d np_remote=%d per_peer_total=%.1f MB\n", npes, np, totalPerPeer / 1048576.0);
    const char* mn[] = {"put_signal_nbi", "put_nbi_nosig", "put_fence_signal", "put_signal_1thr"};
    for (auto& c : cfgs) {
        for (int mode = 0; mode < 4; ++mode) {
            const int iters = 30, warm = 5;
            float tot = 0;
            for (int it = 0; it < iters; ++it) {
                CK(cudaMemset(sig, 0, maxSig * sizeof(uint64_t)));
                nvshmemx_barrier_all_on_stream(st);
                CK(cudaEventRecord(a, st));
                send_kernel<<<np * c.M, 32, 0, st>>>(src, dst, sig, dpeers, np, c.M, c.B, me, mode, it + 1);
                nvshmemx_quiet_on_stream(st);
                nvshmemx_barrier_all_on_stream(st);
                CK(cudaEventRecord(b, st));
                CK(cudaStreamSynchronize(st));
                float ms; CK(cudaEventElapsedTime(&ms, a, b));
                if (it >= warm) tot += ms;
            }
            const double ms = tot / (iters - warm);
            const double bytes = static_cast<double>(np) * c.M * c.B;
            printf("PE%d M=%d B=%zu mode=%s ms=%.4f egress_GBps=%.2f\n", me, c.M, c.B, mn[mode], ms, bytes / (ms * 1e-3) / 1e9);
        }
    }
    nvshmem_finalize();
    return 0;
}
