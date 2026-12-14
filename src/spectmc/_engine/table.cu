// ---------------------------------------------------------------------------------------------------------------
// Tabulated camera response of the Monte Carlo; table.py is the description. This file is compiled AFTER mc.cu,
// in one translation unit (the two sources concatenated), so it uses mc.cu's Params, random numbers, camera()
// and score().
//
// One table per energy window: T[phi][theta][E][bx][by] = the probability that a photon of energy E reaching the
// collimator at polar angle theta and lattice azimuth phi is detected in the window with its event centroid in
// offset bin (bx, by). Offsets are measured from where the photon's straight line crosses the reference plane (the
// middle of the crystal), in a frame whose x axis is the photon's azimuth, on asinh-spaced bins.
// ---------------------------------------------------------------------------------------------------------------

// TABLE-RUNTIME-BEGIN (reading the table and scoring from it: left out of the table cache key)
struct TabParams {
    const float* tab[MAX_WIN];  // per window [n_ph][n_th][n_e][nb * nb]: probability per incident photon
    const float* row[MAX_WIN];  // per window [n_ph][n_th][n_e][nb]: the table summed over by
    const float* tot;           // [n_ph][n_th][n_e][n_win]: the table summed over the offsets (window sensitivity)
    const float* e;             // [n_e] keV, ascending: energy nodes
    const float* th;            // [n_th] degrees: centres of the polar-angle cells
    const float* ph;            // [n_ph] degrees: centres of the azimuth cells (lattice frame, within 0..30)
    int n_e, n_th, n_ph, nb;
    float s0, A;                // offset bins: bin = (asinh(s / s0) / A + 1) nb / 2 on each axis
    float zref;                 // cm from the collimator face to the reference plane
    float tan_cap;              // the origin's displacement is zref min(tan theta, tan_cap) along the azimuth
    float al;                   // rad: direction of the lattice's flat normal 0 in the detector frame
    float rr;                   // Russian roulette below this expected detected weight
    float w_dep;                // sampled scoring: a window's response heavier than this gets more positions
    int max_samples;            // ... at most this many
    int mode;                   // 0: sampled positions; 1: every offset bin of one node; 2: every bin, interpolated
    int pad;
};

extern "C" __global__ void k_tab_sizeof(int* out) { out[0] = (int)sizeof(TabParams); out[1] = (int)sizeof(Params); }

// The eight nodes around (E, theta, phi) and their multilinear weights; the azimuth folded into the lattice's
// 30 degrees (rotations by 60 degrees and mirrors: the response is the same, mirrored in y).
struct TabCell { int node[8]; float w[8]; bool mirror; };

__device__ __forceinline__ void tab_cell(const TabParams& Q, float E, float th_deg, float ph_lattice_deg, TabCell& K) {
    float f1 = ph_lattice_deg - 60.f * floorf(ph_lattice_deg / 60.f);  // [0, 60)
    K.mirror = f1 > 30.f;
    float fe, ft, fp;
    const int ie = arf_bracket(Q.e, Q.n_e, E, fe);
    const int it = arf_bracket(Q.th, Q.n_th, th_deg, ft);
    const int ip = arf_bracket(Q.ph, Q.n_ph, K.mirror ? 60.f - f1 : f1, fp);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int a = q >> 2, b = (q >> 1) & 1, d = q & 1;
        K.w[q] = (a ? fp : 1.f - fp) * (b ? ft : 1.f - ft) * (d ? fe : 1.f - fe);
        K.node[q] = ((ip + a) * Q.n_th + it + b) * Q.n_e + ie + d;  // never read where its weight is 0
    }
}

// Inside an offset bin. The kernel falls by a factor of several from one bin to the next on its wings (the bins
// widen outward), so a position spread evenly over its bin would put the wings in steps. Along each axis the density
// inside the bin is taken exponential in the bins' asinh coordinate, with the slope its two neighbours give.
#define TAB_KMAX 4.f
// The fall of log density from one bin to the next at bin i of an axis (0..n-1): half the log ratio of its neighbours
// (`stride` floats apart around `bin`, which holds p > 0), or the one-sided ratio where a neighbour is empty or missing.
__device__ __forceinline__ float tab_slope(const float* bin, int i, int n, int stride, float p) {
    const float lo = i > 0 ? __ldg(bin - stride) : 0.f, hi = i < n - 1 ? __ldg(bin + stride) : 0.f;
    float k;
    if (lo > 0.f && hi > 0.f) k = 0.5f * __logf(lo / hi);
    else if (lo > 0.f) k = __logf(lo / p);
    else if (hi > 0.f) k = __logf(p / hi);
    else return 0.f;
    return fminf(fmaxf(k, -TAB_KMAX), TAB_KMAX);
}
// A position in a bin (0..1 from its lower edge) for a density that changes by exp(-k) across it.
__device__ __forceinline__ float tab_place(Ctx& C, float k) {
    const float u = uni(C.r);
    if (fabsf(k) < 1e-3f) return u;
    return -__logf(1.f - u * (1.f - __expf(-k))) / k;
}

// One position of offset bin (ix, iy), put on the detector and scored with weight wd. `blk` = the offset bins of
// the node the bin was drawn from (the slopes inside the bin). Returns false when the position is outside the
// crystal (the photon is lost there, as the transported one is).
__device__ __forceinline__ bool tab_deposit(const Params& P, const TabParams& Q, Ctx& C, const float* blk, int wi,
                                            int ix, int iy, float wd, float x0, float y0, float cps, float sps,
                                            float sgn, int order) {
    const float inv = 2.f / (float)Q.nb;
    const float* bin = blk + ix * Q.nb + iy;
    const float p0 = __ldg(bin);
    float kx = 0.f, ky = 0.f;
    if (p0 > 0.f) { kx = tab_slope(bin, ix, Q.nb, Q.nb, p0); ky = tab_slope(bin, iy, Q.nb, 1, p0); }
    const float ax = ((float)ix + tab_place(C, kx)) * inv - 1.f;
    const float ay = ((float)iy + tab_place(C, ky)) * inv - 1.f;
    const float sx = Q.s0 * sinhf(ax * Q.A), sy = sgn * Q.s0 * sinhf(ay * Q.A);
    const float xu = x0 + cps * sx - sps * sy, xv = y0 + sps * sx + cps * sy;
    if (P.op_on) {  // operator build: the emission node's response kernel, bins relative to its reference bin
        const int node = __ldg(P.op_node + C.bpv);
        if (node >= 0) {
            const int oj = (int)floorf(xu / P.pix + 0.5f * P.nbr), ok = (int)floorf(xv / P.pix + 0.5f * P.nbz);
            const int* rf = P.op_ref + ((size_t)C.v * P.op_nn + node) * 2;
            const int dr = oj - __ldg(rf), dz = ok - __ldg(rf + 1);
            const int m = max(dr >= 0 ? dr : -dr - 1, dz >= 0 ? dz : -dz - 1);
            int l = 0;
            while (l < 5 && m >= (8 << l)) ++l;
            if (l < 5)
                atomicAdd(P.op_K + ((((size_t)C.v * P.op_nn + node) * P.n_win + wi) * 2 + (order > 0 ? 1 : 0))
                          * (size_t)1280 + l * 256 + ((dr >> l) + 8) * 16 + ((dz >> l) + 8), wd);
        }
    }
    if (fabsf(xu) > P.half_u || fabsf(xv) > P.half_v) return false;
    const int jr = (int)floorf(xu / P.pix + 0.5f * P.nbr), kz = (int)floorf(xv / P.pix + 0.5f * P.nbz);
    if ((unsigned)jr < (unsigned)P.nbr && (unsigned)kz < (unsigned)P.nbz) {
        const size_t plane = (size_t)P.nbr * P.nbz;
        const size_t base = ((size_t)C.v * P.n_win + wi) * 2 * plane + (size_t)jr * P.nbz + kz;
        if (P.bp_on) {  // back projection: gather g of this window at this bin into the emission voxel
            const size_t gi = (((size_t)C.v * P.n_win + wi) * P.nbr + jr) * P.nbz + kz;
            for (int q = 0; q < P.bp_ng; ++q) {
                const float gv = __ldg(P.bp_g + (size_t)q * P.bp_gs + gi);
                if (gv != 0.f) atomicAdd(P.bp_img + (size_t)q * P.bp_stride + C.bpv, wd * gv);
            }
        } else {
            atomicAdd(P.img + base, wd);
            if (order > 0) atomicAdd(P.img + base + plane, wd);
        }
    }
    return true;
}

// First index k of a[0..n) (entries > 0 only) at which the running sum reaches r; the last positive entry if
// rounding leaves r above the sum; -1 if nothing is positive. v = that entry.
__device__ __forceinline__ int tab_pick(const float* a, int n, float r, float& v) {
    int last = -1;
    for (int k = 0; k < n; ++k) {
        const float x = a[k];  // a table row, or a local array
        if (!(x > 0.f)) continue;
        last = k; v = x;
        r -= x;
        if (r <= 0.f) break;
    }
    return last;
}

// The table camera for one photon at the collimator face (u, v), direction (du, dv, ct) in the camera frame.
__device__ void tab_camera(const Params& P, const TabParams& Q, Ctx& C, float u, float v, float du, float dv, float ct,
                           float E, float w, int order) {
    const float RAD = 57.29577951f;
    ct = fminf(ct, 1.f);
    const float stt = sqrtf(fmaxf(0.f, 1.f - ct * ct));
    float cps = 1.f, sps = 0.f;
    if (stt > 1e-7f) { cps = du / stt; sps = dv / stt; }
    TabCell K;
    tab_cell(Q, E, acosf(ct) * RAD, (atan2f(sps, cps) - Q.al) * RAD, K);
    // window sensitivities at (E, theta, phi): multilinear, deterministic
    float tot[MAX_WIN], all = 0.f;
    for (int wi = 0; wi < P.n_win; ++wi) tot[wi] = 0.f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        if (!(K.w[q] > 0.f)) continue;
        const float* t = Q.tot + (size_t)K.node[q] * P.n_win;
        for (int wi = 0; wi < P.n_win; ++wi) tot[wi] += K.w[q] * __ldg(t + wi);
    }
    for (int wi = 0; wi < P.n_win; ++wi) all += tot[wi];
    const float ex = w * all;
    if (!(ex > 0.f)) return;
    if (ex < Q.rr) {  // Russian roulette on the expected detected weight
        if (uni(C.r) * Q.rr >= ex) return;
        w *= Q.rr / ex;
    }
    // the kernel's origin: the straight line's crossing of the reference plane (its displacement capped: beyond
    // tan_cap the origin stays tan_cap away from the entry point, as at generation)
    const float tt = fminf(stt / fmaxf(ct, 1e-6f), Q.tan_cap);
    const float x0 = u + Q.zref * tt * cps, y0 = v + Q.zref * tt * sps;
    const float sgn = K.mirror ? -1.f : 1.f;
    const int nb = Q.nb, nb2 = nb * nb, oi = order < 25 ? order : 25;
    for (int wi = 0; wi < P.n_win; ++wi) {
        if (!(tot[wi] > 0.f)) continue;
        const float wk = w * tot[wi];
        float got = 0.f;  // of wk, what landed on the crystal
        float S[8];
#pragma unroll
        for (int q = 0; q < 8; ++q)
            S[q] = K.w[q] > 0.f ? K.w[q] * __ldg(Q.tot + (size_t)K.node[q] * P.n_win + wi) : 0.f;
        if (Q.mode == 2) {  // expected value: every offset bin of the interpolated kernel
            int heavy = 0;  // the slopes inside a bin: those of the node that counts most
#pragma unroll
            for (int q = 1; q < 8; ++q)
                if (S[q] > S[heavy]) heavy = q;
            const float* blk = Q.tab[wi] + (size_t)K.node[heavy] * nb2;
            for (int b = 0; b < nb2; ++b) {
                float p = 0.f;
#pragma unroll
                for (int q = 0; q < 8; ++q)
                    if (S[q] > 0.f) p += K.w[q] * __ldg(Q.tab[wi] + (size_t)K.node[q] * nb2 + b);
                if (!(p > 0.f)) continue;
                const int ix = b / nb;
                if (tab_deposit(P, Q, C, blk, wi, ix, b - ix * nb, w * p, x0, y0, cps, sps, sgn, order)) got += w * p;
            }
        } else {
            int n = 1;
            if (Q.mode == 0 && Q.w_dep > 0.f && wk > Q.w_dep) n = min((int)ceilf(wk / Q.w_dep), Q.max_samples);
            const float wd = wk / (float)n;
            for (int s = 0; s < n; ++s) {
                // a node, with probability its interpolation weight x its sensitivity (so the deposited total stays
                // the interpolated sensitivity: nothing of the node choice is in it)
                float Sq = 0.f;
                const int q = tab_pick(S, 8, uni(C.r) * tot[wi], Sq);
                if (q < 0) break;
                const size_t node = (size_t)K.node[q];
                if (Q.mode == 1) {  // every offset bin of that node
                    const float* tb = Q.tab[wi] + node * nb2;
                    const float sc = wk / (Sq / K.w[q]);
                    for (int b = 0; b < nb2; ++b) {
                        const float p = __ldg(tb + b);
                        if (!(p > 0.f)) continue;
                        const int ix = b / nb;
                        if (tab_deposit(P, Q, C, tb, wi, ix, b - ix * nb, sc * p, x0, y0, cps, sps, sgn, order))
                            got += sc * p;
                    }
                    break;
                }
                // one offset bin of that node: its row (bx) from the row sums, then the bin in the row
                float Rx = 0.f, pb = 0.f;
                const int ix = tab_pick(Q.row[wi] + node * nb, nb, uni(C.r) * (Sq / K.w[q]), Rx);
                if (ix < 0) break;
                const int iy = tab_pick(Q.tab[wi] + (node * nb + ix) * nb, nb, uni(C.r) * Rx, pb);
                if (iy < 0) break;
                if (tab_deposit(P, Q, C, Q.tab[wi] + node * nb2, wi, ix, iy, wd, x0, y0, cps, sps, sgn, order))
                    got += wd;
            }
        }
        if (got > 0.f) {
            float* st = C.sst + wi * N_STATS;
            atomicAdd(st + 0, got);
            atomicAdd(st + 1, got * got);  // per photon: its positions are one estimate of the window
            atomicAdd(st + 6 + oi, got);
        }
    }
}

// Wavefront 3 (table): every queued photon scored from the tables, no collimator or detector transport.
extern "C" __global__ void __launch_bounds__(128, 4) k_fd_table(const __grid_constant__ Params P,
                                                                const __grid_constant__ TabParams Q, u64 h0) {
    extern __shared__ float sst[];
    for (int i = threadIdx.x; i < P.n_win * N_STATS; i += blockDim.x) sst[i] = 0.f;
    __syncthreads();
    const u32 n_rec = min(*((volatile u32*)P.rec_ctr), P.rec_cap);
    const size_t cap = P.rec_cap;
    const float* F = P.rec_f;
    Ctx C;
    C.sst = sst;
    for (u32 r = blockIdx.x * blockDim.x + threadIdx.x; r < n_rec; r += gridDim.x * blockDim.x) {
        float w = F[7 * cap + r];
        if (!(w > 0.f)) continue;
        u32 meta = P.rec_u[cap + r];
        int order = (int)(meta >> 16);
        C.v = (int)(meta & 0xffffu);
        if (P.bp_on | P.op_on) C.bpv = P.bp_vox[P.rec_u[r]];  // back projection / kernel tally
        rng_init(C.r, h0 + P.rec_u[r], P.seed_lo, P.seed_hi, 0x80000000u | ((u32)order << 24) | P.stream_id);
        float x = F[r], y = F[cap + r], z = F[2 * cap + r], dx = F[3 * cap + r], dy = F[4 * cap + r];
        float dz = F[5 * cap + r], E = F[6 * cap + r];
        float sb = __ldg(P.views + 4 * C.v), cb = __ldg(P.views + 4 * C.v + 1), R = __ldg(P.views + 4 * C.v + 2);
        float tx = -cb, ty = sb;
        float ct = dx * sb + dy * cb, du = dx * tx + dy * ty, dv = dz;
        float D = (R - (x * sb + y * cb)) / ct;
        float u = (x + D * dx) * tx + (y + D * dy) * ty, v = z + D * dz;
        if (P.coll_finite && (fabsf(u) > P.half_u || fabsf(v) > P.half_v)) continue;  // the housing absorbs it
        tab_camera(P, Q, C, u, v, du, dv, ct, E, w, order);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < P.n_win * N_STATS; i += blockDim.x)
        if (sst[i] != 0.f) atomicAdd(P.stats + i, (double)sst[i]);
}

// Checks -------------------------------------------------------------------------------------------------------------
// Pencil beam at the camera: n photons of energy E at polar angle th and camera-frame azimuth ph (degrees) entering
// the face at (0, 0), through the transported camera (mode 0) or the table (mode 1); stats and view 0 of the image
// as in a run.
extern "C" __global__ void __launch_bounds__(128, 4) k_tab_pencil(const __grid_constant__ Params P,
                                                                  const __grid_constant__ TabParams Q, float E,
                                                                  float th, float ph, u64 n, int mode) {
    extern __shared__ float sst[];
    for (int i = threadIdx.x; i < P.n_win * N_STATS; i += blockDim.x) sst[i] = 0.f;
    __syncthreads();
    Ctx C;
    C.sst = sst;
    C.v = 0;
    float st, ct, sp, cp;
    __sincosf(th / 57.29577951f, &st, &ct);
    __sincosf(ph / 57.29577951f, &sp, &cp);
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        rng_init(C.r, i, P.seed_lo, P.seed_hi, 0x70000000u | P.stream_id);
        if (mode == 0) camera(P, C, 0.f, 0.f, st * cp, st * sp, ct, E, 1.f, 0);
        else tab_camera(P, Q, C, 0.f, 0.f, st * cp, st * sp, ct, E, 1.f, 0);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < P.n_win * N_STATS; i += blockDim.x)
        if (sst[i] != 0.f) atomicAdd(P.stats + i, (double)sst[i]);
}

// The interpolated window sensitivities at q[n][3] = (E keV, theta deg, azimuth deg in the camera frame):
// out[n][n_win]. What tab_camera deposits per unit weight before roulette and the crystal's edge.
extern "C" __global__ void k_tab_sens(const __grid_constant__ TabParams Q, const float* q, float* out, int n,
                                      int n_win) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    TabCell K;
    tab_cell(Q, q[3 * i], q[3 * i + 1], q[3 * i + 2] - Q.al * 57.29577951f, K);
    for (int wi = 0; wi < n_win; ++wi) {
        float s = 0.f;
        for (int k = 0; k < 8; ++k)
            if (K.w[k] > 0.f) s += K.w[k] * __ldg(Q.tot + (size_t)K.node[k] * n_win + wi);
        out[(size_t)i * n_win + wi] = s;
    }
}
// TABLE-RUNTIME-END

// Generation. Work item i0 + t: node (i0 + t) / n_per_node of `nodes` [n][4] = E (keV), cos(theta) at the cell's two
// edges, unused; the photon's polar angle is drawn inside the cell, uniform in cos(theta) (stratified over the
// node's photons), its azimuth is +u (the caller turns the lattice instead), and it enters the face where its straight
// line crosses the reference plane at (0, 0): mc.cu's score() (arf_gen = 1) then histograms the event's centroid
// offset from that point in every window, tally[node][window][bx * nb + by]. The camera is mc.cu's camera(): the
// one a run without tables transports every photon through.
extern "C" __global__ void __launch_bounds__(128, 4) k_tab_gen(const __grid_constant__ Params P, const float* nodes,
                                                               u32 n_per_node, u64 i0, u64 n, u64 h_base, float zref,
                                                               float tan_cap) {
    Ctx C;
    C.sst = nullptr;
    for (u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x; t < n; t += (u64)gridDim.x * blockDim.x) {
        const u64 i = i0 + t;
        const int node = (int)(i / n_per_node);
        const u32 j = (u32)(i - (u64)node * n_per_node);
        rng_init(C.r, h_base + i, P.seed_lo, P.seed_hi, 0xC0000000u | P.stream_id);
        C.v = node;
        const float E = nodes[4 * node], c0 = nodes[4 * node + 1], c1 = nodes[4 * node + 2];
        const float xi = ((float)j + uni(C.r)) / (float)n_per_node;
        const float ct = fminf(fmaxf(c0 + xi * (c1 - c0), 1e-4f), 1.f);
        const float st = sqrtf(fmaxf(0.f, 1.f - ct * ct));
        const float tt = fminf(st / ct, tan_cap);
        camera(P, C, -zref * tt, 0.f, st, 0.f, ct, E, 1.f, 0);
    }
}
