// GPU Monte Carlo SPECT projector: photon transport through a voxel patient and a gamma camera.
// One thread per photon history. Frames:
//   patient: cm, RAS axes (x right, y anterior, z superior) relative to the SPECT frame centre (axis of rotation);
//   view (PyTomography angle beta): detector normal n = (sin b, cos b, 0), bin axis t = (-cos b, sin b, 0), axial s = z;
//     collimator face at p.n = R; detector coordinates u = p.t (bins along r), v = p.s (bins along z);
//   camera: (u, v, depth) with depth 0 at the collimator face, L at its back; the cover / crystal / backscatter stack
//     behind it (depth measured from the collimator back face).
// Physics: photoelectric (K x-rays in collimator and crystal), Compton (Klein-Nishina x S(x)), Rayleigh ((1+cos^2) F^2),
// pair (two 511 keV photons). Electrons deposit locally.
// Variance reduction: forced detection at the emission point and at every collision in the patient (direction drawn
// from a mixture of a narrow cone and a linear-theta cone around the detector normal, weight p/q), ratio tracking
// for the transmission of the forced-detection photon, survival biasing (implicit capture) and Russian roulette for
// the patient photon, Woodcock (delta) tracking with a global majorant; in the collimator the uncollided transmission
// exp(-mu L_lead) is computed exactly from the hexagonal hole lattice (random lattice offset per photon) and the
// collided part is forced to collide in the lead (weight 1 - T), at every flight. Cover, crystal and backscatter
// compartment: analog transport, energy deposits summed per photon, energy-weighted centroid, Gaussian energy and
// intrinsic spatial blur.

typedef unsigned int u32;
typedef unsigned long long u64;

#define MAX_WIN 32
#define MAX_PM 8
#define N_STATS 32
#define TWO_PI 6.28318530718f
#define INV_4PI 0.0795774715459f
#define ME_KEV 510.99895f
#define HC_KEV_A 12.398419843f
#define T_X0 1e-3f
#define FWHM_TO_SIGMA 0.424660900144f
#define MAX_CELLS 256
#define S_MAX 100.0f

enum { CLS_GEOM = 0, CLS_PEN = 1, CLS_SCAT = 2, CLS_XRAY = 3 };
// K_SCATTER: a virtual photon from a scatter vertex whose type (Compton or coherent) is chosen by the differential
// cross-sections in its direction (fd_by_type): its weight carries both, so coherent never carries 1 / its share
enum { K_ISO = 0, K_COMPTON = 1, K_RAYLEIGH = 2, K_PAIR = 3, K_SCATTER = 4 };

struct Params {
    // tables
    const float* xs;         // [n_mat][4][n_e] cm2/g: photo, compton, coherent, pair
    const float* nc;         // [n_mat][n_e] Compton angular normalisation
    const float* nr;         // [n_mat][n_e] Rayleigh angular normalisation
    const float* sz;         // [n_mat][n_t] S/S(inf) on t = log(x + T_X0)
    const float* f2;         // [n_mat][n_t] F^2
    const float* ray_x2;     // [n_ray] x^2 grid
    const float* ray_cum;    // [n_mat][n_ray] cumulative F^2 dx^2
    const float* xray;       // [n_mat][3][8] k_edge, wz, jump, omega, p_ka, e_ka, e_kb, -
    const float* xray_rest;  // [n_mat]
    // phantom (RAS [nx][ny][nz] C order)
    const float* dens;
    const unsigned char* matid;
    const float* majorant;   // [n_e] cm^-1, max over [E_i, E_i+1]
    // source
    const int* src_idx;
    const double* src_cdf;
    const float* line_e;
    const float* line_cdf;
    // views [n_views][4]: sin b, cos b, R, unused
    const float* views;
    // outputs
    float* img;              // [n_views][n_win][2][nr][nzd] (total, scatter)
    float* spec;             // [n_rep][n_kind][n_ch]
    double* stats;           // [n_win][N_STATS]
    // scalars
    int n_e; float e_step; int n_t; float t0; float dt; int n_ray;
    int nx, ny, nz; float vx, vy, vz; float ox, oy, oz;
    int n_pm; int pm[MAX_PM];
    int n_src; int point_src; float psx, psy, psz;
    int n_lines; int n_views;
    int nbr, nbz; float pix;
    int coll_on; int coll_mat; float coll_rho; float hole_half; float pitch; float coll_L;
    float hex_c[3]; float hex_s[3]; float binv[4]; int random_shift; int coll_geom;
    float gap; int cov_mat; float cov_rho; float cov_t; int cry_mat; float cry_rho; float cry_t;
    int bks_mat; float bks_rho; float bks_t; float half_u, half_v;
    int xr_coll, xr_cov, xr_cry, xr_bks;
    int er_model; float er_a, er_b, er_c; float er_frac140; float intr140; int blur;
    int n_win; float win_lo[MAX_WIN]; float win_hi[MAX_WIN];
    int n_ch; float kev_per_ch; int n_rep; int n_kind;
    float cutoff; int max_order; float cutoff_det;
    float tmax; float cos_tn; float cos_tm; float a_n; float a_m; float rr_w; float b_phys;
    float split_w; int max_split;  // collimator splitting of heavy photons
    u32 seed_lo, seed_hi; u32 stream_id; int phantom_on;
    int exact_tr;  // 1: forced-detection transmission by an exact voxel walk, 0: ratio tracking
    int xray_split;  // collimator K x-rays: copies emitted toward the crystal (>= 1)
    int coll_analog;  // 1: analog collimator transport (reference for the forced-collision scheme)
    float emit_frac; float cos_emit;  // tracked photon: share and half-angle cosine of the cone toward the camera
    float hi_split_E; int hi_split_n;  // camera photons at or above hi_split_E keV: simulated as hi_split_n copies
    // forced-detection queue (wavefront pipeline): records SoA [8][cap] floats (x y z dx dy dz E w), [2][cap] u32
    // (history - h0, view | order << 16); counters: records, transmit work, camera work, overflow flag
    float* rec_f; u32* rec_u; u32* rec_ctr; u32 rec_cap; int rec_pad;
    int win_erf;  // 1: each deposit adds its expected share to every window (Gaussian blur through erf), 0: sampled
    int bry, brz;  // phantom stored in 4x4x4 bricks: bricks along y and z (dims padded to multiples of 4)
    int coll_finite;  // 1: the collimator covers the crystal area only; photons reaching the face outside it are lost
    const float* src_prob; const int* src_alias;  // voxel source: Walker alias table over src_idx (O(1) sampling)
    // Tabulated camera response (ARF, arf.py). Generation: arf_gen 1 = detector kernels (photons launched at the
    // collimator back face), 2 = collided-collimator kernels (launched at the face); score() adds every event to
    // arf_tally[node][channel][bin] over asinh bins of the centroid offset (bin = (asinh(s / s0) / A + 1) nb / 2 per
    // axis). Channels: the n_win windows (deposits with any other energy loss, with their window shares), then arf_nx
    // channels of a fixed energy loss arf_dx[k] (k = 0: full absorption; then the crystal's K x-ray escapes) whose window
    // shares the run computes at the photon's own energy (erf, exact in energy). Scoring: arf_on (k_fd_arf).
    float* arf_tally; int arf_gen; int arf_on; int arf_nb; float arf_s0; float arf_A;
    const float* arf_gnodes; int arf_gstride;  // generation: node energies (keV, every arf_gstride floats)
    int arf_nx; float arf_dx[4];
    int arf_spec_every;  // spectra in ARF mode: the full camera for 1 in arf_spec_every photons (weight x that)
    float arf_rr;  // Russian roulette below this expected detected weight (as rr_w in the camera)
    // uncollided transmission [ntU][npU][1 + nmu]: geometric fraction, <exp(-mu_k lead)>; theta nodes k d1 (k < ntU1),
    // then tUb + k d2; phi nodes k pUd (lattice frame, 0..30 deg); mu nodes exp(lmu0 + k dlmu)
    const float* arf_U; int arf_ntU1, arf_ntU; float arf_tUb, arf_tUd1, arf_tUd2; int arf_npU; float arf_pUd;
    int arf_nmu; float arf_lmu0, arf_dlmu;
    // detector: channel totals per photon at the back face [nE][ntD][nch] on (arf_E, theta k tDd); kernel shapes on
    // (arf_ES, same theta): per shape node an alias table over the bins (prob, alias) and per bin and channel the
    // fp16 ratio of the channel's shape to the sampled one, times a per-(node, channel) scale
    const float* arf_E; int arf_nE; int arf_ntD; float arf_tDd; const float* arf_Dt;
    const float* arf_ES; int arf_nES;
    const float* arf_Dp; const unsigned short* arf_Da; const unsigned short* arf_Dx; const float* arf_Ds;
    // collided (conditional on a collision): totals [nEC][ntC][npC][nch] on (arf_EC, arf_tC, phi k pCd); shapes on
    // (arf_ESC, arf_tSC, phi k pSCd)
    const float* arf_EC; int arf_nEC; const float* arf_tC; int arf_ntC; int arf_npC; float arf_pCd; const float* arf_Ct;
    const float* arf_ESC; int arf_nESC; const float* arf_tSC; int arf_ntSC; int arf_npSC; float arf_pSCd;
    const float* arf_Cp; const unsigned short* arf_Ca; const unsigned short* arf_Cx; const float* arf_Cs;
    const float* arf_pC;  // collided totals: phi nodes (deg, ascending, 0..30; dense where the response peaks)
    int fd_by_type;  // 1: a scatter vertex's virtual photon is K_SCATTER (type by the differential cross-sections)

    int pad0;
    int ais_on; float ais_a; float ais_al; int ais_ne; int ais_nt; int ais_np; float ais_dphi; int ais_pad;
    const float* ais_e; const float* ais_omc; const float* ais_tedge; const float* ais_prob;
    const int* ais_alias; const float* ais_q;
    int bp_on; int bp_nwin; float* bp_img; const float* bp_g; u32* bp_vox;
    int bp_ng; int bp_stride; int bp_gs; int op_on; int op_nn; int op_pad;
    float* op_K; const int* op_node; const int* op_ref;
    // energy resolution model 6: FWHM (keV) tabulated at 0, er_de, 2 er_de, ... keV (er_n values)
    const float* er_tab;
    // components (transported camera only; null = off): images [n_views][n_win][N_COMP][nr][nz], component =
    // patient part (0 unscattered, 1 scattered) x N_CAM + camera cell; spectra [n_rep][N_CAM][max_order + 1][n_ch],
    // by camera cell and by the number of scatters in the patient
    float* comp; float* spec_parts;
    // a phantom of shapes (null = the voxel grid): [n_shape][SH_F] floats (SH_* below), later shapes replace earlier
    // ones where they overlap; sh_cdf [n_shape]: the cumulative share of each shape in the source's emissions
    const float* shapes; const float* sh_cdf;
    int er_n; float er_de;
    int n_shape; float sh_lo[3]; float sh_hi[3];  // the shapes' bounding box, cm
};

// A shape: 0 type, 1-3 centre (cm), 4-6 half sizes (ellipsoid: semi-axes; box: half sides; cylinder: radius, radius,
// half length), 7 the cylinder's axis (0 x, 1 y, 2 z), 8 density (g/cm3), 9 its material's slot in pm. A point has no
// extent: it only emits.
enum { SH_ELLIPSOID = 0, SH_CYLINDER = 1, SH_BOX = 2, SH_POINT = 3, SH_F = 16, MAX_SHAPES = 32 };

// What happened to a detected photon in the camera, as two independent facts. In the collimator (CLS_*): through a
// hole without touching lead, through lead without interacting, scattered in the lead, or a lead K x-ray. Behind the
// crystal: whether any of its energy was deposited after a scatter there (backscatter). Camera cell = 2 x CLS + back.
enum { N_CAM = 8, N_COMP = 16 };

// ---------------------------------------------------------------------------------------------------------------
// Random numbers: Philox4x32-10, counter = (draw, stream, history), key = seed
// ---------------------------------------------------------------------------------------------------------------
struct Rng { uint4 ctr; uint2 key; uint4 buf; int n; };

__device__ __forceinline__ uint4 philox10(uint4 c, uint2 k) {
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        u32 hi0 = __umulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
        u32 hi1 = __umulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
        c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k.x += 0x9E3779B9u; k.y += 0xBB67AE85u;
    }
    return c;
}
__device__ __forceinline__ void rng_init(Rng& r, u64 h, u32 seed_lo, u32 seed_hi, u32 stream) {
    r.ctr = make_uint4(0u, stream, (u32)h, (u32)(h >> 32));
    r.key = make_uint2(seed_lo, seed_hi);
    r.n = 4;
}
__device__ __forceinline__ u32 rbits(Rng& r) {
    if (r.n == 4) { r.buf = philox10(r.ctr, r.key); r.ctr.x++; r.n = 0; }
    u32 v = (r.n == 0) ? r.buf.x : (r.n == 1) ? r.buf.y : (r.n == 2) ? r.buf.z : r.buf.w;
    r.n++;
    return v;
}
__device__ __forceinline__ float uni(Rng& r) {  // (0, 1)
    return ((float)(rbits(r) >> 8) + 0.5f) * (1.0f / 16777216.0f);
}
#ifndef SPECTMC_METAL  // the Metal backend (metal.py) has no double
__device__ __forceinline__ double uni_d(Rng& r) {  // [0, 1)
    u64 a = rbits(r) >> 5, b = rbits(r) >> 6;
    return (double)(a * 67108864ull + b) * (1.0 / 9007199254740992.0);
}
#endif
__device__ __forceinline__ float normal(Rng& r) {
    float u1 = uni(r), u2 = uni(r);
    return sqrtf(-2.f * __logf(u1)) * __cosf(TWO_PI * u2);
}
__device__ __forceinline__ float expdist(Rng& r) { return -__logf(uni(r)); }

// Warp-aggregated atomic increment: one atomicAdd per group of lanes that arrive together.
__device__ __forceinline__ u32 agg_inc(u32* ctr) {
    unsigned mask = __activemask();
    int lane = threadIdx.x & 31, leader = __ffs(mask) - 1;
    u32 base = 0;
    if (lane == leader) base = atomicAdd(ctr, (u32)__popc(mask));
    base = __shfl_sync(mask, base, leader);
    return base + (u32)__popc(mask & ((1u << lane) - 1u));
}

// ---------------------------------------------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void e_index(const Params& P, float E, int& i, float& f) {
    float x = fmaxf(E, 0.f) / P.e_step;
    i = (int)x;
    if (i > P.n_e - 2) { i = P.n_e - 2; f = 1.f; } else f = x - (float)i;
}
__device__ __forceinline__ float tab_e(const float* t, int i, float f) {
    float a = __ldg(t + i), b = __ldg(t + i + 1);
    return a + f * (b - a);
}
__device__ __forceinline__ void xs_all(const Params& P, int m, float E, float& ph, float& co, float& ra, float& pa) {
    int i; float f;
    e_index(P, E, i, f);
    const float* t = P.xs + (size_t)m * 4 * P.n_e;
    ph = tab_e(t, i, f);
    co = tab_e(t + P.n_e, i, f);
    ra = tab_e(t + 2 * P.n_e, i, f);
    pa = tab_e(t + 3 * P.n_e, i, f);
}
__device__ __forceinline__ float xs_tot(const Params& P, int m, float E) {
    float a, b, c, d;
    xs_all(P, m, E, a, b, c, d);
    return a + b + c + d;
}
__device__ __forceinline__ float tab_x(const Params& P, const float* t, float x) {
    float g = (__logf(x + T_X0) - P.t0) / P.dt;
    if (g <= 0.f) return __ldg(t);
    int i = (int)g;
    if (i >= P.n_t - 1) return __ldg(t + P.n_t - 1);
    float f = g - (float)i;
    float a = __ldg(t + i), b = __ldg(t + i + 1);
    return a + f * (b - a);
}
__device__ __forceinline__ float majorant(const Params& P, float E) {
    int i = (int)(fmaxf(E, 0.f) / P.e_step);
    if (i > P.n_e - 1) i = P.n_e - 1;
    return __ldg(P.majorant + i);
}

// ---------------------------------------------------------------------------------------------------------------
// Directions
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void iso_dir(Rng& r, float& dx, float& dy, float& dz) {
    float c = 2.f * uni(r) - 1.f, s = sqrtf(fmaxf(0.f, 1.f - c * c)), ph = TWO_PI * uni(r);
    float sp, cp;
    __sincosf(ph, &sp, &cp);
    dx = s * cp; dy = s * sp; dz = c;
}
__device__ __forceinline__ void rotate_dir(float& dx, float& dy, float& dz, float c, float phi) {
    float s = sqrtf(fmaxf(0.f, 1.f - c * c)), sp, cp;
    __sincosf(phi, &sp, &cp);
    if (fabsf(dz) > 0.99999f) {
        float sg = dz > 0.f ? 1.f : -1.f;
        dx = s * cp; dy = s * sp; dz = sg * c;
        return;
    }
    float r = sqrtf(1.f - dz * dz);
    float nx = dx * c + s * (dx * dz * cp - dy * sp) / r;
    float ny = dy * c + s * (dy * dz * cp + dx * sp) / r;
    float nz = dz * c - s * r * cp;
    float inv = rsqrtf(nx * nx + ny * ny + nz * nz);
    dx = nx * inv; dy = ny * inv; dz = nz * inv;
}

// ---------------------------------------------------------------------------------------------------------------
// Interaction sampling and angular pdfs
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float x_mom(float E, float mu) { return E / HC_KEV_A * sqrtf(fmaxf(0.5f * (1.f - mu), 0.f)); }

__device__ float compton_pdf(const Params& P, int m, float E, float mu) {
    float k = E / ME_KEV, r = 1.f / (1.f + k * (1.f - mu));
    float kn = 0.5f * r * r * (r + 1.f / r - (1.f - mu * mu));
    float s = tab_x(P, P.sz + (size_t)m * P.n_t, x_mom(E, mu));
    int i; float f;
    e_index(P, E, i, f);
    return kn * s / tab_e(P.nc + (size_t)m * P.n_e, i, f);
}
__device__ float rayleigh_pdf(const Params& P, int m, float E, float mu) {
    float g = tab_x(P, P.f2 + (size_t)m * P.n_t, x_mom(E, mu));
    int i; float f;
    e_index(P, E, i, f);
    return 0.5f * (1.f + mu * mu) * g / tab_e(P.nr + (size_t)m * P.n_e, i, f);
}
__device__ void sample_compton(const Params& P, Rng& r, int m, float E, float& Eo, float& mu) {
    float k = E / ME_KEV, e0 = 1.f / (1.f + 2.f * k), e0sq = e0 * e0;
    float a1 = -__logf(e0), a2 = 0.5f * (1.f - e0sq);
    const float* st = P.sz + (size_t)m * P.n_t;
    for (int it = 0; it < 4096; ++it) {
        float eps, epssq;
        if (a1 > (a1 + a2) * uni(r)) { eps = __expf(-a1 * uni(r)); epssq = eps * eps; }
        else { epssq = e0sq + (1.f - e0sq) * uni(r); eps = sqrtf(epssq); }
        float t = (1.f - eps) / (k * eps), sint2 = t * (2.f - t);
        if (1.f - eps * sint2 / (1.f + epssq) < uni(r)) continue;
        float c = fminf(fmaxf(1.f - t, -1.f), 1.f);
        if (uni(r) > tab_x(P, st, x_mom(E, c))) continue;
        Eo = eps * E; mu = c;
        return;
    }
    Eo = E; mu = 1.f;
}
__device__ __forceinline__ int bsearch_f(const float* a, int n, float v) {  // largest i with a[i] <= v (0..n-2)
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (__ldg(a + mid) <= v) lo = mid; else hi = mid; }
    return lo;
}
__device__ float sample_rayleigh(const Params& P, Rng& r, int m, float E) {
    float ym = (E / HC_KEV_A) * (E / HC_KEV_A);
    const float* x2 = P.ray_x2;
    const float* cum = P.ray_cum + (size_t)m * P.n_ray;
    int i = bsearch_f(x2, P.n_ray, ym);
    float f = (ym - __ldg(x2 + i)) / fmaxf(__ldg(x2 + i + 1) - __ldg(x2 + i), 1e-30f);
    float amax = __ldg(cum + i) + fminf(fmaxf(f, 0.f), 1.f) * (__ldg(cum + i + 1) - __ldg(cum + i));
    for (int it = 0; it < 4096; ++it) {
        float target = uni(r) * amax;
        int j = bsearch_f(cum, P.n_ray, target);
        float c0 = __ldg(cum + j), c1 = __ldg(cum + j + 1);
        float g = (c1 > c0) ? (target - c0) / (c1 - c0) : 0.f;
        float y = __ldg(x2 + j) + g * (__ldg(x2 + j + 1) - __ldg(x2 + j));
        float c = fmaxf(1.f - 2.f * y / ym, -1.f);
        if (2.f * uni(r) <= 1.f + c * c) return c;
    }
    return 1.f;
}
// K x-ray after a photoabsorption at energy E in material m: its energy, or 0 (none).
__device__ float xray_energy(const Params& P, Rng& r, int m, float E) {
    const float* x = P.xray + (size_t)m * 24;
    float denom = __ldg(P.xray_rest + m);
    for (int k = 0; k < 3; ++k) {
        float wz = __ldg(x + 8 * k + 1);
        if (wz > 0.f) denom += wz * (E > __ldg(x + 8 * k) ? 1.f : 1.f / __ldg(x + 8 * k + 2));
    }
    if (!(denom > 0.f)) return 0.f;
    float u = uni(r);
    for (int k = 0; k < 3; ++k) {
        float wz = __ldg(x + 8 * k + 1);
        if (wz <= 0.f || E <= __ldg(x + 8 * k)) continue;
        float p = wz / denom * (1.f - 1.f / __ldg(x + 8 * k + 2)) * __ldg(x + 8 * k + 3);
        if (u < p) return (uni(r) < __ldg(x + 8 * k + 4)) ? __ldg(x + 8 * k + 5) : __ldg(x + 8 * k + 6);
        u -= p;
    }
    return 0.f;
}

// ---------------------------------------------------------------------------------------------------------------
// Detector: energy and position blur, scoring
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float fwhm_keV(const Params& P, float E) {
    switch (P.er_model) {
        case 1: return P.er_a + P.er_b * sqrtf(fmaxf(E + P.er_c, 0.f));
        case 2: return P.er_a + P.er_b * sqrtf(fmaxf(E + P.er_c * E * E, 0.f));
        case 3: return P.er_a + P.er_b * __expf(P.er_c * E);
        case 4: return P.er_a + P.er_b * E;
        case 5: return P.er_a + P.er_b * E + P.er_c * E * E;
        case 6: {
            const float x = fmaxf(E, 0.f) / P.er_de;
            const int i = min((int)x, P.er_n - 2);
            const float f = fminf(x - (float)i, 1.f);
            return __ldg(P.er_tab + i) + f * (__ldg(P.er_tab + i + 1) - __ldg(P.er_tab + i));
        }
        default: return P.er_frac140 * 140.f * sqrtf(fmaxf(E, 0.f) / 140.f);
    }
}

struct Ctx { Rng r; float* sst; int v; u32 bpv; };

// One detected event: deposited energy edep with energy-weighted centroid (cu, cv) / edep. Windows: with win_erf the
// expected share of the Gaussian energy blur in each window (no sampling noise), else one sampled blurred energy;
// the spectrum always uses the sampled energy. cls: the collimator's part (CLS_*); back: some of the energy was
// deposited after a scatter behind the crystal.
__device__ void score(const Params& P, Ctx& C, float edep, float cu, float cv, float w, int order, int cls,
                      int back) {
    const int cam = 2 * cls + (back ? 1 : 0);
    float xu = cu / edep, xv = cv / edep, Eb = edep, sig = 0.f;
    if (P.blur) {
        sig = fmaxf(fwhm_keV(P, edep), 0.f) * FWHM_TO_SIGMA;
        Eb += sig * normal(C.r);
        if (P.intr140 > 0.f) {
            float si = P.intr140 * sqrtf(140.f / edep) * FWHM_TO_SIGMA;
            xu += si * normal(C.r);
            xv += si * normal(C.r);
        }
    }
    int ch = (int)floorf(Eb / P.kev_per_ch);
    if (!P.arf_gen && ch >= 0 && ch < P.n_ch) {
        float* sp = P.spec + (size_t)(blockIdx.x % P.n_rep) * P.n_kind * P.n_ch;
        atomicAdd(sp + ch, w);
        atomicAdd(sp + (order > 0 ? 2 : 1) * P.n_ch + ch, w);
        if (order >= 1 && order <= P.max_order) atomicAdd(sp + (2 + order) * P.n_ch + ch, w);
        if (P.spec_parts) {
            const int o = order < P.max_order ? order : P.max_order;
            atomicAdd(P.spec_parts + (((size_t)(blockIdx.x % P.n_rep) * N_CAM + cam) * (P.max_order + 1) + o) * P.n_ch
                      + ch, w);
        }
    }
    if (P.arf_on) return;  // ARF mode runs the full camera for the spectra only
    int arf_b = 0;
    if (P.arf_gen) {  // offset from the launch point; collided kernels in the lattice frame
        float sx = xu, sy = xv;
        if (P.arf_gen == 2) { sx = P.hex_c[0] * xu + P.hex_s[0] * xv; sy = P.hex_c[0] * xv - P.hex_s[0] * xu; }
        int bx = (int)floorf((asinhf(sx / P.arf_s0) / P.arf_A + 1.f) * 0.5f * (float)P.arf_nb);
        int by = (int)floorf((asinhf(sy / P.arf_s0) / P.arf_A + 1.f) * 0.5f * (float)P.arf_nb);
        arf_b = min(max(bx, 0), P.arf_nb - 1) * P.arf_nb + min(max(by, 0), P.arf_nb - 1);
        float loss = __ldg(P.arf_gnodes + C.v * P.arf_gstride) - edep, tol = 2e-3f + 2e-5f * edep;
        for (int k = 0; k < P.arf_nx; ++k)
            if (fabsf(loss - P.arf_dx[k]) < tol) {
                atomicAdd(P.arf_tally + ((size_t)C.v * (P.n_win + P.arf_nx) + P.n_win + k) * P.arf_nb * P.arf_nb + arf_b, w);
                return;
            }
    }
    int jr = (int)floorf(xu / P.pix + 0.5f * P.nbr), kz = (int)floorf(xv / P.pix + 0.5f * P.nbz);
    bool in = (unsigned)jr < (unsigned)P.nbr && (unsigned)kz < (unsigned)P.nbz;
    int oi = order < 25 ? order : 25;
    const bool erf_mode = P.win_erf && sig > 0.f;
    const float kq = erf_mode ? 0.70710678f / sig : 0.f;
    for (int wi = 0; wi < P.n_win; ++wi) {
        const float lo = P.win_lo[wi], hi = P.win_hi[wi];
        float wf;
        if (erf_mode) {
            if (edep < lo - 6.f * sig || edep > hi + 6.f * sig) continue;
            float f = 0.5f * (erff((hi - edep) * kq) - erff((lo - edep) * kq));
            if (!(f > 1e-7f)) continue;
            wf = w * f;
        } else {
            if (Eb < lo || Eb >= hi) continue;
            wf = w;
        }
        if (P.arf_gen) {
            atomicAdd(P.arf_tally + ((size_t)C.v * (P.n_win + P.arf_nx) + wi) * P.arf_nb * P.arf_nb + arf_b, wf);
            continue;
        }
        float* st = C.sst + wi * N_STATS;
        atomicAdd(st + 0, wf);
        atomicAdd(st + 1, wf * wf);
        atomicAdd(st + 2 + cls, wf);
        atomicAdd(st + 6 + oi, wf);
        if (in) {
            size_t plane = (size_t)P.nbr * P.nbz;
            size_t base = ((size_t)C.v * P.n_win + wi) * 2 * plane + (size_t)jr * P.nbz + kz;
            atomicAdd(P.img + base, wf);
            if (order > 0) atomicAdd(P.img + base + plane, wf);
            if (P.comp)
                atomicAdd(P.comp + (((size_t)C.v * P.n_win + wi) * N_COMP + (order > 0 ? N_CAM : 0) + cam) * plane
                          + (size_t)jr * P.nbz + kz, wf);
        }
    }
}

struct Ph { float x, y, z, dx, dy, dz, E; };

// Cover / crystal / backscatter stack; (u0, v0) at the collimator back face, direction (du, dv, dn).
__device__ void detector(const Params& P, Ctx& C, float u0, float v0, float du, float dv, float dn, float E, float w,
                         int order, int cls) {
    if (!(w > 0.f) || dn <= 0.f) return;
    const float z0 = P.gap, z1 = z0 + P.cov_t, z2 = z1 + P.cry_t, z3 = z2 + P.bks_t;
    Ph st[4];
    int ns = 0;
    st[ns++] = Ph{u0, v0, 0.f, du, dv, dn, E};
    float edep = 0.f, cu = 0.f, cv = 0.f;
    bool behind = false;  // a photon of the event has interacted behind the crystal
    int back = 0;         // ... and energy was deposited in the crystal after that
    while (ns > 0) {
        Ph p = st[--ns];
        for (int it = 0; it < 96; ++it) {
            if (p.z < 0.f || p.z >= z3) break;
            if (fabsf(p.x) > P.half_u || fabsf(p.y) > P.half_v) break;
            int layer, mat = 0, xr = 0;
            float zlo, zhi, rho = 0.f;
            if (p.z < z0) { layer = 0; zlo = 0.f; zhi = z0; }
            else if (p.z < z1) { layer = 1; zlo = z0; zhi = z1; mat = P.cov_mat; rho = P.cov_rho; xr = P.xr_cov; }
            else if (p.z < z2) { layer = 2; zlo = z1; zhi = z2; mat = P.cry_mat; rho = P.cry_rho; xr = P.xr_cry; }
            else { layer = 3; zlo = z2; zhi = z3; mat = P.bks_mat; rho = P.bks_rho; xr = P.xr_bks; }
            float db = (p.dz > 1e-7f) ? (zhi - p.z) / p.dz : (p.dz < -1e-7f ? (zlo - p.z) / p.dz : 1e30f);
            float ph = 0.f, co = 0.f, ra = 0.f, pa = 0.f, tot = 0.f, s = 1e30f;
            if (layer > 0 && rho > 0.f) {
                xs_all(P, mat, p.E, ph, co, ra, pa);
                tot = ph + co + ra + pa;
                s = expdist(C.r) / (rho * tot);
            }
            if (s >= db) {
                float sb = db + 1e-5f;
                p.x += sb * p.dx; p.y += sb * p.dy; p.z += sb * p.dz;
                continue;
            }
            p.x += s * p.dx; p.y += s * p.dy; p.z += s * p.dz;
            if (fabsf(p.x) > P.half_u || fabsf(p.y) > P.half_v) break;
            bool cry = (layer == 2);
            if (layer == 3) behind = true;
            float q = uni(C.r) * tot;
            if (q < ph) {
                float ex = xr ? xray_energy(P, C.r, mat, p.E) : 0.f;
                if (cry) { back |= (int)behind; float d = p.E - ex; edep += d; cu += d * p.x; cv += d * p.y; }
                if (ex <= 0.f) break;
                p.E = ex;
                iso_dir(C.r, p.dx, p.dy, p.dz);
            } else if (q < ph + co) {
                float E2, mu;
                sample_compton(P, C.r, mat, p.E, E2, mu);
                if (cry) { back |= (int)behind; float d = p.E - E2; edep += d; cu += d * p.x; cv += d * p.y; }
                p.E = E2;
                rotate_dir(p.dx, p.dy, p.dz, mu, TWO_PI * uni(C.r));
            } else if (q < ph + co + ra) {
                float mu = sample_rayleigh(P, C.r, mat, p.E);
                rotate_dir(p.dx, p.dy, p.dz, mu, TWO_PI * uni(C.r));
            } else {
                if (cry) { back |= (int)behind; float d = p.E - 2.f * ME_KEV; edep += d; cu += d * p.x; cv += d * p.y; }
                p.E = ME_KEV;
                iso_dir(C.r, p.dx, p.dy, p.dz);
                if (ns < 4) st[ns++] = Ph{p.x, p.y, p.z, -p.dx, -p.dy, -p.dz, ME_KEV};
            }
            if (p.E < 2.f) {
                if (cry) { back |= (int)behind; edep += p.E; cu += p.E * p.x; cv += p.E * p.y; }
                break;
            }
        }
    }
    if (edep > 0.f) score(P, C, edep, cu, cv, w, order, cls, back);
}

// ---------------------------------------------------------------------------------------------------------------
// Collimator: hexagonal hole lattice (flat-to-flat 2 hole_half, pitch = hole + septum), flat normals hex_c/hex_s
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void nearest_centre(const Params& P, float x, float y, float& cx, float& cy) {
    float a = P.binv[0] * x + P.binv[1] * y, b = P.binv[2] * x + P.binv[3] * y;
    float i0 = rintf(a), j0 = rintf(b);
    float a1x = P.pitch * P.hex_c[0], a1y = P.pitch * P.hex_s[0];
    float a2x = P.pitch * P.hex_c[1], a2y = P.pitch * P.hex_s[1];
    const float di[7] = {0.f, 1.f, -1.f, 0.f, 0.f, 1.f, -1.f};
    const float dj[7] = {0.f, 0.f, 0.f, 1.f, -1.f, -1.f, 1.f};
    float best = 1e30f;
    for (int k = 0; k < 7; ++k) {
        float ii = i0 + di[k], jj = j0 + dj[k];
        float qx = ii * a1x + jj * a2x, qy = ii * a1y + jj * a2y;
        float d = (x - qx) * (x - qx) + (y - qy) * (y - qy);
        if (d < best) { best = d; cx = qx; cy = qy; }
    }
}

// Lead path length along x(s) = x0 + s g, s in [0, s1] (target < 0), or the s where the lead length reaches target.
// Without a target the march stops once the lead length exceeds lead_max (transmission negligible beyond it).
__device__ float hex_march(const Params& P, float x0, float y0, float gx, float gy, float s1, float target,
                           float* s_hit, float lead_max = 1e30f) {
    const float hp = 0.5f * P.pitch, hd = P.hole_half, EPS = 1e-9f;
    float cx, cy;
    nearest_centre(P, x0 + 1e-6f * gx, y0 + 1e-6f * gy, cx, cy);
    // the direction is fixed for the whole march: rates along the three flat normals and their reciprocals once
    float rate[3], inv[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        rate[k] = gx * P.hex_c[k] + gy * P.hex_s[k];
        inv[k] = fabsf(rate[k]) > EPS ? 1.f / rate[k] : 0.f;
    }
    float s = 0.f, lead = 0.f;
    for (int it = 0; it < MAX_CELLS; ++it) {
        float px = x0 + s * gx - cx, py = y0 + s * gy - cy;
        float sex = 1e30f, nxs = 0.f, nys = 0.f;
        float lo = s, hi = 1e30f;
        bool empty = false;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            float c = P.hex_c[k], sn = P.hex_s[k];
            float proj = px * c + py * sn;
            if (rate[k] > EPS) {
                float t = (hp - proj) * inv[k];
                if (t < sex) { sex = t; nxs = c; nys = sn; }
            } else if (rate[k] < -EPS) {
                float t = (-hp - proj) * inv[k];
                if (t < sex) { sex = t; nxs = -c; nys = -sn; }
            }
            // hole slab |proj(s')| <= hd, proj(s') = proj + (s' - s) rate
            if (fabsf(rate[k]) <= EPS) {
                if (fabsf(proj) > hd) empty = true;
            } else {
                float ta = s + (-hd - proj) * inv[k], tb = s + (hd - proj) * inv[k];
                lo = fmaxf(lo, fminf(ta, tb));
                hi = fminf(hi, fmaxf(ta, tb));
            }
        }
        sex = fmaxf(sex, 0.f);
        float send = fminf(s + sex, s1);
        hi = fminf(hi, send);
        float chord = (!empty && hi > lo) ? hi - lo : 0.f;
        if (target >= 0.f) {
            if (chord > 0.f) {
                float l1 = fmaxf(lo - s, 0.f);
                if (lead + l1 >= target) { *s_hit = s + (target - lead); return target; }
                lead += l1;
                float l2 = fmaxf(send - hi, 0.f);
                if (lead + l2 >= target) { *s_hit = hi + (target - lead); return target; }
                lead += l2;
            } else {
                if (lead + (send - s) >= target) { *s_hit = s + (target - lead); return target; }
                lead += send - s;
            }
        } else {
            lead += (send - s) - chord;
            if (lead > lead_max) return lead;
        }
        if (s + sex >= s1) {
            if (target >= 0.f) *s_hit = s1;
            return lead;
        }
        s += sex;
        cx += 2.f * hp * nxs;
        cy += 2.f * hp * nys;
    }
    // more cells than MAX_CELLS: the rest of the path counts as lead
    if (target >= 0.f) {
        float rem = target - lead;
        *s_hit = fminf(s + rem, s1);
        return target;
    }
    return lead + (s1 - s);
}

__device__ __forceinline__ bool roulette(Ctx& C, float& w, float thr) {
    if (w >= thr) return true;
    if (w <= 0.f) return false;
    if (uni(C.r) * thr < w) { w = thr; return true; }
    return false;
}

// Collided part of a flight through the collimator: forced collision on the current flight (lead path ``lead``,
// uncollided transmission T, mu = muP), interaction, then the next flights until the photon leaves, is absorbed or
// drops below the detection cut-off. Every flight scores its uncollided exit through the back face.
__device__ void collimator_chain(const Params& P, Ctx& C, float x, float y, float z, float dx, float dy, float dz,
                                 float E, float S, float lead, float T, float muP, float w, float ou, float ov,
                                 int order) {
    int cls = CLS_GEOM;
    for (int it = 0; it < 48; ++it) {
        // forced collision in the lead along this flight
        float ls = -__logf(1.f - uni(C.r) * (1.f - T)) / muP;
        if (!(ls < lead)) ls = lead * uni(C.r);
        float sh;
        hex_march(P, x, y, dx, dy, S, ls, &sh);
        x += sh * dx; y += sh * dy; z += sh * dz;
        float ph, co, ra, pa;
        xs_all(P, P.coll_mat, E, ph, co, ra, pa);
        float q = uni(C.r) * (ph + co + ra + pa);
        bool scored = false;  // the next flight's uncollided exit was already scored (x-ray copies)
        if (q < ph) {
            float ex = P.xr_coll ? xray_energy(P, C.r, P.coll_mat, E) : 0.f;
            if (ex <= 0.f || ex < P.cutoff_det) return;  // no x-ray, or one that cannot reach any window
            E = ex;
            cls = CLS_XRAY;
            // K x-ray splitting: xray_split copies drawn uniformly over the half space toward the crystal (x-rays
            // emitted toward the patient cannot reach it; weight 1/2 for the half space, 1/K per copy). Each copy's
            // uncollided exit is scored here; one copy, chosen at random, carries the collided part (unbiased).
            float mux = P.coll_rho * xs_tot(P, P.coll_mat, E);
            int K = P.xray_split > 1 ? P.xray_split : 1, keep = (int)(uni(C.r) * K);
            if (keep >= K) keep = K - 1;
            float kx = 0.f, ky = 0.f, kz = 1.f;
            for (int k = 0; k < K; ++k) {
                float cz = uni(C.r), sz = sqrtf(fmaxf(0.f, 1.f - cz * cz)), sp, cp;
                __sincosf(TWO_PI * uni(C.r), &sp, &cp);
                float ax = sz * cp, ay = sz * sp, az = cz;
                float Sk = fminf((P.coll_L - z) / fmaxf(az, 1e-7f), S_MAX);
                float Tk = __expf(-mux * hex_march(P, x, y, ax, ay, Sk, -1.f, nullptr, 30.f / mux));
                if (z + Sk * az >= P.coll_L - 1e-4f) {
                    float wk = w * 0.5f / K * Tk;
                    if (roulette(C, wk, P.rr_w))
                        detector(P, C, x + Sk * ax - ou, y + Sk * ay - ov, ax, ay, az, E, wk, order, CLS_XRAY);
                }
                if (k == keep) { kx = ax; ky = ay; kz = az; }
            }
            dx = kx; dy = ky; dz = kz;
            w *= 0.5f;
            scored = true;
        } else if (q < ph + co) {
            float E2, mu;
            sample_compton(P, C.r, P.coll_mat, E, E2, mu);
            E = E2;
            rotate_dir(dx, dy, dz, mu, TWO_PI * uni(C.r));
            if (cls < CLS_SCAT) cls = CLS_SCAT;
        } else if (q < ph + co + ra) {
            float mu = sample_rayleigh(P, C.r, P.coll_mat, E);
            rotate_dir(dx, dy, dz, mu, TWO_PI * uni(C.r));
            if (cls < CLS_SCAT) cls = CLS_SCAT;
        } else {
            E = ME_KEV;
            w *= 2.f;
            iso_dir(C.r, dx, dy, dz);
            if (cls < CLS_SCAT) cls = CLS_SCAT;
        }
        if (E < P.cutoff_det) return;
        if (dz > 1e-7f) S = (P.coll_L - z) / dz;
        else if (dz < -1e-7f) S = -z / dz;
        else S = S_MAX;
        S = fminf(fmaxf(S, 0.f), S_MAX);
        // next flight
        muP = P.coll_rho * xs_tot(P, P.coll_mat, E);
        lead = hex_march(P, x, y, dx, dy, S, -1.f, nullptr, 30.f / muP);
        T = __expf(-muP * lead);
        if (!scored && dz > 1e-7f && (z + S * dz) >= P.coll_L - 1e-4f) {
            float wt = w * T;
            if (roulette(C, wt, P.rr_w))
                detector(P, C, x + S * dx - ou, y + S * dy - ov, dx, dy, dz, E, wt, order, cls);
        }
        w *= (1.f - T);
        if (!roulette(C, w, P.rr_w)) return;
    }
}

// Analog collimator transport (validation reference, Settings.collimator_analog): free paths in the lead sampled
// from exp(-mu s), analog interactions, K x-rays isotropic, no splitting; scored only when the photon leaves the back
// face. Same expectation as the forced-collision scheme below, much noisier.
__device__ void camera_analog(const Params& P, Ctx& C, float x, float y, float dx, float dy, float dz, float E,
                              float w, float ou, float ov, int order) {
    float z = 0.f;
    int cls = CLS_GEOM;
    bool lead_seen = false;
    for (int it = 0; it < 96; ++it) {
        float S;
        if (dz > 1e-7f) S = (P.coll_L - z) / dz;
        else if (dz < -1e-7f) S = -z / dz;
        else S = S_MAX;
        S = fminf(fmaxf(S, 0.f), S_MAX);
        float muP = P.coll_rho * xs_tot(P, P.coll_mat, E);
        float lead = hex_march(P, x, y, dx, dy, S, -1.f, nullptr, 30.f / muP);
        float ls = expdist(C.r) / muP;
        if (ls >= lead) {  // leaves the lead region of this flight uncollided
            if (dz > 1e-7f && (z + S * dz) >= P.coll_L - 1e-4f) {
                int c = (cls == CLS_GEOM && (lead_seen || lead > 1e-6f)) ? CLS_PEN : cls;
                detector(P, C, x + S * dx - ou, y + S * dy - ov, dx, dy, dz, E, w, order, c);
            }
            return;
        }
        lead_seen = true;
        float sh;
        hex_march(P, x, y, dx, dy, S, ls, &sh);
        x += sh * dx; y += sh * dy; z += sh * dz;
        float ph, co, ra, pa;
        xs_all(P, P.coll_mat, E, ph, co, ra, pa);
        float q = uni(C.r) * (ph + co + ra + pa);
        if (q < ph) {
            float ex = P.xr_coll ? xray_energy(P, C.r, P.coll_mat, E) : 0.f;
            if (ex <= 0.f || ex < P.cutoff_det) return;  // no x-ray, or one that cannot reach any window
            E = ex;
            cls = CLS_XRAY;
            iso_dir(C.r, dx, dy, dz);
        } else if (q < ph + co) {
            float E2, mu;
            sample_compton(P, C.r, P.coll_mat, E, E2, mu);
            E = E2;
            rotate_dir(dx, dy, dz, mu, TWO_PI * uni(C.r));
            if (cls < CLS_SCAT) cls = CLS_SCAT;
        } else if (q < ph + co + ra) {
            float mu = sample_rayleigh(P, C.r, P.coll_mat, E);
            rotate_dir(dx, dy, dz, mu, TWO_PI * uni(C.r));
            if (cls < CLS_SCAT) cls = CLS_SCAT;
        } else {
            E = ME_KEV;
            w *= 2.f;
            iso_dir(C.r, dx, dy, dz);
            if (cls < CLS_SCAT) cls = CLS_SCAT;
        }
        if (E < P.cutoff_det) return;
    }
}

// Photon at the collimator face (u, v) with direction (du, dv, dn), dn > 0. The first flight's uncollided part is
// scored; its collided part is split into n copies (weight / n each, n = ceil(weight / split_w) up to max_split) so
// that heavy photons (directions sampled far from the normal carry large forced-detection weights) do not make the
// collimator-scatter estimate heavy-tailed.
__device__ void camera(const Params& P, Ctx& C, float u, float v, float du, float dv, float dn, float E, float w,
                       int order) {
    if (P.coll_finite && (fabsf(u) > P.half_u || fabsf(v) > P.half_v)) return;  // the camera housing absorbs it
    if (!P.coll_on) {
        if (roulette(C, w, P.rr_w)) detector(P, C, u, v, du, dv, dn, E, w, order, CLS_GEOM);
        return;
    }
    float ou = 0.f, ov = 0.f;
    if (P.random_shift) {
        float r1 = uni(C.r), r2 = uni(C.r);
        ou = P.pitch * (r1 * P.hex_c[0] + r2 * P.hex_c[1]);
        ov = P.pitch * (r1 * P.hex_s[0] + r2 * P.hex_s[1]);
    }
    float x = u + ou, y = v + ov;
    if (P.coll_analog && !P.coll_geom) {
        camera_analog(P, C, x, y, du, dv, dn, E, w, ou, ov, order);
        return;
    }
    float S = fminf(P.coll_L / dn, S_MAX);
    if (P.coll_geom) {  // geometric collimator: any lead on the path absorbs
        float lead = hex_march(P, x, y, du, dv, S, -1.f, nullptr, 1e-5f);
        if (lead <= 1e-6f && roulette(C, w, P.rr_w))
            detector(P, C, u + S * du, v + S * dv, du, dv, dn, E, w, order, CLS_GEOM);
        return;
    }
    // beyond 30 mean free paths of lead the uncollided transmission is < 1e-13: the march stops there
    float muP = P.coll_rho * xs_tot(P, P.coll_mat, E);
    float lead = hex_march(P, x, y, du, dv, S, -1.f, nullptr, 30.f / muP);
    float T = __expf(-muP * lead);
    if (S * dn >= P.coll_L - 1e-4f) {
        float wt = w * T;
        if (roulette(C, wt, P.rr_w))
            detector(P, C, u + S * du, v + S * dv, du, dv, dn, E, wt, order, lead > 1e-6f ? CLS_PEN : CLS_GEOM);
    }
    float wc = w * (1.f - T);
    if (!roulette(C, wc, P.rr_w)) return;
    int n = 1;
    if (P.split_w > 0.f && wc > P.split_w) n = min((int)ceilf(wc / P.split_w), P.max_split);
    for (int k = 0; k < n; ++k)
        collimator_chain(P, C, x, y, 0.f, du, dv, dn, E, S, lead, T, muP, wc / n, ou, ov, order);
}

// ---------------------------------------------------------------------------------------------------------------
// Patient: Woodcock tracking, ratio-tracking transmission, forced detection
// ---------------------------------------------------------------------------------------------------------------
// Phantom arrays are stored in 4x4x4 bricks (256 bytes of density): successive voxels of a ray, whatever its
// direction, mostly share cache lines.
__device__ __forceinline__ int vidx(const Params& P, int i, int j, int k) {
    return (((i >> 2) * P.bry + (j >> 2)) * P.brz + (k >> 2)) * 64 + ((i & 3) << 4) + ((j & 3) << 2) + (k & 3);
}
__device__ __forceinline__ bool voxel(const Params& P, float x, float y, float z, int& idx) {
    int i = (int)floorf((x - P.ox) / P.vx), j = (int)floorf((y - P.oy) / P.vy), k = (int)floorf((z - P.oz) / P.vz);
    if ((unsigned)i >= (unsigned)P.nx || (unsigned)j >= (unsigned)P.ny || (unsigned)k >= (unsigned)P.nz) return false;
    idx = vidx(P, i, j, k);
    return true;
}
__device__ __forceinline__ void phantom_mu(const Params& P, float E, float* mum) {
    for (int k = 0; k < P.n_pm; ++k) mum[k] = xs_tot(P, P.pm[k], E);
}

// ---- a phantom of shapes ---------------------------------------------------------------------------------------
__device__ __forceinline__ bool sh_inside(const float* s, float x, float y, float z) {
    const int type = (int)__ldg(s);
    if (type == SH_POINT) return false;
    float px = x - __ldg(s + 1), py = y - __ldg(s + 2), pz = z - __ldg(s + 3);
    const float a = __ldg(s + 4), b = __ldg(s + 5), c = __ldg(s + 6);
    if (type == SH_ELLIPSOID) { px /= a; py /= b; pz /= c; return px * px + py * py + pz * pz <= 1.f; }
    if (type == SH_BOX) return fabsf(px) <= a && fabsf(py) <= b && fabsf(pz) <= c;
    const int ax = (int)__ldg(s + 7);
    const float pa = ax == 0 ? px : (ax == 1 ? py : pz);
    return fabsf(pa) <= c && px * px + py * py + pz * pz - pa * pa <= a * a;
}
// The shape a point is in: the last one that holds it (-1: none).
__device__ __forceinline__ int sh_top(const Params& P, float x, float y, float z) {
    for (int i = P.n_shape - 1; i >= 0; --i)
        if (sh_inside(P.shapes + (size_t)SH_F * i, x, y, z)) return i;
    return -1;
}
// Where the ray o + t d is inside a shape: [t0, t1] (false: nowhere). The shapes are convex.
__device__ bool sh_span(const float* s, float ox, float oy, float oz, float dx, float dy, float dz, float& t0,
                        float& t1) {
    const int type = (int)__ldg(s);
    if (type == SH_POINT) return false;
    ox -= __ldg(s + 1); oy -= __ldg(s + 2); oz -= __ldg(s + 3);
    const float a = __ldg(s + 4), b = __ldg(s + 5), c = __ldg(s + 6);
    if (type == SH_ELLIPSOID) {
        ox /= a; oy /= b; oz /= c; dx /= a; dy /= b; dz /= c;
        const float A = dx * dx + dy * dy + dz * dz, B = ox * dx + oy * dy + oz * dz, Cc = ox * ox + oy * oy + oz * oz - 1.f;
        const float disc = B * B - A * Cc;
        if (!(disc > 0.f) || A < 1e-20f) return false;
        const float q = sqrtf(disc);
        t0 = (-B - q) / A; t1 = (-B + q) / A;
        return true;
    }
    t0 = -1e30f; t1 = 1e30f;
    if (type == SH_BOX) {
        const float o[3] = {ox, oy, oz}, d[3] = {dx, dy, dz}, h[3] = {a, b, c};
        for (int k = 0; k < 3; ++k) {
            if (fabsf(d[k]) < 1e-12f) { if (fabsf(o[k]) > h[k]) return false; continue; }
            float ta = (-h[k] - o[k]) / d[k], tb = (h[k] - o[k]) / d[k];
            if (ta > tb) { float w = ta; ta = tb; tb = w; }
            t0 = fmaxf(t0, ta); t1 = fminf(t1, tb);
        }
        return t1 > t0;
    }
    const int ax = (int)__ldg(s + 7);
    const float oa = ax == 0 ? ox : (ax == 1 ? oy : oz), da = ax == 0 ? dx : (ax == 1 ? dy : dz);
    const float A = dx * dx + dy * dy + dz * dz - da * da, B = ox * dx + oy * dy + oz * dz - oa * da;
    const float Cc = ox * ox + oy * oy + oz * oz - oa * oa - a * a;
    if (A < 1e-12f) { if (Cc > 0.f) return false; }
    else {
        const float disc = B * B - A * Cc;
        if (!(disc > 0.f)) return false;
        const float q = sqrtf(disc);
        t0 = (-B - q) / A; t1 = (-B + q) / A;
    }
    if (fabsf(da) < 1e-12f) { if (fabsf(oa) > c) return false; }
    else {
        float ta = (-c - oa) / da, tb = (c - oa) / da;
        if (ta > tb) { float w = ta; ta = tb; tb = w; }
        t0 = fmaxf(t0, ta); t1 = fminf(t1, tb);
    }
    return t1 > t0;
}
// Exact transmission through the shapes from p along d over [0, smax]: the ray is cut where it enters and leaves
// each shape, and every piece has the attenuation of the shape it is in.
__device__ float transmission_shapes(const Params& P, float x, float y, float z, float dx, float dy, float dz, float E,
                                     float smax) {
    float mum[MAX_PM];
    phantom_mu(P, E, mum);
    float t[2 * MAX_SHAPES + 2];
    int n = 0;
    t[n++] = 0.f;
    for (int i = 0; i < P.n_shape; ++i) {
        float t0, t1;
        if (!sh_span(P.shapes + (size_t)SH_F * i, x, y, z, dx, dy, dz, t0, t1)) continue;
        if (t0 > 0.f && t0 < smax) t[n++] = t0;
        if (t1 > 0.f && t1 < smax) t[n++] = t1;
    }
    for (int i = 1; i < n; ++i) {  // insertion sort
        const float v = t[i];
        int j = i - 1;
        while (j >= 0 && t[j] > v) { t[j + 1] = t[j]; --j; }
        t[j + 1] = v;
    }
    t[n++] = smax;
    float tau = 0.f;
    for (int k = 0; k + 1 < n; ++k) {
        const float seg = t[k + 1] - t[k];
        if (!(seg > 0.f)) continue;
        const float tm = 0.5f * (t[k] + t[k + 1]);
        const int i = sh_top(P, x + tm * dx, y + tm * dy, z + tm * dz);
        if (i < 0) continue;
        const float* s = P.shapes + (size_t)SH_F * i;
        tau += __ldg(s + 8) * mum[(int)__ldg(s + 9)] * seg;
    }
    return __expf(-tau);
}

// Exact transmission exp(-sum mu_i l_i) from p along d over [0, smax]: 3D voxel walk (Amanatides & Woo 1987),
// from inside the grid (forced-detection vertices are inside it), stopping at the grid boundary.
__device__ float transmission_exact(const Params& P, float x, float y, float z, float dx, float dy, float dz, float E,
                                    float smax) {
    float mum[MAX_PM];
    phantom_mu(P, E, mum);
    float fx = (x - P.ox) / P.vx, fy = (y - P.oy) / P.vy, fz = (z - P.oz) / P.vz;
    int i = (int)floorf(fx), j = (int)floorf(fy), k = (int)floorf(fz);
    int si = dx > 0.f ? 1 : -1, sj = dy > 0.f ? 1 : -1, sk = dz > 0.f ? 1 : -1;
    float ax = fabsf(dx), ay = fabsf(dy), az = fabsf(dz);
    float tdx = ax > 1e-12f ? P.vx / ax : 1e30f, tdy = ay > 1e-12f ? P.vy / ay : 1e30f;
    float tdz = az > 1e-12f ? P.vz / az : 1e30f;
    float tmx = ax > 1e-12f ? ((si > 0 ? (float)(i + 1) - fx : fx - (float)i) * P.vx) / ax : 1e30f;
    float tmy = ay > 1e-12f ? ((sj > 0 ? (float)(j + 1) - fy : fy - (float)j) * P.vy) / ay : 1e30f;
    float tmz = az > 1e-12f ? ((sk > 0 ? (float)(k + 1) - fz : fz - (float)k) * P.vz) / az : 1e30f;
    float s = 0.f, tau = 0.f;
    for (int it = 0; it < 4 * (P.nx + P.ny + P.nz); ++it) {
        if ((unsigned)i >= (unsigned)P.nx || (unsigned)j >= (unsigned)P.ny || (unsigned)k >= (unsigned)P.nz) break;
        int idx = vidx(P, i, j, k);
        float sn = fminf(tmx, fminf(tmy, tmz));
        float se = fminf(sn, smax);
        tau += __ldg(P.dens + idx) * mum[__ldg(P.matid + idx)] * (se - s);
        if (sn >= smax) break;
        s = sn;
        if (tmx <= tmy && tmx <= tmz) { i += si; tmx += tdx; }
        else if (tmy <= tmz) { j += sj; tmy += tdy; }
        else { k += sk; tmz += tdz; }
    }
    return __expf(-tau);
}

// Transmission from p along d over [0, smax] (or to the grid boundary), by ratio tracking (or exactly).
__device__ float transmission(const Params& P, Ctx& C, float x, float y, float z, float dx, float dy, float dz, float E,
                              float smax) {
    if (!P.phantom_on) return 1.f;
    if (P.n_shape) return transmission_shapes(P, x, y, z, dx, dy, dz, E, smax);
    if (P.exact_tr) return transmission_exact(P, x, y, z, dx, dy, dz, E, smax);
    float mum[MAX_PM];
    phantom_mu(P, E, mum);
    float mx = majorant(P, E), T = 1.f, s = 0.f;
    for (int it = 0; it < 100000; ++it) {
        s += expdist(C.r) / mx;
        if (s >= smax) break;
        int idx;
        if (!voxel(P, x + s * dx, y + s * dy, z + s * dz, idx)) break;
        float mu = __ldg(P.dens + idx) * mum[__ldg(P.matid + idx)];
        T *= fmaxf(1.f - mu / mx, 0.f);
        if (T < 0.05f) {
            if (uni(C.r) < 0.25f) T *= 4.f;
            else return 0.f;
        }
    }
    return T;
}


// ---- forced-detection directions drawn from the camera table's integrated response -------------------------------
__device__ __forceinline__ int ais_enode(const Params& P, float E) {
    int lo = 0, hi = P.ais_ne - 1;
    if (E <= __ldg(P.ais_e)) return 0;
    if (E >= __ldg(P.ais_e + hi)) return hi;
    while (hi - lo > 1) { int m = (lo + hi) >> 1; if (__ldg(P.ais_e + m) <= E) lo = m; else hi = m; }
    return (E - __ldg(P.ais_e + lo) < __ldg(P.ais_e + hi) - E) ? lo : hi;
}
// q_ARF per steradian at a direction given in the view's camera frame (ct along the normal, du / dv across it)
__device__ __forceinline__ float ais_density(const Params& P, int e, float ct, float stt, float du, float dv) {
    const float th = atan2f(stt, ct) * 57.29577951f;
    if (!(th < __ldg(P.ais_tedge + P.ais_nt))) return 0.f;
    int lo = 0, hi = P.ais_nt;
    while (hi - lo > 1) { int m = (lo + hi) >> 1; if (__ldg(P.ais_tedge + m) <= th) lo = m; else hi = m; }
    float ph = (atan2f(dv, du) - P.ais_al) * 57.29577951f;
    float f1 = ph - 60.f * floorf(ph / 60.f);
    if (f1 > 30.f) f1 = 60.f - f1;
    const int ip = min(max((int)(f1 / P.ais_dphi), 0), P.ais_np - 1);
    return __ldg(P.ais_q + (size_t)e * P.ais_nt * P.ais_np + (size_t)lo * P.ais_np + ip);
}
__device__ __forceinline__ void ais_sample(const Params& P, Ctx& C, int e, float& ct, float& stt, float& du,
                                           float& dv) {
    const int nc = P.ais_nt * P.ais_np;
    const float u = uni(C.r) * (float)nc;
    const int i = min((int)u, nc - 1);
    const int c = (u - (float)i) < __ldg(P.ais_prob + (size_t)e * nc + i) ? i : __ldg(P.ais_alias + (size_t)e * nc + i);
    const int it = c / P.ais_np, ip = c - it * P.ais_np;
    const float a0 = __ldg(P.ais_omc + it), a1 = __ldg(P.ais_omc + it + 1);
    const float a = a0 + uni(C.r) * (a1 - a0);  // 1 - cos theta, uniform in solid angle inside the cell
    ct = 1.f - a;
    stt = sqrtf(fmaxf(0.f, a * (2.f - a)));
    const float pf = ((float)ip + uni(C.r)) * P.ais_dphi;
    const int k = min((int)(uni(C.r) * 12.f), 11);
    const float pl = 60.f * (float)(k >> 1) + ((k & 1) ? 60.f - pf : pf);
    float sp, cp;
    sincosf(pl / 57.29577951f + P.ais_al, &sp, &cp);
    du = stt * cp; dv = stt * sp;
}

// Forced detection from a vertex: kind K_ISO (emission), K_COMPTON / K_RAYLEIGH / K_PAIR (collision in material m,
// incoming direction din, weight w after survival biasing), or K_SCATTER (Compton or coherent, fc = the Compton share
// of their cross-section: the physical directions from that mixture, the type by the differential cross-sections in
// the chosen direction, weight w x their summed density / q).
__device__ bool fd_sample(const Params& P, Ctx& C, float x, float y, float z, float dix, float diy, float diz,
                          float E, float w, int kind, int m, float& dx, float& dy, float& dz, float& Ed, float& wd,
                          float fc = 1.f) {
    float sb = __ldg(P.views + 4 * C.v), cb = __ldg(P.views + 4 * C.v + 1), R = __ldg(P.views + 4 * C.v + 2);
    float tx = -cb, ty = sb;  // bin axis; normal (sb, cb, 0); axial (0, 0, 1)
    float pn = x * sb + y * cb;
    if (pn >= R) return false;
    // Direction (one-sample multiple importance sampling): with probability b_phys (scatter vertices only) from the
    // physical angular distribution around the incoming direction, else from the detector cones: a narrow and a
    // medium cone (uniform in solid angle) and a wide linear-theta cone around the normal. q = mixture pdf.
    int ais_e = -1;  // the direction sampler's energy node for this vertex and view
    if (P.ais_on) {
        float Eref = E;
        if (kind == K_COMPTON || kind == K_SCATTER) {
            const float mun = dix * sb + diy * cb;
            Eref = E / (1.f + E / ME_KEV * (1.f - mun));
        } else if (kind == K_PAIR) Eref = ME_KEV;
        ais_e = ais_enode(P, Eref);
    }
    const bool mix = (kind == K_SCATTER);
    bool phys = (kind == K_COMPTON || kind == K_RAYLEIGH || mix);
    float ct, stt, du, dv;
    if (phys && uni(C.r) < P.b_phys) {
        float mu, E2;
        int k2 = mix ? (uni(C.r) < fc ? K_COMPTON : K_RAYLEIGH) : kind;
        if (k2 == K_COMPTON) sample_compton(P, C.r, m, E, E2, mu);
        else mu = sample_rayleigh(P, C.r, m, E);
        dx = dix; dy = diy; dz = diz;
        rotate_dir(dx, dy, dz, mu, TWO_PI * uni(C.r));
        ct = dx * sb + dy * cb;
        if (ct <= __cosf(P.tmax)) return false;  // outside the cone the estimator covers
        du = dx * tx + dy * ty;
        dv = dz;
        stt = sqrtf(fmaxf(0.f, 1.f - ct * ct));
    } else {
        if (ais_e >= 0 && uni(C.r) < P.ais_a) {
            ais_sample(P, C, ais_e, ct, stt, du, dv);
        } else {
        float uc = uni(C.r);
        if (uc < P.a_n) ct = 1.f - uni(C.r) * (1.f - P.cos_tn);
        else if (uc < P.a_n + P.a_m) ct = 1.f - uni(C.r) * (1.f - P.cos_tm);
        else ct = __cosf(uni(C.r) * P.tmax);
        stt = sqrtf(fmaxf(0.f, 1.f - ct * ct));
        float sp, cp;
        __sincosf(TWO_PI * uni(C.r), &sp, &cp);
        du = stt * cp; dv = stt * sp;  // components along t and s
        }
        dx = du * tx + ct * sb; dy = du * ty + ct * cb; dz = dv;
    }
    float q = (1.f - P.a_n - P.a_m) / (TWO_PI * P.tmax * fmaxf(stt, 1e-7f));
    if (ct >= P.cos_tn) q += P.a_n / (TWO_PI * (1.f - P.cos_tn));
    if (ct >= P.cos_tm) q += P.a_m / (TWO_PI * (1.f - P.cos_tm));
    if (ais_e >= 0) q = (1.f - P.ais_a) * q + P.ais_a * ais_density(P, ais_e, ct, stt, du, dv);
    float pd, wm = 1.f;
    Ed = E;
    if (kind == K_ISO) pd = INV_4PI;
    else {
        float mu = dix * dx + diy * dy + diz * dz;
        if (mix) {
            const float pc = fc * compton_pdf(P, m, E, mu), pr = (1.f - fc) * rayleigh_pdf(P, m, E, mu);
            pd = pc + pr;
            if (uni(C.r) * pd < pc) Ed = E / (1.f + E / ME_KEV * (1.f - mu));  // Compton; else coherent (E kept)
        } else if (kind == K_COMPTON) {
            pd = compton_pdf(P, m, E, mu);
            Ed = E / (1.f + E / ME_KEV * (1.f - mu));
        } else if (kind == K_RAYLEIGH) pd = rayleigh_pdf(P, m, E, mu);
        else { pd = INV_4PI; Ed = ME_KEV; wm = 2.f; }
    }
    if (phys) q = (1.f - P.b_phys) * q + P.b_phys * pd;
    if (Ed < P.cutoff_det) return false;
    wd = w * wm * pd / q;
    return wd > 0.f;
}

// The detection photon (x, d, Ed, wd) of view C.v: collimator face hit point and camera, high-energy photons split.
__device__ void fd_camera(const Params& P, Ctx& C, float x, float y, float z, float dx, float dy, float dz, float Ed,
                          float wd, int order) {
    float sb = __ldg(P.views + 4 * C.v), cb = __ldg(P.views + 4 * C.v + 1), R = __ldg(P.views + 4 * C.v + 2);
    float tx = -cb, ty = sb;
    float ct = dx * sb + dy * cb, du = dx * tx + dy * ty, dv = dz;
    float D = (R - (x * sb + y * cb)) / ct;
    float hx = x + D * dx, hy = y + D * dy, hz = z + D * dz;
    int ns = (P.hi_split_n > 1 && Ed >= P.hi_split_E) ? P.hi_split_n : 1;
    float wn = wd / ns;
    for (int c = 0; c < ns; ++c) camera(P, C, hx * tx + hy * ty, hz, du, dv, ct, Ed, wn, order);
}

// Monolithic pipeline: transmission and camera right here.
__device__ void forced_detection(const Params& P, Ctx& C, float x, float y, float z, float dix, float diy, float diz,
                                 float E, float w, int order, int kind, int m, float fc = 1.f) {
    float dx, dy, dz, Ed, wd;
    if (!fd_sample(P, C, x, y, z, dix, diy, diz, E, w, kind, m, dx, dy, dz, Ed, wd, fc)) return;
    float sb = __ldg(P.views + 4 * C.v), cb = __ldg(P.views + 4 * C.v + 1), R = __ldg(P.views + 4 * C.v + 2);
    float D = (R - (x * sb + y * cb)) / (dx * sb + dy * cb);
    wd *= transmission(P, C, x, y, z, dx, dy, dz, Ed, D);
    if (!(wd > 0.f)) return;
    fd_camera(P, C, x, y, z, dx, dy, dz, Ed, wd, order);
}

// Wavefront pipeline: queue the detection photon (transmission and camera in their own kernels).
__device__ void fd_queue(const Params& P, Ctx& C, u32 hid, float x, float y, float z, float dix, float diy, float diz,
                         float E, float w, int order, int kind, int m, float fc = 1.f) {
    float dx, dy, dz, Ed, wd;
    if (!fd_sample(P, C, x, y, z, dix, diy, diz, E, w, kind, m, dx, dy, dz, Ed, wd, fc)) return;
    u32 r = agg_inc(P.rec_ctr);
    if (r >= P.rec_cap) { atomicOr(P.rec_ctr + 3, 1u); return; }
    const size_t cap = P.rec_cap;
    float* F = P.rec_f;
    F[r] = x; F[cap + r] = y; F[2 * cap + r] = z;
    F[3 * cap + r] = dx; F[4 * cap + r] = dy; F[5 * cap + r] = dz;
    F[6 * cap + r] = Ed; F[7 * cap + r] = wd;
    P.rec_u[r] = hid;
    P.rec_u[cap + r] = (u32)C.v | ((u32)order << 16);
}

// Woodcock step to the next real collision; false if the photon leaves the grid.
__device__ bool woodcock(const Params& P, Ctx& C, float& x, float& y, float& z, float dx, float dy, float dz, float E,
                         int& m) {
    float mum[MAX_PM];
    phantom_mu(P, E, mum);
    float mx = majorant(P, E);
    if (P.n_shape) {
        for (int it = 0; it < 100000; ++it) {
            float s = expdist(C.r) / mx;
            x += s * dx; y += s * dy; z += s * dz;
            if (x < P.sh_lo[0] || x > P.sh_hi[0] || y < P.sh_lo[1] || y > P.sh_hi[1] || z < P.sh_lo[2] || z > P.sh_hi[2])
                return false;
            const int i = sh_top(P, x, y, z);
            if (i < 0) continue;
            const float* sh = P.shapes + (size_t)SH_F * i;
            const int mm = (int)__ldg(sh + 9);
            if (uni(C.r) * mx < __ldg(sh + 8) * mum[mm]) { m = P.pm[mm]; return true; }
        }
        return false;
    }
    for (int it = 0; it < 100000; ++it) {
        float s = expdist(C.r) / mx;
        x += s * dx; y += s * dy; z += s * dz;
        int idx;
        if (!voxel(P, x, y, z, idx)) return false;
        int mm = __ldg(P.matid + idx);
        if (uni(C.r) * mx < __ldg(P.dens + idx) * mum[mm]) { m = P.pm[mm]; return true; }
    }
    return false;
}

// ---------------------------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------------------------
extern "C" __global__ void k_sizeof(int* out) { out[0] = (int)sizeof(Params); }

// One photon history: emission, forced detection at the emission point and at every collision (Q: queued for the
// wavefront kernels, else transmission and camera here), Woodcock tracking of the patient photon.
template <bool Q>
__device__ __forceinline__ void history(const Params& P, Ctx& C, u64 h, u64 h0) {
    {
        rng_init(C.r, h, P.seed_lo, P.seed_hi, P.stream_id);
        C.v = (int)(h % (u64)P.n_views);
        float x, y, z;
        if (P.point_src) { x = P.psx; y = P.psy; z = P.psz; }
        else if (P.n_shape) {
            // a shape by its share of the emissions, a point uniform in it, kept if no later shape holds the point
            x = y = z = 0.f;
            for (int tries = 0; tries < 4096; ++tries) {
                const float u = uni(C.r);
                int i = 0;
                while (i < P.n_shape - 1 && __ldg(P.sh_cdf + i) <= u) ++i;
                const float* s = P.shapes + (size_t)SH_F * i;
                const int type = (int)__ldg(s);
                const float a = __ldg(s + 4), b = __ldg(s + 5), c = __ldg(s + 6);
                float px, py, pz;
                if (type == SH_POINT) { px = py = pz = 0.f; }
                else if (type == SH_ELLIPSOID) {
                    iso_dir(C.r, px, py, pz);
                    const float r = cbrtf(uni(C.r));
                    px *= r * a; py *= r * b; pz *= r * c;
                } else if (type == SH_BOX) {
                    px = (2.f * uni(C.r) - 1.f) * a; py = (2.f * uni(C.r) - 1.f) * b; pz = (2.f * uni(C.r) - 1.f) * c;
                } else {
                    const float r = a * sqrtf(uni(C.r)), h = (2.f * uni(C.r) - 1.f) * c;
                    float sp, cp;
                    __sincosf(TWO_PI * uni(C.r), &sp, &cp);
                    const int ax = (int)__ldg(s + 7);
                    if (ax == 0) { px = h; py = r * cp; pz = r * sp; }
                    else if (ax == 1) { px = r * sp; py = h; pz = r * cp; }
                    else { px = r * cp; py = r * sp; pz = h; }
                }
                x = __ldg(s + 1) + px; y = __ldg(s + 2) + py; z = __ldg(s + 3) + pz;
                if (type == SH_POINT || sh_top(P, x, y, z) == i) break;
            }
        } else {
            // alias method: an unbiased index from 32 random bits, then the table's own coin
            u32 a = __umulhi(rbits(C.r), (u32)P.n_src);
            if (uni(C.r) >= __ldg(P.src_prob + a)) a = (u32)__ldg(P.src_alias + a);
            int idx = __ldg(P.src_idx + a);
            if (P.bp_on | P.op_on) P.bp_vox[h - h0] = (u32)idx;  // the history's emission voxel
            int k = idx % P.nz, j = (idx / P.nz) % P.ny, i = idx / (P.nz * P.ny);
            x = P.ox + ((float)i + uni(C.r)) * P.vx;
            y = P.oy + ((float)j + uni(C.r)) * P.vy;
            z = P.oz + ((float)k + uni(C.r)) * P.vz;
        }
        float E;
        {
            float u = uni(C.r);
            int lo = 0, hi = P.n_lines - 1;
            while (lo < hi) { int mid = (lo + hi) >> 1; if (__ldg(P.line_cdf + mid) <= u) lo = mid + 1; else hi = mid; }
            E = __ldg(P.line_e + lo);
        }
        if (Q) fd_queue(P, C, (u32)(h - h0), x, y, z, 0.f, 0.f, 0.f, E, 1.f, 0, K_ISO, 0);
        else forced_detection(P, C, x, y, z, 0.f, 0.f, 0.f, E, 1.f, 0, K_ISO, 0);
        if (!P.phantom_on || P.max_order <= 0) return;
        // The tracked (scattering) photon's direction: with probability emit_frac uniform in a cone around the view's
        // detector normal, else isotropic; weight (1 / 4 pi) / q. Photons heading for the camera, whose forward
        // scatters carry the largest forced-detection weights, become more frequent and lighter.
        float dx, dy, dz, w = 1.f;
        if (P.emit_frac > 0.f) {
            float sb = __ldg(P.views + 4 * C.v), cb = __ldg(P.views + 4 * C.v + 1), omc = 1.f - P.cos_emit;
            if (uni(C.r) < P.emit_frac) {
                float ct = 1.f - uni(C.r) * omc, st = sqrtf(fmaxf(0.f, 1.f - ct * ct)), sp, cp;
                __sincosf(TWO_PI * uni(C.r), &sp, &cp);
                dx = ct * sb - st * cp * cb; dy = ct * cb + st * cp * sb; dz = st * sp;
            } else iso_dir(C.r, dx, dy, dz);
            float q = (1.f - P.emit_frac) * INV_4PI + (dx * sb + dy * cb >= P.cos_emit ? P.emit_frac / (TWO_PI * omc) : 0.f);
            w = INV_4PI / q;
        } else iso_dir(C.r, dx, dy, dz);
        const float w_rr = 0.25f * w;  // roulette relative to the starting weight
        for (int order = 1; order <= P.max_order; ++order) {
            int m;
            if (!woodcock(P, C, x, y, z, dx, dy, dz, E, m)) break;
            float ph, co, ra, pa;
            xs_all(P, m, E, ph, co, ra, pa);
            float sc = co + ra + pa;
            w *= sc / (ph + sc);
            if (!roulette(C, w, w_rr)) break;
            float q = uni(C.r) * sc;
            int kind = q < co ? K_COMPTON : (q < co + ra ? K_RAYLEIGH : K_PAIR);
            // Forced detection: ONE virtual photon whose type is chosen by the Compton and coherent
            // differential cross-sections in its direction, weight w x (co + ra) / sc x their summed density / q;
            // pair production as sampled. Before, the virtual photon took the tracked photon's sampled type: coherent
            // then carried sc / ra (7-20x at 80 keV) with its forward peak toward the camera: the bright specks.
            if (P.fd_by_type && co + ra > 0.f) {
                const float fc = co / (co + ra), wcr = w * (co + ra) / sc;
                if (Q) fd_queue(P, C, (u32)(h - h0), x, y, z, dx, dy, dz, E, wcr, order, K_SCATTER, m, fc);
                else forced_detection(P, C, x, y, z, dx, dy, dz, E, wcr, order, K_SCATTER, m, fc);
                if (kind == K_PAIR) {
                    if (Q) fd_queue(P, C, (u32)(h - h0), x, y, z, dx, dy, dz, E, w, order, K_PAIR, m);
                    else forced_detection(P, C, x, y, z, dx, dy, dz, E, w, order, K_PAIR, m);
                }
            } else if (Q) fd_queue(P, C, (u32)(h - h0), x, y, z, dx, dy, dz, E, w, order, kind, m);
            else forced_detection(P, C, x, y, z, dx, dy, dz, E, w, order, kind, m);
            if (order == P.max_order) break;
            if (kind == K_COMPTON) {
                float E2, mu;
                sample_compton(P, C.r, m, E, E2, mu);
                E = E2;
                rotate_dir(dx, dy, dz, mu, TWO_PI * uni(C.r));
            } else if (kind == K_RAYLEIGH) {
                float mu = sample_rayleigh(P, C.r, m, E);
                rotate_dir(dx, dy, dz, mu, TWO_PI * uni(C.r));
            } else {
                E = ME_KEV;
                w *= 2.f;
                iso_dir(C.r, dx, dy, dz);
            }
            if (E < P.cutoff) break;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) k_transport(const __grid_constant__ Params P, u64 h0, u64 n) {
    extern __shared__ float sst[];
    for (int i = threadIdx.x; i < P.n_win * N_STATS; i += blockDim.x) sst[i] = 0.f;
    __syncthreads();
    Ctx C;
    C.sst = sst;
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 h = h0 + (u64)blockIdx.x * blockDim.x + threadIdx.x; h < h0 + n; h += stride) history<false>(P, C, h, h0);
    __syncthreads();
    for (int i = threadIdx.x; i < P.n_win * N_STATS; i += blockDim.x)
        if (sst[i] != 0.f) atomicAdd(P.stats + i, (double)sst[i]);
}

// Wavefront 1: patient transport; detection photons go to the queue.
extern "C" __global__ void __launch_bounds__(128, 6) k_emit(const __grid_constant__ Params P, u64 h0, u64 n) {
    Ctx C;
    C.sst = nullptr;
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 h = h0 + (u64)blockIdx.x * blockDim.x + threadIdx.x; h < h0 + n; h += stride) history<true>(P, C, h, h0);
}

// Wavefront 2: transmission of every queued photon to the collimator face. Exact voxel walk with work stealing: a lane
// whose ray has left the grid takes the next ray at once, so every lane of a warp stays on the same loop body.
extern "C" __global__ void __launch_bounds__(256) k_fd_transmit(const __grid_constant__ Params P, u64 h0) {
    const u32 n_rec = min(*((volatile u32*)P.rec_ctr), P.rec_cap);
    const size_t cap = P.rec_cap;
    float* F = P.rec_f;
    if (P.n_shape) {  // a phantom of shapes: one ray per lane
        for (u32 r = blockIdx.x * blockDim.x + threadIdx.x; r < n_rec; r += gridDim.x * blockDim.x) {
            const int v = (int)(P.rec_u[cap + r] & 0xffffu);
            float x = F[r], y = F[cap + r], z = F[2 * cap + r], dx = F[3 * cap + r], dy = F[4 * cap + r];
            float dz = F[5 * cap + r], E = F[6 * cap + r];
            float sb = __ldg(P.views + 4 * v), cb = __ldg(P.views + 4 * v + 1), R = __ldg(P.views + 4 * v + 2);
            float D = (R - (x * sb + y * cb)) / (dx * sb + dy * cb);
            F[7 * cap + r] *= transmission_shapes(P, x, y, z, dx, dy, dz, E, D);
        }
        return;
    }
    if (!P.exact_tr) {  // ratio tracking: one ray per lane
        Ctx C;
        C.sst = nullptr;
        for (u32 r = blockIdx.x * blockDim.x + threadIdx.x; r < n_rec; r += gridDim.x * blockDim.x) {
            u32 meta = P.rec_u[cap + r];
            C.v = (int)(meta & 0xffffu);
            rng_init(C.r, h0 + P.rec_u[r], P.seed_lo, P.seed_hi, 0x40000000u | ((meta >> 16) << 24) | P.stream_id);
            float x = F[r], y = F[cap + r], z = F[2 * cap + r], dx = F[3 * cap + r], dy = F[4 * cap + r];
            float dz = F[5 * cap + r], E = F[6 * cap + r];
            float sb = __ldg(P.views + 4 * C.v), cb = __ldg(P.views + 4 * C.v + 1), R = __ldg(P.views + 4 * C.v + 2);
            float D = (R - (x * sb + y * cb)) / (dx * sb + dy * cb);
            F[7 * cap + r] *= transmission(P, C, x, y, z, dx, dy, dz, E, D);
        }
        return;
    }
    const bool single = (P.n_pm == 1);
    float mum[MAX_PM];
    int rec = -1, i = 0, j = 0, k = 0, si = 0, sj = 0, sk = 0;
    float tmx = 0.f, tmy = 0.f, tmz = 0.f, tdx = 0.f, tdy = 0.f, tdz = 0.f, s = 0.f, tau = 0.f, smax = 0.f;
    while (true) {
        if (rec < 0) {
            u32 r = agg_inc(P.rec_ctr + 1);
            if (r >= n_rec) break;
            rec = (int)r;
            float x = F[r], y = F[cap + r], z = F[2 * cap + r], dx = F[3 * cap + r], dy = F[4 * cap + r];
            float dz = F[5 * cap + r], E = F[6 * cap + r];
            int v = (int)(P.rec_u[cap + r] & 0xffffu);
            float sb = __ldg(P.views + 4 * v), cb = __ldg(P.views + 4 * v + 1), R = __ldg(P.views + 4 * v + 2);
            smax = (R - (x * sb + y * cb)) / (dx * sb + dy * cb);
            phantom_mu(P, E, mum);
            float fx = (x - P.ox) / P.vx, fy = (y - P.oy) / P.vy, fz = (z - P.oz) / P.vz;
            i = (int)floorf(fx); j = (int)floorf(fy); k = (int)floorf(fz);
            si = dx > 0.f ? 1 : -1; sj = dy > 0.f ? 1 : -1; sk = dz > 0.f ? 1 : -1;
            float ax = fabsf(dx), ay = fabsf(dy), az = fabsf(dz);
            tdx = ax > 1e-12f ? P.vx / ax : 1e30f; tdy = ay > 1e-12f ? P.vy / ay : 1e30f;
            tdz = az > 1e-12f ? P.vz / az : 1e30f;
            tmx = ax > 1e-12f ? ((si > 0 ? (float)(i + 1) - fx : fx - (float)i) * P.vx) / ax : 1e30f;
            tmy = ay > 1e-12f ? ((sj > 0 ? (float)(j + 1) - fy : fy - (float)j) * P.vy) / ay : 1e30f;
            tmz = az > 1e-12f ? ((sk > 0 ? (float)(k + 1) - fz : fz - (float)k) * P.vz) / az : 1e30f;
            s = 0.f; tau = 0.f;
        }
        // up to 4 voxel steps before the next refill, so refills (few lanes at a time) cost less
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            bool fin = (unsigned)i >= (unsigned)P.nx || (unsigned)j >= (unsigned)P.ny || (unsigned)k >= (unsigned)P.nz;
            if (!fin) {
                int idx = vidx(P, i, j, k);
                float sn = fminf(tmx, fminf(tmy, tmz));
                float se = fminf(sn, smax);
                float mu = single ? mum[0] : mum[__ldg(P.matid + idx)];
                tau += __ldg(P.dens + idx) * mu * (se - s);
                if (sn >= smax) fin = true;
                else {
                    s = sn;
                    if (tmx <= tmy && tmx <= tmz) { i += si; tmx += tdx; }
                    else if (tmy <= tmz) { j += sj; tmy += tdy; }
                    else { k += sk; tmz += tdz; }
                }
            }
            if (fin) { F[7 * cap + rec] *= __expf(-tau); rec = -1; break; }
        }
    }
}

// Wavefront 3: collimator and detector for every queued photon (weight already times its transmission).
extern "C" __global__ void __launch_bounds__(128, 4) k_fd_camera(const __grid_constant__ Params P, u64 h0) {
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
        rng_init(C.r, h0 + P.rec_u[r], P.seed_lo, P.seed_hi, 0x80000000u | ((u32)order << 24) | P.stream_id);
        fd_camera(P, C, F[r], F[cap + r], F[2 * cap + r], F[3 * cap + r], F[4 * cap + r], F[5 * cap + r],
                  F[6 * cap + r], w, order);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < P.n_win * N_STATS; i += blockDim.x)
        if (sst[i] != 0.f) atomicAdd(P.stats + i, (double)sst[i]);
}

// ---------------------------------------------------------------------------------------------------------------
// ARF: the camera response tabulated per incidence (arf.py). Uncollided transmission U(theta, phi, mu) from
// the lattice geometry; detector kernels (cover, crystal, backscatter, energy and intrinsic blur) per (E, theta) from
// the back-face exit point; collided kernels (collimator scatter, lead x-rays, then the detector) per (E, theta, phi)
// from the entry point, conditional on a collision (scored x (1 - U)). Every kernel is the full 2D distribution of
// the event centroid with the window shares of every window.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float arf_h2f(unsigned short h) {
#ifdef SPECTMC_NO_PTX  // the CPU and Metal backends (cpu.py, metal.py)
    return spectmc_half_to_float(h);
#else
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
#endif
}

// node i with g[i] <= x <= g[i + 1] (clamped to the grid), f = fraction toward g[i + 1]
__device__ __forceinline__ int arf_bracket(const float* g, int n, float x, float& f) {
    if (n < 2 || x <= __ldg(g)) { f = 0.f; return 0; }
    if (x >= __ldg(g + n - 1)) { f = 1.f; return n - 2; }
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        int m = (lo + hi) >> 1;
        if (__ldg(g + m) <= x) lo = m; else hi = m;
    }
    float a = __ldg(g + lo), b = __ldg(g + lo + 1);
    f = (x - a) / (b - a);
    return lo;
}

__device__ __forceinline__ int arf_uniform(float x, int n, float& f) {  // nodes 0..n-1 at unit spacing
    if (x <= 0.f) { f = 0.f; return 0; }
    int i = (int)x;
    if (i >= n - 1) { f = 1.f; return n - 2; }
    f = x - (float)i;
    return i;
}

// ARF-RUNTIME-BEGIN (run-time code only: left out of the ARF table cache key)
// U and G at (theta, phi in degrees, mu in 1/cm): multilinear in theta, phi and log mu
__device__ void arf_unc(const Params& P, float th, float ph, float mu, float& U, float& G) {
    float ft, fp, fm;
    int it;
    if (th < P.arf_tUb) it = arf_uniform(th / P.arf_tUd1, P.arf_ntU1, ft);
    else {
        it = P.arf_ntU1 - 1 + arf_uniform((th - P.arf_tUb) / P.arf_tUd2, P.arf_ntU - P.arf_ntU1 + 1, ft);
        if (it > P.arf_ntU - 2) { it = P.arf_ntU - 2; ft = 1.f; }
    }
    int ip = arf_uniform(ph / P.arf_pUd, P.arf_npU, fp);
    int im = arf_uniform((__logf(mu) - P.arf_lmu0) / P.arf_dlmu, P.arf_nmu, fm);
    const int st = 1 + P.arf_nmu;
    // the through-lead part ~ a sum of exp(-mu lead), lead growing ~linearly in theta and phi away from the channel
    // directions: interpolated in log (exact for one path length), linearly where a corner has none
    float g = 0.f, lpen = 0.f, lin = 0.f;
    bool all = true;
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            float wab = (a ? ft : 1.f - ft) * (b ? fp : 1.f - fp);
            const float* t = P.arf_U + ((size_t)(it + a) * P.arf_npU + (ip + b)) * st;
            float g0 = __ldg(t), p0 = __ldg(t + 1 + im) - g0, p1 = __ldg(t + 2 + im) - g0;
            float pen;
            if (p0 > 1e-30f && p1 > 1e-30f) {
                float lp = (1.f - fm) * __logf(p0) + fm * __logf(p1);
                pen = __expf(lp);
                lpen += wab * lp;
            } else {
                pen = fmaxf((1.f - fm) * p0 + fm * p1, 0.f);
                all = false;
            }
            g += wab * g0;
            lin += wab * pen;
        }
    float pen = all ? __expf(lpen) : lin;
    U = fminf(fmaxf(g + pen, 0.f), 1.f);
    G = fminf(fmaxf(g, 0.f), U);
}

// Stochastic linear interpolation: node i or i + 1 of a bracket with fraction f (unbiased for the interpolant).
__device__ __forceinline__ int arf_pick(Ctx& C, int i, float f) { return uni(C.r) < f ? i + 1 : i; }

// One sampled centroid from shape node `snode` (alias over the bins); every window scored there with the channel
// totals `tot` (n_win + arf_nx floats) of the photon's total node times the channels' shape ratios in that bin.
// (x0, y0) = kernel origin on the crystal plane; (c, s) rotates the kernel frame into the detector frame, sgn = -1
// mirrors it first. gfrac = share of the weight to class geometric (direct) or -1 (collided).
__device__ void arf_deposit(const Params& P, Ctx& C, const float* prob, const unsigned short* alias,
                            const unsigned short* ratio, const float* scale, int snode, const float* tot, float w,
                            float E, float x0, float y0, float c, float s, float sgn, int order, float gfrac) {
    const int nb = P.arf_nb, nb2 = nb * nb;
    const size_t base = (size_t)snode * nb2;
    u32 b = __umulhi(rbits(C.r), (u32)nb2);
    if (uni(C.r) >= __ldg(prob + base + b)) b = __ldg(alias + base + b);
    const int bx = (int)b / nb, by = (int)b - bx * nb;
    // inside the bin: uniform in the asinh coordinate (density ~ 1 / sqrt(s^2 + s0^2), i.e. ~1/s in the tails)
    float ax = ((float)bx + uni(C.r)) * 2.f / (float)nb - 1.f, ay = ((float)by + uni(C.r)) * 2.f / (float)nb - 1.f;
    float sx = P.arf_s0 * sinhf(ax * P.arf_A), sy = sgn * P.arf_s0 * sinhf(ay * P.arf_A);
    float xu = x0 + c * sx - s * sy, xv = y0 + s * sx + c * sy;
    if (fabsf(xu) > P.half_u || fabsf(xv) > P.half_v) return;  // the centroid would lie outside the crystal
    int jr = (int)floorf(xu / P.pix + 0.5f * P.nbr), kz = (int)floorf(xv / P.pix + 0.5f * P.nbz);
    bool in = (unsigned)jr < (unsigned)P.nbr && (unsigned)kz < (unsigned)P.nbz;
    int oi = order < 25 ? order : 25;
    const int nch = P.n_win + P.arf_nx;
    const unsigned short* xr = ratio + (base + b) * nch;
    const float* sc = scale + (size_t)snode * nch;
    const size_t plane = (size_t)P.nbr * P.nbz;
    float xk[4], ek[4], qk[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        xk[k] = 0.f; ek[k] = 0.f; qk[k] = 0.f;
        if (k < P.arf_nx) {
            xk[k] = tot[P.n_win + k] * __ldg(sc + P.n_win + k) * arf_h2f(__ldg(xr + P.n_win + k));
            ek[k] = E - P.arf_dx[k];
            qk[k] = 0.70710678f / fmaxf(fwhm_keV(P, ek[k]) * FWHM_TO_SIGMA, 1e-3f);
        }
    }
    for (int wi = 0; wi < P.n_win; ++wi) {
        const float lo = P.win_lo[wi], hi = P.win_hi[wi];
        float wf = tot[wi] * __ldg(sc + wi) * arf_h2f(__ldg(xr + wi));
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (xk[k] > 0.f) wf += xk[k] * 0.5f * (erff((hi - ek[k]) * qk[k]) - erff((lo - ek[k]) * qk[k]));
        wf *= w;
        if (!(wf > 0.f)) continue;
        if (P.arf_gen == 0 && P.arf_tally != nullptr && wf >= P.arf_tally[0]) {
            // diagnostics only (the tally buffer is unused at run time; null in every normal run): record deposits at
            // or above the threshold in arf_tally[0]; [1] = count (u32), [2] = capacity; records of 8 floats from [8]:
            // window weight, photon weight, energy, scatter order, direct share (-1 = collided), window, bin, row
            const u32 k = atomicAdd((u32*)(P.arf_tally + 1), 1u);
            if (k < (u32)P.arf_tally[2]) {
                float* rec = P.arf_tally + 8 + 8 * (size_t)k;
                rec[0] = wf; rec[1] = w; rec[2] = E; rec[3] = (float)order; rec[4] = gfrac; rec[5] = (float)wi;
                rec[6] = (float)jr; rec[7] = (float)kz;
            }
        }
        float* st = C.sst + wi * N_STATS;
        atomicAdd(st + 0, wf);
        atomicAdd(st + 1, wf * wf);
        if (gfrac < 0.f) atomicAdd(st + 2 + CLS_SCAT, wf);
        else {
            atomicAdd(st + 2 + CLS_GEOM, wf * gfrac);
            atomicAdd(st + 2 + CLS_PEN, wf * (1.f - gfrac));
        }
        atomicAdd(st + 6 + oi, wf);
        if (in) {
            size_t bse = ((size_t)C.v * P.n_win + wi) * 2 * plane + (size_t)jr * P.nbz + kz;
            atomicAdd(P.img + bse, wf);
            if (order > 0) atomicAdd(P.img + bse + plane, wf);
        }
    }
}

// Russian roulette on the expected detected weight w x sum(tot): below arf_rr kept with probability ex / arf_rr.
__device__ __forceinline__ float arf_roulette(const Params& P, Ctx& C, float w, const float* tot) {
    const int nch = P.n_win + P.arf_nx;
    float sum = 0.f;
    for (int k = 0; k < nch; ++k) sum += tot[k];
    float ex = w * sum;
    if (!(ex > 0.f)) return 0.f;
    if (ex >= P.arf_rr) return w;
    return uni(C.r) * P.arf_rr < ex ? w * P.arf_rr / ex : 0.f;
}

// Centroids to sample for a response of weight wk: the energy rule's ns, or, for a heavy photon, ceil(wk / split_w)
// up to max_split, as the transported camera splits its collided part (directions sampled far from the normal carry
// large forced-detection weights; one centroid each would make single bright pixels).
__device__ __forceinline__ int arf_nsplit(const Params& P, int ns, float wk) {
    if (P.split_w > 0.f && wk > P.split_w) ns = max(ns, min((int)ceilf(wk / P.split_w), P.max_split));
    return ns;
}

// The ARF camera for one photon at the collimator face (u, v), direction (du, dv, ct) in the camera frame.
__device__ void arf_camera(const Params& P, Ctx& C, float u, float v, float du, float dv, float ct, float E, float w,
                           int order) {
    const float RAD = 57.29577951f;
    const float al = atan2f(P.hex_s[0], P.hex_c[0]);
    const int nch = P.n_win + P.arf_nx;
    ct = fminf(ct, 1.f);
    float stt = sqrtf(fmaxf(0.f, 1.f - ct * ct));
    float th = acosf(ct) * RAD;
    float cps = 1.f, sps = 0.f;
    if (stt > 1e-7f) { cps = du / stt; sps = dv / stt; }
    // azimuth in the lattice frame, folded into [0, 30] deg by the lattice's rotations (60 deg) and mirrors
    float phl = (atan2f(sps, cps) - al) * RAD;
    phl -= 360.f * floorf(phl / 360.f);
    float m60 = floorf(phl / 60.f);
    float f1 = phl - 60.f * m60;
    bool mirror = f1 > 30.f;
    float php = mirror ? 60.f - f1 : f1;
    float muP = P.coll_rho * xs_tot(P, P.coll_mat, E);
    float U, G;
    arf_unc(P, th, php, muP, U, G);
    float f;
    // photons at or above hi_split_E: hi_split_n centroids sampled from each kernel, weight / n each (their wide
    // penetration, collimator-scatter and backscatter responses dominate their noise; the totals stay deterministic)
    const int ns = (P.hi_split_n > 1 && E >= P.hi_split_E) ? P.hi_split_n : 1;
    if (U > 0.f) {  // through the collimator without a collision: detector kernel from the back-face exit point
        int jt = arf_uniform(th / P.arf_tDd, P.arf_ntD, f);
        jt = arf_pick(C, jt, f);
        int ie = arf_bracket(P.arf_E, P.arf_nE, E, f);
        ie = arf_pick(C, ie, f);
        const float* tot = P.arf_Dt + (size_t)(ie * P.arf_ntD + jt) * nch;
        float wd = arf_roulette(P, C, w * U, tot);
        if (wd > 0.f) {
            float S = P.coll_L / fmaxf(ct, 1e-6f);
            const int nd = arf_nsplit(P, ns, wd);
            const float inv_ns = 1.f / (float)nd;
            for (int c = 0; c < nd; ++c) {
                int is = arf_bracket(P.arf_ES, P.arf_nES, E, f);
                is = arf_pick(C, is, f);
                arf_deposit(P, C, P.arf_Dp, P.arf_Da, P.arf_Dx, P.arf_Ds, is * P.arf_ntD + jt, tot, wd * inv_ns, E,
                            u + S * du, v + S * dv, cps, sps, 1.f, order, G / U);
            }
        }
    }
    if (U < 1.f) {  // collided in the lead: collided kernel from the entry point, in the lattice frame
        // totals: multilinear over the 8 surrounding nodes (deterministic: less noise than picking one)
        float ft, fp, fe;
        int jc = arf_bracket(P.arf_tC, P.arf_ntC, th, ft);
        int kp = arf_bracket(P.arf_pC, P.arf_npC, php, fp);
        int iec = arf_bracket(P.arf_EC, P.arf_nEC, E, fe);
        float tot[MAX_WIN + 4];
        for (int k = 0; k < nch; ++k) tot[k] = 0.f;
        for (int q = 0; q < 8; ++q) {
            const int a = q >> 2, b = (q >> 1) & 1, d = q & 1;
            const float wq = (a ? fe : 1.f - fe) * (b ? ft : 1.f - ft) * (d ? fp : 1.f - fp);
            if (!(wq > 0.f)) continue;
            const float* t = P.arf_Ct + (size_t)(((iec + a) * P.arf_ntC + jc + b) * P.arf_npC + kp + d) * nch;
            for (int k = 0; k < nch; ++k) tot[k] += wq * __ldg(t + k);
        }
        float wc = arf_roulette(P, C, w * (1.f - U), tot);
        if (wc > 0.f) {
            float beta = al + (60.f * m60 + (mirror ? 60.f : 0.f)) / RAD, sbt, cbt;
            __sincosf(beta, &sbt, &cbt);
            const int nc = arf_nsplit(P, ns, wc);
            const float inv_ns = 1.f / (float)nc;
            for (int c = 0; c < nc; ++c) {
                int is = arf_bracket(P.arf_ESC, P.arf_nESC, E, f);
                is = arf_pick(C, is, f);
                int js = arf_bracket(P.arf_tSC, P.arf_ntSC, th, f);
                js = arf_pick(C, js, f);
                int ks = arf_uniform(php / P.arf_pSCd, P.arf_npSC, f);
                ks = arf_pick(C, ks, f);
                arf_deposit(P, C, P.arf_Cp, P.arf_Ca, P.arf_Cx, P.arf_Cs, (is * P.arf_ntSC + js) * P.arf_npSC + ks,
                            tot, wc * inv_ns, E, u, v, cbt, sbt, mirror ? -1.f : 1.f, order, -1.f);
            }
        }
    }
}

// Wavefront 3 (ARF): every queued photon scored from the tables, no collimator or detector transport.
extern "C" __global__ void __launch_bounds__(128, 4) k_fd_arf(const __grid_constant__ Params P, u64 h0) {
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
        rng_init(C.r, h0 + P.rec_u[r], P.seed_lo, P.seed_hi, 0x80000000u | ((u32)order << 24) | P.stream_id);
        float x = F[r], y = F[cap + r], z = F[2 * cap + r], dx = F[3 * cap + r], dy = F[4 * cap + r];
        float dz = F[5 * cap + r], E = F[6 * cap + r];
        float sb = __ldg(P.views + 4 * C.v), cb = __ldg(P.views + 4 * C.v + 1), R = __ldg(P.views + 4 * C.v + 2);
        float tx = -cb, ty = sb;
        float ct = dx * sb + dy * cb, du = dx * tx + dy * ty, dv = dz;
        float D = (R - (x * sb + y * cb)) / ct;
        float u = (x + D * dx) * tx + (y + D * dy) * ty, v = z + D * dz;
        if (P.coll_finite && (fabsf(u) > P.half_u || fabsf(v) > P.half_v)) continue;
        arf_camera(P, C, u, v, du, dv, ct, E, w, order);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < P.n_win * N_STATS; i += blockDim.x)
        if (sst[i] != 0.f) atomicAdd(P.stats + i, (double)sst[i]);
}

// ARF mode, spectra only: the full camera for 1 in arf_spec_every queued photons, weight x arf_spec_every (score()
// records the spectrum and stops).
extern "C" __global__ void __launch_bounds__(128, 4) k_fd_spec(const __grid_constant__ Params P, u64 h0) {
    const u32 n_rec = min(*((volatile u32*)P.rec_ctr), P.rec_cap);
    const size_t cap = P.rec_cap;
    const float* F = P.rec_f;
    Ctx C;
    C.sst = nullptr;
    for (u32 r = blockIdx.x * blockDim.x + threadIdx.x; r < n_rec; r += gridDim.x * blockDim.x) {
        float w = F[7 * cap + r];
        if (!(w > 0.f)) continue;
        u32 meta = P.rec_u[cap + r];
        int order = (int)(meta >> 16);
        C.v = (int)(meta & 0xffffu);
        rng_init(C.r, h0 + P.rec_u[r], P.seed_lo, P.seed_hi, 0x90000000u | ((u32)order << 24) | P.stream_id);
        if (uni(C.r) * (float)P.arf_spec_every >= 1.f) continue;
        fd_camera(P, C, F[r], F[cap + r], F[2 * cap + r], F[3 * cap + r], F[4 * cap + r], F[5 * cap + r],
                  F[6 * cap + r], w * (float)P.arf_spec_every, order);
    }
}

// ARF-RUNTIME-END

// ARF generation. Work item i0 + t of a batch: node (i0 + t) / n_per_node of `nodes`; tally index = that node.
// Uncollided transmission: block per (theta, phi) node, lattice offsets on an n_side^2 midpoint grid of the cell.
#define ARF_UNC_CHUNK 2048
extern "C" __global__ void __launch_bounds__(256) k_arf_unc(const __grid_constant__ Params P, const float* tp,
                                                             const float* mus, int n_mu, int n_side, float* out) {
    __shared__ float leads[ARF_UNC_CHUNK];
    __shared__ float geo;
    const int node = blockIdx.x;
    if (threadIdx.x == 0) geo = 0.f;
    float st, ct, sp, cp;
    __sincosf(tp[2 * node] / 57.29577951f, &st, &ct);
    __sincosf(atan2f(P.hex_s[0], P.hex_c[0]) + tp[2 * node + 1] / 57.29577951f, &sp, &cp);
    float du = st * cp, dv = st * sp, dn = ct;
    float S = fminf(P.coll_L / fmaxf(dn, 1e-12f), S_MAX);
    const bool exits = S * dn >= P.coll_L - 1e-4f;
    const int n = n_side * n_side;
    float acc[2] = {0.f, 0.f}, mu[2];
    for (int q = 0; q < 2; ++q) {
        int j = threadIdx.x + q * blockDim.x;
        mu[q] = j < n_mu ? __ldg(mus + j) : 0.f;
    }
    float g_loc = 0.f;
    __syncthreads();
    for (int c0 = 0; exits && c0 < n; c0 += ARF_UNC_CHUNK) {
        int m = min(ARF_UNC_CHUNK, n - c0);
        for (int k = threadIdx.x; k < m; k += blockDim.x) {
            int kk = c0 + k;
            // R2 low-discrepancy offsets (Roberts): no alignment with the hole lattice, unlike a regular grid
            // (fractional parts in 32-bit integer arithmetic: float would round them for large kk)
            u32 q1 = (u32)kk * 3242174889u + 0x80000000u, q2 = (u32)kk * 2447445414u + 0x80000000u;
            float r1 = (float)(q1 >> 8) * (1.f / 16777216.f), r2 = (float)(q2 >> 8) * (1.f / 16777216.f);
            float x = P.pitch * (r1 * P.hex_c[0] + r2 * P.hex_c[1]), y = P.pitch * (r1 * P.hex_s[0] + r2 * P.hex_s[1]);
            float lead = hex_march(P, x, y, du, dv, S, -1.f, nullptr, 1e30f);
            leads[k] = lead;
            if (lead <= 1e-6f) g_loc += 1.f;
        }
        __syncthreads();
        for (int q = 0; q < 2; ++q)
            if (threadIdx.x + q * blockDim.x < n_mu)
                for (int k = 0; k < m; ++k) acc[q] += __expf(-mu[q] * leads[k]);
        __syncthreads();
    }
    atomicAdd(&geo, g_loc);
    __syncthreads();
    const float inv = 1.f / (float)n;
    if (threadIdx.x == 0) out[(size_t)node * (1 + n_mu)] = exits ? geo * inv : 0.f;
    for (int q = 0; q < 2; ++q) {
        int j = threadIdx.x + q * blockDim.x;
        if (j < n_mu) out[(size_t)node * (1 + n_mu) + 1 + j] = exits ? acc[q] * inv : 0.f;
    }
}

// Detector kernels: nodes [n][2] = E (keV), theta (deg); photon at the collimator back face (0, 0), azimuth +u.
extern "C" __global__ void __launch_bounds__(128, 4) k_arf_det(const __grid_constant__ Params P, const float* nodes,
                                                               u32 n_per_node, u64 i0, u64 n, u64 h_base) {
    Ctx C;
    C.sst = nullptr;
    for (u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x; t < n; t += (u64)gridDim.x * blockDim.x) {
        u64 i = i0 + t;
        int node = (int)(i / n_per_node);
        rng_init(C.r, h_base + i, P.seed_lo, P.seed_hi, 0xA0000000u | P.stream_id);
        C.v = node;
        float st, ct;
        __sincosf(nodes[2 * node + 1] / 57.29577951f, &st, &ct);
        detector(P, C, 0.f, 0.f, st, 0.f, ct, nodes[2 * node], 1.f, 0, CLS_GEOM);
    }
}

// Collided kernels: nodes [n][3] = E, theta, phi (deg, lattice frame); photon at the face (0, 0), random lattice
// offset, forced collision on its first flight (weight 1 - T), the collimator chain and the detector as in camera().
extern "C" __global__ void __launch_bounds__(128, 4) k_arf_coll(const __grid_constant__ Params P, const float* nodes,
                                                                u32 n_per_node, u64 i0, u64 n, u64 h_base) {
    Ctx C;
    C.sst = nullptr;
    const float al = atan2f(P.hex_s[0], P.hex_c[0]);
    for (u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x; t < n; t += (u64)gridDim.x * blockDim.x) {
        u64 i = i0 + t;
        int node = (int)(i / n_per_node);
        rng_init(C.r, h_base + i, P.seed_lo, P.seed_hi, 0xB0000000u | P.stream_id);
        C.v = node;
        float E = nodes[3 * node], st, ct, sp, cp;
        __sincosf(nodes[3 * node + 1] / 57.29577951f, &st, &ct);
        __sincosf(al + nodes[3 * node + 2] / 57.29577951f, &sp, &cp);
        float du = st * cp, dv = st * sp, dn = ct;
        float r1 = uni(C.r), r2 = uni(C.r);
        float ou = P.pitch * (r1 * P.hex_c[0] + r2 * P.hex_c[1]), ov = P.pitch * (r1 * P.hex_s[0] + r2 * P.hex_s[1]);
        float S = fminf(P.coll_L / fmaxf(dn, 1e-12f), S_MAX);
        float muP = P.coll_rho * xs_tot(P, P.coll_mat, E);
        float lead = hex_march(P, ou, ov, du, dv, S, -1.f, nullptr, 30.f / muP);
        float T = __expf(-muP * lead);
        float wc = 1.f - T;
        if (wc > 0.f) collimator_chain(P, C, ou, ov, 0.f, du, dv, dn, E, S, lead, T, muP, wc, ou, ov, 0);
    }
}

// Test kernels -----------------------------------------------------------------------------------------------------
// Pencil beam at the camera: n photons of energy E at polar angle th and camera-frame azimuth ph (deg) entering the
// face at (0, 0) (the lattice offset is random), through the transported camera (mode 0) or the ARF tables (1);
// stats and view 0 of the image as in a run.
extern "C" __global__ void __launch_bounds__(128, 4) k_cam_pencil(const __grid_constant__ Params P, float E, float th,
                                                                  float ph, u64 n, int mode) {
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
        else arf_camera(P, C, 0.f, 0.f, st * cp, st * sp, ct, E, 1.f, 0);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < P.n_win * N_STATS; i += blockDim.x)
        if (sst[i] != 0.f) atomicAdd(P.stats + i, (double)sst[i]);
}

// rays [n][6]: x0, y0, gx, gy, s1, target -> out [n][2]: lead length (or target), s_hit
extern "C" __global__ void k_lattice(const __grid_constant__ Params P, const float* rays, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* r = rays + 6 * i;
    float sh = -1.f;
    out[2 * i] = hex_march(P, r[0], r[1], r[2], r[3], r[4], r[5], &sh);
    out[2 * i + 1] = sh;
}
// kind 1: Compton (mu, E'); kind 2: Rayleigh (mu); kind 3: K x-ray energy after photoabsorption
extern "C" __global__ void k_sample(const __grid_constant__ Params P, int mat, float E, int kind, int n, u32 seed,
                                    float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Rng r;
    rng_init(r, (u64)i, seed, 7u, 3u);
    if (kind == 1) { float E2, mu; sample_compton(P, r, mat, E, E2, mu); out[2 * i] = mu; out[2 * i + 1] = E2; }
    else if (kind == 2) { out[2 * i] = sample_rayleigh(P, r, mat, E); out[2 * i + 1] = E; }
    else { out[2 * i] = xray_energy(P, r, mat, E); out[2 * i + 1] = 0.f; }
}
// pdf values: kind 1 Compton, 2 Rayleigh at cosines mus[n]
extern "C" __global__ void k_pdf(const __grid_constant__ Params P, int mat, float E, int kind, const float* mus, int n,
                                 float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = kind == 1 ? compton_pdf(P, mat, E, mus[i]) : rayleigh_pdf(P, mat, E, mus[i]);
}
// rays [n][8]: x, y, z, dx, dy, dz, E, smax -> mean ratio-tracking transmission over reps
extern "C" __global__ void k_transmit(const __grid_constant__ Params P, const float* rays, int n, int reps, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* q = rays + 8 * i;
    Ctx C;
    double acc = 0.0;
    for (int k = 0; k < reps; ++k) {
        rng_init(C.r, (u64)i * 1000003ull + k, 11u, 13u, 5u);
        acc += transmission(P, C, q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
    }
    out[i] = (float)(acc / reps);
}
