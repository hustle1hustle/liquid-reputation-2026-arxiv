/* SYNTHETIC simulator core for work package A9: k-distinct release rule in the exposure model.
   Built and driven by kdistinct.py. One call simulates S independent seeds for one configuration and learner. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define KM 12
extern void dpotrf_(char *, int *, double *, int *, int *);
extern void dpotri_(char *, int *, double *, int *, int *);
typedef struct { int tvis, j, dn; double dS; int c[KM]; } Ev;
static inline uint64_t nxt(uint64_t *s) { uint64_t z = (*s += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
static inline double uni(uint64_t *s) { return (nxt(s) >> 11) * (1.0 / 9007199254740992.0); }

static void block_solve(const double *V, const double *r, int n, double *est, double *var) {
    double A[KM][2 * KM];
    for (int i = 0; i < n; i++) { for (int j = 0; j < n; j++) { A[i][j] = V[i * KM + j]; A[i][n + j] = (i == j); } }
    for (int p = 0; p < n; p++) {
        double d = 1.0 / A[p][p];
        for (int j = 0; j < 2 * n; j++) A[p][j] *= d;
        for (int i = 0; i < n; i++) if (i != p) { double f = A[i][p]; if (f != 0) for (int j = 0; j < 2 * n; j++) A[i][j] -= f * A[p][j]; }
    }
    for (int i = 0; i < n; i++) { double e = 0; for (int j = 0; j < n; j++) e += A[i][n + j] * r[j]; est[i] = e; var[i] = A[i][n + i]; }
}
static void full_solve(const double *V, const double *r, int N, double *W, double *est, double *var) {
    int info, n = N; char U = 'U';
    memcpy(W, V, sizeof(double) * N * N);
    dpotrf_(&U, &n, W, &n, &info); dpotri_(&U, &n, W, &n, &info);
    for (int b = 0; b < N; b++) for (int a = 0; a < b; a++) W[b + a * N] = W[a + b * N];  /* upper triangle (column-major) to full */
    for (int i = 0; i < N; i++) { double e = 0; for (int j = 0; j < N; j++) e += W[i * N + j] * r[j]; est[i] = e; var[i] = W[i * N + i]; }
}

/* policy: 0 ETC, 1 UCB, 2 window learner (hold + fillers). holdfix: 1 = hold m (learner c), 0 = growing hold (learner d).
   filler: 0 = highest index, 1 = cyclic rotation. use_full: the learner's working estimate is the N x N regression (overlap only). */
int run(int N, int J, int nb, const int *memb, const int *size, int S, const double *mu, int kd, int m, int D,
        int policy, int holdfix, int filler, double rho, int hmin, int T, int nTS, const int *TS, uint64_t seed, int use_full,
        double *out_reg, double *out_est, double *out_var, double *out_Spub, double *out_npub, double *out_nplay, double *out_diag) {
    int has_full = (J > nb);
    int *deg = calloc(N, sizeof(int)), *blk = malloc(N * sizeof(int)), *slot = malloc(N * sizeof(int));
    for (int j = 0; j < J; j++) for (int s = 0; s < size[j]; s++) { int i = memb[j * KM + s]; deg[i]++; if (j < nb) { blk[i] = j; slot[i] = s; } }
    int DM = 0; for (int i = 0; i < N; i++) if (deg[i] > DM) DM = deg[i];
    int *adjj = malloc(N * DM * sizeof(int)), *adjs = malloc(N * DM * sizeof(int)), *fill = calloc(N, sizeof(int));
    for (int j = 0; j < J; j++) for (int s = 0; s < size[j]; s++) { int i = memb[j * KM + s]; adjj[i * DM + fill[i]] = j; adjs[i * DM + fill[i]] = s; fill[i]++; }
    int cap = (D + 3) * DM + 16; Ev *Q = malloc(cap * sizeof(Ev));
    double *ps = malloc(J * sizeof(double)), *Spub = malloc(J * sizeof(double)), *npub = malloc(J * sizeof(double));
    int *pc = malloc(J * KM * sizeof(int)), *pn = malloc(J * sizeof(int)), *pd = malloc(J * sizeof(int));
    double *Vb = malloc(nb * KM * KM * sizeof(double)), *rb = malloc(nb * KM * sizeof(double));
    double *estb = malloc(N * sizeof(double)), *varb = malloc(N * sizeof(double)), *estf = malloc(N * sizeof(double)), *varf = malloc(N * sizeof(double));
    double *VN = malloc((size_t)N * N * sizeof(double)), *W = malloc((size_t)N * N * sizeof(double)), *rN = malloc(N * sizeof(double));
    double *nplay = malloc(N * sizeof(double)), *nrel = malloc(N * sizeof(double)), *nfocus = malloc(N * sizeof(double)), *ninfo = malloc(N * sizeof(double)), *nsolve = malloc(N * sizeof(double)), *tie = malloc(N * sizeof(double)), *idx = malloc(N * sizeof(double));
    int *perm = malloc(N * sizeof(int)), *rot = malloc(nb * sizeof(int)), *plan = malloc(KM * sizeof(int));
    for (int sd = 0; sd < S; sd++) {
        uint64_t rs = seed * 1000003ULL + (uint64_t)sd * 7919ULL + 17; for (int i = 0; i < 4; i++) nxt(&rs);
        const double *M = mu + (size_t)sd * N; double best = 0; for (int i = 0; i < N; i++) if (M[i] > best) best = M[i];
        memset(ps, 0, J * sizeof(double)); memset(Spub, 0, J * sizeof(double)); memset(npub, 0, J * sizeof(double));
        memset(pc, 0, J * KM * sizeof(int)); memset(pn, 0, J * sizeof(int)); memset(pd, 0, J * sizeof(int));
        memset(Vb, 0, nb * KM * KM * sizeof(double));
        for (int b = 0; b < nb; b++) for (int s = 0; s < KM; s++) { Vb[(b * KM + s) * KM + s] = 1.0; rb[b * KM + s] = 0.5; }
        memset(VN, 0, (size_t)N * N * sizeof(double));
        for (int i = 0; i < N; i++) { VN[i * N + i] = 1.0; rN[i] = 0.5; estb[i] = estf[i] = 0.5; varb[i] = varf[i] = 1.0; nplay[i] = nrel[i] = nfocus[i] = ninfo[i] = nsolve[i] = 0; tie[i] = 1e-7 * uni(&rs); perm[i] = i; }
        memset(rot, 0, nb * sizeof(int));
        double *est = use_full ? estf : estb, *var = use_full ? varf : varb, *nr = use_full ? nsolve : nrel;
        int qh = 0, qt = 0, dirty = 0, nextsolve = 1, q = 0, pi = N, commit = -1, focus = -1, hleft = 0, nf = 0, fpos = 0, a = 0;
        double reg = 0, nfill = 0, nwin = 0, maxwin = 0;
        int n0 = (int)ceil(pow((double)T / N, 2.0 / 3.0) - 1e-9); long E = (long)N * n0; if (E > T) E = T; long ED = E + D; if (ED > T) ED = T;
        for (int t = 1; t <= T + 1; t++) {
            while (qh != qt && Q[qh].tvis <= t) {
                Ev *e = &Q[qh]; int j = e->j; Spub[j] += e->dS; npub[j] += e->dn;
                if (j < nb) {
                    int n = size[j]; double w = 1.0 / e->dn, *V = Vb + j * KM * KM, *r = rb + j * KM;
                    for (int x = 0; x < n; x++) if (e->c[x]) { r[x] += w * e->c[x] * e->dS; nrel[memb[j * KM + x]] += e->c[x]; for (int y = 0; y < n; y++) V[x * KM + y] += w * e->c[x] * e->c[y]; }
                    double eb[KM], vb[KM]; block_solve(V, r, n, eb, vb);
                    for (int x = 0; x < n; x++) { estb[memb[j * KM + x]] = eb[x]; varb[memb[j * KM + x]] = vb[x]; }
                    if (e->dn > maxwin) maxwin = e->dn; nwin += 1;
                }
                if (has_full) {
                    int n = size[j]; double den = 0; for (int x = 0; x < n; x++) den += e->c[x] * deg[memb[j * KM + x]];
                    double w = 1.0 / den;
                    for (int x = 0; x < n; x++) if (e->c[x]) { int ix = memb[j * KM + x]; ninfo[ix] += (double)e->c[x] / deg[ix]; rN[ix] += w * e->c[x] * e->dS; for (int y = 0; y < n; y++) VN[ix * N + memb[j * KM + y]] += w * e->c[x] * e->c[y]; }
                    dirty = 1;
                }
                qh = (qh + 1) % cap;
            }
            if (q < nTS && t - 1 == TS[q]) {
                size_t o = (size_t)sd * nTS + q; out_reg[o] = reg;
                if (has_full) { double *ef = malloc(2 * N * sizeof(double)); full_solve(VN, rN, N, W, ef, ef + N); memcpy(out_est + o * N, ef, N * sizeof(double)); memcpy(out_var + o * N, ef + N, N * sizeof(double)); free(ef); }
                else { memcpy(out_est + o * N, estb, N * sizeof(double)); memcpy(out_var + o * N, varb, N * sizeof(double)); }
                memcpy(out_Spub + o * J, Spub, J * sizeof(double)); memcpy(out_npub + o * J, npub, J * sizeof(double)); memcpy(out_nplay + o * N, nplay, N * sizeof(double));
                q++;
            }
            if (t > T) break;
            if (use_full && dirty && ((policy == 1 && t >= nextsolve) || (policy == 0 && t == ED + 1))) {
                full_solve(VN, rN, N, W, estf, varf); memcpy(nsolve, ninfo, N * sizeof(double)); dirty = 0; nextsolve = t + (t / 100 > 1 ? t / 100 : 1);
            }
            int need_idx = (policy == 1) || (policy == 2 && hleft == 0 && fpos >= nf) || (policy == 0 && t == ED + 1);
            int am = 0;
            if (need_idx) {
                double cl = 0.5 * log(t + 1.0), bv = -1e300;
                for (int i = 0; i < N; i++) {
                    idx[i] = (policy == 0 ? est[i] : est[i] + sqrt(cl * var[i] * (nr[i] + 1.0) / (nplay[i] + 1.0))) + tie[i];
                    if (idx[i] > bv) { bv = idx[i]; am = i; }
                }
            }
            if (policy == 0) {
                if (t <= ED) { if (pi == N) { for (int i = N - 1; i > 0; i--) { int j = (int)(uni(&rs) * (i + 1)); int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp; } pi = 0; } a = perm[pi++]; }
                else { if (commit < 0) commit = am; a = commit; }
            } else if (policy == 1) a = am;
            else {
                if (hleft == 0 && fpos >= nf) {
                    focus = am; int b = blk[focus], n = size[b], kk = kd < n ? kd : n; nf = kk - 1; fpos = 0;
                    int h = m;
                    if (!holdfix && kd > 1) { h = m - kd + 1; if (h < hmin) h = hmin; int g = (int)ceil(rho * nfocus[focus]); if (g > h) h = g; }
                    hleft = h; nfocus[focus] += h;
                    if (filler == 1) { int c0 = rot[b], got = 0; for (int s = 0; got < nf; s++) { int i = memb[b * KM + (c0 + s) % n]; if (i != focus) plan[got++] = i; } rot[b] = (rot[b] + 1) % n; }
                    else { char used[KM] = {0}; for (int g = 0; g < nf; g++) { int bx = -1; double bb = -1e300; for (int s = 0; s < n; s++) { int i = memb[b * KM + s]; if (i != focus && !used[s] && idx[i] > bb) { bb = idx[i]; bx = s; } } used[bx] = 1; plan[g] = memb[b * KM + bx]; } }
                }
                if (hleft > 0) { a = focus; hleft--; } else { a = plan[fpos++]; nfill += 1; }
            }
            double x = uni(&rs) < M[a] ? 1.0 : 0.0; reg += best - M[a]; nplay[a] += 1;
            for (int g = 0; g < deg[a]; g++) {
                int j = adjj[a * DM + g], s = adjs[a * DM + g];
                if (pc[j * KM + s]++ == 0) pd[j]++;
                pn[j]++; ps[j] += x;
                int kk = kd < size[j] ? kd : size[j];
                if (pd[j] >= kk && pn[j] >= m) {
                    Ev *e = &Q[qt]; e->tvis = t + D + 1; e->j = j; e->dn = pn[j]; e->dS = ps[j]; memcpy(e->c, pc + j * KM, KM * sizeof(int));
                    qt = (qt + 1) % cap; memset(pc + j * KM, 0, KM * sizeof(int)); pn[j] = 0; pd[j] = 0; ps[j] = 0;
                }
            }
        }
        out_diag[sd * 3] = nfill / T; out_diag[sd * 3 + 1] = nwin; out_diag[sd * 3 + 2] = maxwin;
    }
    free(deg); free(blk); free(slot); free(adjj); free(adjs); free(fill); free(Q); free(ps); free(Spub); free(npub); free(pc); free(pn); free(pd);
    free(Vb); free(rb); free(estb); free(varb); free(estf); free(varf); free(VN); free(W); free(rN); free(nplay); free(nrel); free(nfocus); free(ninfo); free(nsolve); free(tie); free(idx); free(perm); free(rot); free(plan);
    return 0;
}
