# DA-QR versus the longitudinal ALD method (Gupta): complete simulation study in one file
#
#   source("daqr_study.R")
#   res <- run_study(n_reps = 100, sample_sizes = c(1000, 2000, 5000), workers = 11)
#   res$selection_summary        # TPR, FNR, TNR, FPR by method, n, quantile and grade
#   res$heldout_summary          # check loss and calibration of withheld scores
#   Also in study_results/: LaTeX selection tables and boxplots (pdf, png) per sample size
#
# Data      Supplement S7.1 design with the S1 scale (section 1)
# DA-QR     one normal L-LLLS fit, then the decision analysis on the centered quantiles of
#           each grade and quantile (S1, S2); held-out correction S5.3
# Gupta     a separate longitudinal ALD fit per quantile, grade-specific coefficients with
#           LASSO priors, student effect estimated from all grades (S6); a predictor is
#           selected when its 95% HPD interval excludes zero
# Held-out  one random grade withheld per student; both methods refitted to the other two
#
# Speed: both MCMC samplers are C++ and use one core each; every fit is a separate parallel
# job. No draws x students matrix is ever formed: student-level quantities are summed as
# they are drawn, and the decision analysis uses (P+1) x (P+1) cross-products only.
#
# Needs: Rcpp, RcppArmadillo (and a C++ compiler), QRSubsets, leaps, ggplot2,
#        rstan (diagnostics only)

# ===========================================================================
# 1. Data
# ===========================================================================
#   y_ig = mu_ig + a_i + eps_ig,  a_i ~ N(0, sigma_a^2),  eps_ig ~ N(0, sigma_ig^2)
#   mu_ig = alpha + gamma^g + x_i' gamma,   sigma_ig = sigma exp{(xi^g + x_i' xi) / 2}
#   x_i ~ N(0, I);  sigma^2 = gamma'gamma / snr
simulate_lllls <- function(n, seed, p = 20, p_signal = 6,
                           gamma = rep(c(2, 0), c(p_signal, p - p_signal)),
                           xi = rep(c(0.05, 0), c(p_signal, p - p_signal)),
                           alpha = 450, gamma_g = c(-2, 0, 2), xi_g = c(-0.05, 0, 0.05),
                           sigma_a = 10, snr = 0.5) {
  set.seed(seed)
  G <- length(gamma_g); sigma <- sqrt(sum(gamma^2) / snr)
  X <- matrix(rnorm(n * p), n, p, dimnames = list(NULL, paste0("x", seq_len(p))))
  a <- rnorm(n, 0, sigma_a)
  mu  <- alpha + outer(drop(X %*% gamma), gamma_g, "+")
  sig <- sigma * exp(outer(drop(X %*% xi), xi_g, "+") / 2)
  list(X = X, Y = mu + a + matrix(rnorm(n * G), n, G) * sig,
       truth = list(mu = mu, sigma_ig = sig, a = a, sigma_a = sigma_a,
                    active = gamma != 0 | xi != 0))
}

# The same rep and n always give the same dataset, whatever else is run
data_seed <- function(rep, n) as.integer(rep + 1000 * (n - 1000))

# ===========================================================================
# 2. C++ samplers
# ===========================================================================
STUDY_CPP <- r"---(
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <cstdint>
using namespace arma;

// Random numbers: xoshiro256++, seeded from R so that set.seed() controls it
struct Rng {
  uint64_t s[4]; double spare; bool has;
  Rng() : has(false) {
    uint64_t x = (uint64_t)(unif_rand() * 4294967296.0) << 32 | (uint64_t)(unif_rand() * 4294967296.0);
    for (int i = 0; i < 4; ++i) {
      uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
      s[i] = z ^ (z >> 31);
    }
  }
  static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  inline double unif() {                               // in (0, 1)
    uint64_t r = rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return ((r >> 11) + 0.5) * 1.1102230246251565e-16;
  }
  inline double norm() {
    if (has) { has = false; return spare; }
    double u, v, q;
    do { u = 2 * unif() - 1; v = 2 * unif() - 1; q = u * u + v * v; } while (q >= 1 || q == 0);
    q = std::sqrt(-2 * std::log(q) / q);
    spare = v * q; has = true;
    return u * q;
  }
  double gamma(double shape) {                         // rate 1, shape >= 1
    double d = shape - 1.0 / 3, c = 1 / std::sqrt(9 * d);
    for (;;) {
      double x = norm(), v = 1 + c * x;
      if (v <= 0) continue;
      v = v * v * v;
      if (std::log(unif()) < 0.5 * x * x + d - d * v + d * std::log(v)) return d * v;
    }
  }
  // GIG(1/2, chi, zeta): density prop. to x^(-1/2) exp{-(chi/x + zeta*x)/2}
  inline double gig_half(double chi, double zeta) {
    double m = std::sqrt(std::max(chi, 1e-300) / zeta), e = norm();
    double z = e * e / (2 * zeta), big = m + z + std::sqrt(z * (2 * m + z));
    return unif() * (big + m) <= big ? big : m * (m / big);
  }
};

// For each weight vector q: out[q] = sum_i W(q, i) c_i c_i' (lower triangle, row-major),
// c_i = column i of Ct. Four students at a time; nothing of size n is stored.
static void weighted_cross(const mat& Ct, const mat& W, std::vector<double>& out) {
  const int K = Ct.n_rows, n = Ct.n_cols, Q = W.n_rows;
  std::fill(out.begin(), out.end(), 0.0);
  int i = 0;
  for (; i + 3 < n; i += 4) {
    const double *c0 = Ct.colptr(i), *c1 = c0 + K, *c2 = c1 + K, *c3 = c2 + K;
    const double *w0 = W.colptr(i), *w1 = w0 + Q, *w2 = w1 + Q, *w3 = w2 + Q;
    for (int q = 0; q < Q; ++q) for (int j = 0; j < K; ++j) {
      const double t0 = w0[q] * c0[j], t1 = w1[q] * c1[j], t2 = w2[q] * c2[j], t3 = w3[q] * c3[j];
      double* o = &out[(q * K + j) * K];
      for (int k = 0; k <= j; ++k) o[k] += t0 * c0[k] + t1 * c1[k] + t2 * c2[k] + t3 * c3[k];
    }
  }
  for (; i < n; ++i) {
    const double* c = Ct.colptr(i);
    for (int q = 0; q < Q; ++q) for (int j = 0; j < K; ++j) {
      const double t = W(q, i) * c[j];
      double* o = &out[(q * K + j) * K];
      for (int k = 0; k <= j; ++k) o[k] += t * c[k];
    }
  }
}

// Draw from N(P^{-1} h, P^{-1})
static vec draw_normal(const mat& P, const vec& h, Rng& rng) {
  mat L = chol(P, "lower");
  vec e = solve(trimatl(L), h);
  for (uword k = 0; k < e.n_elem; ++k) e[k] += rng.norm();
  return solve(trimatu(L.t()), e);
}

// ---- Gupta: blocked Gibbs sampler of S6.3 -------------------------------------------
// Y: n x G, centered at the prior mean of the intercepts; O: 1 = observed, 0 = withheld
// B: (P+1) x G starting values (row 1 = intercepts); Q0: prior precision of the intercepts
// [[Rcpp::export]]
Rcpp::List gupta_gibbs(const mat& Y, const mat& O, const mat& X, mat B, vec a, double va, double s,
                       const mat& Q0, double tau, int burn, int keep, int thin) {
  Rng rng;
  const int n = Y.n_rows, G = Y.n_cols, P = X.n_cols, K = P + 1, D = K * G, nG = G * (G + 1) / 2;
  const double kappa = (1 - 2 * tau) / (tau * (1 - tau)), psi2 = 2 / (tau * (1 - tau)), N = accu(O);
  const mat C = join_rows(ones<vec>(n), X), Ct = C.t();
  mat omega(P, G, fill::ones), v(n, G, fill::zeros), w(n, G), z(n, G), M = C * B;
  mat W(nG, n), E(n, G), Prec(D, D), h(K, G), out_B(keep, D);
  vec a_sum(n, fill::zeros), V(n), b(D);
  std::vector<double> cr(nG * K * K);
  double lambda2 = 1;

  for (int it = 1; it <= (burn + keep) * thin; ++it) {
    if (it % 500 == 0) Rcpp::checkUserInterrupt();

    // Step 1: latent ALD variables
    const double zeta = (kappa * kappa / psi2 + 2) / s, sp = s * psi2;
    for (int g = 0; g < G; ++g) for (int i = 0; i < n; ++i) {
      if (O(i, g) == 0) { w(i, g) = 0; z(i, g) = 0; continue; }
      const double e = Y(i, g) - M(i, g) - a[i];
      v(i, g) = rng.gig_half(e * e / sp, zeta);
      z(i, g) = Y(i, g) - kappa * v(i, g);
      w(i, g) = 1 / (sp * v(i, g));
    }

    // Step 2: coefficients with a_i integrated out, then a_i. The weights are the centered
    // cross-products of S6.3, arranged so that large w do not cancel.
    for (int i = 0; i < n; ++i) {
      double sw = 0;
      for (int g = 0; g < G; ++g) sw += w(i, g);
      V[i] = 1 / (1 / va + sw);
      for (int g = 0, c = 0; g < G; ++g) {
        double r = z(i, g) / va, rest = 1 / va;
        for (int l = 0; l < G; ++l) if (l != g) {
          r += w(i, l) * (z(i, g) - z(i, l)); rest += w(i, l);
        }
        const double wv = w(i, g) * V[i];
        E(i, g) = wv * r;
        for (int l = 0; l <= g; ++l) W(c++, i) = wv * (l == g ? rest : -w(i, l));
      }
    }
    weighted_cross(Ct, W, cr);
    for (int g = 0, q = 0; g < G; ++g) for (int l = 0; l <= g; ++l, ++q)
      for (int j = 0; j < K; ++j) for (int k = 0; k <= j; ++k) {
        const double x = cr[(q * K + j) * K + k];
        Prec(g * K + j, l * K + k) = x; Prec(g * K + k, l * K + j) = x;
        Prec(l * K + k, g * K + j) = x; Prec(l * K + j, g * K + k) = x;
      }
    for (int g = 0; g < G; ++g) {
      for (int l = 0; l < G; ++l) Prec(g * K, l * K) += Q0(g, l);
      for (int j = 0; j < P; ++j) Prec(g * K + 1 + j, g * K + 1 + j) += 1 / omega(j, g);
    }
    h = Ct * E;
    b = draw_normal(Prec, vectorise(h), rng);
    B = reshape(b, K, G);
    M = C * B;
    for (int i = 0; i < n; ++i) {
      double m = 0;
      for (int g = 0; g < G; ++g) m += w(i, g) * (z(i, g) - M(i, g));
      a[i] = V[i] * m + std::sqrt(V[i]) * rng.norm();
    }

    // Step 3: shrinkage
    for (int g = 0; g < G; ++g) for (int j = 0; j < P; ++j)
      omega(j, g) = rng.gig_half(B(j + 1, g) * B(j + 1, g), lambda2);
    lambda2 = rng.gamma(2.0 + G * P) / (2 + accu(omega) / 2);

    // Step 4: variance of the random intercepts
    va = (100 + dot(a, a) / 2) / rng.gamma(2 + n / 2.0);

    // Step 5: ALD scale
    double ss = 0;
    for (int g = 0; g < G; ++g) for (int i = 0; i < n; ++i) if (O(i, g) != 0) {
      const double r = z(i, g) - M(i, g) - a[i];
      ss += v(i, g) + r * r / (2 * psi2 * v(i, g));
    }
    s = (0.5 + ss) / rng.gamma(0.5 + 1.5 * N);

    if (it > burn * thin && it % thin == 0) { out_B.row(it / thin - burn - 1) = b.t(); a_sum += a; }
  }
  return Rcpp::List::create(Rcpp::_["b"] = out_B, Rcpp::_["a_hat"] = a_sum / keep);
}

// ---- L-LLLS: MCMC for the normal model of S1 ------------------------------------------
// Univariate slice sampler (Neal 2003, stepping out)
template <class F> static double slice1(double x, F f, double w, Rng& rng) {
  const double y = f(x) + std::log(rng.unif());
  double L = x - w * rng.unif(), U = L + w;
  while (f(L) > y) L -= w;
  while (f(U) > y) U += w;
  for (;;) {
    const double x1 = L + (U - L) * rng.unif();
    if (f(x1) > y) return x1;
    if (x1 < x) L = x1; else U = x1;
  }
}

// Location b = (alpha + gamma^g, gamma); scale z = (log sigma, xi^g, xi); lsa = log sigma_a
// Returns draws of: intercepts, slopes, log sigma + xi^g / 2, xi, sigma_a
// [[Rcpp::export]]
mat lllls_gibbs(const mat& Y, const mat& O, const mat& X, vec b, vec a, vec z, double lsa,
                int warmup, int keep, int thin) {
  Rng rng;
  const int n = Y.n_rows, G = Y.n_cols, P = X.n_cols, K = P + 1, D = G + P;
  const mat Ct = join_rows(ones<vec>(n), X).t(), Xt = X.t();
  double lvg = 0, lvx = std::log(0.02), step = 0.8;
  std::vector<double> cr(K * K);

  // Expected information for z (each score contributes 2 for its log scale)
  mat info(1 + D, 1 + D, fill::zeros);
  {
    mat nobs = sum(O, 1).t();                            // 1 x n
    weighted_cross(Ct, nobs, cr);
    info(0, 0) = 2 * accu(O);
    for (int j = 0; j < P; ++j) {
      info(0, 1 + G + j) = info(1 + G + j, 0) = cr[(j + 1) * K];
      for (int k = 0; k <= j; ++k) info(1 + G + j, 1 + G + k) = info(1 + G + k, 1 + G + j) = cr[(j + 1) * K + k + 1] / 2;
    }
    mat XO = Xt * O;
    for (int g = 0; g < G; ++g) {
      info(0, 1 + g) = info(1 + g, 0) = accu(O.col(g));
      info(1 + g, 1 + g) = accu(O.col(g)) / 2;
      for (int j = 0; j < P; ++j) info(1 + g, 1 + G + j) = info(1 + G + j, 1 + g) = XO(j, g) / 2;
    }
  }
  const vec xo = Xt * vec(sum(O, 1));                    // for the sum of log scales
  const rowvec no = sum(O, 0);

  mat R2(n, G), W(n, G), WX(n, G), XW(P, G), Wd(1, n), E(n, G), Prec(D, D), out(keep, 2 * D + 1);
  vec eta(n), r(n), sc(n), rhs(D);

  // Log posterior of z and its gradient, given squared residuals R2 (0 where not observed)
  auto post = [&](const vec& z, double vx, vec& gr) {
    const vec xi = z.tail(P);
    eta = X * xi;
    for (int i = 0; i < n; ++i) eta[i] = std::exp(-eta[i]);
    double lp = -z[0] * accu(no) - dot(xo, xi) / 2;
    gr.zeros(1 + D);
    sc.zeros();
    for (int g = 0; g < G; ++g) {
      const double c = std::exp(-2 * z[0] - z[1 + g]);
      double sg = 0;
      const double *q = R2.colptr(g), *o = O.colptr(g);
      for (int i = 0; i < n; ++i) { const double e = q[i] * c * eta[i]; sg += e; sc[i] += e - o[i]; }
      lp -= z[1 + g] * no[g] / 2 + sg / 2;
      gr[1 + g] = (sg - no[g]) / 2 - z[1 + g] / vx;
      gr[0] += sg - no[g];
    }
    lp -= (dot(z, z) - z[0] * z[0]) / (2 * vx) + z[0] / 2 + std::exp(-z[0]) / 2;
    gr[0] += -0.5 + std::exp(-z[0]) / 2;
    gr.tail(P) = Xt * sc / 2 - xi / vx;
    return lp;
  };
  // log V, V = prior variance of df effects with sum of squares ss, V^2 ~ Half-Cauchy(0, A)
  auto draw_ltau = [&](double lv, double ss, double df, double A) {
    return slice1(lv, [&](double l) {
      return -df / 2 * l - ss * std::exp(-l) / 2 + 2 * l - std::log1p(std::exp(4 * l) / (A * A)); }, 0.5, rng);
  };

  vec g0, g1, e(1 + D);
  for (int it = 1; it <= (warmup + keep) * thin; ++it) {
    if (it % 500 == 0) Rcpp::checkUserInterrupt();

    // (sigma, xi): preconditioned Langevin Metropolis step
    vec xb = X * b.tail(P);
    for (int g = 0; g < G; ++g) for (int i = 0; i < n; ++i) {
      const double u = Y(i, g) - b[g] - xb[i] - a[i];
      R2(i, g) = O(i, g) * u * u;
    }
    const double vx = std::exp(lvx);
    mat H = info;
    H(0, 0) += 0.1; for (int j = 1; j <= D; ++j) H(j, j) += 1 / vx;
    const mat U = chol(H);
    auto drift = [&](const vec& gr) -> vec {
      return step * step / 2 * solve(trimatu(U), vec(solve(trimatl(U.t()), gr))); };
    const double lp0 = post(z, vx, g0);
    for (int j = 0; j <= D; ++j) e[j] = rng.norm();
    const vec z1 = z + drift(g0) + step * solve(trimatu(U), e);
    const double lp1 = post(z1, vx, g1);
    bool ok = false;
    if (std::isfinite(lp1)) {
      const vec back = U * (z - z1 - drift(g1));
      ok = std::log(rng.unif()) < lp1 - lp0 + dot(e, e) / 2 - dot(back, back) / (2 * step * step);
    }
    if (ok) z = z1;
    if (it <= warmup * thin) step = std::min(2.0, step * std::exp((ok - 0.574) / std::pow(it, 0.6)));

    // Intercepts and slopes with a_i integrated out
    vec xz = X * z.tail(P);
    const double pa = std::exp(-2 * lsa);
    for (int i = 0; i < n; ++i) {
      const double ei = std::exp(-xz[i]);
      double sw = 0, swy = 0;
      for (int g = 0; g < G; ++g) {
        W(i, g) = O(i, g) * ei * std::exp(-2 * z[0] - z[1 + g]);
        sw += W(i, g); swy += W(i, g) * Y(i, g);
      }
      r[i] = 1 / (pa + sw);
      Wd(0, i) = sw * pa * r[i];
      for (int g = 0; g < G; ++g) { WX(i, g) = W(i, g) * pa * r[i]; E(i, g) = W(i, g) * (Y(i, g) - r[i] * swy); }
    }
    weighted_cross(Ct, Wd, cr);
    XW = Xt * WX;
    const double pg = std::exp(-lvg);
    for (int g = 0; g < G; ++g) {
      for (int l = 0; l < G; ++l) {
        double q = 0;
        for (int i = 0; i < n; ++i) q += W(i, g) * W(i, l) * r[i];
        // flat alpha integrated out of the intercept prior: precision (I - J/G) / tau_gamma
        Prec(g, l) = (g == l ? accu(W.col(g)) + pg : 0) - q - pg / G;
      }
      for (int j = 0; j < P; ++j) Prec(g, G + j) = Prec(G + j, g) = XW(j, g);
    }
    for (int j = 0; j < P; ++j) for (int k = 0; k <= j; ++k)
      Prec(G + j, G + k) = Prec(G + k, G + j) = cr[(j + 1) * K + k + 1] + (j == k ? pg : 0);
    rhs.head(G) = sum(E, 0).t(); rhs.tail(P) = Xt * vec(sum(E, 1));
    b = draw_normal(Prec, rhs, rng);

    // Student effects and variance parameters
    xb = X * b.tail(P);
    for (int i = 0; i < n; ++i) {
      double m = 0;
      for (int g = 0; g < G; ++g) m += W(i, g) * (Y(i, g) - b[g] - xb[i]);
      a[i] = r[i] * m + std::sqrt(r[i]) * rng.norm();
    }
    const double ssa = dot(a, a);
    lsa = slice1(lsa, [&](double l) {
      return -(n + 0.5) * l - ssa * std::exp(-2 * l) / 2 - std::exp(-l) / 2; }, 0.1, rng);
    const double mb = mean(b.head(G));
    lvg = draw_ltau(lvg, accu(square(b.head(G) - mb)) + accu(square(b.tail(P))), G - 1 + P, 5);
    lvx = draw_ltau(lvx, dot(z, z) - z[0] * z[0], D, 0.5);

    if (it > warmup * thin && it % thin == 0) {
      const int k = it / thin - warmup - 1;
      for (int j = 0; j < D; ++j) out(k, j) = b[j];
      for (int g = 0; g < G; ++g) out(k, D + g) = z[0] + z[1 + g] / 2;
      for (int j = 0; j < P; ++j) out(k, D + G + j) = z[1 + G + j];
      out(k, 2 * D) = std::exp(lsa);
    }
  }
  return out;
}

// ---- Sums over students or draws needed after the L-LLLS fit ---------------------------
// With e_i = exp(x_i' xi / 2) and sigma_ig = exp(lsig_g) e_i, returns for every draw m
//   XtE(m, .) = (1, X)' e   and   ES(m, g) = e' sbar_g,  sbar_g = posterior mean of sigma_.g
// [[Rcpp::export]]
Rcpp::List scale_sums(const mat& xi, const mat& lsig, const mat& X) {
  const int M = xi.n_rows, n = X.n_rows, P = X.n_cols, G = lsig.n_cols;
  const mat xit = xi.t(), Xt = X.t();
  mat XtE(P + 1, M), ES(M, G), sbar(n, G, fill::zeros);
  for (int pass = 0; pass < 2; ++pass) for (int m = 0; m < M; ++m) {
    vec e = arma::exp(X * xit.col(m) / 2);
    if (pass == 0) {
      XtE(0, m) = accu(e); XtE.col(m).tail(P) = Xt * e;
      for (int g = 0; g < G; ++g) sbar.col(g) += std::exp(lsig(m, g)) / M * e;
    } else for (int g = 0; g < G; ++g) ES(m, g) = dot(e, sbar.col(g));
  }
  return Rcpp::List::create(Rcpp::_["XtE"] = XtE.t(), Rcpp::_["ES"] = ES);
}

// S5.3: posterior means of a_hat_i and of sqrt(sigma_ig*^2 + v_i) - sigma_ig*, given the
// retained scores. out: withheld grade (1-based); draws: columns as in lllls_gibbs
// [[Rcpp::export]]
mat heldout_sums(const mat& draws, const mat& Y, const mat& O, const mat& X, const uvec& out) {
  const int M = draws.n_rows, n = Y.n_rows, G = Y.n_cols, P = X.n_cols, D = G + P;
  mat res(n, 2, fill::zeros);
  for (int m = 0; m < M; ++m) {
    const rowvec d = draws.row(m);
    const vec xb = X * d.subvec(G, D - 1).t(), xz = X * d.subvec(D + G, 2 * D - 1).t();
    const double pa = 1 / (d[2 * D] * d[2 * D]);
    for (int i = 0; i < n; ++i) {
      const double e2 = std::exp(xz[i]);                 // sigma_ig^2 = exp(2 lsig_g) e2
      double sw = 0, swr = 0;
      for (int g = 0; g < G; ++g) if (O(i, g) != 0) {
        const double w = std::exp(-2 * d[D + g]) / e2;
        sw += w; swr += w * (Y(i, g) - d[g] - xb[i]);
      }
      const double v = 1 / (pa + sw), s2 = std::exp(2 * d[D + out[i] - 1]) * e2;
      res(i, 0) += v * swr / M;
      res(i, 1) += (std::sqrt(s2 + v) - std::sqrt(s2)) / M;
    }
  }
  return res;
}
)---"

# Compiles the C++ code once; workers load the compiled result instead of recompiling
compile_cpp <- function() {
  dir <- file.path(tempdir(), "daqr_cpp")
  dir.create(dir, showWarnings = FALSE)
  built <- Rcpp::sourceCpp(code = STUDY_CPP, cacheDir = dir, env = globalenv())
  list.files(built$buildDirectory, "\\.cpp\\.R$", full.names = TRUE)
}

# ===========================================================================
# 3. DA-QR
# ===========================================================================
CENTER <- 450       # subtracted from y while fitting

# Largest split R-hat and smallest bulk effective sample size over the columns of the chains
chain_diagnostics <- function(ch) {
  d <- vapply(seq_len(ncol(ch[[1]])), function(k) {
    x <- vapply(ch, function(z) z[, k], numeric(nrow(ch[[1]])))
    c(rstan::Rhat(x), rstan::ess_bulk(x))
  }, numeric(2))
  c(max_rhat = max(d[1, ]), min_ess = min(d[2, ]))
}

# One normal L-LLLS fit. Y: n x G, NA = withheld. Priors are those of S1 as printed
# (tau is a variance, tau^2 is Half-Cauchy). Intercepts are relative to CENTER.
fit_lllls <- function(Y, X, seed, chains = 2, warmup = 500, keep = 1000, thin = 10) {
  G <- ncol(Y); P <- ncol(X); O <- !is.na(Y); Y <- Y - CENTER; Y0 <- replace(Y, !O, 0)
  ch <- lapply(seq_len(chains), function(k) {
    set.seed(seed + k)
    b <- c(colMeans(Y, na.rm = TRUE), qr.solve(cbind(1, X), rowMeans(Y, na.rm = TRUE))[-1]) +
      rnorm(G + P, sd = 0.1)
    R <- Y - outer(drop(X %*% b[-seq_len(G)]), b[seq_len(G)], "+")
    a <- rowMeans(R, na.rm = TRUE) / 2
    z <- c(log(sd(R - a, na.rm = TRUE)), rnorm(G + P, sd = 0.02))
    lllls_gibbs(Y0, O + 0, X, b, a, z, log(sd(a)), warmup, keep, thin)
  })
  list(draws = do.call(rbind, ch), G = G, P = P, diag = chain_diagnostics(ch))
}

# Decision analysis (S2) for every grade and quantile: (1 + P) x G x tau coefficients of the
# smallest acceptable subset; 0 = not selected.
#
# The centered quantile of draw m is Q_m = X b_m + qnorm(p) sigma_m, and Qhat is its mean. A
# subset with coefficients d is acceptable if Pr(|Q_m - X d|^2 <= |Q_m - Qhat|^2) >= eps_level.
# Expanding the squares leaves only X'X, X'Q_m, Q_m'Qhat and Qhat'Qhat, so the n-vectors Q_m
# are never stored. The subset search likewise needs only the triangular factor of (X, Qhat).
daqr <- function(fit, X, taus, n_best = 10, eps_level = 0.05) {
  G <- fit$G; P <- fit$P; K <- P + 1; d <- fit$draws
  slopes <- d[, G + seq_len(P)]; lsig <- d[, G + P + seq_len(G)]
  sums <- scale_sums(d[, 2 * G + P + seq_len(P)], lsig, X)
  XtX  <- crossprod(cbind(1, X)); R <- chol(XtX)
  out  <- array(0, c(K, G, length(taus)),
                list(c("Intercept", colnames(X)), paste0("g", seq_len(G)), paste0("tau=", taus)))
  for (g in seq_len(G)) {
    B    <- cbind(d[, g], slopes); bbar <- colMeans(B)
    sg   <- exp(lsig[, g])
    XtS  <- sg * sums$XtE                                # X'sigma_m
    StS  <- sg * sums$ES[, g]                            # sigma_m'sigma_bar
    BXX  <- B %*% XtX
    BXS  <- drop(B %*% colMeans(XtS))                    # b_m'X'sigma_bar
    for (t in seq_along(taus)) {
      z    <- qnorm(taus[t])
      XtQ  <- BXX + z * XtS
      XtQh <- colMeans(XtQ)
      QQh  <- drop(XtQ %*% bbar) + z * (BXS + z * StS)   # Q_m'Qhat
      QhQh <- mean(QQh)
      y    <- backsolve(R, XtQh, transpose = TRUE)
      # The search warns when the full model fits exactly, as it does at the median
      cand <- suppressWarnings(QRSubsets::branch_and_bound(
        Q_hat_tau = c(y, sqrt(max(QhQh - sum(y^2), 0))), XX = rbind(R, 0), n_best = n_best))
      coefs <- apply(cand, 1, function(s) {
        b <- numeric(K); b[s] <- solve(XtX[s, s, drop = FALSE], XtQh[s]); b })
      excess <- sweep(-2 * (XtQ %*% coefs - QQh), 2, colSums(coefs * (XtX %*% coefs)) - QhQh, "+")
      prob <- colMeans(excess <= 1e-10 * abs(QhQh))      # tolerance: rounding error only
      size <- rowSums(cand)
      ok   <- which(prob >= eps_level)
      ok   <- ok[size[ok] == min(size[ok])]
      out[, g, t] <- coefs[, ok[which.max(prob[ok])]]
    }
  }
  out[1, , ] <- out[1, , ] + CENTER
  out
}

# Held-out predictions (S16), students x tau. Y has NA for withheld scores.
daqr_heldout <- function(fit, Y, X, out, coefs, taus) {
  O <- !is.na(Y)
  s <- heldout_sums(fit$draws, replace(Y - CENTER, !O, 0), O + 0, X, out)
  vapply(seq_along(taus), function(t)
    rowSums(cbind(1, X) * t(coefs[, , t])[out, ]) + s[, 1] + qnorm(taus[t]) * s[, 2],
    numeric(nrow(X)))
}

# ===========================================================================
# 4. Gupta (S6)
# ===========================================================================
# One quantile. Priors: beta^g_j Laplace(lambda), lambda^2 ~ Ga(2, 2), alpha^1 ~ N(450, 30^2),
# alpha^g - alpha^1 ~ N(0, 10^2), v_a ~ IG(2, 100), s ~ IG(.5, .5).
# Extreme quantiles mix slowly and get longer chains (thin_extreme).
fit_gupta <- function(Y, X, tau, seed, chains = 2, burn = 500, keep = 2000,
                      thin = 3, thin_extreme = 9) {
  G <- ncol(Y); P <- ncol(X); O <- !is.na(Y); Y <- Y - CENTER; Y0 <- replace(Y, !O, 0)
  XX <- cbind(1, X)
  if (min(tau, 1 - tau) < .05) thin <- thin_extreme
  to_ref <- diag(G); to_ref[-1, 1] <- -1                 # reference-grade coding
  Q0 <- crossprod(to_ref, diag(1 / c(30, rep(10, G - 1))^2) %*% to_ref)
  ch <- lapply(seq_len(chains), function(k) {
    set.seed(seed + k)
    B <- vapply(seq_len(G), function(g) qr.solve(XX[O[, g], ], Y[O[, g], g]), numeric(P + 1))
    R <- Y - XX %*% B
    a <- rowMeans(R, na.rm = TRUE) / 2
    B[1, ] <- B[1, ] + apply(R - a, 2, quantile, probs = tau, na.rm = TRUE)
    B <- B + rnorm(length(B), sd = 0.1)
    R <- Y - XX %*% B - a
    gupta_gibbs(Y0, O + 0, X, B, a, var(a), mean(R * (tau - (R < 0)), na.rm = TRUE), Q0, tau,
                burn, keep, thin)
  })
  draws <- do.call(rbind, lapply(ch, `[[`, "b"))
  coefs <- matrix(colMeans(draws), P + 1, G); coefs[1, ] <- coefs[1, ] + CENTER
  list(draws = draws, coefs = coefs, a_hat = rowMeans(vapply(ch, function(z) z$a_hat[, 1], numeric(nrow(Y)))),
       diag = chain_diagnostics(lapply(ch, `[[`, "b")))
}

# P x G logical matrix: does the HPD (shortest) interval of each slope exclude zero?
gupta_select <- function(fit, level = 0.95) {
  excludes0 <- apply(fit$draws, 2, function(x) {
    x <- sort(x); m <- ceiling(level * length(x)); i <- seq_len(length(x) - m + 1)
    k <- which.min(x[i + m - 1] - x[i])
    x[k] > 0 || x[k + m - 1] < 0
  })
  matrix(excludes0, ncol = ncol(fit$coefs))[-1, , drop = FALSE]
}

# ===========================================================================
# 5. The study
# ===========================================================================
check_loss <- function(u, p) u * (p - (u < 0))

# TPR, FNR, TNR, FPR of one selection (P x G) in every grade
selection_rows <- function(sel, active, rep, n, tau, method, diag) {
  TPR <- colMeans(sel[active, , drop = FALSE]); FPR <- colMeans(sel[!active, , drop = FALSE])
  data.frame(rep = rep, n = n, tau = tau, method = method, grade = seq_along(TPR),
             TPR = TPR, FNR = 1 - TPR, TNR = 1 - FPR, FPR = FPR,
             max_rhat = diag[[1]], min_ess = diag[[2]], row.names = NULL)
}

# Check loss and calibration of the withheld scores in every grade
heldout_rows <- function(y, q, out, G, rep, n, tau, method, diag = c(NA, NA)) {
  by_grade <- function(x) as.vector(tapply(x, factor(out, seq_len(G)), mean))
  data.frame(rep = rep, n = n, tau = tau, method = method, grade = seq_len(G),
             check_loss = by_grade(check_loss(y - q, tau)), calibration = by_grade(y <= q),
             max_rhat = diag[[1]], min_ess = diag[[2]])
}

# One parallel job: one fit to one dataset. Returns a few rows of results.
#   part = selection or heldout;  tau = NA for DA-QR (one fit serves all quantiles)
run_job <- function(job, cfg) {
  sim <- simulate_lllls(job$n, data_seed(job$rep, job$n))
  X <- sim$X; Y <- sim$Y; n <- job$n; G <- ncol(Y); tr <- sim$truth
  # MCMC seed: differs between parts, datasets and quantiles
  seed <- 5e8 * (job$part == "heldout") + 1e4 * (job$rep %% 5e4) + 10 * round(990 * max(job$tau, 0, na.rm = TRUE))
  daqr_job <- job$method == "DAQR"

  if (job$part == "selection") {
    if (daqr_job) {
      fit <- do.call(fit_lllls, c(list(Y, X, seed), cfg$mcmc_daqr))
      sel <- abs(daqr(fit, X, cfg$taus_selection)[-1, , , drop = FALSE]) > 1e-8
      return(do.call(rbind, lapply(seq_along(cfg$taus_selection), function(t)
        selection_rows(matrix(sel[, , t], ncol = G), tr$active, job$rep, n,
                       cfg$taus_selection[t], "DAQR", fit$diag))))
    }
    fit <- do.call(fit_gupta, c(list(Y, X, job$tau, seed), cfg$mcmc_gupta))
    return(selection_rows(gupta_select(fit), tr$active, job$rep, n, job$tau, "Gupta", fit$diag))
  }

  # Withhold one random grade per student (same split for both methods)
  set.seed(5e5 + data_seed(job$rep, n))
  out  <- sample.int(G, n, replace = TRUE)
  cell <- cbind(seq_len(n), out)
  y    <- Y[cell]; Y[cell] <- NA
  if (!daqr_job) {
    fit <- do.call(fit_gupta, c(list(Y, X, job$tau, seed), cfg$mcmc_gupta))
    q   <- (cbind(1, X) %*% fit$coefs)[cell] + fit$a_hat # posterior mean plug-in (S17)
    return(heldout_rows(y, q, out, G, job$rep, n, job$tau, "Gupta", fit$diag))
  }
  taus <- cfg$taus_heldout
  fit  <- do.call(fit_lllls, c(list(Y, X, seed), cfg$mcmc_daqr))
  q    <- daqr_heldout(fit, Y, X, out, daqr(fit, X, taus), taus)
  # Truth: quantile of the withheld score given the retained ones at the true parameters
  w  <- replace(1 / tr$sigma_ig^2, cell, 0)
  v  <- 1 / (1 / tr$sigma_a^2 + rowSums(w))
  a0 <- v * rowSums(w * (sim$Y - tr$mu))
  do.call(rbind, lapply(seq_along(taus), function(t) rbind(
    heldout_rows(y, q[, t], out, G, job$rep, n, taus[t], "DAQR", fit$diag),
    heldout_rows(y, tr$mu[cell] + a0 + qnorm(taus[t]) * sqrt(tr$sigma_ig[cell]^2 + v),
                 out, G, job$rep, n, taus[t], "Truth"))))
}

# Means over datasets with SD across datasets and Monte Carlo standard errors
summarize_results <- function(raw, metrics, se_for = metrics) {
  if (is.null(raw)) return(NULL)
  g <- split(raw, list(raw$method, raw$grade, raw$tau, raw$n), drop = TRUE)
  out <- do.call(rbind, lapply(g, function(d) {
    s <- vapply(d[se_for], sd, 0)
    data.frame(d[1, c("n", "tau", "grade", "method")], reps = nrow(d), t(colMeans(d[metrics])),
               t(setNames(s, paste0(se_for, "_sd"))),
               t(setNames(s / sqrt(nrow(d)), paste0(se_for, "_se"))))
  }))
  rownames(out) <- NULL
  out
}

# ===========================================================================
# 6. LaTeX table and figures
# ===========================================================================
METHOD_LABELS <- c(DAQR = "DA-QR", Gupta = "Gupta et al.", Truth = "Truth")

# Variable selection table for one method and sample size, in the layout of Tables S5-S7
# (needs \usepackage{booktabs}): metrics and grades in rows, quantiles in columns
selection_latex <- function(summary, n, method = "Gupta") {
  d <- summary[summary$n == n & summary$method == method, ]
  taus <- sort(unique(d$tau)); grades <- sort(unique(d$grade))
  middle <- grades[ceiling(length(grades) / 2)]          # the metric name goes on this row
  block <- function(m) vapply(grades, function(g) {
    x <- d[d$grade == g, ]
    paste0(if (g == middle) m, " & ", g, " & ",
           paste(sprintf("%.3f", x[[m]][match(taus, x$tau)]), collapse = " & "), " \\\\")
  }, "")
  c("\\begin{table}[htbp]", "\\centering",
    sprintf("\\caption{%sselection metrics across quantile levels for $N=%d$ and $\\sigma_a=10$.}",
            sub("al. ", "al.\\ ", paste0(METHOD_LABELS[[method]], " "), fixed = TRUE), as.integer(n)),
    sprintf("\\label{tab:selection_%s_n%d}", tolower(method), as.integer(n)),
    "\\small",
    paste0("\\begin{tabular}{ll", strrep("c", length(taus)), "}"), "\\toprule",
    paste0("Metric & Grade & ", paste(sprintf("%.2f", taus), collapse = " & "), " \\\\"),
    unlist(lapply(c("TPR", "FNR", "TNR", "FPR"), function(m) c("\\midrule", block(m)))),
    "\\bottomrule", "\\end{tabular}", "\\end{table}")
}

# DA-QR and Gupta in one table for one sample size: as selection_latex(), with the two
# methods on adjacent rows within each grade. summary: columns n, tau, grade, method, TPR, ...
selection_latex_both <- function(summary, n, methods = c("DAQR", "Gupta")) {
  d <- summary[summary$n == n & summary$method %in% methods, ]
  taus <- sort(unique(d$tau)); grades <- sort(unique(d$grade))
  block <- function(m) unlist(lapply(grades, function(g) vapply(methods, function(k) {
    x <- d[d$grade == g & d$method == k, ]
    paste0(if (g == grades[1] && k == methods[1]) m, " & ", if (k == methods[1]) g, " & ",
           METHOD_LABELS[[k]], " & ",
           paste(sprintf("%.3f", x[[m]][match(taus, x$tau)]), collapse = " & "), " \\\\")
  }, "")))
  c("\\begin{table}[htbp]", "\\centering",
    sprintf("\\caption{Selection metrics for DA-QR and Gupta et al.\\ across quantile levels for $N=%d$ and $\\sigma_a=10$.}",
            as.integer(n)),
    sprintf("\\label{tab:selection_both_n%d}", as.integer(n)), "\\small",
    paste0("\\begin{tabular}{lll", strrep("c", length(taus)), "}"), "\\toprule",
    paste0("Metric & Grade & Method & ", paste(sprintf("%.2f", taus), collapse = " & "), " \\\\"),
    unlist(lapply(c("TPR", "FNR", "TNR", "FPR"), function(m) c("\\midrule", block(m)))),
    "\\bottomrule", "\\end{tabular}", "\\end{table}")
}

# Boxplots over datasets for one sample size: grades in rows, quantiles in columns, black
# dot = mean. In the calibration plot the dotted red line marks the target quantile.
heldout_boxplot <- function(heldout, n, metric = c("check_loss", "calibration"),
                            methods = c("DAQR", "Gupta")) {
  metric <- match.arg(metric)
  d <- heldout[heldout$n == n & heldout$method %in% methods, ]
  d$value  <- d[[metric]]
  d$method <- factor(METHOD_LABELS[d$method], rev(METHOD_LABELS[methods]))   # first on top
  target <- unique(d["tau"])
  p <- ggplot2::ggplot(d, ggplot2::aes(x = value, y = method)) +
    ggplot2::geom_boxplot(orientation = "y", width = 0.75, outlier.colour = "grey20")
  if (metric == "calibration")
    p <- p + ggplot2::geom_vline(data = target, ggplot2::aes(xintercept = tau),
                                 colour = "red", linetype = "dotted", linewidth = 1.4)
  p + ggplot2::stat_summary(fun = mean, geom = "point", orientation = "y", size = 1.5) +
    ggplot2::facet_grid(grade ~ tau, scales = "free_x",
                        labeller = ggplot2::labeller(tau = ggplot2::as_labeller(
                          function(t) paste("tau ==", t), ggplot2::label_parsed))) +
    ggplot2::labs(x = c(check_loss = "Check loss", calibration = "Calibration")[[metric]], y = "Method") +
    ggplot2::theme_bw(base_size = 12)
}

# Writes the table (.tex) and both figures (.pdf and .png) for every sample size.
# Also works on saved results: write_outputs(readRDS("study_results/results.rds"), "study_results")
#   plot_methods   add "Truth" to show the best achievable prediction as well
#   table_methods  one table per method; c("DAQR", "Gupta") also writes the DA-QR tables
write_outputs <- function(res, out_dir, plot_methods = c("DAQR", "Gupta"), table_methods = "Gupta") {
  d0 <- unique(res$selection_summary[c("n", "method")])
  d <- d0[d0$method %in% table_methods, ]
  for (k in seq_len(nrow(d)))
    writeLines(selection_latex(res$selection_summary, d$n[k], d$method[k]),
               file.path(out_dir, sprintf("selection_table_%s_n%d.tex", d$method[k], as.integer(d$n[k]))))
  for (n in unique(d0$n)) if (all(c("DAQR", "Gupta") %in% d0$method[d0$n == n]))
    writeLines(selection_latex_both(res$selection_summary, n),
               file.path(out_dir, sprintf("selection_table_both_n%d.tex", as.integer(n))))
  for (n in unique(res$heldout$n)) for (metric in c("check_loss", "calibration")) {
    p <- heldout_boxplot(res$heldout, n, metric, plot_methods)
    for (ext in c("pdf", "png"))
      ggplot2::ggsave(file.path(out_dir, sprintf("%s_boxplot_n%d.%s", metric, as.integer(n), ext)), p,
                      width = 10, height = 1.1 + 0.4 * length(plot_methods) * length(unique(res$heldout$grade)), dpi = 300)
  }
  invisible(NULL)
}

# ===========================================================================
# 7. Run everything
# ===========================================================================
# Runs the whole study.
#   n_reps, sample_sizes   datasets per sample size, and the sample sizes
#   workers                parallel R processes (one core each)
#   parts                  "selection", "heldout" or both
#   selection_methods      drop "DAQR" to run variable selection for Gupta only
#   mcmc_daqr, mcmc_gupta  lists of MCMC settings passed to fit_lllls() and fit_gupta(),
#                          e.g. mcmc_gupta = list(thin_extreme = 20) for longer chains
#   plot_methods           methods shown in the boxplots; add "Truth" for the best achievable
#   out_dir                results, LaTeX tables and figures are written here. progress.rds is updated about once a
#                          minute; rerunning the same call resumes, and raising n_reps or
#                          adding sample sizes only runs what is missing
run_study <- function(n_reps = 100, sample_sizes = c(1000, 2000, 5000),
                      workers = max(1, parallel::detectCores(logical = FALSE) - 2),
                      parts = c("selection", "heldout"),
                      selection_methods = c("DAQR", "Gupta"),
                      taus_selection = c(.01, .10, .25, .50, .75, .90, .99),
                      taus_heldout = c(.01, .50, .99),
                      mcmc_daqr = list(), mcmc_gupta = list(),
                      plot_methods = c("DAQR", "Gupta"), out_dir = "study_results") {
  parts <- match.arg(parts, several.ok = TRUE)
  plot_methods <- match.arg(plot_methods, names(METHOD_LABELS), several.ok = TRUE)
  if (!requireNamespace("ggplot2", quietly = TRUE)) stop("Please install ggplot2 first.")
  selection_methods <- match.arg(selection_methods, several.ok = TRUE)
  cfg <- list(taus_selection = taus_selection, taus_heldout = taus_heldout,
              mcmc_daqr = mcmc_daqr, mcmc_gupta = mcmc_gupta)

  # Jobs, longest first so that workers finish together
  jobs <- rbind(
    if ("selection" %in% parts) rbind(
      if ("Gupta" %in% selection_methods) data.frame(part = "selection", method = "Gupta", tau = taus_selection),
      if ("DAQR" %in% selection_methods) data.frame(part = "selection", method = "DAQR", tau = NA)),
    if ("heldout" %in% parts) rbind(data.frame(part = "heldout", method = "Gupta", tau = taus_heldout),
                                    data.frame(part = "heldout", method = "DAQR", tau = NA)))
  jobs <- merge(jobs, expand.grid(rep = seq_len(n_reps), n = sample_sizes))
  extreme <- !is.na(jobs$tau) & pmin(jobs$tau, 1 - jobs$tau) < .05
  ord  <- order(-jobs$n * ifelse(extreme, 3, 1), jobs$rep)
  jobs <- jobs[ord, ]; extreme <- extreme[ord]
  id <- paste(jobs$part, jobs$method, jobs$tau, jobs$n, jobs$rep, sep = "_")

  # Resume
  dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
  file <- file.path(out_dir, "progress.rds")
  done <- list()
  if (file.exists(file)) {
    old <- readRDS(file)
    if (!identical(old$cfg, cfg))
      stop("'", out_dir, "' holds results with other quantiles or MCMC settings. Use another out_dir.")
    done <- old$done
  }
  todo <- which(!id %in% names(done))
  save_progress <- function() {                          # never leaves a half-written file
    tmp <- paste0(file, ".tmp"); saveRDS(list(cfg = cfg, done = done), tmp); file.rename(tmp, file)
  }

  failed <- character()
  start <- last_save <- proc.time()[[3]]
  if (length(todo)) {
    workers <- min(workers, length(todo))
    message("Compiling, then running ", length(todo), " fits on ", workers, " workers (",
            length(id) - length(todo), " already done)")
    cpp <- compile_cpp()
    cl <- parallel::makePSOCKcluster(workers)
    on.exit(parallel::stopCluster(cl), add = TRUE)
    parallel::clusterExport(cl, c("simulate_lllls", "data_seed", "CENTER", "chain_diagnostics", "fit_lllls",
      "daqr", "daqr_heldout", "fit_gupta", "gupta_select", "check_loss", "selection_rows",
      "heldout_rows", "run_job"), envir = globalenv())
    parallel::clusterCall(cl, function(f) { source(f, local = globalenv()); NULL }, cpp)

    # Hand each worker a new job as soon as it is free
    safe_job <- function(job, cfg) tryCatch(run_job(job, cfg), error = conditionMessage)
    environment(safe_job) <- globalenv()
    send <- function(w, k) parallel:::sendCall(cl[[w]], safe_job, list(as.list(jobs[todo[k], ]), cfg), tag = k)
    work <- jobs$n[todo] * ifelse(extreme[todo], 3, 1)
    for (w in seq_len(workers)) send(w, w)
    nxt <- workers + 1; work_done <- 0; last_msg <- start
    for (i in seq_along(todo)) {
      r <- parallel:::recvOneResult(cl)
      key <- id[todo[r$tag]]
      if (is.data.frame(r$value)) done[[key]] <- r$value else failed[key] <- as.character(r$value)[1]
      if (nxt <= length(todo)) { send(r$node, nxt); nxt <- nxt + 1 }
      now <- proc.time()[[3]]; work_done <- work_done + work[r$tag]
      if (now - last_save > 60) { save_progress(); last_save <- now }
      if (now - last_msg > 60 || i == length(todo)) {
        message(sprintf("%d of %d fits done, %.0f min elapsed, about %.0f min left", i, length(todo),
                        (now - start) / 60, (now - start) / 60 * (sum(work) / work_done - 1)))
        last_msg <- now
      }
    }
    save_progress()
  }
  if (length(failed)) warning(length(failed), " fits failed; rerun the same call to retry them. First: ",
                              names(failed)[1], ": ", failed[1], call. = FALSE)

  got  <- id[id %in% names(done)]
  part <- function(p) { d <- done[got[startsWith(got, p)]]; if (length(d)) `rownames<-`(do.call(rbind, d), NULL) }
  res <- list(selection = part("selection"), heldout = part("heldout"), failed = failed)
  res$selection_summary <- summarize_results(res$selection, c("TPR", "FNR", "TNR", "FPR"), c("TPR", "FPR"))
  res$heldout_summary   <- summarize_results(res$heldout, c("check_loss", "calibration"))
  saveRDS(res, file.path(out_dir, "results.rds"))
  for (s in c("selection_summary", "heldout_summary")) if (!is.null(res[[s]]))
    write.csv(res[[s]], file.path(out_dir, paste0(s, ".csv")), row.names = FALSE)
  write_outputs(res, out_dir, plot_methods)
  message("Results, tables and figures saved in ", normalizePath(out_dir))
  invisible(res)
}
