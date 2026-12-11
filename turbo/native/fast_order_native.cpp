// Exact C version of order_features._corridor_intervening_counts (numpy O(N^3) in 64-row chunks).
// Build WITHOUT floating-point contraction so every multiply/add rounds like numpy's separate ufuncs:
//   c++ -O3 -ffp-contract=off -shared -fPIC turbo/native/fast_order_native.cpp -o turbo/lib/fast_order_native.so
// (never -ffast-math; -march=native is fine together with -ffp-contract=off).
// The inner k loop is branch-free so the compiler can vectorise it. (An x-sorted bounding-box
// pruning variant was tried: exact too, but only ~20% faster on page-like layouts.)
#include <cmath>
#include <cstdint>

extern "C" void corridor_counts(const double* centers, const double* thick, int64_t n, double median, float* out) {
  if (n <= 2) {
    for (int64_t t = 0; t < n * n; ++t) out[t] = 0.f;
    return;
  }
  const double near = 1.5 * median;
  for (int64_t i = 0; i < n; ++i) {
    const double cix = centers[2 * i], ciy = centers[2 * i + 1];
    for (int64_t j = 0; j < n; ++j) {
      // seg = centers[j] - ci; dist2 = sum(seg * seg); dist = sqrt(maximum(dist2, 1e-9)); unit = seg / dist
      const double sx = centers[2 * j] - cix, sy = centers[2 * j + 1] - ciy;
      const double sxx = sx * sx, syy = sy * sy;
      const double dist2 = sxx + syy;
      const double dist = std::sqrt(dist2 > 1e-9 ? dist2 : 1e-9);
      if (!(dist > near)) { out[i * n + j] = 0.f; continue; }
      const double ux = sx / dist, uy = sy / dist;
      const double nuy = -uy;
      // radii = maximum(maximum(t_i, t_j), median); margin = 0.5 * t_k; lo = maximum(0.08 * dist, margin)
      double radius = thick[i] > thick[j] ? thick[i] : thick[j];
      radius = radius > median ? radius : median;
      const double m08 = 0.08 * dist;
      int64_t count = 0;
      for (int64_t k = 0; k < n; ++k) {
        // rel = centers[k] - ci; proj = sum(rel * unit); perp = |rel_x * (-unit_y) + rel_y * unit_x|
        const double rx = centers[2 * k] - cix, ry = centers[2 * k + 1] - ciy;
        const double a = rx * ux, b = ry * uy;
        const double proj = a + b;
        const double c = rx * nuy, d = ry * ux;
        const double perp = std::fabs(c + d);
        const double margin = 0.5 * thick[k];
        const double lo = m08 > margin ? m08 : margin;
        const double hi = dist - lo;
        count += (proj > lo) & (proj < hi) & (perp < radius) & (k != i) & (k != j);
      }
      out[i * n + j] = static_cast<float>(count);
    }
  }
}
