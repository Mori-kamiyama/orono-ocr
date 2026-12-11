// fast_det.expand_masks back end: small-component removal + kaede_pse.cpp's PSE + per-label boxes.
// Build: c++ -O3 -shared -fPIC turbo/native/fast_pse.cpp -o turbo/lib/fast_pse.so
#include <cstdint>
#include <vector>

// labels: (h*w) int32 from cv2.connectedComponents (values 0..n-1), modified in place.
// boxes:  (n*4) int32 out: y0, y1 (exclusive), x0, x1 (exclusive); y0 = -1 for labels absent
//         after growth (same set and order as scipy.ndimage.find_objects).
extern "C" void pse_full(const uint8_t* masks, int32_t* labels, int k, int h, int w,
                         int n_labels, int min_area, int32_t* boxes) {
  const int n = h * w;
  if (min_area > 1) {
    std::vector<int64_t> area(n_labels, 0);
    for (int i = 0; i < n; ++i) ++area[labels[i]];
    std::vector<int32_t> lut(n_labels);
    for (int l = 0; l < n_labels; ++l) lut[l] = (l > 0 && area[l] < min_area) ? 0 : l;
    for (int i = 0; i < n; ++i) labels[i] = lut[labels[i]];
  }
  // Identical to kaede_pse.cpp (same queue order -> same tie-breaking).
  for (int s = k - 2; s >= 0; --s) {
    std::vector<int> q; q.reserve(n);
    for (int i = 0; i < n; ++i) if (labels[i] > 0) q.push_back(i);
    for (std::size_t j = 0; j < q.size(); ++j) {
      int i = q[j], x = i % w, y = i / w;
      int next[4] = {i - w, i + w, i - 1, i + 1};
      bool ok[4] = {y > 0, y < h - 1, x > 0, x < w - 1};
      for (int a = 0; a < 4; ++a) {
        int p = next[a];
        if (ok[a] && labels[p] == 0 && masks[s * n + p]) { labels[p] = labels[i]; q.push_back(p); }
      }
    }
  }
  for (int l = 0; l < n_labels; ++l) { boxes[4*l] = -1; boxes[4*l+1] = 0; boxes[4*l+2] = w; boxes[4*l+3] = 0; }
  for (int y = 0, i = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x, ++i) {
      int l = labels[i];
      if (l <= 0) continue;
      int32_t* b = boxes + 4 * l;
      if (b[0] < 0) b[0] = y;
      b[1] = y + 1;
      if (x < b[2]) b[2] = x;
      if (x + 1 > b[3]) b[3] = x + 1;
    }
  }
}
