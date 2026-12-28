// Evaluate the original ordered triangle candidates in strict float64.
// Broad-phase candidates, barycentric tolerance, extrema and tie order are
// supplied/preserved by the Python adapter. Build without fast math or FMA.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

extern "C" int comob_vertical_candidates(
    const double* vertices, std::int64_t vertex_count,
    const std::int64_t* faces, std::int64_t face_count,
    const double* denominators, const double* xy, std::int64_t query_count,
    const std::int64_t* offsets, const std::int64_t* candidates,
    std::int64_t candidate_count, int up, double* heights,
    std::int64_t* selected) {
  if (vertex_count < 0 || face_count < 0 || query_count < 0 || candidate_count < 0
      || offsets[0] != 0 || offsets[query_count] != candidate_count) return 1;
  for (std::int64_t i = 0; i < query_count; ++i) {
    if (offsets[i] < 0 || offsets[i+1] < offsets[i]
        || offsets[i+1] > candidate_count) return 2;
    heights[i] = std::numeric_limits<double>::quiet_NaN(); selected[i] = -1;
    const double x = xy[2*i], y = xy[2*i+1];
    for (std::int64_t j = offsets[i]; j < offsets[i+1]; ++j) {
      const std::int64_t id = candidates[j];
      if (id < 0 || id >= face_count) return 3;
      const auto f = faces + 3*id;
      if (f[0] < 0 || f[1] < 0 || f[2] < 0
          || f[0] >= vertex_count || f[1] >= vertex_count || f[2] >= vertex_count) return 4;
      const double* t0 = vertices + 3*f[0];
      const double* t1 = vertices + 3*f[1];
      const double* t2 = vertices + 3*f[2];
      const double den = denominators ? denominators[id]
        : (t1[1]-t2[1])*(t0[0]-t2[0])+(t2[0]-t1[0])*(t0[1]-t2[1]);
      const double a = ((t1[1]-t2[1])*(x-t2[0])+(t2[0]-t1[0])*(y-t2[1]))/den;
      const double b = ((t2[1]-t0[1])*(x-t2[0])+(t0[0]-t2[0])*(y-t2[1]))/den;
      const double c = 1-a-b;
      if (!(a >= -1e-9 && b >= -1e-9 && c >= -1e-9)) continue;
      const double z = a*t0[2]+b*t1[2]+c*t2[2];
      if (selected[i] < 0 || (std::isnan(z) && !std::isnan(heights[i]))
          || (up ? z < heights[i] : z > heights[i])) {
        heights[i] = z; selected[i] = id;
      }
    }
  }
  return 0;
}
