// CoACD's bundled OpenVDB uses its bundled oneTBB, independent of OMP_NUM_THREADS.
// Link to that exact CoACD library so this controls the same TBB registry.
#include <oneapi/tbb/global_control.h>

namespace {
tbb::global_control limit(tbb::global_control::max_allowed_parallelism, 1);
}

extern "C" unsigned long comob_coacd_parallelism() {
    return tbb::global_control::active_value(tbb::global_control::max_allowed_parallelism);
}
