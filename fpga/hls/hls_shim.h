// Minimal stand-ins for the Vitis HLS headers so the core compiles and C-simulates with plain
// g++ (no Xilinx tools installed). With Vitis HLS the real headers are used instead.
//
// Only what snn_core uses is provided: hls::stream<T> (FIFO with read/write/empty/size) and an
// AXI-Stream word with TDATA (32 bit) + TLAST. The datapath itself uses fixed-width C++
// integers (int8_t/int32_t/int64_t) with explicit saturation (sat_bits) and rounding (rsr), so
// its results do not depend on ap_int/ap_fixed semantics; for synthesis the widths in
// snn_core.h (WIDTH table) are the ap_int<N> widths to substitute.
#pragma once
#include <cstdint>

#if defined(__SYNTHESIS__) || defined(SNN_USE_VITIS_HEADERS)
#include <ap_int.h>
#include <hls_stream.h>
struct axis_word {
    ap_uint<32> data;
    ap_uint<1> last;
};
#else
#include <deque>
#include <stdexcept>
namespace hls {
template <typename T>
class stream {
   public:
    void write(const T& v) { q_.push_back(v); }
    T read() {
        if (q_.empty()) throw std::runtime_error("hls::stream read from empty stream");
        T v = q_.front();
        q_.pop_front();
        return v;
    }
    bool empty() const { return q_.empty(); }
    std::size_t size() const { return q_.size(); }

   private:
    std::deque<T> q_;
};
}  // namespace hls
struct axis_word {
    uint32_t data;
    uint32_t last;
};
#endif
