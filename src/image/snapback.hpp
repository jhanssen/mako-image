#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace mako::image {

// An edit's result with the pixels it did not change restored from the image it edited: where the two differ by less
// than `threshold` levels (the channels' mean difference, blurred with a Gaussian of `blur` pixels), the reference;
// within `feather` pixels of a change, a smooth blend into the result; the result's colours shifted (in Lab) by how
// it differs from the reference on a ring `feather` pixels around the changes. 8-bit RGB [h][w][3], the same size.
struct Snapback {
    float threshold = 15, blur = 8, feather = 60;
};
std::vector<uint8_t> snapback(std::span<const uint8_t> out, std::span<const uint8_t> ref, uint32_t w, uint32_t h,
                              const Snapback& s = {});

} // namespace mako::image
