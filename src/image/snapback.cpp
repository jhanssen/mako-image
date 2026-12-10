#include "image/snapback.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>

namespace mako::image {

namespace {

// Separable Gaussian blur of a float image (the kernel 8 sigma + 1 wide, odd; edges reflected without the edge pixel).
std::vector<float> gaussian_blur(const std::vector<float>& x, uint32_t w, uint32_t h, float sigma)
{
    const int n = int(std::lround(sigma * 8 + 1)) | 1, r = n / 2;
    std::vector<float> k(static_cast<size_t>(n));
    double sum = 0;
    std::vector<double> kd(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double t = i - r;
        kd[size_t(i)] = std::exp(-0.5 / (double(sigma) * sigma) * t * t);
        sum += kd[size_t(i)];
    }
    for (int i = 0; i < n; ++i)
        k[size_t(i)] = float(kd[size_t(i)] / sum);
    auto reflect = [](int i, int len) {
        while (i < 0 || i >= len)
            i = i < 0 ? -i : 2 * len - 2 - i;
        return i;
    };
    std::vector<float> mid(x.size()), out(x.size());
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t c = 0; c < w; ++c) {
            float s = 0;
            for (int i = 0; i < n; ++i)
                s += k[size_t(i)] * x[uint64_t(y) * w + uint32_t(reflect(int(c) + i - r, int(w)))];
            mid[uint64_t(y) * w + c] = s;
        }
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t c = 0; c < w; ++c) {
            float s = 0;
            for (int i = 0; i < n; ++i)
                s += k[size_t(i)] * mid[uint64_t(reflect(int(y) + i - r, int(h))) * w + c];
            out[uint64_t(y) * w + c] = s;
        }
    return out;
}

// Each nonzero pixel's distance to the nearest zero one: the 5x5 chamfer approximation of the Euclidean distance
// (steps 1, 1.4 and 2.1969, in 16-bit fixed point), as image libraries compute it.
std::vector<float> distance(const std::vector<uint8_t>& src, uint32_t w, uint32_t h)
{
    constexpr unsigned kHv = 65536, kDiag = 91750, kLong = 143976, kInit = INT_MAX;
    const int B = 2, stride = int(w) + 2 * B;
    std::vector<unsigned> t(size_t(stride) * (h + 2 * B), kInit);
    auto at = [&](int y, int x) -> unsigned& { return t[size_t(y + B) * stride + size_t(x + B)]; };
    for (int y = 0; y < int(h); ++y)
        for (int x = 0; x < int(w); ++x) {
            if (!src[uint64_t(y) * w + x]) {
                at(y, x) = 0;
                continue;
            }
            unsigned m = at(y - 2, x - 1) + kLong;
            m = std::min({m, at(y - 2, x + 1) + kLong, at(y - 1, x - 2) + kLong, at(y - 1, x - 1) + kDiag,
                          at(y - 1, x) + kHv, at(y - 1, x + 1) + kDiag, at(y - 1, x + 2) + kLong, at(y, x - 1) + kHv});
            at(y, x) = m;
        }
    std::vector<float> d(uint64_t(w) * h);
    for (int y = int(h) - 1; y >= 0; --y)
        for (int x = int(w) - 1; x >= 0; --x) {
            unsigned m = at(y, x);
            if (m > kHv) {
                m = std::min({m, at(y + 2, x + 1) + kLong, at(y + 2, x - 1) + kLong, at(y + 1, x + 2) + kLong,
                              at(y + 1, x + 1) + kDiag, at(y + 1, x) + kHv, at(y + 1, x - 1) + kDiag,
                              at(y + 1, x - 2) + kLong, at(y, x + 1) + kHv});
                at(y, x) = m;
            }
            d[uint64_t(y) * w + x] = float(m) * (1.0f / 65536.0f);
        }
    return d;
}

// The binary image dilated by an ellipse inscribed in a k x k square (k odd).
std::vector<uint8_t> dilate_ellipse(const std::vector<uint8_t>& src, uint32_t w, uint32_t h, int k)
{
    const int r = k / 2;
    std::vector<int> half(static_cast<size_t>(k)); // each kernel row's reach either side of the centre
    for (int i = 0; i < k; ++i) {
        const int dy = i - r;
        half[size_t(i)] = int(std::lround(r * std::sqrt(double(r * r - dy * dy) / (double(r) * r))));
    }
    // Per row, a prefix count, to test any set pixel in [x - dx, x + dx].
    std::vector<uint32_t> pre(uint64_t(w + 1) * h);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
            pre[uint64_t(y) * (w + 1) + x + 1] = pre[uint64_t(y) * (w + 1) + x] + (src[uint64_t(y) * w + x] != 0);
    std::vector<uint8_t> out(src.size());
    for (int y = 0; y < int(h); ++y)
        for (int x = 0; x < int(w); ++x) {
            uint8_t v = 0;
            for (int i = 0; i < k && !v; ++i) {
                const int sy = y + i - r;
                if (sy < 0 || sy >= int(h))
                    continue;
                const int x0 = std::max(0, x - half[size_t(i)]), x1 = std::min(int(w), x + half[size_t(i)] + 1);
                const uint32_t* p = pre.data() + uint64_t(sy) * (w + 1);
                v = p[x1] > p[x0];
            }
            out[uint64_t(y) * w + x] = v;
        }
    return out;
}

// sRGB in [0, 1] to CIE Lab (D65) and back, as image libraries convert float images.
void to_lab(const float* rgb, float* lab)
{
    auto lin = [](float v) {
        v = std::clamp(v, 0.0f, 1.0f);
        return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
    };
    const float r = lin(rgb[0]), g = lin(rgb[1]), b = lin(rgb[2]);
    const float X = (0.412453f * r + 0.357580f * g + 0.180423f * b) / 0.950456f;
    const float Y = 0.212671f * r + 0.715160f * g + 0.072169f * b;
    const float Z = (0.019334f * r + 0.119193f * g + 0.950227f * b) / 1.088754f;
    auto f = [](float t) { return t > 0.008856f ? std::cbrt(t) : 7.787f * t + 16.0f / 116.0f; };
    const float fx = f(X), fy = f(Y), fz = f(Z);
    lab[0] = Y > 0.008856f ? 116.0f * fy - 16.0f : 903.3f * Y;
    lab[1] = 500.0f * (fx - fy);
    lab[2] = 200.0f * (fy - fz);
}

void from_lab(const float* lab, float* rgb)
{
    float y, fy;
    if (lab[0] <= 0.008856f * 903.3f) {
        y = lab[0] / 903.3f;
        fy = 7.787f * y + 16.0f / 116.0f;
    } else {
        fy = (lab[0] + 16.0f) / 116.0f;
        y = fy * fy * fy;
    }
    auto inv = [](float t) {
        return t <= 7.787f * 0.008856f + 16.0f / 116.0f ? (t - 16.0f / 116.0f) / 7.787f : t * t * t;
    };
    const float x = inv(lab[1] / 500.0f + fy) * 0.950456f, z = inv(fy - lab[2] / 200.0f) * 1.088754f;
    const float lin[3] = {3.240479f * x - 1.53715f * y - 0.498535f * z, -0.969256f * x + 1.875991f * y + 0.041556f * z,
                          0.055648f * x - 0.204043f * y + 1.057311f * z};
    for (int c = 0; c < 3; ++c) {
        const float v = std::clamp(lin[c], 0.0f, 1.0f);
        rgb[c] = v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
    }
}

} // namespace

std::vector<uint8_t> snapback(std::span<const uint8_t> out8, std::span<const uint8_t> ref8, uint32_t w, uint32_t h,
                              const Snapback& s)
{
    const uint64_t n = uint64_t(w) * h;
    if (out8.size() != n * 3 || ref8.size() != n * 3)
        throw std::runtime_error("snapback: both images RGB [h][w][3] of one size");
    std::vector<float> d(n);
    for (uint64_t p = 0; p < n; ++p) {
        float sum = 0;
        for (int c = 0; c < 3; ++c)
            sum += std::abs(float(out8[p * 3 + c]) - float(ref8[p * 3 + c]));
        d[p] = sum / 3.0f;
    }
    if (s.blur > 0)
        d = gaussian_blur(d, w, h, s.blur);
    std::vector<uint8_t> core(n), outside(n);
    bool any = false;
    for (uint64_t p = 0; p < n; ++p) {
        core[p] = d[p] >= s.threshold;
        outside[p] = !core[p];
        any |= core[p] != 0;
    }
    // The blend weight: 1 on a change, easing to 0 over `feather` pixels away from it.
    std::vector<float> a(n);
    if (s.feather > 0) {
        const auto dist = distance(outside, w, h);
        for (uint64_t p = 0; p < n; ++p) {
            const float v = std::clamp(1.0f - dist[p] / s.feather, 0.0f, 1.0f);
            a[p] = v * v * (3.0f - 2.0f * v);
        }
    } else {
        for (uint64_t p = 0; p < n; ++p)
            a[p] = core[p];
    }
    std::vector<float> out(n * 3);
    for (uint64_t i = 0; i < n * 3; ++i)
        out[i] = out8[i];
    if (any) {
        const int k = 2 * std::max(int(std::lround(s.feather)), 1) + 1;
        const auto grown = dilate_ellipse(core, w, h, k);
        uint64_t ring = 0;
        double so[3] = {}, sr[3] = {};
        std::vector<float> lab_out(n * 3);
        for (uint64_t p = 0; p < n; ++p) {
            float rgb[3];
            for (int c = 0; c < 3; ++c)
                rgb[c] = float(out8[p * 3 + c]) / 255.0f;
            to_lab(rgb, &lab_out[p * 3]);
            if (grown[p] && !core[p]) {
                float lr[3];
                for (int c = 0; c < 3; ++c)
                    rgb[c] = float(ref8[p * 3 + c]) / 255.0f;
                to_lab(rgb, lr);
                for (int c = 0; c < 3; ++c) {
                    so[c] += lab_out[p * 3 + c];
                    sr[c] += lr[c];
                }
                ++ring;
            }
        }
        // The result's colours moved by how they differ from the reference's around the changes.
        if (ring > 50) {
            float shift[3];
            for (int c = 0; c < 3; ++c)
                shift[c] = float(sr[c] / double(ring) - so[c] / double(ring));
            for (uint64_t p = 0; p < n; ++p) {
                float lab[3], rgb[3];
                for (int c = 0; c < 3; ++c)
                    lab[c] = lab_out[p * 3 + c] + shift[c];
                from_lab(lab, rgb);
                for (int c = 0; c < 3; ++c)
                    out[p * 3 + c] = std::round(std::clamp(rgb[c], 0.0f, 1.0f) * 255.0f);
            }
        }
    }
    std::vector<uint8_t> res(n * 3);
    for (uint64_t p = 0; p < n; ++p)
        for (int c = 0; c < 3; ++c) {
            const float v = float(ref8[p * 3 + c]) * (1.0f - a[p]) + out[p * 3 + c] * a[p];
            res[p * 3 + c] = uint8_t(std::clamp(v, 0.0f, 255.0f)); // truncated, as the reference's
        }
    return res;
}

} // namespace mako::image
