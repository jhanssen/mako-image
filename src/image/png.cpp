#include "image/png.hpp"

#include <ImageIO/ImageIO.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <numbers>
#include <stdexcept>
#include <thread>

namespace mako::image {

namespace {

template <typename T> struct Cf {
    T ref = nullptr;
    explicit Cf(T r) : ref(r) {}
    ~Cf()
    {
        if (ref)
            CFRelease(ref);
    }
    Cf(const Cf&) = delete;
    Cf& operator=(const Cf&) = delete;
    Cf(Cf&& o) noexcept : ref(o.ref) { o.ref = nullptr; }
};

uint32_t crc32(const uint8_t* p, size_t n, uint32_t c = 0xFFFFFFFFu)
{
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t v = i;
            for (int k = 0; k < 8; ++k)
                v = v & 1 ? 0xEDB88320u ^ (v >> 1) : v >> 1;
            t[i] = v;
        }
        return t;
    }();
    for (size_t i = 0; i < n; ++i)
        c = table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return c;
}

// An iTXt chunk: keyword, uncompressed, no language, UTF-8 text.
std::vector<uint8_t> itxt(const std::string& key, const std::string& text)
{
    std::vector<uint8_t> data(key.begin(), key.end());
    for (uint8_t b : {0, 0, 0, 0, 0})
        data.push_back(b);
    data.insert(data.end(), text.begin(), text.end());
    std::vector<uint8_t> chunk;
    const uint32_t n = uint32_t(data.size());
    for (int s = 24; s >= 0; s -= 8)
        chunk.push_back(uint8_t(n >> s));
    const size_t type = chunk.size();
    for (char c : std::string("iTXt"))
        chunk.push_back(uint8_t(c));
    chunk.insert(chunk.end(), data.begin(), data.end());
    const uint32_t crc = ~crc32(chunk.data() + type, chunk.size() - type);
    for (int s = 24; s >= 0; s -= 8)
        chunk.push_back(uint8_t(crc >> s));
    return chunk;
}

std::string json_string(const std::string& s)
{
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\')
            o += {'\\', char(c)};
        else if (c == '\n')
            o += "\\n";
        else if (c < 0x20)
            o += std::format("\\u{:04x}", c);
        else
            o += char(c);
    }
    return o + "\"";
}

} // namespace

std::vector<uint8_t> with_provenance(std::vector<uint8_t> png, const Provenance& p)
{
    // IEND: the last 12 bytes (length 0, type, CRC).
    if (png.size() < 20 || std::memcmp(png.data() + png.size() - 8, "IEND", 4) != 0)
        throw std::runtime_error("with_provenance: not a PNG ending in IEND");
    std::string params = p.prompt;
    if (p.negative)
        params += "\nNegative prompt: " + *p.negative;
    params += std::format("\nSteps: {}, Sampler: {}, CFG scale: {:g}, Seed: {}, Size: {}x{}, Model: {}", p.steps,
                          p.sampler == "euler_a" ? "Euler a" : p.sampler == "er_sde"      ? "ER-SDE"
                          : p.sampler == "data_space" ? "Data-space"
                                                      : "Euler", p.guidance, p.seed, p.width, p.height,
                          p.model);
    if (p.strength)
        params += std::format(", Denoising strength: {:g}", *p.strength);
    if (p.color_end)
        params += std::format(", Control color end: {:g}", *p.color_end);
    if (p.depth_end)
        params += std::format(", Control depth end: {:g}", *p.depth_end);
    if (p.canvas)
        params += std::format(", Canvas: {}x{}", p.canvas->first, p.canvas->second);
    if (p.references)
        params += std::format(", References: {}", p.references);
    if (p.snapback)
        params += ", Snapback: on";
    if (p.magic_prompt)
        params += p.magic_lora == "both" ? ", Magic prompt: on"
                                         : std::format(", Magic prompt: on, Magic prompt LoRA: {}", p.magic_lora);
    if (p.upscale)
        params += std::format(", Hires upscale: {:g}, Hires upscaler: {}", p.upscale->scale, p.upscale->model);
    std::string loras;
    for (const auto& l : p.loras)
        loras += std::format("{}{{\"name\":{},\"scale\":{:g}{}}}", loras.empty() ? "" : ",", json_string(l.name),
                             l.scale, l.merge ? std::format(",\"merge\":{}", *l.merge) : "");
    if (!p.loras.empty()) {
        params += ", Lora: ";
        for (size_t i = 0; i < p.loras.size(); ++i)
            params += std::format("{}{}:{:g}{}", i ? " " : "", p.loras[i].name, p.loras[i].scale,
                                  !p.loras[i].merge ? "" : *p.loras[i].merge ? ":merge" : ":unmerged");
    }
    std::string skip;
    for (uint32_t b : p.skip_blocks)
        skip += std::format("{}{}", skip.empty() ? "" : ",", b);
    const std::string json = std::format(
        "{{\"prompt\":{},\"negative_prompt\":{},\"model\":{},\"steps\":{},\"guidance\":{:g},\"sampler\":{},"
        "\"seed\":{},\"width\":{},\"height\":{},\"loras\":[{}]{}{}{}{}{}{}{}{}{}{}}}",
        json_string(p.prompt), p.negative ? json_string(*p.negative) : "null", json_string(p.model), p.steps,
        p.guidance, json_string(p.sampler), p.seed, p.width, p.height, loras,
        skip.empty() ? "" : std::format(",\"skip_blocks\":[{}]", skip),
        p.strength ? std::format(",\"strength\":{:g}", *p.strength) : "",
        p.color_end ? std::format(",\"control_color_end\":{:g}", *p.color_end) : "",
        p.depth_end ? std::format(",\"control_depth_end\":{:g}", *p.depth_end) : "",
        p.canvas ? std::format(",\"canvas\":\"{}x{}\"", p.canvas->first, p.canvas->second) : "",
        p.references ? std::format(",\"references\":{}", p.references) : "",
        p.snapback ? ",\"snapback\":true" : "",
        p.magic_prompt ? std::format(",\"magic_prompt\":{}", json_string(*p.magic_prompt)) : "",
        p.magic_prompt && p.magic_lora != "both" ? std::format(",\"magic_prompt_lora\":{}", json_string(p.magic_lora))
                                                 : "",
        p.upscale ? std::format(",\"upscale\":{{\"model\":{},\"scale\":{:g}}}", json_string(p.upscale->model),
                                p.upscale->scale)
                  : "");
    std::vector<uint8_t> chunks = itxt("parameters", params);
    const auto m = itxt("mako", json);
    chunks.insert(chunks.end(), m.begin(), m.end());
    png.insert(png.end() - 12, chunks.begin(), chunks.end());
    return png;
}

std::vector<uint8_t> to_rgba8(std::span<const float> rgba)
{
    std::vector<uint8_t> out(rgba.size());
    for (size_t i = 0; i < rgba.size(); ++i) {
        const float v = std::fmin(std::fmax(rgba[i] * 0.5f + 0.5f, 0.0f), 1.0f);
        out[i] = uint8_t(std::nearbyint(v * 255.0f));
    }
    return out;
}

std::vector<uint8_t> encode_png(std::span<const uint8_t> rgba8, uint32_t width, uint32_t height, bool rgb, bool jpeg)
{
    rgb = rgb || jpeg;
    if (rgba8.size() != size_t(width) * height * 4)
        throw std::runtime_error("encode_png: not width x height RGBA");
    std::vector<uint8_t> px(rgba8.begin(), rgba8.end());
    if (rgb)
        for (size_t i = 3; i < px.size(); i += 4)
            px[i] = 255;
    Cf<CGColorSpaceRef> cs(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
    Cf<CFDataRef> data(CFDataCreate(nullptr, px.data(), CFIndex(px.size())));
    Cf<CGDataProviderRef> prov(CGDataProviderCreateWithCFData(data.ref));
    const CGBitmapInfo info = rgb ? CGBitmapInfo(kCGImageAlphaNoneSkipLast) : CGBitmapInfo(kCGImageAlphaLast);
    Cf<CGImageRef> img(CGImageCreate(width, height, 8, 32, size_t(width) * 4, cs.ref, info, prov.ref, nullptr, false,
                                     kCGRenderingIntentDefault));
    Cf<CFMutableDataRef> out(CFDataCreateMutable(nullptr, 0));
    Cf<CGImageDestinationRef> dst(
        CGImageDestinationCreateWithData(out.ref, jpeg ? CFSTR("public.jpeg") : CFSTR("public.png"), 1, nullptr));
    if (!img.ref || !dst.ref)
        throw std::runtime_error("encode_png: ImageIO could not set up the image");
    const float quality = 0.92f;
    Cf<CFNumberRef> q(CFNumberCreate(nullptr, kCFNumberFloatType, &quality));
    const void* keys[] = {kCGImageDestinationLossyCompressionQuality};
    const void* values[] = {q.ref};
    Cf<CFDictionaryRef> props(CFDictionaryCreate(nullptr, keys, values, 1, &kCFTypeDictionaryKeyCallBacks,
                                                 &kCFTypeDictionaryValueCallBacks));
    CGImageDestinationAddImage(dst.ref, img.ref, jpeg ? props.ref : nullptr);
    if (!CGImageDestinationFinalize(dst.ref))
        throw std::runtime_error("encode_png: ImageIO could not write the PNG");
    const auto* p = CFDataGetBytePtr(out.ref);
    return std::vector<uint8_t>(p, p + CFDataGetLength(out.ref));
}

namespace {

Cf<CGImageRef> oriented(std::span<const uint8_t> data)
{
    Cf<CFDataRef> d(CFDataCreate(nullptr, data.data(), CFIndex(data.size())));
    Cf<CGImageSourceRef> src(CGImageSourceCreateWithData(d.ref, nullptr));
    if (!src.ref || CGImageSourceGetCount(src.ref) < 1)
        throw std::runtime_error("not an image ImageIO reads");
    Cf<CFDictionaryRef> props(CGImageSourceCopyPropertiesAtIndex(src.ref, 0, nullptr));
    int64_t w = 0, h = 0;
    if (props.ref) {
        if (auto n = CFNumberRef(CFDictionaryGetValue(props.ref, kCGImagePropertyPixelWidth)))
            CFNumberGetValue(n, kCFNumberSInt64Type, &w);
        if (auto n = CFNumberRef(CFDictionaryGetValue(props.ref, kCGImagePropertyPixelHeight)))
            CFNumberGetValue(n, kCFNumberSInt64Type, &h);
    }
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384)
        throw std::runtime_error(std::format("an image of {}x{} pixels (at most 16384 a side)", w, h));
    // A thumbnail at full size applies the orientation the file records.
    const int64_t side = std::max(w, h);
    Cf<CFNumberRef> max(CFNumberCreate(nullptr, kCFNumberSInt64Type, &side));
    const void* keys[] = {kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform,
                          kCGImageSourceThumbnailMaxPixelSize};
    const void* values[] = {kCFBooleanTrue, kCFBooleanTrue, max.ref};
    Cf<CFDictionaryRef> opts(CFDictionaryCreate(nullptr, keys, values, 3, &kCFTypeDictionaryKeyCallBacks,
                                                &kCFTypeDictionaryValueCallBacks));
    Cf<CGImageRef> img(CGImageSourceCreateThumbnailAtIndex(src.ref, 0, opts.ref));
    if (!img.ref)
        throw std::runtime_error("ImageIO could not decode the image");
    return img;
}

} // namespace

std::pair<uint32_t, uint32_t> image_size(std::span<const uint8_t> data)
{
    const auto img = oriented(data);
    return {uint32_t(CGImageGetWidth(img.ref)), uint32_t(CGImageGetHeight(img.ref))};
}

std::vector<float> decode_image(std::span<const uint8_t> data, uint32_t width, uint32_t height)
{
    const auto img = oriented(data);
    const double iw = double(CGImageGetWidth(img.ref)), ih = double(CGImageGetHeight(img.ref));
    std::vector<uint8_t> px(size_t(width) * height * 4);
    Cf<CGColorSpaceRef> cs(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
    Cf<CGContextRef> ctx(CGBitmapContextCreate(px.data(), width, height, 8, size_t(width) * 4, cs.ref,
                                               CGBitmapInfo(kCGImageAlphaPremultipliedLast)));
    if (!ctx.ref)
        throw std::runtime_error("decode_image: no bitmap context");
    CGContextSetRGBFillColor(ctx.ref, 1, 1, 1, 1);
    CGContextFillRect(ctx.ref, CGRectMake(0, 0, width, height));
    CGContextSetInterpolationQuality(ctx.ref, kCGInterpolationHigh);
    const double s = std::max(width / iw, height / ih);
    CGContextDrawImage(ctx.ref, CGRectMake((width - iw * s) / 2, (height - ih * s) / 2, iw * s, ih * s), img.ref);
    std::vector<float> out(px.size());
    for (size_t i = 0; i < px.size(); ++i)
        out[i] = i % 4 == 3 ? 1.0f : px[i] / 127.5f - 1.0f;
    return out;
}

std::vector<float> decode_image_rgb(std::span<const uint8_t> data)
{
    Cf<CFDataRef> d(CFDataCreate(nullptr, data.data(), CFIndex(data.size())));
    Cf<CGImageSourceRef> src(CGImageSourceCreateWithData(d.ref, nullptr));
    if (!src.ref || CGImageSourceGetCount(src.ref) < 1)
        throw std::runtime_error("not an image ImageIO reads");
    int32_t orientation = 1;
    {
        Cf<CFDictionaryRef> props(CGImageSourceCopyPropertiesAtIndex(src.ref, 0, nullptr));
        if (props.ref)
            if (auto n = CFNumberRef(CFDictionaryGetValue(props.ref, kCGImagePropertyOrientation)))
                CFNumberGetValue(n, kCFNumberSInt32Type, &orientation);
    }
    // The decoded pixels as stored, where they are 8-bit RGB or grey with alpha unassociated (or none) in memory order.
    if (orientation == 1) {
        Cf<CGImageRef> img(CGImageSourceCreateImageAtIndex(src.ref, 0, nullptr));
        if (!img.ref)
            throw std::runtime_error("ImageIO could not decode the image");
        const size_t w = CGImageGetWidth(img.ref), h = CGImageGetHeight(img.ref), bpp = CGImageGetBitsPerPixel(img.ref);
        const CGImageAlphaInfo alpha = CGImageGetAlphaInfo(img.ref);
        const uint32_t order = CGImageGetBitmapInfo(img.ref) & kCGBitmapByteOrderMask;
        const auto model = CGColorSpaceGetModel(CGImageGetColorSpace(img.ref));
        const bool gray = model == kCGColorSpaceModelMonochrome;
        const size_t channels = gray ? 1 : 3; // grey: its one value in each of R, G and B
        const bool none = alpha == kCGImageAlphaNone && bpp == 8 * channels;
        const bool last = alpha == kCGImageAlphaLast || alpha == kCGImageAlphaNoneSkipLast || none;
        const bool first = alpha == kCGImageAlphaFirst || alpha == kCGImageAlphaNoneSkipFirst;
        const bool sized = none || bpp == 8 * (channels + 1);
        if (w <= 16384 && h <= 16384 && (gray || model == kCGColorSpaceModelRGB) &&
            CGImageGetBitsPerComponent(img.ref) == 8 && sized && (last || first) &&
            (order == kCGBitmapByteOrderDefault || (!gray && order == kCGBitmapByteOrder32Big))) {
            Cf<CFDataRef> raw(CGDataProviderCopyData(CGImageGetDataProvider(img.ref)));
            const size_t row = CGImageGetBytesPerRow(img.ref), step = bpp / 8, c0 = first ? 1 : 0;
            if (raw.ref && size_t(CFDataGetLength(raw.ref)) >= row * (h - 1) + w * step) {
                const uint8_t* p = CFDataGetBytePtr(raw.ref);
                std::vector<float> out(w * h * 4, 1.0f);
                for (size_t y = 0; y < h; ++y)
                    for (size_t x = 0; x < w; ++x)
                        for (size_t c = 0; c < 3; ++c)
                            out[(y * w + x) * 4 + c] = p[y * row + x * step + c0 + (gray ? 0 : c)] / 127.5f - 1.0f;
                return out;
            }
        }
    }
    // Otherwise drawn (oriented) without a background and divided by its alpha: a fully transparent pixel's colour
    // is lost there (black).
    const auto img = oriented(data);
    const size_t w = CGImageGetWidth(img.ref), h = CGImageGetHeight(img.ref);
    std::vector<uint8_t> px(w * h * 4);
    Cf<CGColorSpaceRef> cs(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
    Cf<CGContextRef> ctx(CGBitmapContextCreate(px.data(), w, h, 8, w * 4, cs.ref,
                                               CGBitmapInfo(kCGImageAlphaPremultipliedLast)));
    if (!ctx.ref)
        throw std::runtime_error("decode_image_rgb: no bitmap context");
    CGContextDrawImage(ctx.ref, CGRectMake(0, 0, double(w), double(h)), img.ref);
    std::vector<float> out(px.size(), 1.0f);
    for (size_t p = 0; p < w * h; ++p) {
        const float a = px[p * 4 + 3];
        for (size_t c = 0; c < 3; ++c)
            out[p * 4 + c] = (a > 0 ? std::min(255.0f, std::round(px[p * 4 + c] * 255.0f / a)) : 0.0f) / 127.5f - 1.0f;
    }
    return out;
}

namespace {

// One output position's taps along a source axis: the first source index and the weights (summing to 1).
struct Taps {
    uint32_t i0 = 0;
    std::vector<float> w;
};

// Lanczos (3 lobes) or bicubic (a = -0.5) taps of each of `dst` output positions over `src` source ones, the filter
// widened by the ratio when shrinking.
std::vector<Taps> resample_taps(uint32_t src, uint32_t dst, bool bicubic)
{
    const double scale = double(src) / dst, widen = std::max(scale, 1.0), support = (bicubic ? 2.0 : 3.0) * widen;
    std::vector<Taps> out(dst);
    for (uint32_t o = 0; o < dst; ++o) {
        const double centre = (o + 0.5) * scale;
        const int i0 = std::max(0, int(std::floor(centre - support + 0.5)));
        const int i1 = std::min(int(src), int(std::floor(centre + support + 0.5)));
        Taps& t = out[o];
        t.i0 = uint32_t(i0);
        t.w.resize(size_t(std::max(0, i1 - i0)));
        double sum = 0;
        for (int i = i0; i < i1; ++i) {
            const double x = (i + 0.5 - centre) / widen;
            double v = 0;
            if (bicubic) {
                constexpr double a = -0.5;
                const double ax = std::abs(x);
                v = ax < 1 ? ((a + 2) * ax - (a + 3)) * ax * ax + 1 : ax < 2 ? (((ax - 5) * ax + 8) * ax - 4) * a : 0;
            } else if (x == 0)
                v = 1;
            else if (std::abs(x) < 3)
                v = 3 * std::sin(std::numbers::pi * x) * std::sin(std::numbers::pi * x / 3) /
                    (std::numbers::pi * std::numbers::pi * x * x);
            t.w[size_t(i - i0)] = float(v);
            sum += v;
        }
        for (float& v : t.w)
            v = float(v / sum);
    }
    return out;
}

// Rows [0, rows) split over the hardware's threads.
void over_rows(uint32_t rows, const std::function<void(uint32_t, uint32_t)>& f)
{
    const uint32_t n = std::min(rows, std::max(1u, std::thread::hardware_concurrency()));
    std::vector<std::jthread> threads;
    for (uint32_t t = 0; t < n; ++t)
        threads.emplace_back([&, t] { f(rows * t / n, rows * (t + 1) / n); });
}

// Across, then down; levels8: each pass's values rounded to the 8-bit levels of [-1, 1], as an 8-bit image keeps
// them.
std::vector<float> resample(std::span<const float> rgba, uint32_t w, uint32_t h, uint32_t W, uint32_t H, bool bicubic,
                            bool levels8)
{
    if (rgba.size() != uint64_t(w) * h * 4)
        throw std::runtime_error("resize_image: the image must be RGBA [h][w][4]");
    if (!W || !H)
        throw std::runtime_error("resize_image: the size must be at least 1x1");
    auto level = [&](float v) {
        return levels8 ? std::round(std::clamp((v + 1.0f) * 127.5f, 0.0f, 255.0f)) / 127.5f - 1.0f : v;
    };
    const auto xs = resample_taps(w, W, bicubic), ys = resample_taps(h, H, bicubic);
    std::vector<float> mid(uint64_t(W) * h * 4); // resampled across
    over_rows(h, [&](uint32_t y0, uint32_t y1) {
        for (uint32_t y = y0; y < y1; ++y)
            for (uint32_t x = 0; x < W; ++x) {
                const Taps& t = xs[x];
                float acc[4] = {0, 0, 0, 0};
                for (size_t i = 0; i < t.w.size(); ++i)
                    for (uint32_t ch = 0; ch < 4; ++ch)
                        acc[ch] += t.w[i] * rgba[(uint64_t(y) * w + t.i0 + i) * 4 + ch];
                for (uint32_t ch = 0; ch < 4; ++ch)
                    mid[(uint64_t(y) * W + x) * 4 + ch] = level(acc[ch]);
            }
    });
    std::vector<float> out(uint64_t(W) * H * 4); // then down
    over_rows(H, [&](uint32_t y0, uint32_t y1) {
        for (uint32_t y = y0; y < y1; ++y) {
            const Taps& t = ys[y];
            for (uint32_t x = 0; x < W; ++x) {
                float acc[4] = {0, 0, 0, 0};
                for (size_t i = 0; i < t.w.size(); ++i)
                    for (uint32_t ch = 0; ch < 4; ++ch)
                        acc[ch] += t.w[i] * mid[(uint64_t(t.i0 + i) * W + x) * 4 + ch];
                for (uint32_t ch = 0; ch < 4; ++ch)
                    out[(uint64_t(y) * W + x) * 4 + ch] = level(acc[ch]);
            }
        }
    });
    return out;
}

} // namespace

std::vector<float> resize_image(std::span<const float> rgba, uint32_t w, uint32_t h, uint32_t W, uint32_t H)
{
    return resample(rgba, w, h, W, H, false, false);
}

std::vector<float> resize_bicubic(std::span<const float> rgba, uint32_t w, uint32_t h, uint32_t W, uint32_t H)
{
    return resample(rgba, w, h, W, H, true, true);
}

std::pair<uint32_t, uint32_t> start_size(uint32_t w, uint32_t h)
{
    const double s = std::min(1.0, std::sqrt(1024.0 * 1024.0 / (double(w) * h)));
    auto side = [&](uint32_t v) { return std::max(256u, uint32_t(std::lround(v * s / 32.0)) * 32); };
    return {side(w), side(h)};
}

void write_file(const std::string& path, std::span<const uint8_t> data)
{
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
    if (!f)
        throw std::runtime_error("cannot write " + path);
}

} // namespace mako::image
