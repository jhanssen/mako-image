// Ideogram 4.6 against the release's own code (tools/dump_ideogram_ref.py: fp32, the bf16 pipeline's roundings of the
// timestep and the rotary table kept; 256x256).
//   tokens    token ids of the prompts and other strings
//   schedule  the 12 levels' t, bit-equal
//   text      the prompt's 13 tapped hidden states
//   dit       the transformer on the reference's text and latents: step 0's input and block outputs, every step's
//             velocity
//   pipeline  the engine end to end from the reference's noise, against its decoded image
//   refs      two reference pictures as latent rows, and the edit prompt's text features
//   edit      the transformer with the references in the sequence: the first steps' velocities
//   resize    the bicubic resize against PIL's
//   snapback  restoring an edit's unchanged pixels, against the reference's (OpenCV's blur, distance and colour)
//   magic     the magic prompt's brief call (tools/dump_ideogram_magic_ref.py, its files in the same directory): the
//             chat's token ids, and the logits before each of a greedy continuation's tokens, fed the reference's
//   size      an edit with no size given, through the pipeline: its reference a 300x260 PNG with a transparent corner
//             (decoded with the alpha dropped), generated on the grid, resized back and snapped back
//   ideogram_ref_test <model dir> <reference dir> <mode>
#include "image/ideogram.hpp"
#include "image/magic_prompt.hpp"
#include "image/png.hpp"
#include "image/snapback.hpp"
#include "mtl/context.hpp"

#include <glaze/glaze.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <print>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace fs = std::filesystem;
using mako::image::Ideogram;
namespace magic = mako::image::magic;

int failures = 0;

void check(bool ok, const std::string& what)
{
    std::println("  {:4} {}", ok ? "ok" : "FAIL", what);
    failures += !ok;
}

std::string read_file(const fs::path& p)
{
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<float> read_f32(const fs::path& p)
{
    const std::string s = read_file(p);
    if (s.empty())
        throw std::runtime_error("missing " + p.string());
    std::vector<float> v(s.size() / 4);
    std::memcpy(v.data(), s.data(), v.size() * 4);
    return v;
}

std::vector<uint8_t> read_u8(const fs::path& p)
{
    const std::string s = read_file(p);
    if (s.empty())
        throw std::runtime_error("missing " + p.string());
    return {s.begin(), s.end()};
}

// Relative RMS error over everything, and the lowest cosine similarity of a row of `width`.
struct Diff {
    double rel = 0, min_cos = 1;
};
Diff diff(std::span<const float> got, std::span<const float> want, size_t width)
{
    Diff d;
    double e = 0, r = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        e += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
        r += double(want[i]) * want[i];
    }
    d.rel = std::sqrt(e / r);
    for (size_t row = 0; row < want.size() / width; ++row) {
        double gw = 0, gg = 0, ww = 0;
        for (size_t i = row * width; i < (row + 1) * width; ++i) {
            gw += double(got[i]) * want[i];
            gg += double(got[i]) * got[i];
            ww += double(want[i]) * want[i];
        }
        if (gg > 0 && ww > 0)
            d.min_cos = std::min(d.min_cos, gw / std::sqrt(gg * ww));
    }
    return d;
}

void compare(const std::string& what, std::span<const float> got, const std::vector<float>& want, size_t width,
             double tol)
{
    if (got.size() != want.size()) {
        check(false, std::format("{}: {} values, the reference {}", what, got.size(), want.size()));
        return;
    }
    const Diff d = diff(got, want, width);
    check(d.rel < tol, std::format("{}: rel error {:.2e}, lowest row cosine {:.5f} (tolerance {:.0e})", what, d.rel,
                                   d.min_cos, tol));
}

std::vector<int32_t> ids_of(const glz::generic& v)
{
    std::vector<int32_t> out;
    for (const auto& x : v.get_array())
        out.push_back(int32_t(x.get_number()));
    return out;
}

// Rows [n][128] between the transformer's token order and the engine's.
std::vector<float> to_engine(std::span<const float> rows, float sign = 1.0f)
{
    std::vector<float> out(rows.size());
    for (size_t r = 0; r < rows.size() / 128; ++r)
        for (uint32_t j = 0; j < 128; ++j)
            out[r * 128 + Ideogram::engine_index(j)] = sign * rows[r * 128 + j];
    return out;
}

// 8-bit RGB [h][w][3] as RGBA floats in [-1, 1].
std::vector<float> rgba_of(std::span<const uint8_t> rgb)
{
    std::vector<float> out(rgb.size() / 3 * 4, 1.0f);
    for (size_t p = 0; p < rgb.size() / 3; ++p)
        for (int c = 0; c < 3; ++c)
            out[p * 4 + c] = float(rgb[p * 3 + c]) / 127.5f - 1.0f;
    return out;
}

std::vector<float> rgb_of(std::span<const float> rgba)
{
    std::vector<float> out;
    for (size_t p = 0; p < rgba.size() / 4; ++p)
        for (int c = 0; c < 3; ++c)
            out.push_back(rgba[p * 4 + c]);
    return out;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 4 || !fs::exists(fs::path(argv[1]) / "model_index.json") ||
        !fs::exists(fs::path(argv[2]) / "manifest.json")) {
        std::println("model {} or reference {} not found: skipped", argc > 1 ? argv[1] : "", argc > 2 ? argv[2] : "");
        return 77;
    }
    const fs::path model = argv[1], ref = argv[2];
    const std::string mode = argv[3];
    glz::generic m;
    if (glz::read_json(m, read_file(ref / "manifest.json"))) {
        std::println(stderr, "bad manifest");
        return 1;
    }
    std::println("{}", mode);
    const uint32_t size = uint32_t(m["size"].get_number()), lat = size / 16, N = lat * lat;
    if (mode == "resize") {
        const auto& r = m["resize"].get_array();
        const uint32_t w = uint32_t(r[0].get_number()), h = uint32_t(r[1].get_number()), W = uint32_t(r[2].get_number()),
                       H = uint32_t(r[3].get_number());
        const auto got = mako::image::resize_bicubic(rgba_of(read_u8(ref / "resize_src.u8")), w, h, W, H);
        const auto want = read_u8(ref / "resize_dst.u8");
        uint32_t worst = 0, off = 0;
        for (size_t p = 0; p < want.size() / 3; ++p)
            for (int c = 0; c < 3; ++c) {
                const int g = int(std::lround((got[p * 4 + c] + 1.0f) * 127.5f));
                const uint32_t d = uint32_t(std::abs(g - int(want[p * 3 + c])));
                worst = std::max(worst, d);
                off += d > 0;
            }
        // PIL's weights are fixed point (22 bits): a value on a rounding boundary can land one level away.
        check(worst <= 1, std::format("{}x{} -> {}x{}: largest difference {} levels, {} of {} values off", w, h, W, H,
                                      worst, off, want.size()));
        return failures ? 1 : 0;
    }
    if (mode == "snapback") {
        const auto out = read_u8(ref / "snap_out.u8"), base = read_u8(ref / "snap_ref.u8"),
                   want = read_u8(ref / "snap_result.u8");
        const uint32_t w = uint32_t(m["tensors"]["snap_out"].get_array()[1].get_number()),
                       h = uint32_t(m["tensors"]["snap_out"].get_array()[0].get_number());
        const auto got = mako::image::snapback(out, base, w, h);
        uint32_t worst = 0, off = 0, restored = 0;
        for (size_t i = 0; i < want.size(); ++i) {
            const uint32_t d = uint32_t(std::abs(int(got[i]) - int(want[i])));
            worst = std::max(worst, d);
            off += d > 1;
            restored += want[i] == base[i] && want[i] != out[i];
        }
        // The reference's colour conversions interpolate tables and its blur sums in its own order: a level apart
        // where its truncation falls the other way.
        check(worst <= 1,
              std::format("{}x{}: largest difference {} levels, {} of {} values more than 1 off ({} values restored)", w,
                          h, worst, off, want.size(), restored));
        return failures ? 1 : 0;
    }
    mako::mtl::Context ctx;
    Ideogram engine(model.string(), ctx);

    if (mode == "magic") {
        if (!fs::exists(ref / "magic.json")) {
            std::println("no magic.json in {}: skipped", ref.string());
            return 77;
        }
        glz::generic mj;
        if (glz::read_json(mj, read_file(ref / "magic.json"))) {
            std::println(stderr, "bad magic.json");
            return 1;
        }
        const std::string lora = (model / "magic_prompt_lora").string();
        const auto sys = magic::read_system_prompts(lora + "/system_prompts.json");
        const auto ids = engine.tokenizer().encode(magic::chat(sys.brief, mj["user"].get_string()), true);
        check(ids == ids_of(mj["ids"]), std::format("the brief call's {} token ids", ids.size()));
        auto& te = engine.text_encoder();
        te.load_head(lora + "/lm_head.safetensors");
        check(te.load_adapter(lora) == 252, "252 matrices adapted");
        const auto want = ids_of(mj["tokens"]);
        const auto logits = read_f32(ref / "magic_logits.f32");
        const size_t vocab = size_t(mj["vocab"].get_number());
        uint32_t step = 0, same_top = 0;
        double worst = 0;
        te.generate(ids, uint32_t(want.size()), [&](std::span<const float> got, int32_t) -> int32_t {
            const std::span<const float> w(logits.data() + step * vocab, vocab);
            const Diff d = diff(got, w, vocab);
            worst = std::max(worst, d.rel);
            same_top += std::max_element(got.begin(), got.end()) - got.begin() ==
                        std::max_element(w.begin(), w.end()) - w.begin();
            return want[step++];
        }, true);
        check(step == want.size(), std::format("{} steps of {}", step, want.size()));
        check(worst < 0.02, std::format("logits: worst rel error {:.2e} over {} tokens", worst, step));
        check(same_top == step, std::format("the most likely token the reference's at {} of {}", same_top, step));
        // The same with drafted tokens: the rows of a pass that checks them.
        step = same_top = 0;
        worst = 0;
        const uint64_t drafted0 = te.drafted();
        te.generate(ids, uint32_t(want.size()), [&](std::span<const float> got, int32_t) -> int32_t {
            const std::span<const float> w(logits.data() + step * vocab, vocab);
            worst = std::max(worst, diff(got, w, vocab).rel);
            same_top += std::max_element(got.begin(), got.end()) - got.begin() ==
                        std::max_element(w.begin(), w.end()) - w.begin();
            return want[step++];
        }, true, mako::models::QwenText::kMaxDraft);
        check(step == want.size() && te.drafted() > drafted0,
              std::format("drafted: {} steps of {}, {} tokens drafted", step, want.size(), te.drafted() - drafted0));
        check(worst < 0.02, std::format("drafted: logits worst rel error {:.2e}", worst));
        check(same_top == step, std::format("drafted: the most likely token the reference's at {} of {}", same_top, step));
        // Greedy with and without drafts: the same tokens.
        auto greedy = [&](uint32_t draft) {
            return te.generate(ids, 160, [&](std::span<const float> got, int32_t) -> int32_t {
                return int32_t(std::max_element(got.begin(), got.end()) - got.begin());
            }, true, draft);
        };
        const uint64_t d0 = te.drafted(), p0 = te.verify_passes();
        const auto g0 = greedy(0);
        const uint64_t p1 = te.verify_passes();
        const auto g3 = greedy(mako::models::QwenText::kMaxDraft);
        size_t same = 0;
        while (same < std::min(g0.size(), g3.size()) && g0[same] == g3[same])
            ++same;
        check(g0 == g3, std::format("greedy: drafted {} tokens, the same as undrafted for {} of {} ({} passes for {}, "
                                    "{} drafted)",
                                    g3.size(), same, g0.size(), te.verify_passes() - p1, p1 - p0,
                                    te.drafted() - d0));
        // Without the adapter the logits are the plain model's.
        step = 0;
        double plain = 1;
        te.generate(std::span(ids).first(ids.size()), 1, [&](std::span<const float> got, int32_t) -> int32_t {
            plain = diff(got, std::span<const float>(logits.data(), vocab), vocab).rel;
            return -1;
        }, false);
        check(plain > 0.05, std::format("without the adapter the first logits are off the reference's ({:.2e})", plain));
    } else if (mode == "tokens") {
        for (const auto& c : m["token_cases"].get_array()) {
            const std::string text = c["text"].get_string();
            const auto got = engine.tokenizer().encode(text, true);
            const auto want = ids_of(c["ids"]);
            check(got == want, std::format("\"{}\": {} token ids (the reference's {})",
                                           text.size() > 30 ? text.substr(0, 30) + "..." : text, got.size(), want.size()));
        }
        const auto t2i = engine.tokenizer().encode(Ideogram::templated(m["prompt"].get_string(), false), true);
        check(t2i == ids_of(m["t2i_ids"]), "the templated prompt's ids");
        const auto ed = engine.tokenizer().encode(Ideogram::templated(m["edit_prompt"].get_string(), true), true);
        check(ed == ids_of(m["edit_ids"]), "the templated edit prompt's ids (no assistant turn)");
    } else if (mode == "schedule") {
        const auto& want = m["t"].get_array();
        const auto got = Ideogram::schedule(12, uint64_t(size) * size);
        bool same = got.size() == want.size();
        uint32_t off = 0;
        for (size_t i = 0; same && i < got.size(); ++i)
            off += got[i] != float(want[i].get_number());
        check(same && !off, std::format("{} levels' t, {} not bit-equal", got.size(), off));
    } else if (mode == "text") {
        compare("text features (13 taps)", engine.prompt_embeddings(m["prompt"].get_string()),
                read_f32(ref / "t2i_text.f32"), 13 * 4096, 0.01);
    } else if (mode == "dit" || mode == "edit") {
        const bool edit = mode == "edit";
        const std::string p = edit ? "edit" : "t2i";
        if (edit) {
            // The references' rows as the engine makes them (the refs mode checks them).
            std::vector<std::vector<float>> pics;
            Ideogram::Request r;
            for (size_t i = 0; i < m["refs"].get_array().size(); ++i) {
                const auto& wh = m["refs"].get_array()[i].get_array();
                pics.push_back(rgba_of(read_u8(ref / std::format("ref{}.u8", i))));
                r.references.push_back({uint32_t(wh[0].get_number()), uint32_t(wh[1].get_number()), pics.back()});
            }
            engine.set_references(r);
        }
        std::map<std::string, std::vector<float>> probes;
        engine.set_probe([&](const std::string& name, int layer, const float* data, size_t n) {
            probes[layer < 0 ? name : std::format("{}{}", name, layer)] = std::vector<float>(data, data + n);
        });
        engine.begin(read_f32(ref / (p + "_text.f32")), lat, lat);
        const auto sig = engine.sigmas(12, N, std::nullopt);
        const uint32_t steps = edit ? uint32_t(m["edit_steps"].get_number()) : 12;
        for (uint32_t k = 0; k < steps; ++k) {
            probes.clear();
            const auto v = engine.step(to_engine(read_f32(ref / std::format("{}_z{}.f32", p, k))), sig[k]);
            if (k == 0) {
                if (fs::exists(ref / (p + "_input.f32")))
                    compare("step 0: input rows", probes["input"], read_f32(ref / (p + "_input.f32")), 4608, 0.01);
                // By segment: the text rows, the references' and the image's.
                const uint64_t S = read_f32(ref / (p + "_text.f32")).size() / (13 * 4096), T = probes["block0"].size() / 4608,
                               R = T - S - N;
                for (int b : {0, 1, 16, 33}) {
                    const auto got = probes[std::format("block{}", b)];
                    const auto want = read_f32(ref / std::format("{}_block{}.f32", p, b));
                    for (const auto& [name, r0, r1] : {std::tuple{"text", uint64_t(0), S}, std::tuple{"references", S, S + R},
                                                      std::tuple{"image", S + R, T}}) {
                        if (r0 == r1)
                            continue;
                        // The last block's reference rows feed nothing after it and are unstable: the reference's own
                        // bf16 run is 25% off its fp32 one there (a few rows' outlier channel), mako 14%.
                        if (b == 33 && std::string_view(name) == "references")
                            continue;
                        compare(std::format("step 0: block {}, {} rows", b, name),
                                std::span(got).subspan(r0 * 4608, (r1 - r0) * 4608),
                                std::vector<float>(want.begin() + r0 * 4608, want.begin() + r1 * 4608), 4608, 0.03);
                    }
                }
            }
            compare(std::format("step {} (t {:.4f}): velocity", k, 1.0f - sig[k]), v,
                    to_engine(read_f32(ref / std::format("{}_v{}.f32", p, k)), -1.0f), 128, 0.03);
        }
    } else if (mode == "pipeline") {
        Ideogram::Request r;
        r.prompt = m["prompt"].get_string();
        r.width = r.height = size;
        const auto noise = to_engine(read_f32(ref / "t2i_noise.f32"));
        r.noise = noise;
        const auto img = engine.generate(r);
        const auto want_u8 = read_u8(ref / "t2i_image.u8");
        std::vector<float> want(want_u8.size());
        for (size_t i = 0; i < want.size(); ++i)
            want[i] = float(want_u8[i]) / 127.5f - 1.0f;
        compare("the decoded image from the reference's noise", rgb_of(img), want, 3, 0.05);
    } else if (mode == "refs") {
        std::vector<std::vector<float>> pics;
        Ideogram::Request r;
        for (size_t i = 0; i < m["refs"].get_array().size(); ++i) {
            const auto& wh = m["refs"].get_array()[i].get_array();
            pics.push_back(rgba_of(read_u8(ref / std::format("ref{}.u8", i))));
            r.references.push_back({uint32_t(wh[0].get_number()), uint32_t(wh[1].get_number()), pics.back()});
        }
        engine.set_references(r);
        compare("the references' latent rows", engine.reference_rows(), read_f32(ref / "edit_ref_rows.f32"), 512, 0.01);
        compare("the edit prompt's text features", engine.prompt_embeddings(m["edit_prompt"].get_string()),
                read_f32(ref / "edit_text.f32"), 13 * 4096, 0.01);
    } else if (mode == "size") {
        const auto& e = m["size_edit"];
        const auto file = read_u8(ref / "size_ref.png");
        const auto [w, h] = mako::image::image_size(file);
        const auto pic = mako::image::decode_image_rgb(file);
        auto level = [&](size_t i) { return int(std::lround((pic[i] + 1.0f) * 127.5f)); };
        check(level(0) == 10 && level(1) == 220 && level(2) == 240,
              std::format("the transparent corner's colour as stored: ({}, {}, {})", level(0), level(1), level(2)));
        Ideogram::Request r;
        r.prompt = e["prompt"].get_string();
        r.width = w;
        r.height = h;
        r.references.push_back({w, h, pic});
        const auto noise = to_engine(read_f32(ref / "size_noise.f32"));
        r.noise = noise;
        const auto [cw, ch] = Ideogram::reference_size(w, h);
        check(noise.size() == uint64_t(cw / 16) * (ch / 16) * 128,
              std::format("{}x{} generated on {}x{}, the reference's {} tokens", w, h, cw, ch, noise.size() / 128));
        const auto img = engine.generate(r);
        const auto want_u8 = read_u8(ref / "size_out.u8");
        check(img.size() / 4 * 3 == want_u8.size() && uint32_t(e["width"].get_number()) == w &&
                  uint32_t(e["height"].get_number()) == h,
              std::format("the image at the reference's size, {}x{}", w, h));
        std::vector<float> want(want_u8.size());
        for (size_t i = 0; i < want.size(); ++i)
            want[i] = float(want_u8[i]) / 127.5f - 1.0f;
        const auto got = rgb_of(img);
        uint64_t same = 0;
        for (size_t i = 0; i < want.size(); ++i)
            same += std::lround((got[i] + 1.0f) * 127.5f) == want_u8[i];
        std::println("  {:.1f}% of the values the same as the reference's", 100.0 * double(same) / double(want.size()));
        compare("the edit, resized back and snapped back", got, want, 3, 0.05);
    } else {
        std::println(stderr, "unknown mode {}", mode);
        return 1;
    }
    return failures ? 1 : 0;
}
