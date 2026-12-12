#include "image/ideogram.hpp"

#include "image/caption.hpp"
#include "image/png.hpp"
#include "image/snapback.hpp"
#include "kernels/args.h"
#include "log/log.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <numbers>
#include <random>
#include <stdexcept>

namespace mako::image {

namespace {

using kernels::LnAffineArgs;

struct RmsAffineArgs {
    uint32_t n;
    float eps;
};

safetensors::Files open_files(const std::string& path)
{
    auto f = safetensors::Files::open(path);
    if (!f)
        throw std::runtime_error(f.error());
    return std::move(*f);
}

float bf16_round(float v)
{
    uint32_t b = std::bit_cast<uint32_t>(v);
    b += 0x7fff + ((b >> 16) & 1);
    return std::bit_cast<float>(b & 0xffff0000u);
}

// The standard normal distribution's quantile: Acklam's approximation, refined by two Halley steps.
double ndtri(double p)
{
    if (p <= 0)
        return -INFINITY;
    if (p >= 1)
        return INFINITY;
    static constexpr double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                                   1.383577518672690e+02,  -3.066479806614716e+01, 2.506628277459239e+00};
    static constexpr double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                                   6.680131188771972e+01,  -1.328068155288572e+01};
    static constexpr double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                                   -2.549732539343734e+00, 4.374664141464968e+00,  2.938163982698783e+00};
    static constexpr double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                                   3.754408661907416e+00};
    constexpr double lo = 0.02425;
    double x;
    auto tail = [&](double q) {
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    };
    if (p < lo) {
        x = tail(std::sqrt(-2 * std::log(p)));
    } else if (p <= 1 - lo) {
        const double q = p - 0.5, r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
    } else {
        x = -tail(std::sqrt(-2 * std::log1p(-p)));
    }
    for (int i = 0; i < 2; ++i) {
        const double e = 0.5 * std::erfc(-x / std::numbers::sqrt2) - p;
        const double u = e * std::sqrt(2 * std::numbers::pi) * std::exp(x * x / 2);
        x -= u / (1 + x * u / 2);
    }
    return x;
}

} // namespace

Ideogram::Ideogram(const std::string& dir, mtl::Context& ctx, const Options& opts) : Engine(dir, ctx, opts)
{
    if (text_width() != kText)
        throw std::runtime_error("text encoder: not 4096 wide");
    if (latent_width() != 128)
        throw std::runtime_error("vae: not 32 channels in 2x2 patches");
    // The batch norm's statistics, which the transformer reads as (row, column, channel) of a token's patch.
    {
        const auto vf = open_files(dir + "/vae");
        const auto mean = floats(vf, "bn.running_mean"), var = floats(vf, "bn.running_var");
        if (mean.size() != 128 || var.size() != 128)
            throw std::runtime_error("vae: no batch norm statistics over 128 values");
        std::vector<float> m(128), s(128);
        for (uint32_t j = 0; j < 128; ++j) {
            m[engine_index(j)] = mean[j];
            s[engine_index(j)] = std::sqrt(var[j] + 1e-4f);
        }
        set_latent_stats(std::move(m), std::move(s));
    }
    load_transformer(open_files(opts.transformer.empty() ? dir + "/transformer" : opts.transformer));
}

uint32_t Ideogram::engine_index(uint32_t j)
{
    const uint32_t c = j % 32, px = (j / 32) % 2, py = j / 64;
    return (c * 2 + py) * 2 + px;
}

std::string Ideogram::templated(const std::string& prompt, bool references)
{
    return "<|im_start|>user\n" + prompt + "<|im_end|>\n" + (references ? "" : "<|im_start|>assistant\n");
}

std::pair<uint32_t, uint32_t> Ideogram::reference_size(uint32_t w, uint32_t h)
{
    const double scale = std::min(1.0, std::sqrt(double(kMaxRefPixels) / (double(w) * h)));
    auto side = [&](uint32_t v) { return std::max(32u, uint32_t(double(v) * scale) / 32 * 32); };
    return {side(w), side(h)};
}

bool Ideogram::size_ok(uint32_t w, uint32_t h)
{
    return std::min(w, h) >= 256 && std::max(w, h) <= 8192 && uint64_t(w) * h <= 4096ull * 4096 &&
           std::max(w, h) <= 6 * std::min(w, h);
}

std::vector<float> Ideogram::schedule(uint32_t steps, uint64_t pixels)
{
    if (!steps)
        throw std::runtime_error("Ideogram 4.6: at least one step");
    // V4_6_TURBO_12: the logit-normal mean shifted by the image's size against 512x512.
    const double mean = 1.25 + 0.25 * std::log(double(pixels) / (512.0 * 512.0)), sd = 2.25;
    const double t_min = 1.0 / (1 + std::exp(0.5 * 18.0)), t_max = 1.0 / (1 + std::exp(0.5 * -15.0));
    // The step grid as a float linspace over [0, 1] computes it: from each end to the middle.
    const uint32_t n = steps + 1;
    const float step = 1.0f / float(steps);
    std::vector<float> grid(n);
    for (uint32_t i = 0; i < n; ++i)
        grid[i] = i < n / 2 ? step * float(i) : 1.0f - step * float(n - i - 1);
    std::vector<float> t(n);
    for (uint32_t k = 0; k < n; ++k) {
        const double y = mean + sd * ndtri(double(grid[steps - k]));
        const double v = std::isinf(y) ? (y > 0 ? 0.0 : 1.0) : 1.0 - 1.0 / (1.0 + std::exp(-y));
        t[k] = float(std::clamp(v, t_min, t_max));
    }
    return t;
}

std::vector<float> Ideogram::sigmas(uint32_t steps, uint32_t tokens, std::optional<float> terminal) const
{
    if (terminal && *terminal != 0)
        throw std::runtime_error("Ideogram 4.6: its schedule has no terminal stretch");
    const auto t = schedule(steps, uint64_t(tokens) * 256);
    levels_.clear();
    std::vector<float> s;
    for (float v : t) {
        s.push_back(1.0f - v);
        levels_.emplace_back(s.back(), v);
    }
    return s;
}

void Ideogram::load_transformer(const safetensors::Files& f)
{
    if (!f.find("layers.0.attention.to_q.weight") || !f.find("llm_cond_proj.weight"))
        throw std::runtime_error("transformer: not Ideogram 4.6's weights");
    auto mat = [&](const std::string& n) { return upload(f, n, true); };
    auto vec = [&](const std::string& n) { return upload_f32(f, n); };
    auto f32 = [&](const std::vector<float>& v) {
        Tensor t = reserve(v.size() * 4, gguf::Type::F32, {v.size()});
        std::memcpy(static_cast<char*>(t.buf->contents()) + t.off, v.data(), v.size() * 4);
        return t;
    };
    in_ = mat("input_proj.weight");
    ref_in_ = mat("ref_latent_proj.weight");
    llm_norm_ = vec("llm_cond_norm.weight");
    llm_in_ = mat("llm_cond_proj.weight");
    t_in_ = mat("t_embedding.mlp_in.weight");
    t_in_b_ = vec("t_embedding.mlp_in.bias");
    t_out_ = mat("t_embedding.mlp_out.weight");
    t_out_b_ = vec("t_embedding.mlp_out.bias");
    ada_ = mat("adaln_proj.weight");
    ada_b_ = vec("adaln_proj.bias");
    if (in_.dims[0] != 128 || in_.dims[1] != kDim || ref_in_.dims[0] != kRefWidth || llm_in_.dims[0] != 13 * kText ||
        ada_.dims[1] != kAda)
        throw std::runtime_error("transformer: not Ideogram 4.6's shapes");
    // Every row adds both indicators' embeddings: the image's (row 1 for the generated image) and the reference's.
    const auto img_ind = floats(f, "embed_image_indicator.weight"), ref_ind = floats(f, "reference_latent_indicator.weight");
    if (img_ind.size() != 2 * kDim || ref_ind.size() != 2 * kDim)
        throw std::runtime_error("transformer: indicator embeddings not 2 x 4608");
    auto with = [&](const char* bias, uint32_t img, uint32_t ref) {
        auto b = floats(f, bias);
        for (uint32_t i = 0; i < kDim; ++i)
            b[i] += img_ind[img * kDim + i] + ref_ind[ref * kDim + i];
        return f32(b);
    };
    in_b_ = with("input_proj.bias", 1, 0);
    ref_b_ = with("ref_latent_proj.bias", 0, 1);
    llm_b_ = with("llm_cond_proj.bias", 0, 0);

    std::vector<std::string> mod_names;
    std::vector<float> mod_b, norms;
    for (uint32_t i = 0; f.find(std::format("layers.{}.attention.to_q.weight", i)); ++i) {
        const std::string p = std::format("layers.{}.", i);
        Block B;
        const std::string qkv[3] = {p + "attention.to_q.weight", p + "attention.to_k.weight", p + "attention.to_v.weight"};
        B.qkv = upload_rows(f, qkv);
        B.o = mat(p + "attention.to_out.0.weight");
        const std::string gu[2] = {p + "feed_forward.w1.weight", p + "feed_forward.w3.weight"};
        B.gate_up = upload_rows(f, gu);
        B.down = mat(p + "feed_forward.w2.weight");
        B.norm_q = vec(p + "attention.norm_q.weight");
        B.norm_k = vec(p + "attention.norm_k.weight");
        blocks_.push_back(std::move(B));
        mod_names.push_back(p + "adaln_modulation.weight");
        const auto b = floats(f, p + "adaln_modulation.bias");
        if (b.size() != 4 * kDim)
            throw std::runtime_error("transformer: a block's modulation is not 4 x 4608");
        mod_b.insert(mod_b.end(), b.begin(), b.end());
        for (const char* n : {"attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"}) {
            const auto w = floats(f, p + n + ".weight");
            norms.insert(norms.end(), w.begin(), w.end());
        }
    }
    if (blocks_.empty())
        throw std::runtime_error("transformer: no blocks");
    mods_ = upload_rows(f, mod_names);
    mods_b_ = f32(mod_b);
    norms_ = f32(norms);
    fin_mod_ = mat("final_layer.adaln_modulation.weight");
    fin_mod_b_ = vec("final_layer.adaln_modulation.bias");
    fin_ = mat("final_layer.linear.weight");
    fin_b_ = vec("final_layer.linear.bias");
    log::info("Ideogram 4.6 transformer: {} blocks", blocks_.size());
}

void Ideogram::set_references(const Request& r)
{
    // A JSON prompt is checked against the caption schema first, as the release checks it.
    if (const auto issues = verify_caption(r.prompt); !issues.empty()) {
        std::string all;
        for (const auto& i : issues)
            all += (all.empty() ? "" : "; ") + i;
        if (r.caption_check)
            throw std::runtime_error("Ideogram 4.6: the JSON caption does not fit its schema: " + all);
        log::warn("Ideogram 4.6: the JSON caption does not fit its schema (used as it is): {}", all);
    }
    references_ = !r.references.empty();
    ref_rows_.clear();
    ref_grids_.clear();
    uint32_t tokens = 0;
    std::vector<std::pair<uint32_t, uint32_t>> sizes;
    for (size_t i = 0; i < r.references.size(); ++i) {
        const Request::Reference& src = r.references[i];
        if (!src.width || !src.height || src.rgba.size() != uint64_t(src.width) * src.height * 4)
            throw std::runtime_error(std::format("reference {}: RGBA [height][width][4]", i + 1));
        const auto [w, h] = reference_size(src.width, src.height);
        if (!size_ok(w, h))
            throw std::runtime_error(std::format("reference {} ({}x{}, {}x{} on its grid): each side 256 to 8192 "
                                                 "pixels, at most 6:1",
                                                 i + 1, src.width, src.height, w, h));
        tokens += (w / 32) * (h / 32);
        sizes.emplace_back(w, h);
    }
    if (tokens > kMaxRefTokens)
        throw std::runtime_error(std::format("references: {} tokens, at most {}", tokens, kMaxRefTokens));
    for (size_t i = 0; i < r.references.size(); ++i) {
        const Request::Reference& src = r.references[i];
        const auto [w, h] = sizes[i];
        std::vector<float> sized;
        std::span<const float> rgba = src.rgba;
        if (w != src.width || h != src.height) {
            sized = resize_bicubic(src.rgba, src.width, src.height, w, h);
            rgba = sized;
        }
        // The VAE's latents in 2x2 tokens, regrouped into 4x4 patches of (row, column, channel).
        const uint32_t lw = w / 16, gh = h / 32, gw = w / 32;
        const auto lat = encode(rgba, h / 16, lw);
        const size_t base = ref_rows_.size();
        ref_rows_.resize(base + uint64_t(gh) * gw * kRefWidth);
        for (uint32_t gy = 0; gy < gh; ++gy)
            for (uint32_t gx = 0; gx < gw; ++gx)
                for (uint32_t py = 0; py < 4; ++py)
                    for (uint32_t px = 0; px < 4; ++px) {
                        const uint32_t Y = 4 * gy + py, X = 4 * gx + px;
                        const float* tok = lat.data() + (uint64_t(Y / 2) * lw + X / 2) * 128;
                        float* out = ref_rows_.data() + base + (uint64_t(gy) * gw + gx) * kRefWidth + (py * 4 + px) * 32;
                        for (uint32_t c = 0; c < 32; ++c)
                            out[c] = tok[(c * 2 + Y % 2) * 2 + X % 2];
                    }
        ref_grids_.emplace_back(gh, gw);
    }
}

std::string Ideogram::expand_prompt(const std::string& prompt, uint32_t width, uint32_t height, uint64_t seed,
                                    MagicLora lora)
{
    if (const auto i = prompt.find_first_not_of(" \t\r\n"); i != std::string::npos && prompt[i] == '{')
        return prompt;
    if (!magic_) {
        const std::string lora = dir_ + "/magic_prompt_lora";
        if (!std::filesystem::is_directory(lora))
            throw std::runtime_error(std::format("{}: no magic_prompt_lora directory", dir_));
        sampling_ = magic::read_sampling(lora + "/generation_config.json");
        system_ = magic::read_system_prompts(lora + "/system_prompts.json");
        text_encoder().load_head(lora + "/lm_head.safetensors");
        const uint32_t n = text_encoder().load_adapter(lora);
        log::info("magic prompt: {} matrices adapted", n);
        magic_ = true;
    }
    // The longest response the release allows.
    constexpr uint32_t kMaxNew = 4096;
    auto call = [&](const std::string& system, const std::string& user, bool adapter) {
        const auto ids = tok_->encode(magic::chat(system, user), true);
        std::mt19937_64 rng(seed);
        bool ended = false;
        const uint64_t passes0 = text_encoder().verify_passes(), drafted0 = text_encoder().drafted();
        const auto t0 = std::chrono::steady_clock::now();
        auto t1 = t0;
        const auto out = text_encoder().generate(
            ids, kMaxNew,
            [&](std::span<const float> logits, int32_t draft) {
                if (t1 == t0)
                    t1 = std::chrono::steady_clock::now();
                const int32_t t = magic::sample_token(logits, sampling_, rng, draft);
                ended = std::ranges::contains(sampling_.eos, t);
                return ended ? -1 : t;
            },
            adapter, models::QwenText::kMaxDraft);
        if (!ended)
            throw std::runtime_error(std::format("magic prompt: the response ran past {} tokens", kMaxNew));
        const double pre = std::chrono::duration<double>(t1 - t0).count();
        const double dec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        const uint64_t passes = text_encoder().verify_passes() - passes0;
        log::info("magic prompt: {} prompt tokens in {:.2f} s, {} tokens in {:.1f} s ({:.1f}/s; {} passes of {:.1f} ms, "
                  "{:.2f} tokens and {:.2f} drafted a pass)",
                  ids.size(), pre, out.size(), dec, out.size() / std::max(dec, 1e-9), passes,
                  passes ? dec * 1e3 / passes : 0.0, passes ? double(out.size() - 1) / passes : 0.0,
                  passes ? double(text_encoder().drafted() - drafted0) / passes : 0.0);
        return tok_->decode(out, false);
    };
    const std::string ar = magic::aspect_ratio(width, height);
    const std::string brief =
        magic::parse_brief(call(system_.brief, magic::user_turn(ar, prompt), lora == MagicLora::both));
    return magic::parse_caption(call(system_.caption, magic::user_turn(ar, brief), lora != MagicLora::none));
}

std::vector<float> Ideogram::prompt_embeddings(const std::string& prompt)
{
    const auto ids = tok_->encode(templated(prompt, references_), true);
    if (ids.size() > kMaxTokens)
        throw std::runtime_error(std::format("Ideogram 4.6: the prompt is {} tokens, at most {}", ids.size(), kMaxTokens));
    const auto taps = encode_text(ids, 0, kTaps);
    // [S][13][4096] to [S][4096][13].
    constexpr uint32_t L = std::size(kTaps);
    const uint64_t S = ids.size();
    std::vector<float> out(taps.size());
    for (uint64_t s = 0; s < S; ++s)
        for (uint32_t l = 0; l < L; ++l)
            for (uint32_t e = 0; e < kText; ++e)
                out[(s * kText + e) * L + l] = taps[(s * L + l) * kText + e];
    return out;
}

void Ideogram::begin(std::span<const float> prompt, uint32_t h, uint32_t w, uint32_t slot)
{
    if (slot != 0)
        throw std::runtime_error("Ideogram 4.6 is not guided: no negative prompt");
    if (!size_ok(16 * w, 16 * h))
        throw std::runtime_error(std::format("Ideogram 4.6: {}x{} is outside each side 256 to 8192 pixels, at most "
                                             "4096x4096 pixels, at most 6:1",
                                             16 * w, 16 * h));
    const uint32_t F = 13 * kText, D = kDim;
    if (prompt.empty() || prompt.size() % F)
        throw std::runtime_error("prompt states must be rows of 4096 x 13");
    S_ = uint32_t(prompt.size() / F);
    R_ = uint32_t(ref_rows_.size() / kRefWidth);
    gh_ = h;
    gw_ = w;
    const uint32_t S = S_, R = R_, C = S + R, T = C + h * w;
    MTL::Buffer* llm = scratch("i_llm", prompt.size() * 4);
    MTL::Buffer* llmn = scratch("i_llmn", prompt.size() * 4);
    MTL::Buffer* cond = scratch("k_cond", uint64_t(C) * D * 4);
    std::memcpy(llm->contents(), prompt.data(), prompt.size() * 4);
    MTL::Buffer* refs = R ? scratch("i_refs", ref_rows_.size() * 4) : nullptr;
    if (R)
        std::memcpy(refs->contents(), ref_rows_.data(), ref_rows_.size() * 4);
    MTL::CommandBuffer* cb = ctx_.queue()->commandBuffer();
    cur_cb_ = cb;
    MTL::ComputeCommandEncoder* enc = encoder(cb, 0, -1);
    norm(enc, llm, &llm_norm_, llmn, S, F, F, 1e-6f);
    proj(enc, llm_in_, llmn, 0, cond, 0, S);
    bias(enc, cond, llm_b_, D, S);
    if (R) {
        proj(enc, ref_in_, refs, 0, cond, uint64_t(S) * D * 4, R);
        bias(enc, cond, ref_b_, D, R, uint64_t(S) * D * 4);
    }
    probe(enc, "cond", -1, cond, uint64_t(C) * D);
    enc->endEncoding();
    finish(cb);
    drop_scratch("i_llm");
    drop_scratch("i_llmn");

    // Rotary positions (t, h, w): the text at (i, i, i); each reference a grid one past the one before (Qwen-VL's
    // positions of [vision start, image] blocks), the first at the text's length; the image's grid at kImageOffset.
    std::vector<std::array<uint32_t, 3>> pos(T);
    for (uint32_t i = 0; i < S; ++i)
        pos[i] = {i, i, i};
    uint32_t row = S, start = S;
    for (const auto& [rh, rw] : ref_grids_) {
        for (uint32_t y = 0; y < rh; ++y)
            for (uint32_t x = 0; x < rw; ++x)
                pos[row++] = {start, start + y, start + x};
        start += std::max(rh, rw) + 1;
    }
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
            pos[row++] = {kImageOffset, kImageOffset + y, kImageOffset + x};
    // Of each frequency pair, the time axis's angle, but the height axis's at 1, 4, ..., 58 and the width axis's at
    // 2, 5, ..., 59 (interleaved sections 24 / 20 / 20); angles in float as the reference takes them, cos and sin
    // rounded to bfloat as its rotation sees them.
    constexpr uint32_t P = kHead / 2;
    float inv[P];
    for (uint32_t i = 0; i < P; ++i)
        inv[i] = 1.0f / std::pow(5e6f, float(2 * i) / float(kHead));
    MTL::Buffer* cs = scratch("k_cs", uint64_t(T) * P * 8);
    auto* c = static_cast<float*>(cs->contents());
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t i = 0; i < P; ++i) {
            const uint32_t axis = i < 60 && i % 3 ? i % 3 : 0;
            const float ang = float(pos[t][axis]) * inv[i];
            c[(uint64_t(t) * P + i) * 2] = bf16_round(std::cos(ang));
            c[(uint64_t(t) * P + i) * 2 + 1] = bf16_round(std::sin(ang));
        }
}

std::vector<float> Ideogram::step(std::span<const float> latents, float sigma, uint32_t slot)
{
    if (slot != 0)
        throw std::runtime_error("Ideogram 4.6 is not guided: no negative prompt");
    const uint32_t N = gh_ * gw_, D = kDim, C = S_ + R_, T = C + N, nb = uint32_t(blocks_.size());
    if (latents.size() != uint64_t(N) * 128)
        throw std::runtime_error("latents must be [h * w][128]");
    // The level's t as the schedule made it (the transformer sees it in bfloat).
    float t = 1.0f - sigma;
    for (const auto& [s, tv] : levels_)
        if (s == sigma)
            t = tv;
    t = bf16_round(t);

    const uint32_t q_pad = round_up(T, kAttnRows), k_pad = round_up(T, 128);
    const uint32_t Tg = T > 256 ? round_up(T, 256) : T;
    const uint64_t nff = blocks_.front().down.dims[0];
    MTL::Buffer* x = scratch("d_x", uint64_t(Tg) * D * 4);
    MTL::Buffer* xn = scratch("d_xn", uint64_t(Tg) * D * 4);
    MTL::Buffer* qkv = scratch("d_qkv", uint64_t(Tg) * 3 * D * 4);
    MTL::Buffer* gu = scratch("d_gu", uint64_t(Tg) * 2 * nff * 4);
    MTL::Buffer* ffm = scratch("d_ffm", uint64_t(Tg) * nff * 4);
    MTL::Buffer* qh = scratch("d_qh", uint64_t(kHeads) * q_pad * kHead * 2);
    MTL::Buffer* kh = scratch("d_kh", uint64_t(kHeads) * k_pad * kHead * 2);
    MTL::Buffer* vh = scratch("d_vh", uint64_t(kHeads) * k_pad * kHead * 2);
    MTL::Buffer* att = scratch("d_att", uint64_t(Tg) * D * 4);
    MTL::Buffer* y = scratch("d_y", uint64_t(Tg) * D * 4);
    MTL::Buffer* lat = scratch("d_lat", uint64_t(N) * 128 * 4);
    MTL::Buffer* out = scratch("d_out", uint64_t(N) * 128 * 4);
    MTL::Buffer* temb = scratch("d_temb", D * 4);
    MTL::Buffer* ta = scratch("d_ta", D * 4);
    MTL::Buffer* tc = scratch("d_tc", D * 4);
    MTL::Buffer* ain = scratch("d_ain", kAda * 4);
    MTL::Buffer* ain2 = scratch("d_ain2", kAda * 4);
    MTL::Buffer* mraw = scratch("d_mraw", uint64_t(nb) * 4 * D * 4);
    MTL::Buffer* mods = scratch("d_mods", uint64_t(nb) * 4 * D * 4);
    MTL::Buffer* fm = scratch("d_fm", D * 4);
    MTL::Buffer* zero = scratch("d_zero", D * 4);
    MTL::Buffer* cond = scratch("k_cond", uint64_t(C) * D * 4);
    MTL::Buffer* cs = scratch("k_cs", uint64_t(T) * kHead / 2 * 8);
    std::memset(zero->contents(), 0, D * 4);
    {
        auto* l = static_cast<float*>(lat->contents());
        for (uint64_t r = 0; r < N; ++r)
            for (uint32_t j = 0; j < 128; ++j)
                l[r * 128 + j] = latents[r * 128 + engine_index(j)];
    }
    // The timestep's sinusoids ([sin | cos]) of 1e4 t, in float as the reference computes them.
    {
        auto* e = static_cast<float*>(temb->contents());
        const uint32_t half = D / 2;
        const float step = float(-std::log(1e4) / double(half - 1)), scaled = 1e4f * t;
        for (uint32_t i = 0; i < half; ++i) {
            const float a = scaled * std::exp(float(i) * step);
            e[i] = std::sin(a);
            e[half + i] = std::cos(a);
        }
    }

    MTL::CommandBuffer* cb = ctx_.queue()->commandBuffer();
    cur_cb_ = cb;
    MTL::ComputeCommandEncoder* enc = encoder(cb, 0, -1);
    proj(enc, t_in_, temb, 0, ta, 0, 1);
    bias(enc, ta, t_in_b_, D, 1);
    unary(enc, "silu", ta, D);
    proj(enc, t_out_, ta, 0, tc, 0, 1);
    bias(enc, tc, t_out_b_, D, 1);
    proj(enc, ada_, tc, 0, ain, 0, 1);
    bias(enc, ain, ada_b_, kAda, 1);
    unary(enc, "silu", ain, kAda);
    probe(enc, "adaln", -1, ain, kAda);
    proj(enc, mods_, ain, 0, mraw, 0, 1);
    bias(enc, mraw, mods_b_, nb * 4 * D, 1);
    dispatch_at(enc, "ideo_mod", {mraw, norms_, mods}, &D, sizeof(D), MTL::Size(D, 4, nb), MTL::Size(256, 1, 1));
    uint32_t na = kAda;
    dispatch(enc, "copy_f32", {ain, ain2}, &na, sizeof(na), MTL::Size(na, 1, 1), MTL::Size(256, 1, 1));
    unary(enc, "silu", ain2, kAda);
    proj(enc, fin_mod_, ain2, 0, fm, 0, 1);
    bias(enc, fm, fin_mod_b_, D, 1);

    uint32_t nc = C * D;
    dispatch(enc, "copy_f32", {cond, x}, &nc, sizeof(nc), MTL::Size(nc, 1, 1), MTL::Size(256, 1, 1));
    proj(enc, in_, lat, 0, x, uint64_t(C) * D * 4, N);
    bias(enc, x, in_b_, D, N, uint64_t(C) * D * 4);
    probe(enc, "input", -1, x, uint64_t(T) * D);

    // y (+)= rms(src) * mods[s] over T rows.
    auto rms = [&](MTL::Buffer* src, MTL::Buffer* dst, uint64_t s_off, uint32_t add) {
        const RmsAffineArgs a{D, kEps};
        enc->setComputePipelineState(pso("rms_scale"));
        enc->setBuffer(src, 0, 0);
        enc->setBuffer(mods, s_off * 4, 1);
        enc->setBuffer(dst, 0, 2);
        enc->setBytes(&a, sizeof(a), 3);
        enc->setBytes(&add, sizeof(add), 4);
        enc->dispatchThreadgroups(MTL::Size(T, 1, 1), MTL::Size(256, 1, 1));
        after(enc, "rms_scale");
    };
    auto clear = [&](MTL::Buffer* b) {
        if (k_pad > T) {
            const uint32_t cl[4] = {kHead, k_pad, T, 0};
            dispatch(enc, "heads_clear", {b}, cl, sizeof(cl), MTL::Size(kHead, k_pad - T, kHeads), MTL::Size(256, 1, 1));
        }
    };
    for (uint32_t il = 0; il < nb; ++il) {
        const Block& B = blocks_[il];
        cur_layer_ = il;
        const uint64_t mo = uint64_t(il) * 4 * D;
        rms(x, xn, mo, 0);
        proj(enc, B.qkv, xn, 0, qkv, 0, Tg);
        heads_partial(enc, qkv, 3 * D, 0, kHead, kHead, kHead, kHeads, T, q_pad, cs, &B.norm_q, kEps, qh);
        heads_partial(enc, qkv, 3 * D, D, kHead, kHead, kHead, kHeads, T, k_pad, cs, &B.norm_k, kEps, kh);
        heads_partial(enc, qkv, 3 * D, 2 * D, kHead, kHead, 0, kHeads, T, k_pad, nullptr, nullptr, 0.0f, vh);
        clear(kh);
        clear(vh);
        attention(enc, qh, kh, vh, att, T, q_pad, T, k_pad, kHeads, kHeads, 0, 0, kHead);
        proj(enc, B.o, att, 0, y, 0, Tg);
        rms(y, x, mo + D, 1);
        rms(x, xn, mo + 2 * D, 0);
        proj(enc, B.gate_up, xn, 0, gu, 0, Tg);
        uint32_t f = uint32_t(nff);
        dispatch(enc, "swiglu_rows", {gu, ffm}, &f, sizeof(f), MTL::Size(f, Tg, 1), MTL::Size(256, 1, 1));
        proj(enc, B.down, ffm, 0, y, 0, Tg);
        rms(y, x, mo + 3 * D, 1);
        probe(enc, "block", int(il), x, uint64_t(T) * D);
    }
    {
        const LnAffineArgs a{D, 1e-6f};
        enc->setComputePipelineState(pso("ln_affine"));
        enc->setBuffer(x, uint64_t(C) * D * 4, 0);
        enc->setBuffer(fm, 0, 1);
        enc->setBuffer(zero, 0, 2);
        enc->setBuffer(xn, 0, 3);
        enc->setBytes(&a, sizeof(a), 4);
        enc->dispatchThreadgroups(MTL::Size(N, 1, 1), MTL::Size(256, 1, 1));
        after(enc, "ln_affine");
    }
    proj(enc, fin_, xn, 0, out, 0, N);
    bias(enc, out, fin_b_, 128, N);
    probe(enc, "out", -1, out, uint64_t(N) * 128);
    enc->endEncoding();
    finish(cb);
    // The reference's velocity points at the image; the engine's steps along the noise.
    const auto* o = static_cast<const float*>(out->contents());
    std::vector<float> v(uint64_t(N) * 128);
    for (uint64_t r = 0; r < N; ++r)
        for (uint32_t j = 0; j < 128; ++j)
            v[r * 128 + engine_index(j)] = -o[r * 128 + j];
    return v;
}

std::pair<uint32_t, uint32_t> Ideogram::canvas(uint32_t width, uint32_t height, std::optional<uint32_t>) const
{
    return reference_size(width, height);
}

std::vector<float> Ideogram::resize_output(std::vector<float> rgba, uint32_t w, uint32_t h, uint32_t W, uint32_t H)
{
    for (float& v : rgba)
        v = std::round(std::clamp((v + 1.0f) * 127.5f, 0.0f, 255.0f)) / 127.5f - 1.0f;
    return resize_bicubic(rgba, w, h, W, H);
}

bool Ideogram::snaps_back(const Request& r) const
{
    return r.snapback && !r.references.empty() && r.references[0].width == r.width &&
           r.references[0].height == r.height;
}

std::vector<float> Ideogram::finish_image(const Request& r, std::vector<float> rgba)
{
    if (!snaps_back(r))
        return rgba;
    // Both at 8 bits, as the reference compares them: the image's levels rounded, the picture's as it came.
    const uint64_t n = uint64_t(r.width) * r.height;
    std::vector<uint8_t> out(n * 3), ref(n * 3);
    for (uint64_t p = 0; p < n; ++p)
        for (int c = 0; c < 3; ++c) {
            out[p * 3 + c] = uint8_t(std::lround(std::clamp((rgba[p * 4 + c] + 1.0f) * 127.5f, 0.0f, 255.0f)));
            ref[p * 3 + c] = uint8_t(std::lround(std::clamp((r.references[0].rgba[p * 4 + c] + 1.0f) * 127.5f, 0.0f, 255.0f)));
        }
    const auto res = snapback(out, ref, r.width, r.height);
    for (uint64_t p = 0; p < n; ++p)
        for (int c = 0; c < 3; ++c)
            rgba[p * 4 + c] = float(res[p * 3 + c]) / 127.5f - 1.0f;
    return rgba;
}

Engine::Tensor* Ideogram::lora_bias(const std::string& module)
{
    return module == "input_proj"              ? &in_b_
           : module == "ref_latent_proj"       ? &ref_b_
           : module == "llm_cond_proj"         ? &llm_b_
           : module == "t_embedding.mlp_in"    ? &t_in_b_
           : module == "t_embedding.mlp_out"   ? &t_out_b_
           : module == "adaln_proj"            ? &ada_b_
           : module == "final_layer.adaln_modulation" ? &fin_mod_b_
           : module == "final_layer.linear"    ? &fin_b_
                                               : nullptr;
}

Engine::LoraTarget Ideogram::lora_target(const std::string& module)
{
    unsigned i = 0;
    int used = 0;
    if (std::sscanf(module.c_str(), "layers.%u.%n", &i, &used) == 1 && used > 0 && i < blocks_.size()) {
        Block& B = blocks_[i];
        const std::string_view rest = std::string_view(module).substr(size_t(used));
        const uint32_t nff = uint32_t(B.down.dims[0]);
        if (rest == "attention.to_q")
            return {&B.qkv, 0, kDim};
        if (rest == "attention.to_k")
            return {&B.qkv, kDim, kDim};
        if (rest == "attention.to_v")
            return {&B.qkv, 2 * kDim, kDim};
        if (rest == "attention.qkv") // the fused name: q, k, v rows
            return {&B.qkv, 0, 3 * kDim};
        if (rest == "attention.to_out.0" || rest == "attention.o")
            return {&B.o, 0, kDim};
        if (rest == "feed_forward.w1")
            return {&B.gate_up, 0, nff};
        if (rest == "feed_forward.w3")
            return {&B.gate_up, nff, nff};
        if (rest == "feed_forward.w2")
            return {&B.down, 0, kDim};
        if (rest == "adaln_modulation")
            return {&mods_, i * 4 * kDim, 4 * kDim};
        return {};
    }
    Tensor* t = module == "input_proj"                     ? &in_
                : module == "ref_latent_proj"              ? &ref_in_
                : module == "llm_cond_proj"                ? &llm_in_
                : module == "t_embedding.mlp_in"           ? &t_in_
                : module == "t_embedding.mlp_out"          ? &t_out_
                : module == "adaln_proj"                   ? &ada_
                : module == "final_layer.adaln_modulation" ? &fin_mod_
                : module == "final_layer.linear"           ? &fin_
                                                           : nullptr;
    return t ? LoraTarget{t, 0, uint32_t(t->dims[1])} : LoraTarget{};
}

} // namespace mako::image
