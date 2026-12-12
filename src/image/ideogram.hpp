#pragma once

#include "image/engine.hpp"
#include "image/magic_prompt.hpp"

#include <utility>

namespace mako::image {

// Ideogram 4.6: a single-stream transformer over one packed sequence [text | reference images | image], the text as
// thirteen of Qwen3-VL-8B's hidden states per token side by side, reference images as the VAE's latents in 4x4
// patches, three-axis rotary positions over the whole sequence; one modulation vector from the timestep for every
// row; FLUX.2's VAE with its own latent statistics. Distilled: 12 steps on a logit-normal schedule shifted by the
// image's size, no guidance.
class Ideogram final : public Engine {
public:
    Ideogram(const std::string& dir, mtl::Context& ctx, const Options& opts = {});

    const char* name() const override { return "Ideogram 4.6"; }
    uint32_t default_steps() const override { return 12; }
    float default_guidance() const override { return 1.0f; }
    // The text encoder's 13 tapped hidden states of the templated prompt, [S][4096][13] (each channel's taps side by
    // side, as the transformer reads them); at most kMaxTokens.
    std::vector<float> prompt_embeddings(const std::string& prompt) override;
    // The text and reference rows of the sequence, once; their positions and the image's. Slot 0 only.
    void begin(std::span<const float> prompt, uint32_t h, uint32_t w, uint32_t slot = 0) override;
    // The velocity along the noise of latents [h * w][128] at `sigma`.
    std::vector<float> step(std::span<const float> latents, float sigma, uint32_t slot = 0) override;
    // The schedule's levels (1 - its t, from about 1 down to about 0.0005; no terminal stretch).
    std::vector<float> sigmas(uint32_t steps, uint32_t tokens, std::optional<float> terminal) const override;
    // The references of the next generation, at their sizes on the reference grid (32 pixels), as latent rows.
    void set_references(const Request& r) override;
    // Two calls of the text encoder with the release's LoRA (magic_prompt_lora/; per `lora`): the prompt into a brief,
    // the brief into the caption. Text to image only.
    std::string expand_prompt(const std::string& prompt, uint32_t width, uint32_t height, uint64_t seed,
                              MagicLora lora = MagicLora::both) override;
    // An edit at its first reference's size (unless r.snapback is off).
    bool snaps_back(const Request& r) const override;

    // The template around a prompt (the assistant turn opened only without references).
    static std::string templated(const std::string& prompt, bool references);
    // A reference's size on its grid: scaled down to kMaxRefPixels when larger, each side down to a multiple of 32
    // (at least 32).
    static std::pair<uint32_t, uint32_t> reference_size(uint32_t w, uint32_t h);
    // Whether w x h is a size the model takes (each side 256 to 8192, at most 4096x4096 pixels, at most 6:1).
    static bool size_ok(uint32_t w, uint32_t h);
    // The schedule's t (0: noise, 1: the image) at each of steps + 1 levels for an image of `pixels`, in sampling
    // order.
    static std::vector<float> schedule(uint32_t steps, uint64_t pixels);
    // A token's latent values in the engine's order (channel, row, column of its 2x2 patch) from the transformer's
    // (row, column, channel), and back.
    static uint32_t engine_index(uint32_t model_index);
    // The reference rows set_references() made, [rows][512].
    std::span<const float> reference_rows() const { return ref_rows_; }

    static constexpr uint32_t kTaps[13] = {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36};
    static constexpr uint32_t kMaxTokens = 2048, kMaxRefTokens = 20480, kMaxRefPixels = 4096 * 4096;
    static constexpr uint32_t kImageOffset = 65536; // the image's rotary positions, past any text's

protected:
    // A size off the 32-pixel grid (an edit at its reference's size): generated at reference_size() of it.
    std::pair<uint32_t, uint32_t> canvas(uint32_t width, uint32_t height,
                                         std::optional<uint32_t> min_area) const override;
    // Bicubic over the image's 8-bit levels, as the pipeline resizes its output.
    std::vector<float> resize_output(std::vector<float> rgba, uint32_t w, uint32_t h, uint32_t W, uint32_t H) override;
    // With snaps_back(r): the pixels the edit did not change restored from its first reference (image::snapback).
    std::vector<float> finish_image(const Request& r, std::vector<float> rgba) override;
    LoraTarget lora_target(const std::string& module) override;
    Tensor* lora_bias(const std::string& module) override;

private:
    struct Block {
        Tensor qkv, o, gate_up, down, norm_q, norm_k;
    };
    void load_transformer(const safetensors::Files& f);

    Tensor in_, ref_in_, llm_norm_, llm_in_, t_in_, t_in_b_, t_out_, t_out_b_, ada_, ada_b_;
    Tensor in_b_, ref_b_, llm_b_; // the projections' biases with their rows' indicator embeddings added
    Tensor mods_, mods_b_;         // every block's modulation projection, rows one block after another, and biases
    Tensor norms_;                 // every block's four norm weights, [blocks][4][D]
    Tensor fin_mod_, fin_mod_b_, fin_, fin_b_;
    std::vector<Block> blocks_;
    // The references of the next generation: their rows [rows][512] and token grids.
    std::vector<float> ref_rows_;
    std::vector<std::pair<uint32_t, uint32_t>> ref_grids_;
    bool references_ = false; // prompt_embeddings() templates for references
    bool magic_ = false;      // the magic prompt's head and adapter loaded
    magic::Sampling sampling_;
    magic::SystemPrompts system_;
    // The generation begun: the latent grid, text and reference rows.
    uint32_t gh_ = 0, gw_ = 0, S_ = 0, R_ = 0;
    // The levels sigmas() made last and their exact t, which step() takes for its level.
    mutable std::vector<std::pair<float, float>> levels_;
    static constexpr uint32_t kDim = 4608, kHeads = 18, kHead = 256, kAda = 512, kText = 4096, kRefWidth = 512;
    static constexpr float kEps = 1e-5f;
};

} // namespace mako::image
