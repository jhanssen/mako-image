#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mako::image::magic {

// How a magic prompt samples its tokens (the adapter's generation_config.json).
struct Sampling {
    bool sample = true; // false: the most likely token
    float temperature = 0.7f, top_p = 0.8f;
    uint32_t top_k = 20;
    std::vector<int32_t> eos;
};
Sampling read_sampling(const std::string& path);
// The tokens a draw is from, most likely first, with their weights: the logits scaled by the temperature, cut to
// the top_k (and those tied with the last), then to the most likely ones whose share reaches top_p.
std::vector<std::pair<int32_t, double>> candidates(std::span<const float> logits, const Sampling& s);
// A token drawn from candidates(), or the most likely one when not sampling.
int32_t sample_token(std::span<const float> logits, const Sampling& s, std::mt19937_64& rng);
// sample_token() checking a drafted token (draft >= 0): the draft with the probability sampling gives it, else a token
// drawn from the others in proportion; what is returned is distributed as sample_token()'s.
int32_t sample_token(std::span<const float> logits, const Sampling& s, std::mt19937_64& rng, int32_t draft);

// The system prompts the adapter was trained with (system_prompts.json): text to image's brief and caption calls.
struct SystemPrompts {
    std::string brief, caption;
};
SystemPrompts read_system_prompts(const std::string& path);

// "W:H" in lowest terms.
std::string aspect_ratio(uint32_t w, uint32_t h);
// A call's user turn.
std::string user_turn(std::string_view aspect, std::string_view text);
// The chat around a call, up to the opened assistant turn.
std::string chat(std::string_view system, std::string_view user);
// A response without the code fence around it.
std::string strip_fences(std::string_view text);
// The first call's brief (its "prompt" string); throws without one.
std::string parse_brief(std::string_view response);
// The second call's caption as the model reads it: no aspect_ratio, no bboxes, each element's keys in the schema's
// order (others after them), minified; throws when it is not a JSON object.
std::string parse_caption(std::string_view response);

} // namespace mako::image::magic
