#include "image/magic_prompt.hpp"

#include <glaze/glaze.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <iterator>
#include <numeric>
#include <stdexcept>

namespace mako::image::magic {

namespace {

using Value = glz::generic_i64;

Value read_json(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error(std::format("{}: cannot read it", path));
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    Value v;
    if (const auto err = glz::read_json(v, text))
        throw std::runtime_error(std::format("{}: {}", path, glz::format_error(err, text)));
    return v;
}

const Value* field(const Value& o, std::string_view key)
{
    if (!o.is_object())
        return nullptr;
    const auto& obj = o.get_object();
    const auto it = obj.find(std::string(key));
    return it == obj.end() ? nullptr : &it->second;
}

double number(const Value& v) { return v.holds<int64_t>() ? double(v.get<int64_t>()) : v.get<double>(); }

std::string_view trim(std::string_view s)
{
    const auto a = s.find_first_not_of(" \t\r\n\f\v");
    if (a == std::string_view::npos)
        return {};
    return s.substr(a, s.find_last_not_of(" \t\r\n\f\v") - a + 1);
}

std::string head(std::string_view s) { return std::string(s.substr(0, 500)); }

} // namespace

Sampling read_sampling(const std::string& path)
{
    const Value j = read_json(path);
    Sampling s;
    if (const Value* v = field(j, "do_sample"); v && v->is_boolean())
        s.sample = v->get_boolean();
    if (const Value* v = field(j, "temperature"); v && v->is_number())
        s.temperature = float(number(*v));
    if (const Value* v = field(j, "top_p"); v && v->is_number())
        s.top_p = float(number(*v));
    if (const Value* v = field(j, "top_k"); v && v->is_number())
        s.top_k = uint32_t(number(*v));
    if (const Value* v = field(j, "eos_token_id")) {
        if (v->is_number())
            s.eos.push_back(int32_t(number(*v)));
        else if (v->is_array())
            for (const Value& e : v->get_array())
                if (e.is_number())
                    s.eos.push_back(int32_t(number(e)));
    }
    if (s.eos.empty())
        throw std::runtime_error(path + ": no eos_token_id");
    return s;
}

std::vector<std::pair<int32_t, double>> candidates(std::span<const float> logits, const Sampling& s)
{
    if (logits.empty())
        throw std::runtime_error("magic prompt: no logits");
    std::vector<int32_t> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    auto more = [&](int32_t a, int32_t b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };
    size_t k = s.top_k ? std::min<size_t>(s.top_k, idx.size()) : idx.size();
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), more);
    while (k < idx.size() && logits[idx[k]] == logits[idx[k - 1]]) {
        std::partial_sort(idx.begin() + k, idx.begin() + k + 1, idx.end(), more);
        ++k;
    }
    std::vector<std::pair<int32_t, double>> out(k);
    const double top = logits[idx[0]] / double(s.temperature);
    double sum = 0;
    for (size_t i = 0; i < k; ++i)
        sum += (out[i] = {idx[i], std::exp(logits[idx[i]] / double(s.temperature) - top)}).second;
    // A token stays while the share of those more likely than it is below top_p.
    size_t keep = 1;
    for (double before = out[0].second / sum; keep < k && before < s.top_p; ++keep)
        before += out[keep].second / sum;
    out.resize(keep);
    return out;
}

int32_t sample_token(std::span<const float> logits, const Sampling& s, std::mt19937_64& rng)
{
    if (logits.empty())
        throw std::runtime_error("magic prompt: no logits");
    if (!s.sample || s.temperature <= 0)
        return int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    const auto c = candidates(logits, s);
    double total = 0;
    for (const auto& [t, w] : c)
        total += w;
    double u = std::uniform_real_distribution<double>(0.0, total)(rng);
    for (const auto& [t, w] : c) {
        if (u < w)
            return t;
        u -= w;
    }
    return c.back().first;
}

int32_t sample_token(std::span<const float> logits, const Sampling& s, std::mt19937_64& rng, int32_t draft)
{
    if (draft < 0 || !s.sample || s.temperature <= 0)
        return sample_token(logits, s, rng);
    auto c = candidates(logits, s);
    double total = 0, wd = 0;
    for (const auto& [t, w] : c) {
        total += w;
        if (t == draft)
            wd = w;
    }
    if (std::uniform_real_distribution<double>(0.0, total)(rng) < wd)
        return draft;
    std::erase_if(c, [&](const auto& e) { return e.first == draft; });
    total -= wd;
    double u = std::uniform_real_distribution<double>(0.0, total)(rng);
    for (const auto& [t, w] : c) {
        if (u < w)
            return t;
        u -= w;
    }
    return c.back().first;
}

SystemPrompts read_system_prompts(const std::string& path)
{
    const Value j = read_json(path);
    auto text = [&](const char* key) {
        const Value* e = field(j, key);
        const Value* t = e ? field(*e, "text") : nullptr;
        if (!t || !t->is_string())
            throw std::runtime_error(std::format("{}: no {}.text", path, key));
        return t->get_string();
    };
    return {text("text_to_image_brief"), text("text_to_image_caption")};
}

std::string aspect_ratio(uint32_t w, uint32_t h)
{
    const uint32_t d = std::gcd(w, h) ? std::gcd(w, h) : 1;
    return std::format("{}:{}", w / d, h / d);
}

std::string user_turn(std::string_view aspect, std::string_view text)
{
    return std::format("Aspect ratio: {}\nPrompt: {}", aspect, text);
}

std::string chat(std::string_view system, std::string_view user)
{
    return std::format("<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                       system, user);
}

std::string strip_fences(std::string_view text)
{
    text = trim(text);
    if (!text.starts_with("```"))
        return std::string(text);
    std::vector<std::string_view> lines;
    for (size_t a = 0; a <= text.size();) {
        const size_t b = std::min(text.find('\n', a), text.size());
        lines.push_back(text.substr(a, b - a));
        a = b + 1;
    }
    size_t first = 0, last = lines.size();
    if (first < last && lines[first].starts_with("```"))
        ++first;
    if (first < last && trim(lines[last - 1]) == "```")
        --last;
    std::string out;
    for (size_t i = first; i < last; ++i)
        out += std::string(lines[i]) + (i + 1 < last ? "\n" : "");
    return std::string(trim(out));
}

std::string parse_brief(std::string_view response)
{
    Value j;
    const std::string text = strip_fences(response);
    const Value* p = glz::read_json(j, text) ? nullptr : field(j, "prompt");
    if (!p || !p->is_string() || trim(p->get_string()).empty())
        throw std::runtime_error("magic prompt returned no brief: " + head(response));
    return p->get_string();
}

std::string parse_caption(std::string_view response)
{
    Value j;
    const std::string text = strip_fences(response);
    if (glz::read_json(j, text) || !j.is_object())
        throw std::runtime_error("magic prompt did not return a JSON caption: " + head(response));
    Value out = glz::generic_i64::object_t{};
    for (auto& [k, v] : j.get_object())
        if (k != "aspect_ratio")
            out[k] = std::move(v);
    if (Value* cd = const_cast<Value*>(field(out, "compositional_deconstruction")))
        if (Value* elements = const_cast<Value*>(field(*cd, "elements")); elements && elements->is_array())
            for (Value& e : elements->get_array()) {
                if (!e.is_object())
                    continue;
                static constexpr std::string_view kOrder[] = {"type", "bbox", "text", "desc", "color_palette"};
                Value ordered = glz::generic_i64::object_t{};
                for (std::string_view k : kOrder)
                    if (const Value* v = field(e, k); v && k != "bbox")
                        ordered[std::string(k)] = *v;
                for (auto& [k, v] : e.get_object())
                    if (k != "bbox" && !std::ranges::contains(kOrder, std::string_view(k)))
                        ordered[k] = v;
                e = std::move(ordered);
            }
    std::string s;
    if (glz::write_json(out, s))
        throw std::runtime_error("magic prompt: the caption cannot be written back");
    return s;
}

} // namespace mako::image::magic
