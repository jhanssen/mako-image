// Ideogram 4.6's magic prompt responses and sampling against the release's (tests/data/magic_parse.json, made by
// tools/gen_magic_parse.py): the caption and the brief each response gives (or a refusal), and the tokens its
// sampling settings leave to draw from.
//   magic_test <cases file>
#include "image/magic_prompt.hpp"

#include <glaze/glaze.hpp>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <optional>
#include <print>
#include <string>
#include <vector>

struct CaptionCase {
    std::string response;
    std::optional<std::string> caption;
};
struct BriefCase {
    std::string response;
    std::optional<std::string> brief;
};
struct SamplingCase {
    std::vector<float> logits;
    std::vector<int32_t> kept;
};
struct Cases {
    std::vector<CaptionCase> captions;
    std::vector<BriefCase> briefs;
    std::vector<SamplingCase> sampling;
};

namespace magic = mako::image::magic;

template <class F>
std::optional<std::string> run(F f, const std::string& s)
{
    try {
        return f(s);
    } catch (const std::runtime_error&) {
        return std::nullopt;
    }
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::println(stderr, "usage: magic_test <cases file>");
        return 1;
    }
    std::ifstream in(argv[1], std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    Cases cases;
    if (const auto ec = glz::read_json(cases, text)) {
        std::println(stderr, "{}: {}", argv[1], glz::format_error(ec, text));
        return 1;
    }
    int failures = 0;
    auto check = [&](bool ok, const std::string& what, const std::optional<std::string>& got,
                     const std::optional<std::string>& want) {
        std::println("{} {}", ok ? "  ok  " : "  FAIL", what);
        if (!ok) {
            std::println("        got  {}", got.value_or("(refused)"));
            std::println("        want {}", want.value_or("(refused)"));
            ++failures;
        }
    };
    for (size_t i = 0; i < cases.captions.size(); ++i) {
        const auto& c = cases.captions[i];
        const auto got = run([](const std::string& s) { return magic::parse_caption(s); }, c.response);
        check(got == c.caption, std::format("caption {}", i), got, c.caption);
    }
    for (size_t i = 0; i < cases.briefs.size(); ++i) {
        const auto& c = cases.briefs[i];
        const auto got = run([](const std::string& s) { return magic::parse_brief(s); }, c.response);
        check(got == c.brief, std::format("brief {}", i), got, c.brief);
    }
    const magic::Sampling s{.sample = true, .temperature = 0.7f, .top_p = 0.8f, .top_k = 20, .eos = {0}};
    for (size_t i = 0; i < cases.sampling.size(); ++i) {
        std::vector<int32_t> got;
        for (const auto& [t, w] : magic::candidates(cases.sampling[i].logits, s))
            got.push_back(t);
        std::ranges::sort(got);
        auto list = [](const std::vector<int32_t>& v) {
            std::string out;
            for (int32_t t : v)
                out += std::format("{} ", t);
            return out;
        };
        check(got == cases.sampling[i].kept, std::format("sampling {}: {} tokens kept", i, got.size()), list(got),
              list(cases.sampling[i].kept));
    }
    std::println("{} failed", failures);
    return failures ? 1 : 0;
}
