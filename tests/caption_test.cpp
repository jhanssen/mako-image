// Ideogram 4.6's caption check against the release's verifier (tests/data/ideogram_captions.json, made by
// tools/gen_ideogram_captions.py): the same messages for each prompt, but where Python's wording is its own (a
// parse error's position and reason, a set's order) only their start.
//   caption_test <cases file>
#include "image/caption.hpp"

#include <glaze/glaze.hpp>

#include <fstream>
#include <iterator>
#include <print>
#include <string>
#include <vector>

struct Case {
    std::string prompt;
    std::vector<std::string> warnings;
};

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::println(stderr, "usage: caption_test <cases file>");
        return 1;
    }
    std::ifstream in(argv[1], std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    std::vector<Case> cases;
    if (const auto ec = glz::read_json(cases, text)) {
        std::println(stderr, "{}: {}", argv[1], glz::format_error(ec, text));
        return 1;
    }
    int failures = 0;
    for (const Case& c : cases) {
        const auto got = mako::image::verify_caption(c.prompt);
        auto same = [](const std::string& g, const std::string& w) {
            for (const char* loose : {"invalid JSON: ", "' must be one of frozenset({"})
                if (const size_t at = w.find(loose); at != std::string::npos)
                    return g.substr(0, at + std::string(loose).size()) == w.substr(0, at + std::string(loose).size());
            return g == w;
        };
        bool ok = got.size() == c.warnings.size();
        for (size_t i = 0; ok && i < got.size(); ++i)
            ok = same(got[i], c.warnings[i]);
        std::println("  {:4} {}: {} messages", ok ? "ok" : "FAIL",
                     c.prompt.size() > 60 ? c.prompt.substr(0, 60) + "..." : c.prompt, got.size());
        if (!ok) {
            for (const auto& g : got)
                std::println("       got:  {}", g);
            for (const auto& w : c.warnings)
                std::println("       want: {}", w);
        }
        failures += !ok;
    }
    return failures ? 1 : 0;
}
