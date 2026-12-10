// decode_image_rgb against PIL's RGB of the same files (tests/data/rgb_decode, made by tools/gen_rgb_decode.py):
// transparency dropped rather than composited, the colours under it as stored.
//   decode_test <rgb_decode dir>
#include "image/png.hpp"

#include <glaze/glaze.hpp>

#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <print>
#include <string>
#include <vector>

struct DecodeCase {
    std::string file;
    uint32_t width = 0, height = 0;
};

namespace {

std::vector<uint8_t> read(const std::filesystem::path& p)
{
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::println(stderr, "usage: decode_test <rgb_decode dir>");
        return 1;
    }
    const std::filesystem::path dir = argv[1];
    const auto json = read(dir / "cases.json");
    std::vector<DecodeCase> cases;
    if (const auto ec = glz::read_json(cases, std::string(json.begin(), json.end()))) {
        std::println(stderr, "cases.json: {}", glz::format_error(ec, std::string(json.begin(), json.end())));
        return 1;
    }
    int failures = 0;
    for (const auto& c : cases) {
        const auto got = mako::image::decode_image_rgb(read(dir / c.file));
        const auto want = read(dir / (std::filesystem::path(c.file).stem().string() + ".rgb"));
        bool ok = got.size() == uint64_t(c.width) * c.height * 4 && want.size() == uint64_t(c.width) * c.height * 3;
        int worst = 0;
        for (uint64_t p = 0; ok && p < uint64_t(c.width) * c.height; ++p)
            for (int ch = 0; ch < 3; ++ch)
                worst = std::max(worst, std::abs(int(std::lround((got[p * 4 + ch] + 1.0f) * 127.5f)) - int(want[p * 3 + ch])));
        ok = ok && worst == 0;
        std::println("  {:4} {} ({}x{}): largest difference {} levels", ok ? "ok" : "FAIL", c.file, c.width, c.height,
                     worst);
        failures += !ok;
    }
    return failures ? 1 : 0;
}
