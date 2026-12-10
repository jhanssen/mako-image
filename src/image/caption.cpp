#include "image/caption.hpp"

#include <glaze/glaze.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <format>
#include <set>

namespace mako::image {

namespace {

// The caption as glaze reads it: objects keep their keys in the order written, whole numbers apart from others.
using Value = glz::generic_i64;

// Python's name of a value's type.
const char* type_of(const Value& v)
{
    return v.is_null() ? "NoneType"
           : v.is_boolean() ? "bool"
           : v.holds<int64_t>() ? "int"
           : v.holds<double>() ? "float"
           : v.is_string() ? "str"
           : v.is_array() ? "list"
                          : "dict";
}

// A value as Python's str() writes it (scalars; containers as JSON).
std::string str_of(const Value& v)
{
    if (v.is_string())
        return v.get_string();
    if (v.is_null())
        return "None";
    if (v.is_boolean())
        return v.get_boolean() ? "True" : "False";
    if (v.holds<int64_t>())
        return std::to_string(v.get<int64_t>());
    if (v.holds<double>())
        return std::format("{}", v.get<double>());
    std::string out;
    (void)glz::write_json(v, out);
    return out;
}

const Value* get(const Value& o, std::string_view key)
{
    const auto& obj = o.get_object();
    const auto it = obj.find(std::string(key));
    return it == obj.end() ? nullptr : &it->second;
}
bool has(const Value& o, std::string_view key) { return get(o, key) != nullptr; }

// Python's repr of a string, a list of strings and a tuple of strings.
std::string repr(std::string_view s)
{
    const bool dq = s.find('\'') != std::string_view::npos && s.find('"') == std::string_view::npos;
    std::string out(1, dq ? '"' : '\'');
    for (char c : s) {
        if (c == '\\')
            out += "\\\\";
        else if (c == '\'' && !dq)
            out += "\\'";
        else if (c == '\n')
            out += "\\n";
        else if (c == '\t')
            out += "\\t";
        else
            out += c;
    }
    return out + (dq ? '"' : '\'');
}
std::string seq(const std::vector<std::string>& v, bool tuple)
{
    std::string out = tuple ? "(" : "[";
    for (size_t i = 0; i < v.size(); ++i)
        out += (i ? ", " : "") + repr(v[i]);
    if (tuple && v.size() == 1)
        out += ",";
    return out + (tuple ? ")" : "]");
}

using Keys = std::vector<std::string>;

class Verifier {
public:
    std::vector<std::string> w;

    void verify(const Value& c)
    {
        if (!c.is_object()) {
            w.push_back(std::format("root: expected a JSON object (dict), got {}", type_of(c)));
            return;
        }
        if (const Value* ic = get(c, "instruction_caption")) {
            unknown(c, {"instruction_caption"}, "root");
            instruction(*ic);
            return;
        }
        unknown(c, {"high_level_description", "style_description", "compositional_deconstruction"}, "root");
        if (const Value* h = get(c, "high_level_description"); h && !h->is_string())
            w.push_back(std::format("high_level_description: expected a string, got {}", type_of(*h)));
        if (const Value* s = get(c, "style_description"))
            style(*s);
        if (const Value* cd = get(c, "compositional_deconstruction"))
            composition(*cd);
        else
            w.push_back("root: 'compositional_deconstruction' must exist");
    }

private:
    void unknown(const Value& o, std::set<std::string> known, const std::string& path)
    {
        Keys u;
        for (const auto& [k, _] : o.get_object())
            if (!known.contains(k))
                u.push_back(k);
        if (!u.empty())
            w.push_back(std::format("{}: unknown keys {} (not in schema)", path, seq(u, false)));
    }
    void order(const Value& o, const Keys& expected, const std::string& path)
    {
        Keys present, extra;
        for (const auto& [k, _] : o.get_object())
            (std::ranges::contains(expected, k) ? present : extra).push_back(k);
        if (present != expected)
            w.push_back(std::format("{}: key order is {}, expected {}", path, seq(present, true), seq(expected, true)));
        if (!extra.empty())
            w.push_back(std::format("{}: keys {} are not allowed in this context", path, seq(extra, false)));
    }
    void instruction(const Value& ic)
    {
        if (!ic.is_object()) {
            w.push_back("instruction_caption: expected a dict");
            return;
        }
        const Keys keys = {"high_level_instruction", "content_change_instructions", "content_that_stay_the_same",
                           "style_change_instructions", "style_that_stay_the_same"};
        Keys missing;
        for (const auto& k : keys)
            if (!has(ic, k))
                missing.push_back(k);
        if (!missing.empty()) {
            w.push_back(std::format("instruction_caption: keys {} must exist", seq(missing, false)));
            return;
        }
        order(ic, keys, "instruction_caption");
        if (const Value* h = get(ic, keys[0]); !h->is_string())
            w.push_back(std::format("instruction_caption.high_level_instruction: expected a string, got {}", type_of(*h)));
        for (size_t k = 1; k < keys.size(); ++k) {
            const Value& entries = *get(ic, keys[k]);
            if (!entries.is_array()) {
                w.push_back(std::format("instruction_caption.{}: expected a list", keys[k]));
                continue;
            }
            for (size_t i = 0; i < entries.get_array().size(); ++i) {
                const Value& e = entries.get_array()[i];
                const std::string path = std::format("instruction_caption.{}[{}]", keys[k], i);
                if (!e.is_object()) {
                    w.push_back(path + ": expected a dict");
                    continue;
                }
                Keys miss;
                for (const char* f : {"type", "desc"})
                    if (!has(e, f))
                        miss.push_back(f);
                if (!miss.empty()) {
                    w.push_back(std::format("{}: keys {} must exist", path, seq(miss, false)));
                    continue;
                }
                order(e, {"type", "desc"}, path);
                for (const char* f : {"type", "desc"})
                    if (const Value* v = get(e, f); !v->is_string())
                        w.push_back(std::format("{}.{}: expected a string, got {}", path, f, type_of(*v)));
            }
        }
    }
    void palette(const Value& p, const std::string& path, size_t most)
    {
        if (!p.is_array()) {
            w.push_back(path + ": expected a list");
            return;
        }
        if (p.get_array().size() > most) {
            w.push_back(std::format("{}: too many colors ({}), expected at most {}", path, p.get_array().size(), most));
            return;
        }
        for (size_t i = 0; i < p.get_array().size(); ++i) {
            const Value& c = p.get_array()[i];
            const bool ok = c.is_string() && c.get_string().size() == 7 && c.get_string()[0] == '#' &&
                            std::all_of(c.get_string().begin() + 1, c.get_string().end(), [](char h) {
                                return (h >= '0' && h <= '9') || (h >= 'A' && h <= 'F');
                            });
            if (!ok)
                w.push_back(std::format("{}[{}]: '{}' is not a valid #RRGGBB hex color", path, i,
                                        str_of(c)));
        }
    }
    void style(const Value& sd)
    {
        if (!sd.is_object()) {
            w.push_back("style_description: expected a dict");
            return;
        }
        unknown(sd, {"aesthetics", "lighting", "photo", "art_style", "medium", "color_palette"}, "style_description");
        const bool photo = has(sd, "photo"), art = has(sd, "art_style");
        if (photo && art) {
            w.push_back("style_description: contains both 'photo' and 'art_style'; expected exactly one");
            return;
        }
        if (!photo && !art) {
            w.push_back("style_description: expected one of 'photo' (for photo captions) or 'art_style' (for non-photo "
                        "captions)");
            return;
        }
        Keys keys = photo ? Keys{"aesthetics", "lighting", "photo", "medium"}
                          : Keys{"aesthetics", "lighting", "medium", "art_style"};
        if (has(sd, "color_palette"))
            keys.push_back("color_palette");
        order(sd, keys, "style_description");
        if (const Value* p = get(sd, "color_palette"))
            palette(*p, "style_description.color_palette", 16);
    }
    void composition(const Value& cd)
    {
        if (!cd.is_object()) {
            w.push_back("compositional_deconstruction: expected a dict");
            return;
        }
        const Value* bg = get(cd, "background");
        if (!bg) {
            w.push_back("compositional_deconstruction: 'background' must exist");
            return;
        }
        if (!bg->is_string()) {
            w.push_back(std::format("compositional_deconstruction.background: expected a string, got {}", type_of(*bg)));
            return;
        }
        const Value* el = get(cd, "elements");
        if (!el) {
            w.push_back("compositional_deconstruction: 'elements' must exist");
            return;
        }
        order(cd, {"background", "elements"}, "compositional_deconstruction");
        if (!el->is_array()) {
            w.push_back("compositional_deconstruction.elements: expected a list");
            return;
        }
        for (size_t i = 0; i < el->get_array().size(); ++i)
            element(i, el->get_array()[i]);
    }
    void element(size_t i, const Value& e)
    {
        const std::string path = std::format("elements[{}]", i);
        if (!e.is_object()) {
            w.push_back(path + ": expected a dict");
            return;
        }
        unknown(e, {"type", "bbox", "text", "desc", "color_palette"}, path);
        const Value* t = get(e, "type");
        if (!t) {
            w.push_back(path + ": 'type' must exist");
            return;
        }
        const bool text = t->is_string() && t->get_string() == "text";
        if (!text && !(t->is_string() && t->get_string() == "obj")) {
            w.push_back(path + ": 'type' must be one of frozenset({'obj', 'text'})");
            return;
        }
        Keys keys = {"type"};
        if (has(e, "bbox"))
            keys.push_back("bbox");
        if (text)
            keys.push_back("text");
        keys.push_back("desc");
        if (has(e, "color_palette"))
            keys.push_back("color_palette");
        order(e, keys, path);
        if (const Value* b = get(e, "bbox"))
            bbox(path, *b);
        if (const Value* p = get(e, "color_palette"))
            palette(*p, path + ".color_palette", 5);
    }
    void bbox(const std::string& path, const Value& b)
    {
        if (!b.is_array() || b.get_array().size() != 4) {
            w.push_back(path + ".bbox: expected [ymin, xmin, ymax, xmax]");
            return;
        }
        // Python's booleans count as whole numbers.
        double v[4];
        for (int k = 0; k < 4; ++k) {
            const Value& x = b.get_array()[size_t(k)];
            if (!x.holds<int64_t>() && !x.is_boolean()) {
                w.push_back(path + ".bbox: all values must be int");
                return;
            }
            v[k] = x.is_boolean() ? double(x.get_boolean()) : double(x.get<int64_t>());
        }
        auto num = [](double d) { return std::format("{:.0f}", d); };
        if (!std::all_of(v, v + 4, [](double d) { return d >= 0 && d <= 1000; }))
            w.push_back(std::format("{}.bbox: values must be in [0, 1000], got [{}, {}, {}, {}]", path, num(v[0]),
                                    num(v[1]), num(v[2]), num(v[3])));
        if (v[0] > v[2])
            w.push_back(std::format("{}.bbox: ymin ({}) > ymax ({})", path, num(v[0]), num(v[2])));
        if (v[1] > v[3])
            w.push_back(std::format("{}.bbox: xmin ({}) > xmax ({})", path, num(v[1]), num(v[3])));
    }
};

// \u escapes of non-ASCII characters in text with no literal non-ASCII character: written with ASCII escaping.
std::vector<std::string> escapes(std::string_view raw)
{
    if (std::ranges::any_of(raw, [](char c) { return uint8_t(c) > 0x7f; }))
        return {};
    std::set<std::string> seen;
    size_t count = 0;
    for (size_t i = 0; i + 6 <= raw.size(); ++i) {
        if (raw[i] != '\\' || raw[i + 1] != 'u')
            continue;
        const std::string_view h = raw.substr(i + 2, 4);
        if (!std::ranges::all_of(h, [](char c) { return std::isxdigit(uint8_t(c)); }))
            continue;
        if (std::stoul(std::string(h), nullptr, 16) < 0x80)
            continue;
        ++count;
        seen.insert("\\u" + std::string(h));
    }
    if (!count)
        return {};
    std::string ex;
    size_t n = 0;
    for (const auto& s : seen)
        if (n++ < 3)
            ex += (ex.empty() ? "" : ", ") + s;
    return {std::format("raw text: found {} non-ASCII unicode escape(s) (e.g. {}{}) and no literal non-ASCII "
                        "characters. This usually means the file was saved with ensure_ascii=True; please re-save "
                        "with json.dump(..., ensure_ascii=False) so non-ASCII characters are stored as literal UTF-8. "
                        "Note: this is a warning, not an error, because the escapes could have been written "
                        "intentionally — we cannot tell from the file alone.",
                        count, ex, seen.size() > 3 ? ", ..." : "")};
}

} // namespace

std::vector<std::string> verify_caption(std::string_view prompt)
{
    const size_t first = prompt.find_first_not_of(" \t\n\r\f\v");
    if (first == std::string_view::npos || prompt[first] != '{')
        return {};
    auto out = escapes(prompt);
    Value v;
    const std::string text(prompt);
    if (const auto ec = glz::read_json(v, text)) {
        out.push_back(std::format("invalid JSON: {}", glz::format_error(ec, text)));
        return out;
    }
    Verifier ver;
    ver.verify(v);
    out.insert(out.end(), ver.w.begin(), ver.w.end());
    return out;
}

} // namespace mako::image
