#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace mako::image {

// Ideogram 4.6's JSON captions checked against their schema, as its release checks them before generating: a prompt
// that starts with '{' must be a text-to-image caption (high_level_description, style_description,
// compositional_deconstruction with its background and elements: their keys in the schema's order, bboxes of four
// whole numbers in [0, 1000], palettes of #RRGGBB colours) or an edit's instruction caption; non-ASCII characters
// written as \u escapes alone are flagged too. Returns what is wrong (empty: fine, or not JSON).
std::vector<std::string> verify_caption(std::string_view prompt);

} // namespace mako::image
