#include "words.h"
#include <algorithm>

Words ranked(const Counts& counts) {
    Words keys;
    for (auto& entry : counts) keys.push_back(entry.first);
    std::sort(keys.begin(), keys.end(), [&](const auto& a, const auto& b) {
        auto x = counts.at(a), y = counts.at(b);
        return x == y ? a < b : x > y;
    });
    return keys;
}
