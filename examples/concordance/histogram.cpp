#include "words.h"

Counts histogram(const Words& words) {
    Counts counts;
    for (auto& word : words) ++counts[word];
    return counts;
}
