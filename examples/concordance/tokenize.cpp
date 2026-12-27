#include "words.h"
#include <algorithm>
#include <cctype>

Words tokenize(std::istream& input) {
    Words words;
    for (std::string word; input >> word;) {
        word.erase(std::remove_if(word.begin(), word.end(),
            [](unsigned char c) { return !std::isalnum(c); }), word.end());
        std::transform(word.begin(), word.end(), word.begin(),
            [](unsigned char c) { return std::tolower(c); });
        if (!word.empty()) words.push_back(word);
    }
    return words;
}
