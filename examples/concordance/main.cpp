#include "words.h"
#include <iostream>

int main() {
    auto counts = histogram(tokenize(std::cin));
    for (auto& word : ranked(counts))
        std::cout << word << " " << counts.at(word) << "\n";
}
