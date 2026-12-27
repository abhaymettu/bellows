#pragma once
#include <istream>
#include <string>
#include <unordered_map>
#include <vector>

using Words = std::vector<std::string>;
using Counts = std::unordered_map<std::string, int>;
Words tokenize(std::istream& input);
Counts histogram(const Words& words);
Words ranked(const Counts& counts);
