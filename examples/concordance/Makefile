CXXFLAGS = -std=c++17 -O2
concordance: main.o histogram.o rank.o tokenize.o
	$(CXX) $^ -o $@
main.o histogram.o rank.o tokenize.o: words.h
