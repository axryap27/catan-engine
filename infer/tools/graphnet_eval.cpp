// Runs a GraphNet weights file on a batch of inputs from a file and writes the outputs: the
// bridge train/tests/test_graphnet_cpp.py uses to compare the C++ forward pass with torch's
// (the Python module does not expose GraphNet yet).
//
//   graphnet_eval WEIGHTS INPUTS OUTPUTS [--mask MASK] [--backend portable|blas]
//                 [--mixing sparse|dense] [--chunk N]
//
// INPUTS: float32 little-endian, batch x input_size (GraphNet.split_flat's order); the batch is
// the file's length over input_size. MASK: uint8, batch x mask_size. OUTPUTS: float32, the
// logits (batch x mask_size) then the value logits (batch). Prints "batch input_size mask_size".

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "catan/graphnet.h"

namespace {

std::vector<char> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::fprintf(stderr,
                         "usage: graphnet_eval WEIGHTS INPUTS OUTPUTS [--mask MASK] "
                         "[--backend portable|blas] [--mixing sparse|dense] [--chunk N]\n");
            return 2;
        }
        const std::vector<char> weights = read_file(argv[1]);
        catan::GraphNet net = catan::GraphNet::parse(weights.data(), weights.size());
        std::string mask_path;
        for (int i = 4; i + 1 < argc; i += 2) {
            const std::string flag = argv[i], value = argv[i + 1];
            if (flag == "--mask") {
                mask_path = value;
            } else if (flag == "--backend") {
                net.set_backend(value == "blas" ? catan::GraphNet::Backend::blas
                                                : catan::GraphNet::Backend::portable);
            } else if (flag == "--mixing") {
                net.set_mixing(value == "dense" ? catan::GraphNet::Mixing::dense
                                                : catan::GraphNet::Mixing::sparse);
            } else if (flag == "--chunk") {
                net.set_chunk(std::stoi(value));
            } else {
                throw std::runtime_error("unknown flag " + flag);
            }
        }
        const std::vector<char> raw = read_file(argv[2]);
        const size_t row = sizeof(float) * net.input_size();
        if (raw.size() % row) throw std::runtime_error("inputs are not a whole number of rows");
        const int batch = static_cast<int>(raw.size() / row);
        std::vector<float> inputs(raw.size() / sizeof(float));
        std::memcpy(inputs.data(), raw.data(), raw.size());
        std::vector<char> mask;
        if (!mask_path.empty()) {
            mask = read_file(mask_path);
            if (mask.size() != static_cast<size_t>(batch) * net.mask_size())
                throw std::runtime_error("mask is not batch x mask_size bytes");
        }
        std::vector<float> out(static_cast<size_t>(batch) * (net.mask_size() + 1));
        catan::GraphNet::Scratch scratch;
        net.forward(inputs.data(), batch, out.data(),
                    out.data() + static_cast<size_t>(batch) * net.mask_size(), scratch,
                    mask.empty() ? nullptr : reinterpret_cast<const uint8_t*>(mask.data()));
        std::ofstream o(argv[3], std::ios::binary);
        o.write(reinterpret_cast<const char*>(out.data()),
                static_cast<std::streamsize>(out.size() * sizeof(float)));
        if (!o) throw std::runtime_error(std::string("cannot write ") + argv[3]);
        std::printf("%d %d %d\n", batch, net.input_size(), net.mask_size());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "graphnet_eval: %s\n", e.what());
        return 1;
    }
}
