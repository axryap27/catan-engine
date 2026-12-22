// GraphNet (graphnet.h): the forward pass against a plain double-precision reference written
// from graphnet.py, for every config option; batch, chunk, thread and input-layout invariance;
// the backends and mixings against each other; masks; and the weights file's checks.
// (train/tests/test_graphnet_cpp.py compares against torch itself.)

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../src/graph_kernels.h"
#include "catan/graphnet.h"
#include "graph_testing.h"

using namespace catan;
using namespace catan::graph_testing;

namespace {

struct Out {
    std::vector<float> logits, value;
};

Out run(const GraphNet& net, const std::vector<float>& x, int batch,
        const uint8_t* mask = nullptr) {
    Out o{std::vector<float>(static_cast<size_t>(batch) * net.mask_size()),
          std::vector<float>(batch)};
    GraphNet::Scratch scratch;
    net.forward(x.data(), batch, o.logits.data(), o.value.data(), scratch, mask);
    return o;
}

GraphNet parse(const File& f) {
    return GraphNet::parse(f.bytes.data(), f.bytes.size());
}

// Max over outputs of |got - want| / (1 + |want|).
double rel_error(const Out& o, const Spec& s, const Tensors& t, const std::vector<float>& x,
                 int batch) {
    Reference ref(s, t);
    double worst = 0;
    const int m = s.mask_size();
    for (int p = 0; p < batch; ++p) {
        const auto [logits, value] = ref.forward(x.data() + static_cast<size_t>(p) * s.input_size());
        for (int i = 0; i < m; ++i) {
            worst = std::max(worst, std::abs(o.logits[p * m + i] - logits[i]) / (1 + std::abs(logits[i])));
        }
        worst = std::max(worst, std::abs(o.value[p] - value) / (1 + std::abs(value)));
    }
    return worst;
}

void check_config(const Spec& s, int batch = 3) {
    const File f = random_file(s, 7);
    GraphNet net = parse(f);
    REQUIRE(net.input_size() == s.input_size());
    REQUIRE(net.mask_size() == s.mask_size());
    const auto x = random_inputs(s, batch, 11);
    CHECK(rel_error(run(net, x, batch), s, f.tensors, x, batch) < 5e-5);
    net.set_mixing(GraphNet::Mixing::dense);
    CHECK(rel_error(run(net, x, batch), s, f.tensors, x, batch) < 5e-5);
    if (GraphNet::blas_available()) {
        net.set_mixing(GraphNet::Mixing::sparse);
        net.set_backend(GraphNet::Backend::blas);
        CHECK(rel_error(run(net, x, batch), s, f.tensors, x, batch) < 5e-5);
    }
}

}  // namespace

TEST_CASE("graphnet: GELU's erf is within 4e-7 of std::erf (about 6 float ulps near 1)", "[graphnet]") {
    double worst = 0;
    for (int i = -100000; i <= 100000; ++i) {
        const float x = static_cast<float>(i) * 1e-4f;
        worst = std::max(worst, std::abs(graph_detail::erf1(x) - std::erf(static_cast<double>(x))));
        float v[4] = {x, -x, x * 0.5f, x * 2};
        graph_detail::store4(v, graph_detail::erf4(graph_detail::load4(v)));
        worst = std::max(worst, std::abs(v[0] - std::erf(static_cast<double>(x))));
    }
    CHECK(worst < 4e-7);
}

TEST_CASE("graphnet: exp4 is within 2 ulp of exp on the softmax's range", "[graphnet]") {
    double worst = 0;
    for (int i = 0; i <= 80000; ++i) {
        const float x = -static_cast<float>(i) * 1e-3f;
        float v[4] = {x, x, x, x};
        graph_detail::store4(v, graph_detail::exp4(graph_detail::load4(v)));
        const double want = std::exp(static_cast<double>(x));
        worst = std::max(worst, std::abs(v[0] - want) / want);
    }
    CHECK(worst < 3e-7);
}

TEST_CASE("graphnet: matches the reference for every config option", "[graphnet]") {
    Spec s;
    SECTION("LayerNorm, default") { check_config(s); }
    SECTION("RMSNorm") {
        s.rms = true;
        s.eps = std::numeric_limits<float>::epsilon();
        check_config(s);
    }
    SECTION("attention") {
        s.attention_layers = 2;
        check_config(s);
    }
    SECTION("attention, RMSNorm, one head") {
        s.attention_layers = 1;
        s.attention_heads = 1;
        s.rms = true;
        check_config(s);
    }
    SECTION("global stream every block, and never") {
        s.global_every = 1;
        check_config(s);
        s.global_every = 5;
        check_config(s);
    }
    SECTION("no HexBlocks") {
        s.depth = 0;
        check_config(s);
    }
    SECTION("log1p inputs") {
        s.log1p = true;
        check_config(s);
    }
    SECTION("widths that are not multiples of 4 or 16") {
        s.width = 10, s.hidden = 7, s.global_width = 9, s.head = 13, s.attention_layers = 1;
        s.attention_heads = 2;
        check_config(s);
    }
    SECTION("a 1v1 mask layout (fewer player entries, sections reordered)") {
        s.sections = {{"type", 13}, {"settlement", 54}, {"city", 54}, {"edge", 72},
                      {"tile", 19}, {"devcard", 5},     {"player", 1}, {"resource", 5}};
        check_config(s);
        s.sections = {{"tile", 19}, {"type", 9}, {"edge", 72}, {"settlement", 54},
                      {"resource", 5}, {"city", 54}};
        check_config(s);
    }
    SECTION("the proposed sizes, with attention") {
        s = Spec::proposed();
        s.attention_layers = 1;
        check_config(s, 2);
    }
}

TEST_CASE("graphnet: a position gives the same bits in any batch, chunk and layout",
          "[graphnet]") {
    Spec s;
    s.attention_layers = 1;
    const File f = random_file(s, 3);
    GraphNet net = parse(f);
    const int batch = 37;
    const auto x = random_inputs(s, batch, 5);
    const Out all = run(net, x, batch);
    for (int chunk : {1, 3, 16, 64}) {
        net.set_chunk(chunk);
        const Out o = run(net, x, batch);
        CHECK(o.logits == all.logits);
        CHECK(o.value == all.value);
    }
    // One position alone.
    const int m = net.mask_size(), n = net.input_size();
    for (int p : {0, 17, 36}) {
        const std::vector<float> one(x.begin() + p * n, x.begin() + (p + 1) * n);
        const Out o = run(net, one, 1);
        CHECK(std::equal(o.logits.begin(), o.logits.end(), all.logits.begin() + p * m));
        CHECK(o.value[0] == all.value[p]);
    }
    // The four tensors as separate arrays.
    std::vector<float> corners, edges, tiles, global;
    for (int p = 0; p < batch; ++p) {
        const float* row = x.data() + p * n;
        corners.insert(corners.end(), row, row + 54 * s.fc);
        row += 54 * s.fc;
        edges.insert(edges.end(), row, row + 72 * s.fe);
        row += 72 * s.fe;
        tiles.insert(tiles.end(), row, row + 19 * s.ft);
        row += 19 * s.ft;
        global.insert(global.end(), row, row + s.fg);
    }
    Out o{std::vector<float>(all.logits.size()), std::vector<float>(batch)};
    GraphNet::Scratch scratch;
    net.forward(corners.data(), edges.data(), tiles.data(), global.data(), batch,
                o.logits.data(), o.value.data(), scratch);
    CHECK(o.logits == all.logits);
    CHECK(o.value == all.value);
}

TEST_CASE("graphnet: threads with their own scratch agree with one thread", "[graphnet]") {
    Spec s;
    const File f = random_file(s, 9);
    const GraphNet net = parse(f);
    const int batch = 20;
    const auto x = random_inputs(s, batch, 1);
    const Out want = run(net, x, batch);
    std::vector<Out> got(4);
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            for (int i = 0; i < 5; ++i) got[t] = run(net, x, batch);
        });
    }
    for (auto& t : threads) t.join();
    for (const Out& o : got) {
        CHECK(o.logits == want.logits);
        CHECK(o.value == want.value);
    }
}

TEST_CASE("graphnet: a mask sets illegal logits to -inf and leaves the rest", "[graphnet]") {
    Spec s;
    const File f = random_file(s, 4);
    const GraphNet net = parse(f);
    const int batch = 4, m = net.mask_size();
    const auto x = random_inputs(s, batch, 2);
    const Out plain = run(net, x, batch);
    std::vector<uint8_t> mask(static_cast<size_t>(batch) * m, 0);
    // 0: only type entries; 1: everything; 2: some roads and a tile; 3: one city.
    for (int i = 0; i < 13; ++i) mask[i] = 1;
    for (int i = 0; i < m; ++i) mask[m + i] = 1;
    mask[2 * m + net.section_start("edge") + 5] = 1;
    mask[2 * m + net.section_start("edge") + 71] = 1;
    mask[2 * m + net.section_start("tile") + 3] = 1;
    mask[3 * m + net.section_start("city") + 53] = 1;
    mask[3 * m + 0] = 1;
    const Out masked = run(net, x, batch, mask.data());
    CHECK(masked.value == plain.value);
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i]) {
            CHECK(masked.logits[i] == plain.logits[i]);
        } else {
            CHECK(masked.logits[i] == -std::numeric_limits<float>::infinity());
        }
    }
}

TEST_CASE("graphnet: the backends and mixings agree", "[graphnet]") {
    Spec s = Spec::proposed();
    const File f = random_file(s, 21);
    GraphNet net = parse(f);
    const int batch = 9;
    const auto x = random_inputs(s, batch, 3);
    const Out base = run(net, x, batch);
    const auto close = [&](const Out& o) {
        double worst = 0;
        for (size_t i = 0; i < o.logits.size(); ++i)
            worst = std::max(worst, std::abs(static_cast<double>(o.logits[i]) - base.logits[i]) /
                                        (1 + std::abs(base.logits[i])));
        for (size_t i = 0; i < o.value.size(); ++i)
            worst = std::max(worst, std::abs(static_cast<double>(o.value[i]) - base.value[i]) /
                                        (1 + std::abs(base.value[i])));
        return worst;
    };
    net.set_mixing(GraphNet::Mixing::dense);
    CHECK(close(run(net, x, batch)) < 2e-5);
    if (GraphNet::blas_available()) {
        net.set_backend(GraphNet::Backend::blas);
        CHECK(close(run(net, x, batch)) < 2e-5);
        net.set_mixing(GraphNet::Mixing::sparse);
        CHECK(close(run(net, x, batch)) < 2e-5);
    } else {
        CHECK_THROWS_AS(net.set_backend(GraphNet::Backend::blas), std::logic_error);
    }
}

TEST_CASE("graphnet: P(win) is the sigmoid of the value logit", "[graphnet]") {
    CHECK(GraphNet::win_probability(0) == 0.5f);
    CHECK(std::abs(GraphNet::win_probability(2) - 1 / (1 + std::exp(-2.0))) < 1e-7);
    CHECK(GraphNet::win_probability(-200) == 0.0f);
    CHECK(GraphNet::win_probability(200) == 1.0f);
}

TEST_CASE("graphnet: the weights file is checked", "[graphnet]") {
    Spec s;
    s.feature_version = 42;
    const File good = random_file(s, 1);
    const GraphNet net = parse(good);
    CHECK(net.config().feature_version == 42);
    CHECK(net.config().width == s.width);
    CHECK(net.section_start("settlement") == 13);
    CHECK(net.section_start("resource") == 220);
    CHECK(net.section_start("nope") == -1);
    const auto bad = [](std::vector<uint8_t> b) {
        return [b] { GraphNet::parse(b.data(), b.size()); };
    };
    auto b = good.bytes;
    b[0] = 'X';
    CHECK_THROWS_AS(bad(b)(), std::invalid_argument);
    b = good.bytes;
    b[8] = 2;  // version
    CHECK_THROWS_AS(bad(b)(), std::invalid_argument);
    b = good.bytes;
    b.pop_back();
    CHECK_THROWS_AS(bad(b)(), std::invalid_argument);
    b = good.bytes;
    b.push_back(0);
    CHECK_THROWS_AS(bad(b)(), std::invalid_argument);
    b = std::vector<uint8_t>(good.bytes.begin(), good.bytes.begin() + 40);
    CHECK_THROWS_AS(bad(b)(), std::invalid_argument);
    b = good.bytes;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(b.data() + b.size() - 8, &nan, 4);
    CHECK_THROWS_AS(bad(b)(), std::invalid_argument);

    Spec t = s;
    t.sections[3].second = 71;  // edge
    CHECK_THROWS_AS(parse(random_file(t, 1)), std::invalid_argument);
    t = s;
    t.sections.erase(t.sections.begin() + 4);  // tile
    CHECK_THROWS_AS(parse(random_file(t, 1)), std::invalid_argument);
    t = s;
    t.sections[0].first = "player";  // twice
    CHECK_THROWS_AS(parse(random_file(t, 1)), std::invalid_argument);
    t = s;
    t.attention_layers = 1;
    t.attention_heads = 3;  // 16 % 3
    CHECK_THROWS_AS(parse(random_file(t, 1)), std::invalid_argument);
    try {
        GraphNet::parse(good.bytes.data(), good.bytes.size() - 4);
    } catch (const std::invalid_argument& e) {
        CHECK(std::string(e.what()).find("GraphNet weights:") == 0);
    }
}
