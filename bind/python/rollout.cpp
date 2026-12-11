// The `catan_engine` bindings of infer/ and selfplay/: Network, with MlpNet and TileNet (policy
// networks loaded from export.py's weights files), and rollout() (selfplay/rollout.h: a batch
// of games played to the end in C++, on several threads). The API is fixed by
// catan_engine.pyi; bad arguments raise ValueError.

#include "catan/rollout.h"

#include "catan/expert.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "catan/encode.h"
#include "catan/mlp.h"
#include "catan/network.h"
#include "catan/tilenet.h"

namespace py = pybind11;
using namespace std;
using namespace catan;

namespace {

// A network of type Net (Mlp or TileNet) read from a weights file's bytes.
template <class Net>
shared_ptr<Net> load(const py::bytes& weights) {
    const string_view data = weights;
    try {
        return make_shared<Net>(Net::parse(data.data(), data.size()));
    } catch (const invalid_argument& e) {
        throw py::value_error(e.what());
    }
}

// (logits (B, MASK_SIZE) float32, value (B,) float32 or None) for obs (B, OBS_SIZE) uint8.
py::tuple net_forward(const Network& net, const py::handle& obs_arg) {
    const py::array a = py::array::ensure(obs_arg);
    if (!a || a.ndim() != 2 || a.shape(1) != OBS_SIZE || a.dtype().kind() != 'u' ||
        a.dtype().itemsize() != 1) {
        throw py::value_error("forward: obs must be a uint8 array of shape (B, " +
                              to_string(OBS_SIZE) + ")");
    }
    using U8 = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
    const U8 obs = U8::ensure(a);
    const py::ssize_t rows = obs.shape(0);
    py::array_t<float> logits(vector<py::ssize_t>{rows, MASK_SIZE});
    py::object value = py::none();
    float* vp = nullptr;
    if (net.has_value()) {
        py::array_t<float> v(rows);
        vp = v.mutable_data();
        value = v;
    }
    const uint8_t* op = obs.data();
    float* lp = logits.mutable_data();
    {
        py::gil_scoped_release nogil;
        Network::Scratch scratch;
        for (py::ssize_t r = 0; r < rows; ++r) {
            net.forward(op + r * OBS_SIZE, lp + r * MASK_SIZE, vp ? vp + r : nullptr, scratch);
        }
    }
    return py::make_tuple(logits, value);
}

template <class T>
py::array_t<T> array_of(const vector<T>& v) {
    py::array_t<T> out(static_cast<py::ssize_t>(v.size()));
    if (!v.empty()) memcpy(out.mutable_data(), v.data(), v.size() * sizeof(T));
    return out;
}

py::dict rollout(const vector<shared_ptr<const Network>>& nets, const py::handle& lineup_arg,
                 uint64_t first_seed, bool standard_board, uint64_t seed, int64_t threads,
                 bool record, bool trace) {
    if (nets.empty())
        throw py::value_error("rollout: need at least one net (nets[0] is the learner)");
    const py::array a = py::array::ensure(lineup_arg);
    if (!a || a.ndim() != 2 || a.shape(0) < 1 || a.shape(1) != NUM_PLAYERS ||
        (a.dtype().kind() != 'i' && a.dtype().kind() != 'u')) {
        throw py::value_error("rollout: lineup must be an integer array of shape (games >= 1, 4)");
    }
    using I64 = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
    const I64 ids = I64::ensure(a);
    const py::ssize_t games = ids.shape(0);
    vector<int8_t> lineup(static_cast<size_t>(games) * NUM_PLAYERS);
    const auto n_nets = static_cast<int64_t>(nets.size());
    for (size_t i = 0; i < lineup.size(); ++i) {
        const int64_t id = ids.data()[i];
        if (id < GREEDY_CONTROLLER || id >= n_nets) {
            throw py::value_error(
                "rollout: lineup ids must be GREEDY (-2), RANDOM (-1) or a net 0.." +
                to_string(n_nets - 1) + ", got " + to_string(id));
        }
        lineup[i] = static_cast<int8_t>(id);
    }
    if (threads < 1) {
        throw py::value_error("rollout: threads must be at least 1, got " + to_string(threads));
    }
    vector<const Network*> raw;
    for (const auto& net : nets) {
        if (!net) throw py::value_error("rollout: a net is None");
        raw.push_back(net.get());
    }
    RolloutOptions options;
    options.first_seed = first_seed;
    options.standard_board = standard_board;
    options.seed = seed;
    options.threads = static_cast<int>(min<int64_t>(threads, 1024));
    options.record = record;
    options.trace = trace;

    vector<GameRecord> records;
    {
        // `nets` holds a reference to every network until we return.
        py::gil_scoped_release nogil;
        records = run_rollout(raw, lineup, options);
    }

    // Learner moves, game by game.
    size_t moves = 0, traced = 0;
    int64_t decisions = 0;
    for (const GameRecord& r : records) {
        moves += r.moves.size();
        traced += r.trace.size();
        decisions += r.decisions;
    }
    const auto m = static_cast<py::ssize_t>(moves);
    py::array_t<uint8_t> obs(vector<py::ssize_t>{m, OBS_SIZE});
    py::array_t<uint8_t> mask(vector<py::ssize_t>{m, MASK_SIZE});
    py::array_t<int64_t> types(m), args(m), game(m), seat(m);
    py::array_t<float> log_prob(m);
    py::array_t<int8_t> winner(games);
    py::array_t<int64_t> vp(vector<py::ssize_t>{games, NUM_PLAYERS});
    py::array_t<int64_t> turns(games);
    py::array_t<int64_t> trace_game(static_cast<py::ssize_t>(traced)),
        trace_seat(static_cast<py::ssize_t>(traced)),
        trace_controller(static_cast<py::ssize_t>(traced)),
        trace_type(static_cast<py::ssize_t>(traced)), trace_arg(static_cast<py::ssize_t>(traced));
    py::array_t<float> trace_log_prob(static_cast<py::ssize_t>(traced));
    {
        uint8_t* op = obs.mutable_data();
        uint8_t* mp = mask.mutable_data();
        int64_t *tp = types.mutable_data(), *ap = args.mutable_data(), *gp = game.mutable_data(),
                *sp = seat.mutable_data();
        float* lp = log_prob.mutable_data();
        int64_t *tg = trace_game.mutable_data(), *ts = trace_seat.mutable_data(),
                *tc = trace_controller.mutable_data(), *tt = trace_type.mutable_data(),
                *ta = trace_arg.mutable_data();
        float* tl = trace_log_prob.mutable_data();
        int8_t* wp = winner.mutable_data();
        int64_t* vpp = vp.mutable_data();
        int64_t* np = turns.mutable_data();
        py::gil_scoped_release nogil;
        size_t at = 0, t_at = 0;
        for (size_t i = 0; i < records.size(); ++i) {
            const GameRecord& r = records[i];
            const size_t n = r.moves.size();
            if (n) {
                memcpy(op + at * OBS_SIZE, r.obs.data(), n * OBS_SIZE);
                memcpy(mp + at * MASK_SIZE, r.mask.data(), n * MASK_SIZE);
            }
            for (const RecordedMove& mv : r.moves) {
                tp[at] = mv.type;
                ap[at] = mv.arg;
                gp[at] = static_cast<int64_t>(i);
                sp[at] = mv.seat;
                lp[at] = mv.log_prob;
                ++at;
            }
            for (const TracedMove& tm : r.trace) {
                tg[t_at] = static_cast<int64_t>(i);
                ts[t_at] = tm.seat;
                tc[t_at] = tm.controller;
                tt[t_at] = tm.type;
                ta[t_at] = tm.arg;
                tl[t_at] = tm.log_prob;
                ++t_at;
            }
            wp[i] = r.winner;
            for (int p = 0; p < NUM_PLAYERS; ++p) vpp[i * NUM_PLAYERS + p] = r.vp[p];
            np[i] = r.turns;
        }
    }

    py::dict out;
    out["obs"] = obs;
    out["mask"] = mask;
    out["types"] = types;
    out["args"] = args;
    out["log_prob"] = log_prob;
    out["game"] = game;
    out["seat"] = seat;
    out["winner"] = winner;
    out["vp"] = vp;
    out["turns"] = turns;
    out["decisions"] = decisions;
    if (trace) {
        out["trace_game"] = trace_game;
        out["trace_seat"] = trace_seat;
        out["trace_controller"] = trace_controller;
        out["trace_type"] = trace_type;
        out["trace_arg"] = trace_arg;
        out["trace_log_prob"] = trace_log_prob;
    }
    return out;
}

py::dict expert_games(const shared_ptr<const Network>& net, int64_t games, uint64_t first_seed,
                      uint64_t seed, int64_t threads, int64_t simulations,
                      int64_t determinizations, double c_puct, double temperature,
                      const string& opponents) {
    if (!net) throw py::value_error("expert_games: net is None");
    if (games < 1 || games > (int64_t{1} << 30)) {
        throw py::value_error("expert_games: games must be in 1 .. 2^30, got " + to_string(games));
    }
    if (threads < 1) {
        throw py::value_error("expert_games: threads must be at least 1, got " +
                              to_string(threads));
    }
    if (simulations < 2 || simulations > (int64_t{1} << 20)) {
        throw py::value_error("expert_games: simulations must be in 2 .. 2^20, got " +
                              to_string(simulations));
    }
    if (determinizations < 1 || determinizations > (int64_t{1} << 20)) {
        throw py::value_error("expert_games: determinizations must be in 1 .. 2^20");
    }
    ExpertOptions options;
    options.first_seed = first_seed;
    options.seed = seed;
    options.threads = static_cast<int>(min<int64_t>(threads, 1024));
    options.search.simulations = static_cast<int>(simulations);
    options.search.determinizations = static_cast<int>(determinizations);
    options.search.c_puct = c_puct;
    options.search.temperature = temperature;
    if (opponents == "net") {
        options.search.opponents = OpponentModel::NETWORK;
    } else if (opponents == "policy") {
        options.search.opponents = OpponentModel::POLICY;
    } else if (opponents == "greedy") {
        options.search.opponents = OpponentModel::GREEDY;
    } else {
        throw py::value_error("expert_games: opponents must be net, policy or greedy, got " +
                              opponents);
    }

    vector<ExpertGame> records;
    string bad;  // an invalid_argument's message, raised as ValueError once the GIL is back
    {
        py::gil_scoped_release nogil;
        try {
            records = run_expert(*net, static_cast<int>(games), options);
        } catch (const invalid_argument& e) {
            bad = e.what();
        }
    }
    if (!bad.empty()) throw py::value_error(bad);

    size_t rows = 0;
    for (const ExpertGame& r : records) rows += r.type.size();
    const auto m = static_cast<py::ssize_t>(rows);
    const auto g = static_cast<py::ssize_t>(records.size());
    py::array_t<uint8_t> obs(vector<py::ssize_t>{m, OBS_SIZE});
    py::array_t<uint8_t> mask(vector<py::ssize_t>{m, MASK_SIZE});
    py::array_t<float> target(vector<py::ssize_t>{m, MASK_SIZE});
    py::array_t<int64_t> types(m), args(m), game(m), index(m);
    py::array_t<float> root_value(m);
    py::array_t<int64_t> seat(g), decisions(g), turns(g), sims(g), evals(g);
    py::array_t<int8_t> winner(g);
    py::array_t<int64_t> vp(vector<py::ssize_t>{g, NUM_PLAYERS});
    {
        uint8_t* op = obs.mutable_data();
        uint8_t* mp = mask.mutable_data();
        float* tp = target.mutable_data();
        int64_t *ty = types.mutable_data(), *ar = args.mutable_data(), *gm = game.mutable_data(),
                *ix = index.mutable_data();
        float* rv = root_value.mutable_data();
        int64_t *st = seat.mutable_data(), *dc = decisions.mutable_data(),
                *tu = turns.mutable_data(), *sm = sims.mutable_data(), *ev = evals.mutable_data();
        int8_t* wn = winner.mutable_data();
        int64_t* vpp = vp.mutable_data();
        py::gil_scoped_release nogil;
        size_t at = 0;
        for (size_t i = 0; i < records.size(); ++i) {
            const ExpertGame& r = records[i];
            const size_t n = r.type.size();
            if (n) {
                memcpy(op + at * OBS_SIZE, r.obs.data(), n * OBS_SIZE);
                memcpy(mp + at * MASK_SIZE, r.mask.data(), n * MASK_SIZE);
                memcpy(tp + at * MASK_SIZE, r.target.data(), n * MASK_SIZE * sizeof(float));
            }
            for (size_t k = 0; k < n; ++k, ++at) {
                ty[at] = r.type[k];
                ar[at] = r.arg[k];
                gm[at] = static_cast<int64_t>(i);
                ix[at] = r.index[k];
                rv[at] = r.root_value[k];
            }
            st[i] = r.seat;
            dc[i] = r.decisions;
            tu[i] = r.turns;
            sm[i] = r.simulations;
            ev[i] = r.evaluations;
            wn[i] = r.winner;
            for (int p = 0; p < NUM_PLAYERS; ++p) vpp[i * NUM_PLAYERS + p] = r.vp[p];
        }
    }
    py::dict out;
    out["obs"] = obs;
    out["mask"] = mask;
    out["target"] = target;
    out["types"] = types;
    out["args"] = args;
    out["game"] = game;
    out["index"] = index;
    out["root_value"] = root_value;
    out["seat"] = seat;
    out["decisions"] = decisions;
    out["turns"] = turns;
    out["simulations"] = sims;
    out["evaluations"] = evals;
    out["winner"] = winner;
    out["vp"] = vp;
    return out;
}

}  // namespace

namespace catan_bind {

void bind_rollout(py::module_& m) {
    m.attr("MLP_FORMAT_VERSION") = MLP_FORMAT_VERSION;
    m.attr("TILES_FORMAT_VERSION") = TILES_FORMAT_VERSION;

    py::class_<Network, shared_ptr<Network>>(
        m, "Network", "A policy network run in C++ (infer/network.h): an MlpNet or a TileNet.")
        .def_property_readonly("has_value", &Network::has_value)
        .def("forward", net_forward, py::arg("obs"),
             "(logits (B, MASK_SIZE) float32, value (B,) float32 or None) of obs (B, OBS_SIZE).");

    py::class_<Mlp, Network, shared_ptr<Mlp>>(m, "MlpNet",
                                              "A policy network (infer/mlp.h) read from "
                                              "export.py's weights file.")
        .def(py::init(&load<Mlp>), py::arg("weights"))
        .def_property_readonly("hidden", &Mlp::hidden)
        .def_property_readonly("layers", &Mlp::layers);

    py::class_<TileNet, Network, shared_ptr<TileNet>>(
        m, "TileNet",
        "The attention-over-tiles network (infer/tilenet.h) read from export.py's weights file.")
        .def(py::init(&load<TileNet>), py::arg("weights"))
        .def_property_readonly("hidden", &TileNet::hidden)
        .def_property_readonly("layers", &TileNet::layers)
        .def_property_readonly("dim", &TileNet::dim)
        .def_property_readonly("heads", &TileNet::heads)
        .def_property_readonly("blocks", &TileNet::blocks)
        .def_property_readonly("ff", &TileNet::ff)
        .def_static(
            "board_map",
            [] {
                const vector<float> map = TileNet::board_map();
                py::array_t<float> out(vector<py::ssize_t>{TILE_TOKENS * BOARD_SCORES, MASK_SIZE});
                memcpy(out.mutable_data(), map.data(), map.size() * sizeof(float));
                return out;
            },
            "The board map the C++ forward pass uses, built from the topology: "
            "(TILES * BOARD_SCORES, MASK_SIZE) float32, equal to tiles.board_map().");

    m.def(
        "rollout",
        [](const vector<shared_ptr<Network>>& nets, const py::handle& lineup, uint64_t first_seed,
           bool standard_board, uint64_t seed, int64_t threads, bool record, bool trace) {
            const vector<shared_ptr<const Network>> held(nets.begin(), nets.end());
            return rollout(held, lineup, first_seed, standard_board, seed, threads, record, trace);
        },
        py::arg("nets"), py::arg("lineup"), py::arg("first_seed") = 1,
        py::arg("standard_board") = false, py::arg("seed") = 0, py::arg("threads") = 1,
        py::arg("record") = true, py::arg("trace") = false,
        "Plays every game of the lineup to the end in C++ (see catan_engine.pyi).");
    m.def(
        "expert_games",
        [](const shared_ptr<Network>& net, int64_t games, uint64_t first_seed, uint64_t seed,
           int64_t threads, int64_t simulations, int64_t determinizations, double c_puct,
           double temperature, const string& opponents) {
            return expert_games(net, games, first_seed, seed, threads, simulations,
                                determinizations, c_puct, temperature, opponents);
        },
        py::arg("net"), py::arg("games"), py::arg("first_seed") = 1'000'000, py::arg("seed") = 0,
        py::arg("threads") = 1, py::arg("simulations") = 32, py::arg("determinizations") = 8,
        py::arg("c_puct") = 0.05, py::arg("temperature") = 0.0, py::arg("opponents") = "net",
        "Expert-iteration games: search with `net` vs 3 greedy bots (see catan_engine.pyi).");
}

}  // namespace catan_bind
