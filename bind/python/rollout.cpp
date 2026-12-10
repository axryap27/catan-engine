// The `catan_engine` bindings of infer/ and selfplay/: Network, with MlpNet and TileNet (policy
// networks loaded from export.py's weights files), and rollout() (selfplay/rollout.h: a batch
// of games played to the end in C++, on several threads). The API is fixed by
// catan_engine.pyi; bad arguments raise ValueError.

#include "catan/rollout.h"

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
}

}  // namespace catan_bind
