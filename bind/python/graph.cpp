// The `catan_engine` bindings of the board-graph network: the encoder's sizes and feature groups
// (encode/graph_encode.h), the 1v1 mask layout (encode/mask_layout.h), GraphNet (infer/
// graphnet.h, read from graphnet_export.py's bytes) and graph_rollout() (selfplay/
// batch_rollout.h: lockstep self-play of GraphNets, with what PPO needs recorded) and
// graph_az_selfplay() (selfplay/az.h: search self-play for expert iteration). The API is
// fixed by catan_engine.pyi; bad arguments raise ValueError.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catan/az.h"
#include "catan/batch_rollout.h"
#include "catan/encode.h"
#include "catan/evaluator.h"
#include "catan/graph_encode.h"
#include "catan/graphnet.h"
#include "catan/mask_layout.h"
#include "catan/rollout.h"
#include "catan/rules.h"

namespace py = pybind11;
using namespace std;
using namespace catan;

namespace catan_bind {
// graph.cpp: a Python forward(x) as the BatchForward of served_evaluator.h, taking the GIL back
// for each call. `forward` must outlive it.
BatchForward batch_forward(const py::object& forward, int mask_size, const char* who);
}

namespace {

Variant variant_arg(const string& name) {
    Variant v = Variant::STANDARD;
    if (!parse_variant(name, v)) throw py::value_error("unknown variant '" + name + "'");
    return v;
}

shared_ptr<GraphNet> load_graph(const py::bytes& weights) {
    const string_view data = weights;
    try {
        return make_shared<GraphNet>(GraphNet::parse(data.data(), data.size()));
    } catch (const invalid_argument& e) {
        throw py::value_error(e.what());
    }
}

MaskLayout layout_of(const GraphNet& net) {
    vector<pair<string, int>> sections;
    for (const auto& s : net.config().sections) sections.emplace_back(s.name, s.size);
    try {
        return MaskLayout::from_sections(sections);
    } catch (const invalid_argument& e) {
        throw py::value_error(e.what());
    }
}

using F32 = py::array_t<float, py::array::c_style | py::array::forcecast>;
using U8 = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;

// (logits (B, mask_size) float32, value_logit (B,) float32) of x (B, input_size).
py::tuple graph_forward(const GraphNet& net, const py::handle& x_arg, const py::handle& mask_arg) {
    const F32 x = F32::ensure(x_arg);
    if (!x || x.ndim() != 2 || x.shape(1) != net.input_size()) {
        throw py::value_error("GraphNet.forward: x must be a float array of shape (B, " +
                              to_string(net.input_size()) + ")");
    }
    const py::ssize_t rows = x.shape(0);
    U8 mask;
    if (!mask_arg.is_none()) {
        mask = U8::ensure(mask_arg);
        if (!mask || mask.ndim() != 2 || mask.shape(0) != rows ||
            mask.shape(1) != net.mask_size()) {
            throw py::value_error("GraphNet.forward: mask must be a uint8 array of shape (B, " +
                                  to_string(net.mask_size()) + ")");
        }
    }
    py::array_t<float> logits(vector<py::ssize_t>{rows, net.mask_size()});
    py::array_t<float> value(rows);
    const float* xp = x.data();
    const uint8_t* mp = mask_arg.is_none() ? nullptr : mask.data();
    float* lp = logits.mutable_data();
    float* vp = value.mutable_data();
    {
        py::gil_scoped_release nogil;
        GraphNet::Scratch scratch;
        if (rows > 0) net.forward(xp, static_cast<int>(rows), lp, vp, scratch, mp);
    }
    return py::make_tuple(logits, value);
}

// Engine masks (B, MASK_SIZE) -> the net's layout (B, mask_size).
py::array_t<uint8_t> graph_mask_from_engine(const GraphNet& net, const py::handle& arg) {
    const U8 m = U8::ensure(arg);
    if (!m || m.ndim() != 2 || m.shape(1) != MASK_SIZE) {
        throw py::value_error("mask_from_engine: masks must be uint8 of shape (B, " +
                              to_string(MASK_SIZE) + ")");
    }
    const MaskLayout layout = layout_of(net);
    py::array_t<uint8_t> out(vector<py::ssize_t>{m.shape(0), layout.size()});
    for (py::ssize_t i = 0; i < m.shape(0); ++i) {
        try {
            layout.from_engine(m.data() + i * MASK_SIZE, out.mutable_data() + i * layout.size());
        } catch (const logic_error& e) {
            throw py::value_error(e.what());
        }
    }
    return out;
}

py::list sections_of(const GraphNet& net) {
    py::list out;
    for (const auto& s : net.config().sections) out.append(py::make_tuple(s.name, s.start, s.size));
    return out;
}

py::dict config_dict(const GraphNet& net) {
    const GraphNetConfig& c = net.config();
    py::dict d;
    d["corner_features"] = c.corner_features;
    d["edge_features"] = c.edge_features;
    d["tile_features"] = c.tile_features;
    d["global_features"] = c.global_features;
    d["width"] = c.width;
    d["hidden"] = c.hidden;
    d["global_width"] = c.global_width;
    d["depth"] = c.depth;
    d["global_every"] = c.global_every;
    d["head"] = c.head;
    d["attention_layers"] = c.attention_layers;
    d["attention_heads"] = c.attention_heads;
    d["feature_version"] = c.feature_version;
    return d;
}

py::list groups(const GraphFeatureGroup* g, size_t n) {
    py::list out;
    for (size_t i = 0; i < n; ++i) out.append(py::make_tuple(g[i].name, g[i].offset, g[i].width));
    return out;
}

template <class T>
py::array_t<T> vec_array(py::ssize_t n) {
    return py::array_t<T>(n);
}

py::dict graph_rollout(const vector<shared_ptr<GraphNet>>& nets, const py::handle& lineup_arg,
                       uint64_t first_seed, bool standard_board, uint64_t seed, int64_t threads,
                       int64_t batch, int64_t group, bool half, const string& variant,
                       bool record) {
    if (nets.empty()) throw py::value_error("graph_rollout: nets is empty");
    for (const auto& n : nets) {
        if (!n) throw py::value_error("graph_rollout: a net is None");
    }
    BatchOptions o;
    o.variant = variant_arg(variant);
    const int seats = rules_of(o.variant).num_players;
    using I64 = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
    const I64 lineup = I64::ensure(lineup_arg);
    if (!lineup || lineup.ndim() != 2 || lineup.shape(1) != seats || lineup.shape(0) < 1) {
        throw py::value_error("graph_rollout: lineup must be an int array of shape (G, " +
                              to_string(seats) + "), G >= 1");
    }
    vector<int8_t> ids(static_cast<size_t>(lineup.size()));
    for (py::ssize_t i = 0; i < lineup.size(); ++i) {
        const int64_t v = lineup.data()[i];
        if (v < GREEDY_CONTROLLER || v >= static_cast<int64_t>(nets.size())) {
            throw py::value_error("graph_rollout: lineup entry " + to_string(v) +
                                  " is not -2 (greedy), -1 (random) or a net index 0.." +
                                  to_string(nets.size() - 1));
        }
        ids[i] = static_cast<int8_t>(v);
    }
    if (threads < 1 || batch < 1 || batch > 4096 || group < 0) {
        throw py::value_error("graph_rollout: threads and batch must be >= 1, group >= 0");
    }
    o.first_seed = first_seed;
    o.standard_board = standard_board;
    o.seed = seed;
    o.threads = static_cast<int>(min<int64_t>(threads, 1024));
    o.batch = static_cast<int>(batch);
    o.group = static_cast<int>(min<int64_t>(group, 1 << 30));
    o.half_inputs = half;
    o.record = record;

    vector<unique_ptr<GraphEvaluator>> evals;
    vector<const PositionEvaluator*> ptrs;
    try {
        for (const auto& n : nets) {
            evals.push_back(make_unique<GraphEvaluator>(*n));
            ptrs.push_back(evals.back().get());
        }
    } catch (const invalid_argument& e) {
        throw py::value_error(e.what());
    }
    const int mask_size = evals[0]->mask_layout().size();
    const size_t in_bytes = recorded_input_bytes(*evals[0], o);
    const py::ssize_t width = static_cast<py::ssize_t>(GRAPH_INPUT_SIZE);

    vector<BatchGame> records;
    BatchStats stats;
    string bad;
    {
        py::gil_scoped_release nogil;
        try {
            records = run_batch_rollout(ptrs, ids, o, &stats);
        } catch (const invalid_argument& e) {
            bad = e.what();
        }
    }
    if (!bad.empty()) throw py::value_error(bad);

    size_t rows = 0;
    for (const BatchGame& r : records) rows += r.type.size();
    const auto n = static_cast<py::ssize_t>(rows);
    const auto g = static_cast<py::ssize_t>(records.size());
    py::array x = half ? py::array(py::dtype("float16"), vector<py::ssize_t>{n, width})
                       : py::array(py::dtype::of<float>(), vector<py::ssize_t>{n, width});
    py::array_t<uint8_t> mask(vector<py::ssize_t>{n, mask_size});
    py::array_t<uint8_t> phase(n), type(n), arg(n), seat(n);
    py::array_t<float> logp(n), value(n);
    py::array_t<int32_t> game(n), step(n), turn(n);
    py::array_t<int32_t> winner(g), turns(g), actions(g), decisions(g), forced(g);
    py::array_t<bool> capped(g);
    py::array_t<int32_t> vp(vector<py::ssize_t>{g, seats});
    py::array_t<uint8_t> corner(vector<py::ssize_t>{g, NUM_VERTICES});
    py::array_t<uint8_t> edge(vector<py::ssize_t>{g, NUM_EDGES});
    {
        auto* xp = static_cast<uint8_t*>(x.mutable_data());
        uint8_t *mp = mask.mutable_data(), *ph = phase.mutable_data(), *ty = type.mutable_data(),
                *ar = arg.mutable_data(), *se = seat.mutable_data();
        float *lp = logp.mutable_data(), *va = value.mutable_data();
        int32_t *gm = game.mutable_data(), *st = step.mutable_data(), *tu = turn.mutable_data();
        int32_t *wn = winner.mutable_data(), *gt = turns.mutable_data(),
                *ac = actions.mutable_data(), *dc = decisions.mutable_data(),
                *fo = forced.mutable_data(), *vpp = vp.mutable_data();
        bool* cp = capped.mutable_data();
        uint8_t *co = corner.mutable_data(), *ed = edge.mutable_data();
        py::gil_scoped_release nogil;
        size_t at = 0;
        for (size_t i = 0; i < records.size(); ++i) {
            BatchGame& r = records[i];
            const size_t k = r.type.size();
            if (k) {
                memcpy(xp + at * in_bytes, r.input.data(), k * in_bytes);
                memcpy(mp + at * mask_size, r.mask.data(), k * mask_size);
                memcpy(ph + at, r.phase.data(), k);
                memcpy(ty + at, r.type.data(), k);
                memcpy(ar + at, r.arg.data(), k);
                memcpy(se + at, r.seat.data(), k);
                memcpy(lp + at, r.log_prob.data(), k * sizeof(float));
                memcpy(va + at, r.value.data(), k * sizeof(float));
                for (size_t j = 0; j < k; ++j) {
                    gm[at + j] = static_cast<int32_t>(i);
                    st[at + j] = r.step[j];
                    tu[at + j] = r.turn[j];
                }
            }
            // Free the game's rows now: the peak is the output plus one game, not twice the
            // output.
            vector<uint8_t>().swap(r.input);
            vector<uint8_t>().swap(r.mask);
            at += k;
            wn[i] = r.winner;
            cp[i] = r.capped;
            gt[i] = r.turns;
            ac[i] = r.actions;
            dc[i] = static_cast<int32_t>(r.decisions);
            fo[i] = static_cast<int32_t>(r.forced);
            for (int s = 0; s < seats; ++s) vpp[i * seats + s] = r.vp[s];
            memcpy(co + i * NUM_VERTICES, r.final_corner.data(), NUM_VERTICES);
            memcpy(ed + i * NUM_EDGES, r.final_edge.data(), NUM_EDGES);
        }
    }
    py::dict out;
    out["x"] = x;
    out["mask"] = mask;
    out["phase"] = phase;
    out["type"] = type;
    out["arg"] = arg;
    out["logp"] = logp;
    out["value"] = value;
    out["game"] = game;
    out["seat"] = seat;
    out["step"] = step;
    out["turn"] = turn;
    out["winner"] = winner;
    out["capped"] = capped;
    out["n_seats"] = seats;
    out["vp"] = vp;
    out["turns"] = turns;
    out["actions"] = actions;
    out["decisions"] = decisions;
    out["forced"] = forced;
    out["final_corner"] = corner;
    out["final_edge"] = edge;
    py::dict st;
    st["encode_seconds"] = stats.encode_seconds;
    st["forward_seconds"] = stats.forward_seconds;
    st["total_seconds"] = stats.total_seconds;
    st["positions"] = stats.positions;
    st["forwards"] = stats.forwards;
    out["stats"] = st;
    return out;
}

py::dict graph_az_selfplay(const shared_ptr<GraphNet>& net, int64_t games, uint64_t first_seed,
                           bool standard_board, uint64_t seed, int64_t threads, int64_t batch,
                           int64_t simulations, int64_t fast_simulations, double full_fraction,
                           int64_t determinizations, double c_puct, double root_noise,
                           double root_alpha, bool fast_noise, double temperature,
                           int64_t temperature_turns, const string& opponents, bool half,
                           const string& variant, bool record, bool record_fast,
                           const string& values, const string& chance, const string& root,
                           int64_t gumbel_m, double gumbel_scale, double c_visit, double c_scale,
                           int64_t setup_multiplier, const py::object& forward,
                           int64_t max_batch, int64_t local_threads, int64_t local_batch, int64_t served_min,
                           double stop_after) {
    if (!net) throw py::value_error("graph_az_selfplay: net is None");
    if (games < 1 || games > (1 << 30)) throw py::value_error("graph_az_selfplay: games >= 1");
    if (threads < 1 || batch < 1 || batch > 4096) {
        throw py::value_error("graph_az_selfplay: threads and batch must be >= 1");
    }
    AzOptions o;
    o.variant = variant_arg(variant);
    o.first_seed = first_seed;
    o.standard_board = standard_board;
    o.seed = seed;
    o.threads = static_cast<int>(min<int64_t>(threads, 1024));
    o.batch = static_cast<int>(batch);
    o.search.simulations = static_cast<int>(min<int64_t>(max<int64_t>(simulations, -1), 1 << 24));
    o.search.determinizations =
        static_cast<int>(min<int64_t>(max<int64_t>(determinizations, 0), 1 << 16));
    o.search.c_puct = c_puct;
    o.search.root_noise = root_noise;
    o.search.root_alpha = root_alpha;
    if (opponents == "network") {
        o.search.opponents = OpponentModel::NETWORK;
    } else if (opponents == "policy") {
        o.search.opponents = OpponentModel::POLICY;
    } else {
        throw py::value_error("graph_az_selfplay: opponents must be network or policy");
    }
    try {
        o.search.values = leaf_values_from(values);
        o.search.chance = chance_mode_from(chance);
        o.search.root = root_mode_from(root);
    } catch (const invalid_argument& e) {
        throw py::value_error(string("graph_az_selfplay: ") + e.what());
    }
    o.search.gumbel_m = static_cast<int>(min<int64_t>(max<int64_t>(gumbel_m, 0), 1 << 16));
    o.search.gumbel_scale = gumbel_scale;
    o.search.c_visit = c_visit;
    o.search.c_scale = c_scale;
    o.setup_multiplier =
        static_cast<int>(min<int64_t>(max<int64_t>(setup_multiplier, 0), 1 << 24));
    o.fast_simulations =
        static_cast<int>(min<int64_t>(max<int64_t>(fast_simulations, -1), 1 << 24));
    o.full_fraction = full_fraction;
    o.fast_noise = fast_noise;
    o.temperature = temperature;
    o.temperature_turns = static_cast<int>(min<int64_t>(max<int64_t>(temperature_turns, -1), 1 << 16));
    o.record = record;
    o.record_fast = record_fast;
    o.half_inputs = half;

    unique_ptr<GraphEvaluator> eval;
    try {
        eval = make_unique<GraphEvaluator>(*net);
    } catch (const invalid_argument& e) {
        throw py::value_error(e.what());
    }
    const int mask_size = eval->mask_layout().size();
    if (max_batch < 1) throw py::value_error("graph_az_selfplay: max_batch must be >= 1");
    o.max_batch = static_cast<int>(min<int64_t>(max_batch, 1 << 20));
    if (local_threads < 0 || local_threads > 1024 || local_batch < 1 || local_batch > 4096) {
        throw py::value_error("graph_az_selfplay: local_threads >= 0, local_batch >= 1");
    }
    o.local_threads = static_cast<int>(local_threads);
    o.local_batch = static_cast<int>(local_batch);
    if (served_min < 0 || served_min > 4096) {
        throw py::value_error("graph_az_selfplay: served_min must be 0 .. 4096");
    }
    o.served_min = static_cast<int>(served_min);
    o.stop_after = stop_after;
    if (!forward.is_none()) {
        // Called on this thread (run_az_selfplay serves on its caller's).
        o.forward = catan_bind::batch_forward(forward, mask_size, "graph_az_selfplay");
    }
    const size_t in_bytes = half ? eval->input_bytes() / 2 : eval->input_bytes();
    const py::ssize_t width = static_cast<py::ssize_t>(GRAPH_INPUT_SIZE);
    const int seats = rules_of(o.variant).num_players;

    vector<AzGame> records;
    AzStats stats;
    string bad;
    {
        py::gil_scoped_release nogil;
        try {
            records = run_az_selfplay(*eval, static_cast<int>(games), o, &stats);
        } catch (const invalid_argument& e) {
            bad = e.what();
        }
    }
    if (!bad.empty()) throw py::value_error(bad);

    size_t rows = 0;
    for (const AzGame& r : records) rows += r.type.size();
    const auto n = static_cast<py::ssize_t>(rows);
    const auto g = static_cast<py::ssize_t>(records.size());
    py::array x = half ? py::array(py::dtype("float16"), vector<py::ssize_t>{n, width})
                       : py::array(py::dtype::of<float>(), vector<py::ssize_t>{n, width});
    py::array_t<uint8_t> mask(vector<py::ssize_t>{n, mask_size});
    py::array_t<float> target(vector<py::ssize_t>{n, mask_size});
    py::array_t<uint8_t> phase(n), type(n), arg(n), seat(n), full(n);
    py::array_t<float> root_value(n), played_q(n), net_value(n);
    py::array_t<float> logits(vector<py::ssize_t>{n, mask_size});
    py::array_t<float> q(vector<py::ssize_t>{n, mask_size});
    py::array_t<float> improved(vector<py::ssize_t>{n, mask_size});
    py::array_t<int32_t> game(n), step(n), turn(n);
    py::array_t<int32_t> winner(g), turns(g), actions(g), searches(g), full_searches(g), forced(g);
    py::array_t<int64_t> sims(g), evals(g);
    py::array_t<bool> capped(g);
    py::array_t<int32_t> vp(vector<py::ssize_t>{g, seats});
    {
        auto* xp = static_cast<uint8_t*>(x.mutable_data());
        uint8_t *mp = mask.mutable_data(), *ph = phase.mutable_data(), *ty = type.mutable_data(),
                *ar = arg.mutable_data(), *se = seat.mutable_data(), *fu = full.mutable_data();
        float *tp = target.mutable_data(), *rv = root_value.mutable_data(),
              *pq = played_q.mutable_data(), *nv = net_value.mutable_data(),
              *lo = logits.mutable_data(), *qp = q.mutable_data(), *im = improved.mutable_data();
        int32_t *gm = game.mutable_data(), *st = step.mutable_data(), *tu = turn.mutable_data();
        int32_t *wn = winner.mutable_data(), *gt = turns.mutable_data(),
                *ac = actions.mutable_data(), *sr = searches.mutable_data(),
                *fs = full_searches.mutable_data(), *fo = forced.mutable_data(),
                *vpp = vp.mutable_data();
        int64_t *si = sims.mutable_data(), *ev = evals.mutable_data();
        bool* cp = capped.mutable_data();
        py::gil_scoped_release nogil;
        size_t at = 0;
        for (size_t i = 0; i < records.size(); ++i) {
            AzGame& r = records[i];
            const size_t k = r.type.size();
            if (k) {
                memcpy(xp + at * in_bytes, r.input.data(), k * in_bytes);
                memcpy(mp + at * mask_size, r.mask.data(), k * mask_size);
                memcpy(tp + at * mask_size, r.target.data(), k * mask_size * sizeof(float));
                memcpy(ph + at, r.phase.data(), k);
                memcpy(ty + at, r.type.data(), k);
                memcpy(ar + at, r.arg.data(), k);
                memcpy(se + at, r.seat.data(), k);
                memcpy(fu + at, r.full.data(), k);
                memcpy(rv + at, r.root_value.data(), k * sizeof(float));
                memcpy(pq + at, r.played_q.data(), k * sizeof(float));
                memcpy(nv + at, r.net_value.data(), k * sizeof(float));
                memcpy(lo + at * mask_size, r.logits.data(), k * mask_size * sizeof(float));
                memcpy(qp + at * mask_size, r.q.data(), k * mask_size * sizeof(float));
                memcpy(im + at * mask_size, r.improved.data(), k * mask_size * sizeof(float));
                for (size_t j = 0; j < k; ++j) {
                    gm[at + j] = static_cast<int32_t>(i);
                    st[at + j] = r.step[j];
                    tu[at + j] = r.turn[j];
                }
            }
            vector<uint8_t>().swap(r.input);
            vector<uint8_t>().swap(r.mask);
            for (vector<float>* v : {&r.target, &r.logits, &r.q, &r.improved}) {
                vector<float>().swap(*v);
            }
            at += k;
            wn[i] = r.winner;
            cp[i] = r.capped;
            gt[i] = r.turns;
            ac[i] = r.actions;
            sr[i] = static_cast<int32_t>(r.searches);
            fs[i] = static_cast<int32_t>(r.full_searches);
            fo[i] = static_cast<int32_t>(r.forced);
            si[i] = r.simulations;
            ev[i] = r.evaluations;
            for (int s = 0; s < seats; ++s) vpp[i * seats + s] = r.vp[s];
        }
    }
    py::dict out;
    out["x"] = x;
    out["mask"] = mask;
    out["target"] = target;
    out["phase"] = phase;
    out["type"] = type;
    out["arg"] = arg;
    out["seat"] = seat;
    out["full"] = full;
    out["root_value"] = root_value;
    out["net_value"] = net_value;
    out["played_q"] = played_q;
    out["logits"] = logits;
    out["q"] = q;
    out["improved"] = improved;
    out["game"] = game;
    out["step"] = step;
    out["turn"] = turn;
    out["winner"] = winner;
    out["capped"] = capped;
    out["n_seats"] = seats;
    out["vp"] = vp;
    out["turns"] = turns;
    out["actions"] = actions;
    out["searches"] = searches;
    out["full_searches"] = full_searches;
    out["forced"] = forced;
    out["simulations"] = sims;
    out["evaluations"] = evals;
    py::dict st;
    st["encode_seconds"] = stats.encode_seconds;
    st["forward_seconds"] = stats.forward_seconds;
    st["total_seconds"] = stats.total_seconds;
    st["positions"] = stats.positions;
    st["forwards"] = stats.forwards;
    st["served_positions"] = stats.served_positions;
    st["served_forwards"] = stats.served_forwards;
    st["served_seconds"] = stats.served_seconds;
    st["served_idle_seconds"] = stats.served_idle_seconds;
    out["stats"] = st;
    return out;
}

}  // namespace

namespace catan_bind {

BatchForward batch_forward(const py::object& forward, int mask_size, const char* who) {
    return [&forward, mask_size, who = string(who)](const uint16_t* in, int rows, float* logits,
                                                    float* win_prob) {
        const py::gil_scoped_acquire gil;
        const py::array x(py::dtype("float16"), vector<py::ssize_t>{rows, GRAPH_INPUT_SIZE},
                          in);  // a copy: the callee may keep it
        const auto out = forward(x).cast<pair<F32, F32>>();
        const F32& l = out.first;
        const F32& v = out.second;
        if (l.ndim() != 2 || l.shape(0) != rows || l.shape(1) != mask_size || v.ndim() != 1 ||
            v.shape(0) != rows) {
            throw py::value_error(who + ": forward(x) must return (logits (n, " +
                                  to_string(mask_size) + "), win_prob (n,))");
        }
        memcpy(logits, l.data(), sizeof(float) * static_cast<size_t>(l.size()));
        memcpy(win_prob, v.data(), sizeof(float) * static_cast<size_t>(rows));
    };
}

void bind_graph(py::module_& m) {
    m.attr("GRAPH_FEATURE_VERSION") = GRAPH_FEATURE_VERSION;
    m.attr("GRAPH_CORNER_FEATURES") = GRAPH_CORNER_FEATURES;
    m.attr("GRAPH_EDGE_FEATURES") = GRAPH_EDGE_FEATURES;
    m.attr("GRAPH_TILE_FEATURES") = GRAPH_TILE_FEATURES;
    m.attr("GRAPH_GLOBAL_FEATURES") = GRAPH_GLOBAL_FEATURES;
    m.attr("GRAPH_INPUT_SIZE") = GRAPH_INPUT_SIZE;
    {
        py::dict sizes;  // GraphConfig(**GRAPH_SIZES, ...)
        sizes["corner_features"] = GRAPH_CORNER_FEATURES;
        sizes["edge_features"] = GRAPH_EDGE_FEATURES;
        sizes["tile_features"] = GRAPH_TILE_FEATURES;
        sizes["global_features"] = GRAPH_GLOBAL_FEATURES;
        m.attr("GRAPH_SIZES") = sizes;
        py::dict g;
        g["corner"] = groups(GRAPH_CORNER_GROUPS, size(GRAPH_CORNER_GROUPS));
        g["edge"] = groups(GRAPH_EDGE_GROUPS, size(GRAPH_EDGE_GROUPS));
        g["tile"] = groups(GRAPH_TILE_GROUPS, size(GRAPH_TILE_GROUPS));
        g["global"] = groups(GRAPH_GLOBAL_GROUPS, size(GRAPH_GLOBAL_GROUPS));
        m.attr("GRAPH_FEATURE_GROUPS") = g;
        py::list sec;
        for (const MaskSection& s : GRAPH_MASK_SECTIONS) {
            sec.append(py::make_tuple(string(s.name), s.start, s.size));
        }
        m.attr("GRAPH_MASK_SECTIONS") = sec;
        m.attr("GRAPH_MASK_SIZE") = GRAPH_MASK_SIZE;
    }

    py::class_<GraphNet, shared_ptr<GraphNet>>(
        m, "GraphNet",
        "The board-graph network (infer/graphnet.h) read from graphnet_export.py's bytes.")
        .def(py::init(&load_graph), py::arg("weights"))
        .def_property_readonly("input_size", &GraphNet::input_size)
        .def_property_readonly("mask_size", &GraphNet::mask_size)
        .def_property_readonly("mask_sections", sections_of)
        .def_property_readonly("feature_version",
                               [](const GraphNet& n) { return n.config().feature_version; })
        .def_property_readonly("config", config_dict)
        .def_property_readonly("backend",
                               [](const GraphNet& n) {
                                   return n.backend() == GraphNet::Backend::blas ? "blas"
                                                                                 : "portable";
                               })
        .def(
            "set_backend",
            [](GraphNet& n, const string& b) {
                if (b == "portable") {
                    n.set_backend(GraphNet::Backend::portable);
                } else if (b == "blas") {
                    if (!GraphNet::blas_available()) {
                        throw py::value_error("GraphNet: this build has no BLAS backend");
                    }
                    n.set_backend(GraphNet::Backend::blas);
                } else {
                    throw py::value_error("GraphNet.set_backend: portable or blas, got " + b);
                }
            },
            py::arg("backend"))
        .def_static("blas_available", &GraphNet::blas_available)
        .def_static("blas_single_threaded", &GraphNet::blas_single_threaded)
        .def("forward", graph_forward, py::arg("x"), py::arg("mask") = py::none(),
             "(logits (B, mask_size), value_logit (B,)) float32 of x (B, input_size).")
        .def("mask_from_engine", graph_mask_from_engine, py::arg("masks"),
             "Engine masks (B, MASK_SIZE) -> this net's layout (B, mask_size).");

    m.def("graph_rollout", graph_rollout, py::arg("nets"), py::arg("lineup"),
          py::arg("first_seed") = 1, py::arg("standard_board") = false, py::arg("seed") = 0,
          py::arg("threads") = 1, py::arg("batch") = 8, py::arg("group") = 0,
          py::arg("half") = false, py::arg("variant") = "dcog1v1", py::arg("record") = true,
          "Self-play of GraphNets in C++, recording nets[0]'s decisions (see catan_engine.pyi).");
    m.def(
        "halving_schedule",
        [](int64_t considered, int64_t simulations) {
            if (considered < 1 || considered > (1 << 20) || simulations < 0 ||
                simulations > (1 << 24)) {
                throw py::value_error("halving_schedule: m >= 1 and simulations >= 0");
            }
            return halving_schedule(static_cast<int>(considered), static_cast<int>(simulations));
        },
        py::arg("m"), py::arg("simulations"),
        "The Gumbel root's visit schedule (search.h halving_schedule).");
    m.def(
        "gumbel_root",
        [](const py::handle& prior_arg, const py::handle& visits_arg, const py::handle& q_arg,
           double root_value, double c_visit, double c_scale) {
            using F64 = py::array_t<double, py::array::c_style | py::array::forcecast>;
            using U32 = py::array_t<uint32_t, py::array::c_style | py::array::forcecast>;
            const F64 prior = F64::ensure(prior_arg), q = F64::ensure(q_arg);
            const U32 visits = U32::ensure(visits_arg);
            if (!prior || !q || !visits || prior.ndim() != 1 || q.size() != prior.size() ||
                visits.size() != prior.size() || prior.size() < 1) {
                throw py::value_error("gumbel_root: prior, visits and q must be equal 1-d arrays");
            }
            const int k = static_cast<int>(prior.size());
            py::array_t<double> completed(k), sigma(k);
            complete_q(prior.data(), visits.data(), q.data(), k, root_value,
                       completed.mutable_data());
            gumbel_sigma(completed.data(), visits.data(), k, c_visit, c_scale,
                         sigma.mutable_data());
            return py::make_tuple(completed, sigma);
        },
        py::arg("prior"), py::arg("visits"), py::arg("q"), py::arg("root_value"),
        py::arg("c_visit") = 50.0, py::arg("c_scale") = 0.1,
        "(completed Q, sigma) of a root's moves (search.h complete_q, gumbel_sigma).");
    m.def("graph_az_selfplay", graph_az_selfplay, py::arg("net"), py::arg("games"),
          py::arg("first_seed") = 1, py::arg("standard_board") = false, py::arg("seed") = 0,
          py::arg("threads") = 1, py::arg("batch") = 8, py::arg("simulations") = 64,
          py::arg("fast_simulations") = 0, py::arg("full_fraction") = 1.0,
          py::arg("determinizations") = 8, py::arg("c_puct") = 0.05, py::arg("root_noise") = 0.0,
          py::arg("root_alpha") = 0.3, py::arg("fast_noise") = false,
          py::arg("temperature") = 1.0, py::arg("temperature_turns") = 0,
          py::arg("opponents") = "network", py::arg("half") = false,
          py::arg("variant") = "dcog1v1", py::arg("record") = true, py::arg("record_fast") = true,
          py::arg("values") = "auto", py::arg("chance") = "auto", py::arg("root") = "puct",
          py::arg("gumbel_m") = 16, py::arg("gumbel_scale") = 1.0, py::arg("c_visit") = 50.0,
          py::arg("c_scale") = 0.1, py::arg("setup_multiplier") = 1,
          py::arg("forward") = py::none(), py::arg("max_batch") = 1024,
          py::arg("local_threads") = 0, py::arg("local_batch") = 16, py::arg("served_min") = 32,
          py::arg("stop_after") = 0.0,
          "Search self-play of a GraphNet for expert iteration (selfplay/az.h; see "
          "catan_engine.pyi).");
}

}  // namespace catan_bind
