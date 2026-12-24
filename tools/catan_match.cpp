// Plays policy lineups on paired seeds with full seat rotation and prints win rates.
//   catan_match <a> <b> [seeds=250] [first_seed=1] [--threads N] [--1v3] [--csv FILE]
//               [--variant standard|dcog1v1]
// Runs "1 a vs 3 b" and (unless --1v3) the fair 2v2 lineup a,b,a,b. Each seed is played in all
// 4 rotations. With --variant dcog1v1 (2 players) it runs the one lineup "a vs b", each seed
// played twice with the seats swapped (paired seeds: same board both times). --csv appends one
// line per game (lineup, seed, rotation, the winning slot or -1, each slot's final VP), for
// paired comparisons of settings played on the same seeds. A policy is one of
//   random, greedy                        the baselines (eval/)
//   net:<weights>                         a network's top move (search/players.h)
//   net-sample:<weights>                  a move sampled from the network
//   search:<weights>:<sims>[:k=v,...]     search (search/search.h) with <sims> simulations and
//                                         options dets=8, c=0.05, temp=0, opp=net|policy|greedy,
//                                         leaf=value|greedy-rollout|net-rollout, share=0|1,
//                                         root=puct|gumbel, m=16, gscale=0; adaptive budgets
//                                         stop=0|1, cap=0, close=0.3 (search.h); the opening
//                                         planner of the 2-player game plan=0|1, pk=6, pn=32,
//                                         pc=128, pt=8, pz=2, pmin=0.01 (opening.h)
// <weights> is a file of train/catan_rl/export.py (an MLP or a tiles network). Games run on
// --threads workers (default 1), each with its own players; results do not depend on the count.
// For network and search players, the time per move is printed after each lineup.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "catan/match.h"
#include "catan/mlp.h"
#include "catan/players.h"
#include "catan/tilenet.h"

using namespace std;
using namespace catan;

namespace {

// A network file, loaded once and shared by every thread (forward() is const).
const Network& load_net(const string& path) {
    static map<string, unique_ptr<Network>> nets;
    auto& slot = nets[path];
    if (slot) return *slot;
    ifstream in(path, ios::binary);
    if (!in) throw invalid_argument("cannot read weights file " + path);
    const vector<char> bytes{istreambuf_iterator<char>(in), istreambuf_iterator<char>()};
    const bool tiles = bytes.size() >= sizeof TILES_MAGIC &&
                       memcmp(bytes.data(), TILES_MAGIC, sizeof TILES_MAGIC) == 0;
    if (tiles) {
        slot = make_unique<TileNet>(TileNet::parse(bytes.data(), bytes.size()));
    } else {
        slot = make_unique<Mlp>(Mlp::parse(bytes.data(), bytes.size()));
    }
    return *slot;
}

vector<string> split(const string& s, char sep) {
    vector<string> out;
    size_t start = 0;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == sep) {
            out.push_back(s.substr(start, i - start));
            start = i + 1;
        }
    }
    return out;
}

void set_option(SearchConfig& c, OpeningConfig& o, const string& kv) {
    const size_t eq = kv.find('=');
    if (eq == string::npos) throw invalid_argument("search option " + kv + " is not key=value");
    const string k = kv.substr(0, eq), v = kv.substr(eq + 1);
    if (k == "dets") {
        c.determinizations = stoi(v);
    } else if (k == "c") {
        c.c_puct = stod(v);
    } else if (k == "temp") {
        c.temperature = stod(v);
    } else if (k == "opp" && v == "net") {
        c.opponents = OpponentModel::NETWORK;
    } else if (k == "opp" && v == "policy") {
        c.opponents = OpponentModel::POLICY;
    } else if (k == "opp" && v == "greedy") {
        c.opponents = OpponentModel::GREEDY;
    } else if (k == "leaf" && v == "value") {
        c.leaf = Leaf::VALUE;
    } else if (k == "leaf" && v == "greedy-rollout") {
        c.leaf = Leaf::GREEDY_ROLLOUT;
    } else if (k == "leaf" && v == "net-rollout") {
        c.leaf = Leaf::NETWORK_ROLLOUT;
    } else if (k == "values") {
        c.values = leaf_values_from(v);
    } else if (k == "chance") {
        c.chance = chance_mode_from(v);
    } else if (k == "root") {
        c.root = root_mode_from(v);
    } else if (k == "m") {
        c.gumbel_m = stoi(v);
    } else if (k == "gscale") {
        c.gumbel_scale = stod(v);
    } else if (k == "stop" && (v == "0" || v == "1")) {
        c.early_stop = v == "1";
    } else if (k == "cap") {
        c.max_simulations = stoi(v);
    } else if (k == "close") {
        c.extend_ratio = stod(v);
    } else if (k == "plan" && (v == "0" || v == "1")) {
        o.enabled = v == "1";
    } else if (k == "pk") {
        o.candidates = stoi(v);
    } else if (k == "pn") {
        o.screen = stoi(v);
    } else if (k == "pc") {
        o.confirm = stoi(v);
    } else if (k == "pt") {
        o.turns = stoi(v);
    } else if (k == "pz") {
        o.z = stod(v);
    } else if (k == "pmin") {
        o.min_gain = stod(v);
    } else if (k == "share" && (v == "0" || v == "1")) {
        c.value_share = v == "1";
    } else {
        throw invalid_argument("unknown search option " + kv);
    }
}

// The policy text with each weights path cut to its file name, for printing.
string short_name(const string& text) {
    string out;
    for (const string& part : split(text, ':')) {
        const size_t slash = part.rfind('/');
        if (!out.empty()) out += ':';
        out += slash == string::npos ? part : part.substr(slash + 1);
    }
    return out;
}

// One lineup slot's policy: how to build it, and the players built so far (for their stats).
struct Spec {
    string text;   // as given
    string label;  // as printed
    enum Kind { RANDOM, GREEDY, NET, NET_SAMPLE, SEARCH } kind = RANDOM;
    const Network* net = nullptr;
    SearchConfig search;
    OpeningConfig opening;

    mutex mu;
    vector<shared_ptr<Policy>> built;

    shared_ptr<Policy> make() {
        shared_ptr<Policy> p;
        switch (kind) {
            case RANDOM: return make_random_policy();
            case GREEDY: return make_greedy_policy();
            case NET:
            case NET_SAMPLE: p = make_shared<NetworkPlayer>(*net, kind == NET_SAMPLE); break;
            case SEARCH: p = make_shared<SearchPlayer>(*net, search, opening); break;
        }
        const lock_guard<mutex> lock(mu);
        built.push_back(p);
        return p;
    }

    PlayerStats stats() {
        PlayerStats s;
        for (const auto& p : built) {
            if (const auto* n = dynamic_cast<const NetworkPlayer*>(p.get())) s += n->stats();
            if (const auto* n = dynamic_cast<const SearchPlayer*>(p.get())) s += n->stats();
        }
        return s;
    }
};

unique_ptr<Spec> parse_spec(const string& text) {
    auto spec = make_unique<Spec>();
    spec->text = text;
    spec->label = short_name(text);
    const vector<string> parts = split(text, ':');
    const string& kind = parts[0];
    if (kind == "random" && parts.size() == 1) {
        spec->kind = Spec::RANDOM;
    } else if (kind == "greedy" && parts.size() == 1) {
        spec->kind = Spec::GREEDY;
    } else if ((kind == "net" || kind == "net-sample") && parts.size() == 2) {
        spec->kind = kind == "net" ? Spec::NET : Spec::NET_SAMPLE;
        spec->net = &load_net(parts[1]);
    } else if (kind == "search" && (parts.size() == 3 || parts.size() == 4)) {
        spec->kind = Spec::SEARCH;
        spec->net = &load_net(parts[1]);
        spec->search.simulations = stoi(parts[2]);
        if (parts.size() == 4) {
            for (const string& kv : split(parts[3], ',')) set_option(spec->search, spec->opening, kv);
        }
        SearchPlayer check(*spec->net, spec->search, spec->opening);  // refuses a bad configuration now
    } else {
        throw invalid_argument("unknown policy " + text);
    }
    return spec;
}

void run(const string& title, const array<Spec*, NUM_PLAYERS>& lineup, int seeds,
         uint64_t first_seed, int threads, FILE* csv, Variant variant) {
    const int n = rules_of(variant).num_players;
    array<PlayerStats, NUM_PLAYERS> before;
    for (int i = 0; i < n; ++i) before[i] = lineup[i]->stats();
    const auto t0 = chrono::steady_clock::now();
    const MatchResult m = run_match(
        [&] {
            array<shared_ptr<Policy>, NUM_PLAYERS> seats;
            for (int i = 0; i < n; ++i) seats[i] = lineup[i]->make();
            return seats;
        },
        seeds, first_seed, threads, variant);
    const double secs = chrono::duration<double>(chrono::steady_clock::now() - t0).count();

    printf("%s, %d seeds x %d rotations = %d games (%d capped), %.1f s, %d threads\n",
           title.c_str(), seeds, n, m.games, m.capped, secs, threads);
    printf("  %-9s  %-10s  %5s  %-14s  %s\n", "seat-slot", "policy", "win%", "95% CI", "mean VP");
    for (int i = 0; i < n; ++i) {
        const EntrantStats& e = m.entrant[i];
        char ci[32];
        snprintf(ci, sizeof ci, "[%.1f, %.1f]", 100 * e.ci_low(), 100 * e.ci_high());
        printf("  %-9d  %-10s  %5.1f  %-14s  %.2f\n", i, e.name, 100 * e.win_rate(), ci,
               e.mean_vp);
    }
    printf("  break-even %.1f (of games with a winner)\n", 100.0 / n);
    // Per-move cost, once per distinct spec of the lineup (its slots pooled).
    for (int i = 0; i < n; ++i) {
        bool seen = false;
        for (int j = 0; j < i; ++j) seen |= lineup[j] == lineup[i];
        if (seen || lineup[i]->kind < Spec::NET) continue;
        PlayerStats s = lineup[i]->stats();
        s.decisions -= before[i].decisions;
        s.searched -= before[i].searched;
        s.simulations -= before[i].simulations;
        s.evaluations -= before[i].evaluations;
        s.seconds -= before[i].seconds;
        if (s.searched == 0) continue;
        printf("  %s: %lld decisions, %lld with a choice: %.2f ms each, %.0f forward passes each\n",
               lineup[i]->label.c_str(), static_cast<long long>(s.decisions),
               static_cast<long long>(s.searched), 1000 * s.seconds / s.searched,
               static_cast<double>(s.evaluations) / s.searched);
    }
    printf("\n");
    fflush(stdout);
    if (!csv) return;
    for (size_t j = 0; j < m.results.size(); ++j) {
        const GameResult& r = m.results[j];
        const int k = static_cast<int>(j % n);  // entrant i sits in seat (i + k) % n
        int winner = -1;
        for (int i = 0; i < n; ++i) {
            if (r.winner == (i + k) % n) winner = i;
        }
        fprintf(csv, "\"%s\",%llu,%d,%d", title.c_str(), static_cast<unsigned long long>(r.seed),
                k, winner);
        for (int i = 0; i < n; ++i) fprintf(csv, ",%d", r.vp[(i + k) % n]);
        fprintf(csv, "\n");
    }
    fflush(csv);
}

}  // namespace

int main(int argc, char** argv) {
    vector<string> args;
    int threads = 1;
    bool only_1v3 = false;
    const char* csv_path = nullptr;
    Variant variant = Variant::STANDARD;
    bool bad_variant = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--variant") == 0 && i + 1 < argc) {
            bad_variant |= !parse_variant(argv[++i], variant);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--csv") == 0 && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (strcmp(argv[i], "--1v3") == 0) {
            only_1v3 = true;
        } else {
            args.emplace_back(argv[i]);
        }
    }
    if (args.size() < 2 || args.size() > 4 || threads < 1 || bad_variant) {
        fprintf(stderr,
                "usage: catan_match <a> <b> [seeds] [first_seed] [--threads N] [--1v3] "
                "[--csv FILE] [--variant standard|dcog1v1]\n"
                "  a, b: random | greedy | net:<weights> | net-sample:<weights> |\n"
                "        search:<weights>:<sims>[:dets=8,c=0.05,temp=0,opp=net|policy|greedy,\n"
                "            leaf=value|greedy-rollout|net-rollout,share=0|1,root=puct|gumbel,m=16,gscale=0,\n"
                "            stop=0|1,cap=0,close=0.3,plan=0|1,pk=6,pn=32,pc=128,pt=8,pz=2,pmin=0.01]\n");
        return 2;
    }
    unique_ptr<Spec> a, b;
    try {
        a = parse_spec(args[0]);
        b = args[1] == args[0] ? nullptr : parse_spec(args[1]);
    } catch (const exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 2;
    }
    Spec* pb = b ? b.get() : a.get();
    if (rules_of(variant).num_players != 2 && (a->opening.enabled || pb->opening.enabled)) {
        fprintf(stderr, "plan=1 needs --variant dcog1v1\n");
        return 2;
    }
    const int seeds = args.size() > 2 ? atoi(args[2].c_str()) : 250;
    const uint64_t first_seed = args.size() > 3 ? strtoull(args[3].c_str(), nullptr, 10) : 1;
    if (seeds <= 0) {
        fprintf(stderr, "seeds must be positive\n");
        return 2;
    }

    FILE* csv = nullptr;
    if (csv_path && !(csv = fopen(csv_path, "a"))) {
        fprintf(stderr, "cannot open %s\n", csv_path);
        return 2;
    }
    if (rules_of(variant).num_players == 2) {
        printf("variant %s\n", variant_name(variant));
        run(a->label + " vs " + pb->label, {a.get(), pb, nullptr, nullptr}, seeds, first_seed,
            threads, csv, variant);
    } else {
        run("1 " + a->label + " vs 3 " + pb->label, {a.get(), pb, pb, pb}, seeds, first_seed,
            threads, csv, variant);
        if (!only_1v3) {
            run("2 " + a->label + " vs 2 " + pb->label + " (a,b,a,b)", {a.get(), pb, a.get(), pb},
                seeds, first_seed, threads, csv, variant);
        }
    }
    if (csv) fclose(csv);
    return 0;
}
