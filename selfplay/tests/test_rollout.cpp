// Tests for rollout.h, written from the header.
//
// Every game a rollout plays is replayed here through the engine's own API (a separate driver,
// not the rollout's): each traced decision must be the decider's, legal, made by the seat's
// controller, and exactly the move the documented draws give (the greedy bot's choice, the
// random bot's, or a network's sample); the learner's recorded observations and masks must be
// what encode() gives in that state; and the game must end as recorded. Results must not depend
// on the number of threads.

#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "catan/belief.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/encode.h"
#include "catan/mlp.h"
#include "catan/policy.h"
#include "catan/rng.h"
#include "catan/rollout.h"
#include "catan/rules.h"
#include "catan/sample.h"
#include "catan/tilenet.h"
#include "mlp_testing.h"
#include "tiles_testing.h"

using namespace std;
using namespace catan;
using namespace catan::test;

namespace {

constexpr int8_t G = GREEDY_CONTROLLER;
constexpr int8_t R = RANDOM_CONTROLLER;

// Small nets keep the debug and sanitizer builds quick; the head scale makes their policies
// clearly different from uniform and from each other.
const Mlp& learner() {
    static const Mlp net = parse_tensors(random_tensors(21, 16, 2, false, 2.0f));
    return net;
}
const Mlp& other() {
    static const Mlp net = parse_tensors(random_tensors(22, 12, 1, true, 2.0f));
    return net;
}
const vector<const Mlp*>& nets() {
    static const vector<const Mlp*> n = {&learner(), &other()};
    return n;
}
const vector<const Network*>& mlp_players() {
    static const vector<const Network*> n(nets().begin(), nets().end());
    return n;
}

// Tile nets, small for the same reason: a learner and another with a value head.
const TileNet& tile_learner() {
    TileSizes s;
    s.hidden = 16;
    s.dim = 8;
    s.heads = 2;
    s.blocks = 1;
    s.ff = 16;
    static const TileNet net = parse_tiles(random_tiles(23, s, 2.0f));
    return net;
}
const TileNet& tile_other() {
    TileSizes s;
    s.hidden = 12;
    s.layers = 2;
    s.dim = 12;
    s.heads = 3;
    s.blocks = 2;
    s.ff = 8;
    s.has_value = true;
    static const TileNet net = parse_tiles(random_tiles(24, s, 2.0f));
    return net;
}

// Every kind of seat in every position: learner alone or in several seats, against each bot,
// another net, or a mix; one game without the learner.
const vector<int8_t>& mixed_lineup() {
    static const vector<int8_t> lineup = {
        0, R, R, R,  //
        G, 0, G, G,  //
        1, G, 0, R,  //
        0, 0, 1, G,  //
        0, 0, 0, 0,  //
        R, 1, 0, 1,  //
        G, G, G, 0,  //
        1, G, R, 1,  //  no learner seat
    };
    return lineup;
}

RolloutOptions options(int threads, uint64_t seed = 5, bool trace = true) {
    RolloutOptions o;
    o.first_seed = 300;
    o.seed = seed;
    o.threads = threads;
    o.record = true;
    o.trace = trace;
    return o;
}

void require_same(const GameRecord& a, const GameRecord& b) {
    REQUIRE(a.moves.size() == b.moves.size());
    for (size_t m = 0; m < a.moves.size(); ++m) {
        REQUIRE(a.moves[m].seat == b.moves[m].seat);
        REQUIRE(a.moves[m].type == b.moves[m].type);
        REQUIRE(a.moves[m].arg == b.moves[m].arg);
        REQUIRE(memcmp(&a.moves[m].log_prob, &b.moves[m].log_prob, sizeof(float)) == 0);
    }
    REQUIRE(a.obs == b.obs);
    REQUIRE(a.mask == b.mask);
    REQUIRE(a.decisions == b.decisions);
    REQUIRE(a.winner == b.winner);
    REQUIRE(a.vp == b.vp);
    REQUIRE(a.turns == b.turns);
    REQUIRE(a.trace.size() == b.trace.size());
    for (size_t m = 0; m < a.trace.size(); ++m) {
        REQUIRE(a.trace[m].seat == b.trace[m].seat);
        REQUIRE(a.trace[m].controller == b.trace[m].controller);
        REQUIRE(a.trace[m].type == b.trace[m].type);
        REQUIRE(a.trace[m].arg == b.trace[m].arg);
        REQUIRE(memcmp(&a.trace[m].log_prob, &b.trace[m].log_prob, sizeof(float)) == 0);
    }
}

// A game driven through the engine API directly, as the Python module's Game does it.
struct Replay {
    uint64_t seed;
    Board board;
    GameState state;
    BeliefState belief = initial_belief();
    Decision decision;
    uint8_t winner = NONE;

    Replay(uint64_t seed_, bool standard)
        : seed(seed_),
          board(standard ? standard_board() : random_board(seed_)),
          state(initial_state(board)),
          decision(next_decision(board, state)) {
        settle();
    }

    void absorb(const EventList& events) {
        observe(belief, state.pub, events);
        for (const Event& e : events) {
            if (e.type == EventType::GAME_OVER) winner = e.player;
        }
    }

    void settle() {
        decision = next_decision(board, state);
        while (decision.kind == DecisionKind::CHANCE) {
            absorb(apply_chance(board, state, sample_chance(decision.chance, state, seed)));
            decision = next_decision(board, state);
        }
    }
};

// Replays game i of a rollout from its trace and checks everything the header promises.
void check_game(int i, const GameRecord& rec, const vector<int8_t>& lineup, const RolloutOptions& o,
                const vector<const Network*>& players = mlp_players()) {
    INFO("game " << i);
    const int8_t* seats = lineup.data() + 4 * i;
    Replay g(o.first_seed + i, o.standard_board);
    const unique_ptr<Policy> greedy = make_greedy_policy();
    const uint64_t key = random_u64(o.seed, ROLLOUT_STREAM, i);
    Mlp::Scratch scratch;
    size_t recorded = 0;
    int64_t learner_moves = 0;

    for (size_t n = 0; n < rec.trace.size(); ++n) {
        INFO("decision " << n);
        const TracedMove& t = rec.trace[n];
        REQUIRE(g.decision.kind == DecisionKind::PLAYER);
        REQUIRE(t.seat == g.decision.player);
        REQUIRE(t.controller == seats[t.seat]);
        const Action a{static_cast<ActionType>(t.type), t.arg};
        REQUIRE(is_legal(g.decision.mask, g.decision.phase, a));

        MaskBuffer mask;
        encode_mask(g.decision, mask);
        const uint64_t r_type = random_u64(key, n, 0), r_arg = random_u64(key, n, 1);
        const Phase phase = g.state.pub.phase;
        if (t.controller == G) {
            const Action want = greedy->choose(g.board, g.state, g.decision,
                                               random_u64(g.seed, 100 + t.seat, g.state.pub.ply));
            REQUIRE(want.type == a.type);
            REQUIRE(want.arg == a.arg);
            REQUIRE(std::isnan(t.log_prob));
        } else if (t.controller == R) {
            const Action want = uniform_legal_move(mask.data(), phase, r_type, r_arg);
            REQUIRE(want.type == a.type);
            REQUIRE(want.arg == a.arg);
            REQUIRE(std::isnan(t.log_prob));
        } else {
            Observation obs;
            encode(g.board, g.state, g.belief, t.seat, obs);
            float logits[MASK_SIZE];
            players[t.controller]->forward(obs.data(), logits, nullptr, scratch);
            const SampledMove want = sample_move(logits, mask.data(), phase, unit_interval(r_type),
                                                 unit_interval(r_arg));
            REQUIRE(want.type == t.type);
            REQUIRE(want.arg == t.arg);
            REQUIRE(t.log_prob == want.log_prob);
            REQUIRE(t.log_prob ==
                    static_cast<float>(move_log_prob(logits, mask.data(), phase, t.type, t.arg)));
            if (t.controller == 0) {
                ++learner_moves;
                REQUIRE(recorded < rec.moves.size());
                const RecordedMove& m = rec.moves[recorded];
                REQUIRE(m.seat == t.seat);
                REQUIRE(m.type == t.type);
                REQUIRE(m.arg == t.arg);
                REQUIRE(m.log_prob == t.log_prob);
                REQUIRE(memcmp(rec.obs.data() + recorded * OBS_SIZE, obs.data(), OBS_SIZE) == 0);
                REQUIRE(memcmp(rec.mask.data() + recorded * MASK_SIZE, mask.data(), MASK_SIZE) ==
                        0);
                ++recorded;
            }
        }
        g.absorb(apply(g.board, g.state, a));
        g.settle();
    }

    REQUIRE(g.decision.kind == DecisionKind::TERMINAL);
    REQUIRE(recorded == rec.moves.size());
    REQUIRE(rec.obs.size() == recorded * OBS_SIZE);
    REQUIRE(rec.mask.size() == recorded * MASK_SIZE);
    REQUIRE(rec.decisions == learner_moves);
    REQUIRE(rec.winner == (g.winner == NONE ? -1 : static_cast<int>(g.winner)));
    REQUIRE(rec.turns == g.state.pub.turn);
    for (int p = 0; p < NUM_PLAYERS; ++p) {
        REQUIRE(rec.vp[p] ==
                g.state.pub.public_vp[p] + g.state.hid.dev_held[p][idx(DevCard::VICTORY_POINT)]);
    }
    if (rec.winner >= 0) {
        REQUIRE(rec.vp[rec.winner] >= VICTORY_POINTS_TO_WIN);
    } else {
        REQUIRE(rec.turns >= TURN_CAP);
    }
}

}  // namespace

TEST_CASE("every game replays exactly, move by move, from the documented draws") {
    const RolloutOptions o = options(3);
    const vector<GameRecord> records = run_rollout(nets(), mixed_lineup(), o);
    REQUIRE(records.size() == mixed_lineup().size() / 4);
    for (size_t i = 0; i < records.size(); ++i)
        check_game(static_cast<int>(i), records[i], mixed_lineup(), o);
    // The game without a learner seat records nothing.
    CHECK(records[7].moves.empty());
    CHECK(records[7].decisions == 0);
    // Every other game has learner moves.
    for (size_t i = 0; i < 7; ++i) CHECK(records[i].decisions > 0);
}

TEST_CASE("the records do not depend on the number of threads") {
    const vector<GameRecord> one = run_rollout(nets(), mixed_lineup(), options(1));
    for (const int threads : {2, 5, 64}) {
        INFO(threads << " threads");
        const vector<GameRecord> many = run_rollout(nets(), mixed_lineup(), options(threads));
        REQUIRE(many.size() == one.size());
        for (size_t i = 0; i < one.size(); ++i) require_same(one[i], many[i]);
    }
}

TEST_CASE("the seed changes the sampled moves, not the boards or the greedy bot") {
    const vector<int8_t> lineup = {0, R, R, R, G, G, G, G};
    const vector<GameRecord> a = run_rollout(nets(), lineup, options(2, 5));
    const vector<GameRecord> b = run_rollout(nets(), lineup, options(2, 6));
    bool differs = a[0].trace.size() != b[0].trace.size();
    for (size_t n = 0; !differs && n < a[0].trace.size(); ++n) {
        differs =
            a[0].trace[n].type != b[0].trace[n].type || a[0].trace[n].arg != b[0].trace[n].arg;
    }
    CHECK(differs);
    // Greedy against greedy uses no draws at all: the same game either way.
    require_same(a[1], b[1]);
    // And the same seed again gives the same games.
    const vector<GameRecord> again = run_rollout(nets(), lineup, options(1, 5));
    for (size_t i = 0; i < a.size(); ++i) require_same(a[i], again[i]);
}

TEST_CASE("record and trace only add outputs: the games are the same") {
    RolloutOptions bare = options(2, 9, false);
    bare.record = false;
    const vector<GameRecord> plain = run_rollout(nets(), mixed_lineup(), bare);
    const vector<GameRecord> full = run_rollout(nets(), mixed_lineup(), options(2, 9, true));
    for (size_t i = 0; i < plain.size(); ++i) {
        CHECK(plain[i].moves.empty());
        CHECK(plain[i].obs.empty());
        CHECK(plain[i].mask.empty());
        CHECK(plain[i].trace.empty());
        CHECK(plain[i].decisions == full[i].decisions);
        CHECK(plain[i].winner == full[i].winner);
        CHECK(plain[i].vp == full[i].vp);
        CHECK(plain[i].turns == full[i].turns);
    }
}

TEST_CASE("the standard board and first_seed are honoured") {
    RolloutOptions o = options(2, 3);
    o.standard_board = true;
    o.first_seed = 77;
    const vector<int8_t> lineup = {0, G, G, G, G, 0, R, G};
    const vector<GameRecord> records = run_rollout(nets(), lineup, o);
    for (size_t i = 0; i < records.size(); ++i)
        check_game(static_cast<int>(i), records[i], lineup, o);
}

TEST_CASE("run_rollout rejects bad arguments") {
    const vector<int8_t> lineup = {0, G, G, G};
    CHECK_THROWS_AS(run_rollout({}, lineup, options(1)), invalid_argument);
    CHECK_THROWS_AS(run_rollout({nullptr}, lineup, options(1)), invalid_argument);
    CHECK_THROWS_AS(run_rollout(nets(), {}, options(1)), invalid_argument);
    CHECK_THROWS_AS(run_rollout(nets(), {0, G, G}, options(1)), invalid_argument);
    CHECK_THROWS_AS(run_rollout(nets(), {0, G, G, 2}, options(1)), invalid_argument);
    CHECK_THROWS_AS(run_rollout(nets(), {0, G, G, -3}, options(1)), invalid_argument);
    CHECK_THROWS_AS(run_rollout(nets(), lineup, options(0)), invalid_argument);
}

TEST_CASE("tile nets play rollouts too, alone or with an MLP, on any number of threads") {
    const vector<const TileNet*> tiles = {&tile_learner(), &tile_other()};
    const vector<const Network*> as_networks(tiles.begin(), tiles.end());
    const vector<const Network*> mixed = {&tile_learner(), &learner()};  // net 1 an MLP
    for (const auto* players : {&as_networks, &mixed}) {
        const RolloutOptions o = options(3, 13);
        const vector<GameRecord> records = run_rollout(*players, mixed_lineup(), o);
        for (size_t i = 0; i < records.size(); ++i)
            check_game(static_cast<int>(i), records[i], mixed_lineup(), o, *players);
        for (const int threads : {1, 4}) {
            INFO(threads << " threads");
            const vector<GameRecord> again =
                run_rollout(*players, mixed_lineup(), options(threads, 13));
            for (size_t i = 0; i < records.size(); ++i) require_same(records[i], again[i]);
        }
    }
    // A vector of TileNet pointers is taken as it is, like one of Mlp pointers.
    const vector<GameRecord> direct = run_rollout(tiles, mixed_lineup(), options(2, 13));
    const vector<GameRecord> via = run_rollout(as_networks, mixed_lineup(), options(2, 13));
    for (size_t i = 0; i < direct.size(); ++i) require_same(direct[i], via[i]);
}
