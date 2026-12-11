// Tests for expert.h, written from the header: the visit targets on hand-made search results,
// and the games run_expert plays (valid targets over legal moves, the moves search would play,
// independence from the thread count).

#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "catan/belief.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/encode.h"
#include "catan/expert.h"
#include "catan/mask.h"
#include "catan/mlp.h"
#include "catan/policy.h"
#include "catan/rng.h"
#include "catan/rules.h"
#include "catan/sample.h"
#include "catan/search.h"
#include "mlp_testing.h"

using namespace std;
using namespace catan;
using namespace catan::test;

namespace {

const Mlp& value_net() {
    static const Mlp net = parse_tensors(random_tensors(31, 16, 1, true, 2.0f));
    return net;
}

RootMove move(ActionType t, uint8_t arg, uint32_t visits) {
    RootMove m;
    m.action = {t, arg};
    m.visits = visits;
    return m;
}

ExpertOptions small_options(int threads) {
    ExpertOptions o;
    o.first_seed = 1'000'123;
    o.seed = 77;
    o.threads = threads;
    o.search.simulations = 8;
    o.search.determinizations = 2;
    return o;
}

}  // namespace

TEST_CASE("visit_target splits the visits into type and argument shares") {
    SearchResult r;
    r.root = {move(ActionType::BUILD_ROAD, 3, 2), move(ActionType::BUILD_ROAD, 10, 6),
              move(ActionType::BUILD_SETTLEMENT, 7, 0), move(ActionType::BUY_DEV, 0, 4),
              move(ActionType::END_TURN, 0, 4)};
    float t[MASK_SIZE];
    visit_target(r, Phase::MAIN, t);
    const ArgSection edge = arg_section(Phase::MAIN, idx(ActionType::BUILD_ROAD));
    CHECK(t[MASK_TYPE + idx(ActionType::BUILD_ROAD)] == 0.5f);
    CHECK(t[MASK_TYPE + idx(ActionType::BUY_DEV)] == 0.25f);
    CHECK(t[MASK_TYPE + idx(ActionType::END_TURN)] == 0.25f);
    CHECK(t[MASK_TYPE + idx(ActionType::BUILD_SETTLEMENT)] == 0.0f);
    CHECK(t[edge.offset + 3] == 0.25f);
    CHECK(t[edge.offset + 10] == 0.75f);
    double sum = 0;
    for (float v : t) sum += v;
    CHECK(std::abs(sum - 2.0) < 1e-6);  // the types' 1 plus the road section's 1
}

TEST_CASE("visit_target puts a resource pick in the resource section") {
    SearchResult r;
    r.root = {move(ActionType::PLAY_DEV, 1, 3), move(ActionType::PLAY_DEV, 4, 1)};
    float t[MASK_SIZE];
    visit_target(r, Phase::YOP_PICK, t);
    CHECK(t[MASK_TYPE + idx(ActionType::PLAY_DEV)] == 1.0f);
    CHECK(t[MASK_RESOURCE + 1] == 0.75f);
    CHECK(t[MASK_RESOURCE + 4] == 0.25f);
    CHECK(t[MASK_DEVCARD + 1] == 0.0f);
}

TEST_CASE("visit_target refuses results it cannot represent") {
    float t[MASK_SIZE];
    SearchResult none;
    none.root = {move(ActionType::END_TURN, 0, 0)};
    CHECK_THROWS_AS(visit_target(none, Phase::MAIN, t), logic_error);
    SearchResult shared;  // DISCARD and BANK_EXCHANGE both take a resource
    shared.root = {move(ActionType::DISCARD, 0, 1), move(ActionType::BANK_EXCHANGE, 1, 1)};
    CHECK_THROWS_AS(visit_target(shared, Phase::MAIN, t), logic_error);
}

TEST_CASE("run_expert checks its arguments") {
    ExpertOptions o = small_options(1);
    CHECK_THROWS_AS(run_expert(value_net(), 0, o), invalid_argument);
    o.threads = 0;
    CHECK_THROWS_AS(run_expert(value_net(), 1, o), invalid_argument);
    o = small_options(1);
    o.search.simulations = 1;
    CHECK_THROWS_AS(run_expert(value_net(), 1, o), invalid_argument);
    o = small_options(1);
    o.search.c_puct = -1;
    CHECK_THROWS_AS(run_expert(value_net(), 1, o), invalid_argument);
}

TEST_CASE("run_expert records valid targets at the searcher's choices, replayable") {
    const int games = 3;
    const ExpertOptions o = small_options(1);
    const vector<ExpertGame> records = run_expert(value_net(), games, o);
    REQUIRE(records.size() == games);
    Search search(value_net(), o.search);
    unique_ptr<Policy> greedy = make_greedy_policy();

    for (int i = 0; i < games; ++i) {
        const ExpertGame& r = records[i];
        CHECK(r.seat == i % NUM_PLAYERS);
        const size_t rows = r.type.size();
        REQUIRE(rows > 10);
        REQUIRE(r.obs.size() == rows * OBS_SIZE);
        REQUIRE(r.mask.size() == rows * MASK_SIZE);
        REQUIRE(r.target.size() == rows * MASK_SIZE);
        CHECK(r.decisions > static_cast<int64_t>(rows));  // the setup's forced moves, at least
        CHECK(r.simulations == static_cast<int64_t>(rows) * o.search.simulations);

        // Replay the game through the engine: every searched decision must be the searcher's,
        // with a choice, and the recorded obs, mask, target and move what a fresh search gives.
        const uint64_t seed = o.first_seed + i;
        const Board board = random_board(seed);
        GameState state = initial_state(board);
        BeliefState belief = initial_belief();
        const uint64_t key = random_u64(o.seed, EXPERT_STREAM, static_cast<uint64_t>(i));
        size_t row = 0;
        int64_t mine = 0;
        int winner = -1;
        auto absorb = [&](const EventList& events) {
            observe(belief, state.pub, events);
            for (const Event& e : events) {
                if (e.type == EventType::GAME_OVER) winner = e.player;
            }
        };
        Decision d = next_decision(board, state);
        for (uint64_t n = 0;; ) {
            if (d.kind == DecisionKind::CHANCE) {
                absorb(apply_chance(board, state, sample_chance(d.chance, state, seed)));
                d = next_decision(board, state);
                continue;
            }
            if (d.kind != DecisionKind::PLAYER) break;
            Action a;
            if (d.player != r.seat) {
                a = greedy->choose(board, state, d, random_u64(seed, 100 + d.player,
                                                               state.pub.ply));
            } else if (d.n_legal == 1) {
                a = nth_legal(d.mask, d.phase, 0);
                ++mine;
            } else {
                REQUIRE(row < rows);
                Observation obs;
                MaskBuffer mask;
                encode(board, state, belief, d.player, obs);
                encode_mask(d, mask);
                CHECK(memcmp(obs.data(), &r.obs[row * OBS_SIZE], OBS_SIZE) == 0);
                CHECK(memcmp(mask.data(), &r.mask[row * MASK_SIZE], MASK_SIZE) == 0);
                const SearchResult s = search.run(board, state, belief, d, random_u64(key, n, 0));
                float want[MASK_SIZE];
                visit_target(s, state.pub.phase, want);
                CHECK(memcmp(want, &r.target[row * MASK_SIZE], sizeof want) == 0);
                CHECK(r.index[row] == mine);
                a = s.action;
                CHECK(r.type[row] == idx(a.type));
                CHECK(r.arg[row] == a.arg);

                // The target: a distribution over the legal moves.
                const float* t = &r.target[row * MASK_SIZE];
                double type_sum = 0;
                for (int ty = 0; ty < NUM_ACTION_TYPES; ++ty) {
                    const float p = t[MASK_TYPE + ty];
                    CHECK(p >= 0);
                    if (p > 0) CHECK(mask[MASK_TYPE + ty] != 0);
                    type_sum += p;
                    const ArgSection sec = arg_section(state.pub.phase, ty);
                    if (p > 0 && sec.size > 0) {
                        double arg_sum = 0;
                        for (int k = 0; k < sec.size; ++k) {
                            const float q = t[sec.offset + k];
                            if (q > 0) {
                                CHECK(mask[sec.offset + k] != 0);
                                CHECK(is_legal(d.mask, d.phase,
                                               Action{static_cast<ActionType>(ty),
                                                      static_cast<uint8_t>(k)}));
                            }
                            arg_sum += q;
                        }
                        CHECK(std::abs(arg_sum - 1) < 1e-5);
                    }
                }
                CHECK(std::abs(type_sum - 1) < 1e-5);
                CHECK(r.root_value[row] >= 0);
                CHECK(r.root_value[row] <= 1);
                ++row;
                ++mine;
            }
            absorb(apply(board, state, a));
            d = next_decision(board, state);
            ++n;
        }
        CHECK(row == rows);
        CHECK(mine == r.decisions);
        CHECK(r.winner == winner);
        CHECK(r.turns == state.pub.turn);
    }
}

TEST_CASE("run_expert gives the same games for any thread count") {
    const int games = 5;
    const vector<ExpertGame> one = run_expert(value_net(), games, small_options(1));
    const vector<ExpertGame> three = run_expert(value_net(), games, small_options(3));
    REQUIRE(one.size() == three.size());
    for (int i = 0; i < games; ++i) {
        CHECK(one[i].obs == three[i].obs);
        CHECK(one[i].mask == three[i].mask);
        CHECK(one[i].target == three[i].target);
        CHECK(one[i].type == three[i].type);
        CHECK(one[i].arg == three[i].arg);
        CHECK(one[i].index == three[i].index);
        CHECK(one[i].root_value == three[i].root_value);
        CHECK(one[i].winner == three[i].winner);
        CHECK(one[i].vp == three[i].vp);
        CHECK(one[i].turns == three[i].turns);
    }
    // Another seed searches differently somewhere.
    ExpertOptions other = small_options(2);
    other.seed = 78;
    const vector<ExpertGame> diff = run_expert(value_net(), games, other);
    bool differs = false;
    for (int i = 0; i < games; ++i) differs |= diff[i].target != one[i].target;
    CHECK(differs);
}
