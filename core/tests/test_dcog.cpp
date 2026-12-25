// Rules tests for the DCOG_1V1 variant: one section per rule where the catan.dcog.com 1v1 game
// differs from the standard game (notes/dcog-rules.md lists them with their evidence).
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <vector>

#include "catan/action.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/decision.h"
#include "catan/event.h"
#include "catan/invariants.h"
#include "catan/mask.h"
#include "catan/rules.h"
#include "catan/state.h"
#include "catan/topology.h"
#include "catan/types.h"
#include "catan/variant.h"
#include "support/fixtures.h"
#include "support/reference.h"

using namespace std;
using namespace catan;
using namespace catan::test;

namespace {

constexpr uint8_t BRICK = 0, WOOL = 2, GRAIN = 3, ORE = 4;
constexpr uint32_t ALL_HEXES = (uint32_t{1} << NUM_HEXES) - 1;
constexpr int SEVEN = 5;  // dice outcome index of a 7

// The beginner layout (harbors not rotated) under the dcog rules.
const Board& board() {
    static const Board b = standard_board(Variant::DCOG_1V1);
    return b;
}

void ok(const GameState& s, const Board& b = board()) {
    const char* why = invariant_violation(b, s);
    INFO((why ? why : ""));
    CHECK(why == nullptr);
}

// Empty board in MAIN for seat p (dice 8), empty hands, robber on the desert (hex 9).
GameState blank(uint8_t p = 0) {
    GameState s = random_setup(board(), 11);
    clear_board(s);
    clear_hands(s);
    set_main(s, p);
    return s;
}

GameState blank_roll(uint8_t p = 0) {
    GameState s = blank(p);
    s.pub.phase = Phase::ROLL;
    s.pub.dice = 0;
    return s;
}

uint8_t hv(int hex, int corner) { return topology().hex_vertices[hex][corner]; }

Decision decide(const GameState& s) { return next_decision(board(), s); }

bool can(const Decision& d, ActionType t, int arg = 0) {
    return is_legal(d.mask, d.phase, Action{t, static_cast<uint8_t>(arg)});
}

EventList act(GameState& s, ActionType t, int arg = 0) {
    REQUIRE(can(decide(s), t, arg));
    return apply(board(), s, Action{t, static_cast<uint8_t>(arg)});
}

void hand(GameState& s, uint8_t p, array<int, NUM_RES> counts) {
    for (int r = 0; r < NUM_RES; ++r) give(s, p, static_cast<Resource>(r), counts[r]);
}

bool game_over(const EventList& events, uint8_t& winner) {
    for (const Event& e : events) {
        if (e.type == EventType::GAME_OVER) {
            winner = e.player;
            return true;
        }
    }
    return false;
}

}  // namespace

// ------------------------------------------------------------------ the rules table

TEST_CASE("dcog: the rules table and the variant names") {
    constexpr Rules r = rules_of(Variant::DCOG_1V1);
    STATIC_CHECK(r.num_players == 2);
    STATIC_CHECK(r.vp_to_win == 15);
    STATIC_CHECK(r.discard_threshold == 9);
    STATIC_CHECK(r.friendly_robber_vp == 3);
    STATIC_CHECK(r.balanced_dice);
    STATIC_CHECK(r.no_trade_back);
    STATIC_CHECK(r.rotate_ports);
    STATIC_CHECK(r.turn_cap == 0);
    STATIC_CHECK(r.action_cap == 3000);

    constexpr Rules st = rules_of(Variant::STANDARD);
    STATIC_CHECK(st.num_players == 4);
    STATIC_CHECK(st.vp_to_win == 10);
    STATIC_CHECK(st.friendly_robber_vp == 0);
    STATIC_CHECK(!st.balanced_dice);
    STATIC_CHECK(st.turn_cap == 1000);
    STATIC_CHECK(st.action_cap == 0);

    Variant v = Variant::STANDARD;
    CHECK(parse_variant("dcog1v1", v));
    CHECK(v == Variant::DCOG_1V1);
    CHECK(parse_variant("standard", v));
    CHECK(v == Variant::STANDARD);
    CHECK_FALSE(parse_variant("1v1", v));
    CHECK(v == Variant::STANDARD);
    CHECK(standard_board().rules.variant == Variant::STANDARD);
    CHECK(random_board(3).rules.variant == Variant::STANDARD);
    CHECK(random_board(3, Variant::DCOG_1V1).rules.variant == Variant::DCOG_1V1);
}

// ------------------------------------------------------------------ two players, setup 0 1 1 0

TEST_CASE("dcog: setup runs 0 1 1 0 and the second settlements pay") {
    CHECK(setup_steps(2) == 8);
    const array<uint8_t, 8> order = {0, 0, 1, 1, 1, 1, 0, 0};
    for (int i = 0; i < 8; ++i) CHECK(setup_player(static_cast<uint8_t>(i), 2) == order[i]);

    for (uint64_t seed = 1; seed <= 20; ++seed) {
        const Board b = random_board(seed, Variant::DCOG_1V1);
        GameState s = initial_state(b);
        ok(s, b);
        for (int step = 0; step < 8; ++step) {
            const Decision d = next_decision(b, s);
            REQUIRE(d.kind == DecisionKind::PLAYER);
            CHECK(d.player == order[step]);
            const Action a = nth_legal(d.mask, d.phase,
                                       static_cast<int>(seed * 7 + step) % d.n_legal);
            const array<uint8_t, NUM_PLAYERS> before = s.pub.hand_size;
            apply(b, s, a);
            if (a.type == ActionType::BUILD_SETTLEMENT) {
                // One card per producing hex of the second settlement, nothing for the first.
                int producing = 0;
                for (uint8_t h : topology().vertex_hexes[a.arg]) {
                    producing += h != NONE && b.hex_type[h] != HexType::DESERT;
                }
                CHECK(s.pub.hand_size[d.player] - before[d.player] == (step >= 4 ? producing : 0));
            }
            ok(s, b);
        }
        CHECK(s.pub.phase == Phase::ROLL);
        CHECK(s.pub.current_player == 0);  // the first placer rolls first
        CHECK(s.pub.turn == 0);
        CHECK(s.pub.public_vp[0] == 2);
        CHECK(s.pub.public_vp[1] == 2);
        for (int q = 2; q < NUM_PLAYERS; ++q) {
            CHECK(s.pub.public_vp[q] == 0);
            CHECK(s.pub.pieces_left[q][PIECE_ROAD] == ROADS_PER_PLAYER);
        }
    }
}

TEST_CASE("dcog: turns alternate between the two seats") {
    GameState s = blank(0);
    act(s, ActionType::END_TURN);
    CHECK(s.pub.current_player == 1);
    CHECK(s.pub.phase == Phase::ROLL);
    s.pub.phase = Phase::MAIN;
    s.pub.dice = 8;
    act(s, ActionType::END_TURN);
    CHECK(s.pub.current_player == 0);
    CHECK(s.pub.turn == 2);
    ok(s);
}

TEST_CASE("dcog: a steal names the one opponent, and Monopoly takes only from them") {
    GameState s = blank(0);
    place_settlement(s, 1, hv(4, 0));  // on hex 4
    place_settlement(s, 1, hv(0, 0));
    place_settlement(s, 1, hv(16, 3));  // seat 1 at 3 VP: not protected
    place_settlement(s, 0, hv(18, 3));
    place_settlement(s, 0, hv(2, 0));
    place_settlement(s, 0, hv(11, 1));  // seat 0 at 3 VP too
    hand(s, 1, {0, 0, 0, 2, 0});
    s.pub.phase = Phase::MOVE_ROBBER;
    ok(s);
    act(s, ActionType::MOVE_ROBBER, 4);
    REQUIRE(s.pub.phase == Phase::STEAL);
    const Decision d = decide(s);
    CHECK(d.mask.player == 0b001);  // relative seat 0, the opponent
    CHECK(d.n_legal == 1);
    act(s, ActionType::STEAL, 0);
    CHECK(s.pub.steal_victim == 1);
    apply_chance(board(), s, GRAIN);
    CHECK(s.hid.hands[0][GRAIN] == 1);
    CHECK(s.hid.hands[1][GRAIN] == 1);
    ok(s);

    give_dev(s, 0, DevCard::MONOPOLY);
    act(s, ActionType::PLAY_DEV, idx(DevCard::MONOPOLY));
    const EventList events = act(s, ActionType::PLAY_DEV, GRAIN);
    const auto mono = events_of(events, EventType::MONOPOLY);
    REQUIRE(mono.size() == 1);
    CHECK(mono[0].target == 1);
    CHECK(s.hid.hands[0][GRAIN] == 2);
    ok(s);
}

// ------------------------------------------------------------------ 15 VP

TEST_CASE("dcog: 15 victory points win, 10 do not") {
    GameState s = blank(0);
    // 4 cities + 2 settlements = 10 VP: a standard win, not a dcog one.
    const int spots[] = {hv(0, 0), hv(2, 0), hv(7, 5), hv(11, 1), hv(16, 3), hv(18, 3)};
    for (int v : spots) place_settlement(s, 0, v);
    for (int i = 0; i < 4; ++i) place_city(s, 0, spots[i]);
    REQUIRE(s.pub.public_vp[0] == 10);
    ok(s);
    act(s, ActionType::END_TURN);
    CHECK(s.pub.phase == Phase::ROLL);

    // 14 VP and a VP card bought: 15 wins at once, on the draw.
    s = blank(0);
    for (int v : spots) place_settlement(s, 0, v);
    for (int i = 0; i < 4; ++i) place_city(s, 0, spots[i]);
    give_dev(s, 0, DevCard::VICTORY_POINT, 4);
    REQUIRE(s.pub.public_vp[0] + s.hid.dev_held[0][idx(DevCard::VICTORY_POINT)] == 14);
    hand(s, 0, {0, 0, 1, 1, 1});
    act(s, ActionType::BUY_DEV);
    uint8_t w = NONE;
    CHECK(game_over(apply_chance(board(), s, idx(DevCard::VICTORY_POINT)), w));
    CHECK(w == 0);
    CHECK(winner(board(), s.pub) == 0);
    CHECK_FALSE(ended_by_cap(board(), s.pub));
    ok(s);
}

// ------------------------------------------------------------------ discards above 9

TEST_CASE("dcog: a 7 makes hands of 10 or more discard half; 9 keep everything") {
    GameState s = blank_roll(0);
    hand(s, 0, {2, 2, 2, 2, 1});   // 9: keeps all
    hand(s, 1, {3, 3, 2, 2, 1});   // 11: owes 5
    act(s, ActionType::ROLL);
    apply_chance(board(), s, SEVEN);
    CHECK(s.pub.phase == Phase::DISCARD);
    CHECK(s.pub.pending_discard[0] == 0);
    CHECK(s.pub.pending_discard[1] == 5);
    CHECK(decide(s).player == 1);
    ok(s);

    s = blank_roll(1);
    hand(s, 0, {2, 2, 2, 2, 2});  // 10: owes 5, discards after the roller
    hand(s, 1, {2, 2, 2, 2, 2});
    act(s, ActionType::ROLL);
    apply_chance(board(), s, SEVEN);
    CHECK(decide(s).player == 1);  // the roller first
    for (int i = 0; i < 5; ++i) act(s, ActionType::DISCARD, BRICK + i);
    CHECK(decide(s).player == 0);
    for (int i = 0; i < 5; ++i) act(s, ActionType::DISCARD, BRICK + i);
    CHECK(s.pub.phase == Phase::MOVE_ROBBER);
    ok(s);
}

// ------------------------------------------------------------------ friendly robber

TEST_CASE("dcog: the friendly robber keeps off players below 3 public VP") {
    GameState s = blank(0);
    place_settlement(s, 1, hv(0, 0));  // seat 1: 1 VP, only on hex 0
    place_settlement(s, 0, hv(18, 3));  // seat 0 (the mover): 1 VP, only on hex 18
    s.pub.phase = Phase::MOVE_ROBBER;
    ok(s);
    Decision d = decide(s);
    // Neither the opponent's nor the mover's own protected hexes, nor the robber's.
    CHECK(d.mask.tile == (ALL_HEXES & ~(1u << 9) & ~(1u << 0) & ~(1u << 18)));
    CHECK(robber_protected(board(), s.pub, 0));
    CHECK(robber_protected(board(), s.pub, 1));

    // At 3 public VP seat 1 loses the protection.
    place_settlement(s, 1, hv(2, 0));
    place_settlement(s, 1, hv(16, 3));
    CHECK_FALSE(robber_protected(board(), s.pub, 1));
    d = decide(s);
    CHECK((d.mask.tile & (1u << 0)) != 0);
    CHECK((d.mask.tile & (1u << 18)) == 0);  // the mover is still protected

    // Hidden VP cards do not count; awards do.
    s = blank(0);
    place_settlement(s, 1, hv(0, 0));
    give_dev(s, 1, DevCard::VICTORY_POINT, 3);
    s.pub.phase = Phase::MOVE_ROBBER;
    CHECK(robber_protected(board(), s.pub, 1));
    s.pub.knights_played[1] = 3;
    s.hid.dev_deck[idx(DevCard::KNIGHT)] -= 3;
    s.pub.largest_army_holder = 1;
    s.pub.public_vp[1] = static_cast<uint8_t>(s.pub.public_vp[1] + 2);
    s.pub.dev_deck_remaining = static_cast<uint8_t>(s.pub.dev_deck_remaining - 3);
    ok(s);
    CHECK_FALSE(robber_protected(board(), s.pub, 1));
    CHECK((decide(s).mask.tile & 1u) != 0);
}

TEST_CASE("dcog: a protected player is never robbed") {
    // Real play cannot shield every hex (two players below 3 VP have at most 4 settlements), so
    // a raised threshold builds the case: every hex shielded, so the robber may go anywhere,
    // and still robs nobody shielded.
    GameState s = blank(0);
    Board b = board();
    b.rules.friendly_robber_vp = 20;  // everybody shielded
    // Cover every hex but the desert with buildings, alternating owners, keeping distance.
    // Greedy: each settlement on the free vertex that covers the most uncovered hexes.
    uint32_t covered = 1u << 9;
    for (int k = 0; k < 2 * SETTLEMENTS_PER_PLAYER && covered != ALL_HEXES; ++k) {
        int best = -1, best_gain = 0;
        for (int v = 0; v < NUM_VERTICES; ++v) {
            bool free = !vertex_occupied(s.pub.vertex[v]);
            for (uint8_t n : topology().vertex_vertices[v]) {
                if (n != NONE && vertex_occupied(s.pub.vertex[n])) free = false;
            }
            int gain = 0;
            for (uint8_t h : topology().vertex_hexes[v]) gain += h != NONE && !((covered >> h) & 1);
            if (free && gain > best_gain) {
                best = v;
                best_gain = gain;
            }
        }
        if (best < 0) break;
        place_settlement(s, static_cast<uint8_t>(k % 2), best);
        for (uint8_t h : topology().vertex_hexes[best]) {
            if (h != NONE) covered |= 1u << h;
        }
    }
    REQUIRE(covered == ALL_HEXES);
    hand(s, 1, {1, 1, 1, 1, 1});
    s.pub.phase = Phase::MOVE_ROBBER;
    ok(s, b);
    const Decision d = next_decision(b, s);
    CHECK(d.mask.tile == (ALL_HEXES & ~(1u << 9)));  // the fallback: any hex but the robber's
    // Wherever it goes, the protected opponent is not robbed.
    for (int h = 0; h < NUM_HEXES; ++h) {
        if (h == 9) continue;
        GameState t = s;
        apply(b, t, Action{ActionType::MOVE_ROBBER, static_cast<uint8_t>(h)});
        CHECK(t.pub.phase == Phase::MAIN);
        CHECK(t.pub.hand_size[1] == 5);
    }
}

// ------------------------------------------------------------------ balanced dice

TEST_CASE("dcog: balanced dice start as the 36-card deck") {
    const GameState s = initial_state(board());
    const BalancedDice& bd = s.pub.balanced;
    CHECK(bd.left == DICE_TOTAL_COUNTS);
    CHECK(bd.n_recent == 0);
    CHECK(bd.streak_seat == NONE);
    CHECK(bd.rolled == 0);

    GameState r = blank_roll(0);
    r.pub.balanced = bd;
    act(r, ActionType::ROLL);
    const Decision d = decide(r);
    REQUIRE(d.kind == DecisionKind::CHANCE);
    REQUIRE(d.chance.kind == ChanceKind::DICE);
    // No history: weights proportional to the 2d6 counts (scale 100 * 5).
    for (int i = 0; i < 11; ++i) CHECK(d.chance.weight[i] == 500u * DICE_TOTAL_COUNTS[i]);
    CHECK(d.chance.total == 18000u);
    // The standard game's dice are plain 2d6.
    GameState st = random_setup(standard_board(), 3);
    apply(standard_board(), st, Action{ActionType::ROLL, 0});
    CHECK(next_decision(standard_board(), st).chance.total == 36u);
}

namespace {

// Probability of each total for `roller` from the engine's weights in state bd.
array<double, 11> engine_dice(const BalancedDice& bd, uint8_t roller) {
    GameState s = blank_roll(roller);
    s.pub.balanced = bd;
    apply(board(), s, Action{ActionType::ROLL, 0});
    const ChanceDist c = decide(s).chance;
    array<double, 11> p{};
    for (int i = 0; i < 11; ++i) p[i] = static_cast<double>(c.weight[i]) / c.total;
    return p;
}

void same_dist(const array<double, 11>& a, const array<double, 11>& b) {
    for (int i = 0; i < 11; ++i) CHECK(fabs(a[i] - b[i]) < 1e-12);
}

BalancedDice fresh() { return initial_state(board()).pub.balanced; }

}  // namespace

TEST_CASE("dcog: balanced dice draw without replacement and reshuffle below 13 cards") {
    GameState s = blank_roll(0);
    s.pub.balanced = fresh();
    act(s, ActionType::ROLL);
    apply_chance(board(), s, 6);  // an 8
    const BalancedDice& bd = s.pub.balanced;
    CHECK(bd.left[6] == 4);
    CHECK(bd.n_recent == 1);
    CHECK(bd.recent[0] == 6);
    CHECK(bd.rolled == 0b01);
    ok(s);

    // 13 cards left: drawn from as they are. 12 left: the full deck is used.
    BalancedDice low = fresh();
    low.left = {0, 0, 1, 2, 3, 0, 3, 2, 1, 1, 0};  // 13 cards, no 7s
    auto p = engine_dice(low, 0);
    CHECK(p[SEVEN] == 0.0);
    CHECK(fabs(p[3] - 2.0 / 13) < 1e-12);
    same_dist(p, reference_balanced_dice(low, 0));
    low.left[9] = 0;  // 12 cards: about to reshuffle
    p = engine_dice(low, 0);
    for (int i = 0; i < 11; ++i) CHECK(fabs(p[i] - DICE_TOTAL_COUNTS[i] / 36.0) < 1e-12);

    // The draw from a nearly empty deck reshuffles first.
    s = blank_roll(0);
    s.pub.balanced = low;
    act(s, ActionType::ROLL);
    apply_chance(board(), s, SEVEN);
    CHECK(s.pub.balanced.left[SEVEN] == 5);
    int cards = 0;
    for (uint8_t c : s.pub.balanced.left) cards += c;
    CHECK(cards == 35);
}

TEST_CASE("dcog: balanced dice damp recent totals and keep only the last 5") {
    BalancedDice bd = fresh();
    bd.recent = {3, 3, 0, 0, 0};
    bd.n_recent = 2;
    auto p = engine_dice(bd, 0);
    same_dist(p, reference_balanced_dice(bd, 0));
    // 5 (index 3) twice: weight 4 * (1 - 0.68), against 4 for a 9 (index 7).
    CHECK(fabs(p[3] / p[7] - 0.32) < 1e-12);
    bd.recent = {3, 3, 3, 0, 0};
    bd.n_recent = 3;
    CHECK(engine_dice(bd, 0)[3] == 0.0);  // three times in the last 5: impossible

    GameState s = blank_roll(0);
    s.pub.balanced = fresh();
    s.pub.balanced.recent = {0, 1, 2, 3, 4};
    s.pub.balanced.n_recent = 5;
    s.pub.balanced.left = {0, 1, 2, 3, 4, 6, 5, 4, 3, 2, 1};
    act(s, ActionType::ROLL);
    apply_chance(board(), s, 8);
    CHECK(s.pub.balanced.n_recent == 5);
    CHECK(s.pub.balanced.recent == array<uint8_t, 5>{1, 2, 3, 4, 8});
    ok(s);
}

TEST_CASE("dcog: balanced dice push 7s toward the seat with fewer and off a streak") {
    BalancedDice bd = fresh();
    bd.rolled = 0b11;
    bd.sevens = {2, 0, 0, 0};
    bd.streak_seat = 0;
    bd.streak = 2;
    // Seat 0 rolled both 7s, the last two in a row: imbalance 0, streak -0.8 -> factor 0.
    auto p0 = engine_dice(bd, 0);
    CHECK(p0[SEVEN] == 0.0);
    same_dist(p0, reference_balanced_dice(bd, 0));
    // Seat 1: imbalance 2 + streak 0.8 -> clamped to 2.
    auto p1 = engine_dice(bd, 1);
    same_dist(p1, reference_balanced_dice(bd, 1));
    CHECK(fabs(p1[SEVEN] / p1[4] - 2.0 * 6 / 5) < 1e-12);

    // Before both seats have rolled, the imbalance is judged among those who have.
    bd = fresh();
    bd.rolled = 0b01;
    bd.sevens = {1, 0, 0, 0};
    bd.streak_seat = 0;
    bd.streak = 1;
    same_dist(engine_dice(bd, 0), reference_balanced_dice(bd, 0));
    same_dist(engine_dice(bd, 1), reference_balanced_dice(bd, 1));
    // Seat 1 has not rolled: size 2, T 1 < 2, imbalance 1, streak +0.4 -> 1.4.
    const auto q = engine_dice(bd, 1);
    CHECK(fabs(q[SEVEN] / q[4] - 1.4 * 6 / 5) < 1e-12);

    // Rolling a 7 updates the counts and the streak.
    GameState s = blank_roll(1);
    s.pub.balanced = bd;
    act(s, ActionType::ROLL);
    apply_chance(board(), s, SEVEN);
    CHECK(s.pub.balanced.sevens[1] == 1);
    CHECK(s.pub.balanced.streak_seat == 1);
    CHECK(s.pub.balanced.streak == 1);
    CHECK(s.pub.balanced.rolled == 0b11);
}

TEST_CASE("dcog: the dice distribution is the state's and the roller's, and exact") {
    // Every roll of random dcog games: weights match the floating-point statement.
    for (uint64_t seed = 1; seed <= 10; ++seed) {
        const Board b = random_board(seed, Variant::DCOG_1V1);
        GameState s = initial_state(b);
        int rolls = 0;
        play_random(b, s, seed, 1 << 30,
                    [&](const GameState& before, const Decision& d, const GameState&,
                        const EventList&) {
                        if (d.kind != DecisionKind::CHANCE || d.chance.kind != ChanceKind::DICE)
                            return;
                        ++rolls;
                        const auto want =
                            reference_balanced_dice(before.pub.balanced, before.pub.current_player);
                        for (int i = 0; i < 11; ++i) {
                            CHECK(fabs(static_cast<double>(d.chance.weight[i]) / d.chance.total -
                                       want[i]) < 1e-12);
                        }
                    });
        CHECK(rolls > 10);
    }
}

// ------------------------------------------------------------------ no trading back

TEST_CASE("dcog: a resource bought from the bank cannot be traded back the same turn") {
    GameState s = blank(0);
    hand(s, 0, {4, 0, 0, 4, 0});
    act(s, ActionType::BANK_EXCHANGE, BRICK);
    act(s, ActionType::BANK_EXCHANGE, GRAIN);  // 4 brick -> 1 grain
    CHECK(s.pub.traded_for == (1u << GRAIN));
    Decision d = decide(s);
    CHECK_FALSE(can(d, ActionType::BANK_EXCHANGE, GRAIN));  // 5 grain, but grain was bought
    ok(s);
    // Still tradable: other resources; and the bought one may be received again.
    give(s, 0, Resource::ORE, 4);
    act(s, ActionType::BANK_EXCHANGE, ORE);
    act(s, ActionType::BANK_EXCHANGE, GRAIN);
    CHECK(s.pub.traded_for == (1u << GRAIN));
    act(s, ActionType::END_TURN);
    CHECK(s.pub.traded_for == 0);
    s.pub.phase = Phase::MAIN;
    s.pub.dice = 8;
    s.pub.current_player = 0;
    d = decide(s);
    CHECK(can(d, ActionType::BANK_EXCHANGE, GRAIN));  // a new turn
    ok(s);

    // The standard game has no such rule.
    GameState st = random_setup(standard_board(), 2);
    clear_hands(st);
    set_main(st, 0);
    give(st, 0, Resource::BRICK, 4);
    give(st, 0, Resource::GRAIN, 4);
    apply(standard_board(), st, Action{ActionType::BANK_EXCHANGE, BRICK});
    apply(standard_board(), st, Action{ActionType::BANK_EXCHANGE, GRAIN});
    CHECK(st.pub.traded_for == 0);
    CHECK(can(next_decision(standard_board(), st), ActionType::BANK_EXCHANGE, GRAIN));
}

// ------------------------------------------------------------------ harbor frame

TEST_CASE("dcog: boards rotate the harbor frame along the coast") {
    const Topology& topo = topology();
    // The coast ring: 30 distinct coastal edges, consecutive ones sharing a vertex, slot 0 first.
    set<int> edges;
    for (int i = 0; i < NUM_COAST; ++i) {
        const PortSlot& a = topo.coast[i];
        const PortSlot& b = topo.coast[(i + 1) % NUM_COAST];
        edges.insert(a.edge);
        CHECK(edge_set_has(topo.coastal_edges, a.edge));
        CHECK((a.v0 == b.v0 || a.v0 == b.v1 || a.v1 == b.v0 || a.v1 == b.v1));
        CHECK(count(topo.hex_edges[a.hex].begin(), topo.hex_edges[a.hex].end(), a.edge) == 1);
    }
    CHECK(edges.size() == NUM_COAST);
    const array<int, NUM_PORTS> positions = {0, 3, 7, 10, 13, 17, 20, 23, 27};
    for (int p = 0; p < NUM_PORTS; ++p) {
        CHECK(topo.port_slot_coast[p] == positions[p]);
        CHECK(topo.coast[positions[p]].edge == topo.port_slots[p].edge);
    }
    // Clockwise: slot 1 (hex 1, top row) comes after slot 0 (hex 0, top left).
    CHECK(topo.coast[1].hex == 0);

    set<int> offsets;
    for (uint64_t seed = 1; seed <= 400; ++seed) {
        const Board base = random_board(seed);
        const Board b = random_board(seed, Variant::DCOG_1V1);
        CHECK(b.hex_type == base.hex_type);
        CHECK(b.token == base.token);
        CHECK(b.port_type == base.port_type);
        int offset = 0;
        while (offset < NUM_COAST && topo.coast[offset].edge != b.ports[0].edge) ++offset;
        REQUIRE(offset < NUM_COAST);
        offsets.insert(offset);
        array<int, NUM_HEXES> per_hex{};
        for (int p = 0; p < NUM_PORTS; ++p) {
            CHECK(b.ports[p].edge == topo.coast[(positions[p] + offset) % NUM_COAST].edge);
            CHECK(b.vertex_port[b.ports[p].v0] == static_cast<uint8_t>(b.port_type[p]));
            CHECK(b.vertex_port[b.ports[p].v1] == static_cast<uint8_t>(b.port_type[p]));
            ++per_hex[b.ports[p].hex];
        }
        CHECK(*max_element(per_hex.begin(), per_hex.end()) == 1);  // a hex borders one harbor
        int port_vertices = 0;
        for (uint8_t v : b.vertex_port) port_vertices += v != NONE;
        CHECK(port_vertices == 18);
    }
    CHECK(offsets.size() == NUM_COAST);  // every rotation occurs

    Board b = random_board(5);
    const Board printed = b;
    rotate_ports(b, 0);
    CHECK(b.vertex_port == printed.vertex_port);
    CHECK(standard_board(Variant::DCOG_1V1).vertex_port == standard_board().vertex_port);
}

// ------------------------------------------------------------------ the action cap

TEST_CASE("dcog: actions are counted as the dcog engine counts them") {
    GameState s = blank(0);
    s.pub.actions = 100;
    hand(s, 0, {4, 0, 0, 0, 0});
    act(s, ActionType::BANK_EXCHANGE, BRICK);
    CHECK(s.pub.actions == 101);
    act(s, ActionType::BANK_EXCHANGE, ORE);  // the receive pick finishes the same trade
    CHECK(s.pub.actions == 101);

    give_dev(s, 0, DevCard::YEAR_OF_PLENTY);
    act(s, ActionType::PLAY_DEV, idx(DevCard::YEAR_OF_PLENTY));
    act(s, ActionType::PLAY_DEV, GRAIN);
    act(s, ActionType::PLAY_DEV, WOOL);
    CHECK(s.pub.actions == 102);
    act(s, ActionType::END_TURN);
    CHECK(s.pub.actions == 103);
    act(s, ActionType::ROLL);
    CHECK(s.pub.actions == 104);
    apply_chance(board(), s, 6);  // chance is not an action
    CHECK(s.pub.actions == 104);
    ok(s);

    // Setup: 8 actions.
    GameState g = random_setup(board(), 4);
    CHECK(g.pub.actions == 8);
    // The standard game counts nothing.
    CHECK(random_setup(standard_board(), 4).pub.actions == 0);
}

TEST_CASE("dcog: the action cap ends the game with no winner, between dcog actions") {
    GameState s = blank(0);
    s.pub.actions = 2999;
    hand(s, 0, {4, 0, 0, 0, 0});
    act(s, ActionType::BANK_EXCHANGE, BRICK);
    CHECK(s.pub.actions == 3000);
    CHECK(s.pub.phase == Phase::EXCHANGE_RECV);  // the trade finishes first
    uint8_t w = 0;
    CHECK(game_over(act(s, ActionType::BANK_EXCHANGE, ORE), w));
    CHECK(w == NONE);
    CHECK(s.pub.phase == Phase::TERMINAL);
    CHECK(s.hid.hands[0][ORE] == 1);
    CHECK(s.pub.action_capped == 1);
    CHECK(ended_by_cap(board(), s.pub));
    CHECK(winner(board(), s.pub) == NONE);
    CHECK(decide(s).kind == DecisionKind::TERMINAL);
    ok(s);

    // A roll: capped once the dice are in (a 7 caps between discards too).
    s = blank_roll(0);
    s.pub.actions = 2999;
    hand(s, 1, {3, 3, 3, 3, 0});
    act(s, ActionType::ROLL);
    CHECK(s.pub.phase == Phase::ROLL);
    apply_chance(board(), s, SEVEN);
    CHECK(s.pub.phase == Phase::TERMINAL);
    CHECK(s.pub.pending_discard[1] == 0);
    ok(s);

    // A win on the capping action stands.
    s = blank(0);
    const int spots[] = {hv(0, 0), hv(2, 0), hv(7, 5), hv(11, 1), hv(16, 3), hv(18, 3)};
    for (int v : spots) place_settlement(s, 0, v);
    for (int i = 0; i < 4; ++i) place_city(s, 0, spots[i]);
    give_dev(s, 0, DevCard::VICTORY_POINT, 4);
    hand(s, 0, {0, 0, 1, 1, 1});
    s.pub.actions = 2999;
    act(s, ActionType::BUY_DEV);
    CHECK(game_over(apply_chance(board(), s, idx(DevCard::VICTORY_POINT)), w));
    CHECK(w == 0);
    CHECK_FALSE(ended_by_cap(board(), s.pub));
    CHECK(winner(board(), s.pub) == 0);
    ok(s);

    // There is no turn cap.
    s = blank(0);
    s.pub.turn = 2000;
    act(s, ActionType::END_TURN);
    CHECK(s.pub.phase == Phase::ROLL);
}

TEST_CASE("dcog: random games end by 15 VP or at exactly 3000 actions") {
    int won = 0, capped = 0;
    for (uint64_t seed = 1; seed <= 60; ++seed) {
        const Board b = random_board(seed, Variant::DCOG_1V1);
        GameState s = initial_state(b);
        uint8_t w = NONE;
        play_random(b, s, seed, 1 << 30,
                    [&](const GameState&, const Decision&, const GameState&, const EventList& e) {
                        game_over(e, w);
                    });
        REQUIRE(s.pub.phase == Phase::TERMINAL);
        CHECK(w == winner(b, s.pub));
        if (w == NONE) {
            ++capped;
            CHECK(s.pub.actions == 3000);
        } else {
            ++won;
            CHECK(s.pub.public_vp[w] + s.hid.dev_held[w][idx(DevCard::VICTORY_POINT)] >= 15);
            CHECK(w < 2);
        }
        for (int q = 2; q < NUM_PLAYERS; ++q) CHECK(s.pub.public_vp[q] == 0);
    }
    CHECK(won + capped == 60);
    CHECK(won > 0);
}

// ------------------------------------------------------------------ state hash

TEST_CASE("dcog: the variant block enters the hash only when in use") {
    GameState s = initial_state(standard_board());
    const uint64_t h = state_hash(s);
    s.pub.actions = 1;
    CHECK(state_hash(s) != h);
    s.pub.actions = 0;
    CHECK(state_hash(s) == h);
    CHECK(state_hash(initial_state(standard_board(Variant::DCOG_1V1))) != h);
}

TEST_CASE("dcog: a board from its layout", "[dcog]") {
    for (uint64_t seed = 1; seed <= 20; ++seed) {
        const Board want = random_board(seed, Variant::DCOG_1V1);
        array<uint8_t, NUM_PORTS> edges;
        for (int p = 0; p < NUM_PORTS; ++p) edges[p] = want.ports[p].edge;
        const Board got = board_from_layout(want.hex_type, want.token, edges, want.port_type,
                                            Variant::DCOG_1V1);
        CHECK(got.desert_hex == want.desert_hex);
        CHECK(got.vertex_port == want.vertex_port);
        CHECK(got.hexes_for_roll == want.hexes_for_roll);
        CHECK(got.rules.vp_to_win == 15);

        const auto refused = [&](auto change) {
            auto hexes = want.hex_type;
            auto token = want.token;
            auto e = edges;
            change(hexes, token, e);
            CHECK_THROWS_AS(
                board_from_layout(hexes, token, e, want.port_type, Variant::DCOG_1V1),
                invalid_argument);
        };
        const int land = want.desert_hex == 0 ? 1 : 0;
        refused([&](auto& h, auto&, auto&) { h[want.desert_hex] = HexType::ORE; });
        refused([&](auto&, auto& t, auto&) { t[want.desert_hex] = 8; });
        refused([&](auto&, auto& t, auto&) { t[land] = 7; });
        refused([&](auto&, auto& t, auto&) {
            for (int h = 0; h < NUM_HEXES; ++h) t[h] = t[h] ? 6 : 0;
        });
        refused([&](auto&, auto&, auto& e) { e[1] = e[0]; });
        refused([&](auto&, auto&, auto& e) { e[0] = NUM_EDGES; });
    }
}
