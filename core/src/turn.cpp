#include <algorithm>
#include <array>
#include <bit>

#include "rules_internal.h"

using namespace std;

namespace catan::detail {
namespace {

bool touches(const EdgeSet& a, const EdgeSet& b) {
    return ((a[0] & b[0]) | (a[1] & b[1])) != 0;
}

// Pays out a non-7 roll. Demand is totalled first so a short bank is judged per resource.
void produce(const Board& board, GameState& s, EventList& events) {
    const PublicState& pub = s.pub;
    const Topology& topo = topology();
    array<array<uint8_t, NUM_RES>, NUM_PLAYERS> demand{};
    for (uint8_t h : board.hexes_for_roll[pub.dice]) {
        if (h == NONE || h == pub.robber_hex) continue;
        const int r = static_cast<int>(board.hex_type[h]);
        for (uint8_t v : topo.hex_vertices[h]) {
            const uint8_t b = pub.vertex[v];
            if (!vertex_occupied(b)) continue;
            uint8_t& owed = demand[vertex_owner(b)][r];
            owed = static_cast<uint8_t>(owed + (vertex_is_city(b) ? 2 : 1));
        }
    }

    // A short bank pays a sole claimant what is left, and nobody when two or more are owed.
    array<array<uint8_t, NUM_RES>, NUM_PLAYERS> grant{};
    for (int r = 0; r < NUM_RES; ++r) {
        int total = 0, claimants = 0;
        uint8_t sole = NONE;
        for (uint8_t p = 0; p < NUM_PLAYERS; ++p) {
            if (demand[p][r] == 0) continue;
            total += demand[p][r];
            ++claimants;
            sole = p;
        }
        if (total <= pub.bank[r]) {
            for (int p = 0; p < NUM_PLAYERS; ++p) grant[p][r] = demand[p][r];
        } else if (claimants == 1) {
            grant[sole][r] = pub.bank[r];
        }
    }

    for (uint8_t p = 0; p < NUM_PLAYERS; ++p) {
        for (int r = 0; r < NUM_RES; ++r) {
            if (grant[p][r] == 0) continue;
            bank_to_hand(s, p, r, grant[p][r]);
            events.push(event(EventType::GAIN, p, static_cast<uint8_t>(r), grant[p][r]));
        }
    }
}

void end_turn(const Board& board, GameState& s, EventList& events) {
    PublicState& pub = s.pub;
    events.push(event(EventType::TURN_ENDED, pub.current_player, 0));
    pub.turn = static_cast<uint16_t>(pub.turn + 1);
    pub.played_dev_this_turn = 0;
    pub.trades_this_turn = 0;
    pub.traded_for = 0;
    s.hid.dev_bought_this_turn.fill(0);
    if (board.rules.turn_cap != 0 && pub.turn >= board.rules.turn_cap) {
        pub.phase = Phase::TERMINAL;
        events.push(event(EventType::GAME_OVER, NONE, 0));
        return;
    }
    pub.current_player = static_cast<uint8_t>((pub.current_player + 1) % board.rules.num_players);
    pub.phase = Phase::ROLL;
    pub.dice = 0;  // resume_phase reads 0 as "not rolled yet"
}

// ---- Balanced dice (Rules::balanced_dice) ----------------------------------------------------
//
// The weight of total i (index i = total - 2) for roller p, as colonist.io computes it (the
// dcog engine's balanced_weights, see notes/dcog-rules.md), scaled to exact integers:
//   deck     the deck's cards of i over the cards left; below 13 cards the deck is about to be
//            reshuffled and the full 36-card deck is used instead
//   recency  times (1 - 0.34 k), floored at 0, for a total drawn k times in the last 5 rolls
//   sevens   the 7 also times clamp(imbalance + streak, 0, 2), where, with `size` the number of
//            seats that have rolled (counting p) and T the 7s rolled so far,
//              imbalance = 2 - size * sevens[p] / T    if T >= size, else 1
//              streak    = 0.4 * streak, negated if p rolled the latest 7
// Every term is a ratio of small integers: the common 1 / cards factor drops, recency is
// (100 - 34 k) / 100 and the 7's factor is N / D with D = 5 T (or 5), so
//   w[i] = deck[i] * max(0, 100 - 34 k[i]) * D, and the 7's factor D replaced by clamp(N, 0, 2D).
// With 7 counts saturating at 255 per seat, T <= 1020, so a weight is at most
// 6 * 100 * 2 * 5 * 1020 (about 6.1M) and the total stays far below 2^32.
inline constexpr int BD_RESHUFFLE_BELOW = 13;
inline constexpr int BD_RECENT = 5;
inline constexpr int SEVEN = 5;  // outcome index of a 7

int balanced_cards_left(const BalancedDice& bd) {
    int n = 0;
    for (uint8_t c : bd.left) n += c;
    return n;
}

}  // namespace

void balanced_dice_weights(const BalancedDice& bd, uint8_t p, array<uint32_t, 11>& w) {
    const bool reshuffle = balanced_cards_left(bd) < BD_RESHUFFLE_BELOW;
    array<int, 11> recent{};
    for (int i = 0; i < bd.n_recent; ++i) ++recent[bd.recent[i]];

    const int size = popcount(static_cast<unsigned>(bd.rolled | (1u << p)));
    int t = 0;
    for (uint8_t n : bd.sevens) t += n;
    const int sign = bd.streak_seat == p ? -1 : 1;  // streak is 0 before any 7
    int num, den;
    if (t >= size) {
        den = 5 * t;
        num = 10 * t - 5 * size * bd.sevens[p] + 2 * sign * bd.streak * t;
    } else {
        den = 5;
        num = 5 + 2 * sign * bd.streak;
    }
    num = clamp(num, 0, 2 * den);

    for (int i = 0; i < 11; ++i) {
        const int deck = reshuffle ? DICE_TOTAL_COUNTS[i] : bd.left[i];
        const int recency = max(0, 100 - 34 * recent[i]);
        w[i] = static_cast<uint32_t>(deck * recency * (i == SEVEN ? num : den));
    }
}

void draw_balanced(BalancedDice& bd, uint8_t p, uint8_t outcome) {
    bd.rolled = static_cast<uint8_t>(bd.rolled | (1u << p));
    if (balanced_cards_left(bd) < BD_RESHUFFLE_BELOW) bd.left = DICE_TOTAL_COUNTS;
    CATAN_CHECK(bd.left[outcome] > 0);
    --bd.left[outcome];
    if (bd.n_recent == BD_RECENT) {
        for (int i = 1; i < BD_RECENT; ++i) bd.recent[i - 1] = bd.recent[i];
        --bd.n_recent;
    }
    bd.recent[bd.n_recent++] = outcome;
    if (outcome == SEVEN) {
        if (bd.sevens[p] < 255) ++bd.sevens[p];
        if (bd.streak_seat == p) {
            if (bd.streak < 255) ++bd.streak;
        } else {
            bd.streak_seat = p;
            bd.streak = 1;
        }
    }
}

}  // namespace catan::detail

namespace catan {

ChanceDist dice_distribution(const Board& board, const PublicState& pub, uint8_t roller) {
    ChanceDist c = detail::dice_dist();
    if (!board.rules.balanced_dice) return c;
    detail::balanced_dice_weights(pub.balanced, roller, c.weight);
    c.total = 0;
    for (uint32_t w : c.weight) c.total += w;
    return c;
}

uint8_t next_roller(const Board& board, const PublicState& pub) {
    if (pub.dice == 0) return pub.current_player;
    return static_cast<uint8_t>((pub.current_player + 1) % board.rules.num_players);
}

}  // namespace catan

namespace catan::detail {

array<uint8_t, NUM_RES> exchange_rates(const Board& board, const PublicState& pub, uint8_t p) {
    array<uint8_t, NUM_RES> rate;
    rate.fill(4);
    bool generic = false;
    for (int v = 0; v < NUM_VERTICES; ++v) {
        const uint8_t port = board.vertex_port[v];
        if (port == NONE || vertex_owner(pub.vertex[v]) != p) continue;
        if (port == static_cast<uint8_t>(PortType::GENERIC)) generic = true;
        else rate[port] = 2;
    }
    if (generic) {
        for (uint8_t& r : rate) r = min<uint8_t>(r, 3);
    }
    return rate;
}

EdgeSet buildable_roads(const PublicState& pub, uint8_t p) {
    // An opponent's building on a vertex cuts p's network there.
    const Topology& topo = topology();
    EdgeSet reach{};
    for (int v = 0; v < NUM_VERTICES; ++v) {
        const EdgeSet& inc = topo.vertex_edge_mask[v];
        const uint8_t owner = vertex_owner(pub.vertex[v]);
        if (owner == p || (owner == NONE && touches(inc, pub.roads[p]))) {
            reach[0] |= inc[0];
            reach[1] |= inc[1];
        }
    }
    const EdgeSet taken = all_roads(pub);
    return {reach[0] & ~taken[0], reach[1] & ~taken[1]};
}

Decision roll_decision(const GameState& s) {
    Decision d = player_decision(s.pub.current_player, Phase::ROLL);
    set_type(d.mask, ActionType::ROLL);
    // A development card may be played before rolling (usually a Knight).
    d.mask.devcard = playable_dev_cards(s);
    if (d.mask.devcard != 0) set_type(d.mask, ActionType::PLAY_DEV);
    return finish(d);
}

void apply_roll(GameState& s, Action action, EventList& events) {
    if (action.type == ActionType::PLAY_DEV) {
        apply_play_dev(s, action.arg, events);
        return;
    }
    // DICE_ROLLED is emitted by apply_dice once the outcome arrives.
    s.pub.pending_chance = static_cast<uint8_t>(ChanceKind::DICE);
}

ChanceDist dice_dist() {
    ChanceDist c;
    c.kind = ChanceKind::DICE;
    c.n_outcomes = 11;
    for (int i = 0; i < 11; ++i) c.weight[i] = DICE_TOTAL_COUNTS[i];
    c.total = DICE_DECK_SIZE;
    return c;
}

ChanceDist dice_dist(const Board& board, const GameState& s) {
    return dice_distribution(board, s.pub, s.pub.current_player);
}

void apply_dice(const Board& board, GameState& s, uint8_t outcome, EventList& events) {
    PublicState& pub = s.pub;
    pub.dice = static_cast<uint8_t>(outcome + 2);
    events.push(event(EventType::DICE_ROLLED, pub.current_player, pub.dice));
    if (board.rules.balanced_dice) draw_balanced(pub.balanced, pub.current_player, outcome);
    if (pub.dice == 7) {
        start_robber(board, s);
        return;
    }
    produce(board, s, events);
    pub.phase = Phase::MAIN;
}

Decision main_decision(const Board& board, const GameState& s) {
    const PublicState& pub = s.pub;
    const Topology& topo = topology();
    const uint8_t p = pub.current_player;
    const EdgeSet& roads = pub.roads[p];
    Decision d = player_decision(p, Phase::MAIN);
    set_type(d.mask, ActionType::END_TURN);

    VertexSet own_settlements = 0, road_touched = 0;
    for (int v = 0; v < NUM_VERTICES; ++v) {
        if (touches(topo.vertex_edge_mask[v], roads)) road_touched |= vertex_bit(v);
        if (pub.vertex[v] == make_settlement(p)) own_settlements |= vertex_bit(v);
    }

    const auto& pieces = pub.pieces_left[p];
    if (can_afford(s, p, ROAD_COST) && pieces[PIECE_ROAD] > 0) {
        d.mask.edge = buildable_roads(pub, p);
        if ((d.mask.edge[0] | d.mask.edge[1]) != 0) set_type(d.mask, ActionType::BUILD_ROAD);
    }
    if (can_afford(s, p, SETTLEMENT_COST) && pieces[PIECE_SETTLEMENT] > 0) {
        d.mask.settlement = distance_legal(pub) & road_touched;
        if (d.mask.settlement != 0) set_type(d.mask, ActionType::BUILD_SETTLEMENT);
    }
    if (can_afford(s, p, CITY_COST) && pieces[PIECE_CITY] > 0) {
        d.mask.city = own_settlements;
        if (d.mask.city != 0) set_type(d.mask, ActionType::BUILD_CITY);
    }
    if (can_afford(s, p, DEV_CARD_COST) && pub.dev_deck_remaining > 0) {
        set_type(d.mask, ActionType::BUY_DEV);
    }
    d.mask.devcard = playable_dev_cards(s);
    if (d.mask.devcard != 0) set_type(d.mask, ActionType::PLAY_DEV);

    uint8_t bank_has = 0;
    for (int r = 0; r < NUM_RES; ++r) {
        if (pub.bank[r] > 0) bank_has = static_cast<uint8_t>(bank_has | (1u << r));
    }
    const auto rate = exchange_rates(board, pub, p);
    for (int r = 0; r < NUM_RES; ++r) {
        if ((pub.traded_for >> r) & 1) continue;  // no trading back (Rules::no_trade_back)
        if (s.hid.hands[p][r] >= rate[r] && (bank_has & ~(1u << r)) != 0) {
            d.mask.resource = static_cast<uint8_t>(d.mask.resource | (1u << r));
        }
    }
    if (d.mask.resource != 0) set_type(d.mask, ActionType::BANK_EXCHANGE);
    return finish(d);
}

void apply_main(const Board& board, GameState& s, Action action, EventList& events) {
    PublicState& pub = s.pub;
    const uint8_t p = pub.current_player;
    const uint8_t arg = action.arg;
    switch (action.type) {
        case ActionType::BUILD_ROAD:
            pay(s, p, ROAD_COST, events);
            edge_set_add(pub.roads[p], arg);
            --pub.pieces_left[p][PIECE_ROAD];
            events.push(event(EventType::ROAD_BUILT, p, arg));
            update_longest_road(s, events);
            break;
        case ActionType::BUILD_SETTLEMENT:
            pay(s, p, SETTLEMENT_COST, events);
            pub.vertex[arg] = make_settlement(p);
            --pub.pieces_left[p][PIECE_SETTLEMENT];
            ++pub.public_vp[p];
            events.push(event(EventType::SETTLEMENT_BUILT, p, arg));
            update_longest_road(s, events);  // a settlement can cut an opponent's road
            break;
        case ActionType::BUILD_CITY:
            pay(s, p, CITY_COST, events);
            pub.vertex[arg] = make_city(p);
            --pub.pieces_left[p][PIECE_CITY];
            ++pub.pieces_left[p][PIECE_SETTLEMENT];  // the replaced settlement returns to supply
            ++pub.public_vp[p];
            events.push(event(EventType::CITY_BUILT, p, arg));
            break;
        case ActionType::BANK_EXCHANGE:
            // Step 1 of 2: only the resource given is chosen; cards move on the receive pick.
            pub.exchange_give = arg;
            pub.phase = Phase::EXCHANGE_RECV;
            break;
        case ActionType::BUY_DEV: apply_buy_dev(s, events); break;
        case ActionType::PLAY_DEV: apply_play_dev(s, arg, events); break;
        case ActionType::END_TURN: end_turn(board, s, events); break;
        default: CATAN_CHECK(false);
    }
}

Decision exchange_recv_decision(const Board&, const GameState& s) {
    const PublicState& pub = s.pub;
    Decision d = player_decision(pub.current_player, Phase::EXCHANGE_RECV);
    for (int r = 0; r < NUM_RES; ++r) {
        if (r == pub.exchange_give || pub.bank[r] == 0) continue;
        d.mask.resource = static_cast<uint8_t>(d.mask.resource | (1u << r));
    }
    if (d.mask.resource != 0) set_type(d.mask, ActionType::BANK_EXCHANGE);
    return finish(d);
}

void apply_exchange_recv(const Board& board, GameState& s, Action action, EventList& events) {
    PublicState& pub = s.pub;
    const uint8_t p = pub.current_player;
    const uint8_t give = pub.exchange_give;
    const uint8_t rate = exchange_rates(board, pub, p)[give];
    hand_to_bank(s, p, give, rate);
    events.push(event(EventType::SPEND, p, give, rate));
    bank_to_hand(s, p, action.arg, 1);
    events.push(event(EventType::GAIN, p, action.arg, 1));
    if (board.rules.no_trade_back) {
        pub.traded_for = static_cast<uint8_t>(pub.traded_for | (1u << action.arg));
    }
    pub.exchange_give = NONE;
    pub.phase = Phase::MAIN;
}

// Only the current player is checked: a player can win only on their own turn. Run after
// END_TURN too, so 10 points reached on someone else's turn win as the new turn begins.
void check_victory(const Board& board, GameState& s, EventList& events) {
    PublicState& pub = s.pub;
    if (pub.phase == Phase::TERMINAL) return;
    const uint8_t p = pub.current_player;
    const int vp = pub.public_vp[p] + s.hid.dev_held[p][idx(DevCard::VICTORY_POINT)];
    if (vp < board.rules.vp_to_win) return;
    // A win can land mid sub-phase (the first free road takes Longest Road); drop what's owed.
    pub.free_roads = 0;
    pub.yop_remaining = 0;
    pub.phase = Phase::TERMINAL;
    events.push(event(EventType::GAME_OVER, p, 0));
}

}  // namespace catan::detail
