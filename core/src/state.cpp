#include "catan/state.h"

#include <cstring>

namespace catan {

GameState initial_state(uint8_t robber_hex) {
    GameState s{};
    PublicState& p = s.pub;

    p.bank.fill(RESOURCE_PER_TYPE);
    for (auto& pieces : p.pieces_left) {
        pieces[PIECE_ROAD] = ROADS_PER_PLAYER;
        pieces[PIECE_SETTLEMENT] = SETTLEMENTS_PER_PLAYER;
        pieces[PIECE_CITY] = CITIES_PER_PLAYER;
    }
    p.dev_deck_remaining = DEV_DECK_SIZE;
    p.robber_hex = robber_hex;
    p.phase = Phase::SETUP;
    p.longest_road_holder = NONE;
    p.largest_army_holder = NONE;
    p.exchange_give = NONE;
    p.trade_target = NONE;
    p.steal_victim = NONE;

    s.hid.dev_deck = DEV_DECK_COUNTS;
    return s;
}

namespace {

void fnv1a(uint64_t& h, const unsigned char* bytes, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= bytes[i];
        h *= 0x100000001B3;
    }
}

}  // namespace

uint64_t state_hash(const GameState& state) {
    unsigned char pub[sizeof(PublicState)];
    unsigned char hid[sizeof(HiddenState)];
    std::memcpy(pub, &state.pub, sizeof pub);
    std::memcpy(hid, &state.hid, sizeof hid);
    uint64_t h = 0xCBF29CE484222325;
    fnv1a(h, pub, PUBLIC_CLASSIC_BYTES);
    fnv1a(h, hid, sizeof hid);
    const unsigned char* variant = pub + PUBLIC_CLASSIC_BYTES;
    const size_t variant_bytes = sizeof pub - PUBLIC_CLASSIC_BYTES;
    for (size_t i = 0; i < variant_bytes; ++i) {
        if (variant[i] != 0) {
            fnv1a(h, variant, variant_bytes);
            break;
        }
    }
    return h;
}

}  // namespace catan
