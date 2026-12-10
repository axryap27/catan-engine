#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

// What every policy network run from C++ offers (mlp.h's Mlp, tilenet.h's TileNet): one
// observation (OBS_SIZE bytes) in, MASK_SIZE logits and optionally a value out. Self-play holds
// its networks through this interface, so a rollout can mix architectures.
//
// forward() is a pure function of the weights and the observation: each output is summed in an
// order fixed by the network and the observation alone, never by the thread, the batch or what
// the scratch held before, so results are the same in any thread and any batch.

namespace catan {

class Network {
public:
    // Working memory for forward(): one per thread, shared by every network that thread runs;
    // it grows to fit the largest. Its contents between calls mean nothing.
    class Scratch {
    public:
        // Room for at least n floats (indices: n uint16s), valid until a call asks for more.
        float* floats(size_t n) {
            if (floats_.size() < n) floats_.resize(n);
            return floats_.data();
        }
        uint16_t* indices(size_t n) {
            if (indices_.size() < n) indices_.resize(n);
            return indices_.data();
        }

    private:
        std::vector<float> floats_;
        std::vector<uint16_t> indices_;
    };

    virtual ~Network() = default;

    virtual bool has_value() const = 0;

    // One observation (OBS_SIZE bytes) -> logits (MASK_SIZE floats) and, if `value` is not null,
    // the value head's output (std::logic_error if the net has none).
    virtual void forward(const uint8_t* obs, float* logits, float* value,
                         Scratch& scratch) const = 0;

protected:
    Network() = default;
    Network(const Network&) = default;
    Network(Network&&) = default;
    Network& operator=(const Network&) = default;
    Network& operator=(Network&&) = default;
};

}  // namespace catan
