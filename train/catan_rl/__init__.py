"""Reinforcement-learning trainer for the Catan engine (REINFORCE, actor-critic, GAE and PPO,
against bots or by self-play in a league).

    engine        imports the compiled catan_engine module (from build/python/bind if needed)
    actions       the move distribution: a type, then that type's argument, both masked
    policy        PolicyNet (observation -> logits) and Agent (plays games: numpy in, numpy out)
    tiles         TileNet: attention over the board's tiles, the --arch tiles alternative to
                  PolicyNet's MLP
    evaluate      play_match: win rate against random, greedy or itself
    rollout       the random bot, and play() / play_lineup(): batches of games, each seat played
                  by a bot or a network, optionally recording the learner's moves (Episodes)
    export        writes a network's weights (the MLP's or the tiles net's) in the file formats
                  the C++ inference code reads
    cpp_rollout   play() / play_lineup() in C++ (ce.rollout): the same Episodes, many games at
                  once on several threads (--rollout cpp)
    trainer       the training loop every algorithm shares (Config, Trainer)
    reinforce     stage 2: REINFORCE against bots
    actor_critic  stage 3: a critic (value head), discounted returns, the actor-critic loss
    gae           stage 4: actor-critic with generalized advantage estimation
    ppo           stage 5: PPO, several clipped steps per batch of games
    league        stage 6: self-play, against a pool of past snapshots mixed with bots
    imitation     stage 7: behavior cloning of the greedy bot (a warm start: --init-from)
"""
