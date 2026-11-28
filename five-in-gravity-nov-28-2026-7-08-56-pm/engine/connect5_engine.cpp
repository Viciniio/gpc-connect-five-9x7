// Five in Gravity — High-Speed 9x7 Connect-5 Bitboard Search Engine
// Compile: g++ -O3 -march=native -DNDEBUG -std=c++17 -pthread engine/connect5_engine.cpp -o engine/connect5_engine

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace c5 {

using u128 = unsigned __int128;
using Clock = std::chrono::steady_clock;

constexpr int W = 9;
constexpr int H = 7;
constexpr int STRIDE = 8;
constexpr int CONNECT = 5;
constexpr int CELLS = W * H;          // 63
constexpr int NUM_WINDOWS = 92;
constexpr int MAX_PLY = 64;
constexpr int MATE = 100000;
constexpr int MATE_BOUND = 90000;
constexpr int COL_ORDER[W] = {4, 3, 5, 2, 6, 1, 7, 0, 8};

// Board bit masks (STRIDE = 8, guard bit at row 7 of every column is always 0)
constexpr u128 make_board_mask() {
    u128 m = 0;
    for (int c = 0; c < W; ++c) {
        m |= (u128(0x7FULL) << (c * STRIDE));
    }
    return m;
}

constexpr u128 make_bottom_mask() {
    u128 m = 0;
    for (int c = 0; c < W; ++c) {
        m |= (u128(1ULL) << (c * STRIDE));
    }
    return m;
}

constexpr u128 BOARD_MASK = make_board_mask();
constexpr u128 BOTTOM_MASK = make_bottom_mask();

inline int popcount128(u128 x) {
    uint64_t lo = static_cast<uint64_t>(x);
    uint64_t hi = static_cast<uint64_t>(x >> 64);
    return __builtin_popcountll(lo) + __builtin_popcountll(hi);
}

inline int ctz128(u128 x) {
    uint64_t lo = static_cast<uint64_t>(x);
    if (lo != 0) return __builtin_ctzll(lo);
    uint64_t hi = static_cast<uint64_t>(x >> 64);
    return 64 + __builtin_ctzll(hi);
}

inline u128 bit_at(int c, int r) {
    return u128(1ULL) << (c * STRIDE + r);
}

inline bool has_won(u128 p) {
    const int dirs[4] = {1, 8, 9, 7};
    for (int d : dirs) {
        u128 m = p & (p >> d);
        u128 m2 = m & (m >> (2 * d));
        if (m2 & (p >> (4 * d))) return true;
    }
    return false;
}

inline u128 compute_threats(u128 p, u128 empty) {
    u128 t = 0;
    const int dirs[4] = {1, 8, 9, 7};
    for (int d : dirs) {
        u128 p1 = p & (p >> d);
        u128 p2 = p1 & (p1 >> (2 * d));
        u128 p3 = p1 & (p >> (2 * d));
        t |= (p2 << (4 * d));
        t |= (p2 >> d);
        t |= ((p3 & (p >> (4 * d))) << (3 * d));
        t |= ((p & (p3 >> (2 * d))) << d);
        t |= ((p1 & (p1 >> (3 * d))) << (2 * d));
    }
    return t & empty;
}

// Precomputed tables
struct Tables {
    u128 win_masks[NUM_WINDOWS]{};
    u128 win_center_mask = 0;
    int cell_pst[W][H]{};
    uint64_t zobrist[2][W][H]{};
    int window_count[W][H]{};
    int window_center_weight[NUM_WINDOWS]{};
    int window_parity_mask[NUM_WINDOWS]{}; // bitmask of whether window contains odd/even rows
    // Store cell coords for each window if needed
    uint8_t win_cells[NUM_WINDOWS][CONNECT]{};

    Tables() {
        const int dirs[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
        int idx = 0;
        for (int c = 0; c < W; ++c) {
            for (int r = 0; r < H; ++r) {
                for (int di = 0; di < 4; ++di) {
                    int dc = dirs[di][0], dr = dirs[di][1];
                    int ec = c + (CONNECT - 1) * dc;
                    int er = r + (CONNECT - 1) * dr;
                    if (ec >= 0 && ec < W && er >= 0 && er < H) {
                        u128 m = 0;
                        int cw = 0;
                        for (int k = 0; k < CONNECT; ++k) {
                            int cc = c + k * dc;
                            int rr = r + k * dr;
                            m |= bit_at(cc, rr);
                            win_cells[idx][k] = static_cast<uint8_t>(cc * H + rr);
                            window_count[cc][rr]++;
                            cw += (4 - std::abs(cc - 4));
                        }
                        win_masks[idx] = m;
                        window_center_weight[idx] = cw;
                        idx++;
                    }
                }
            }
        }

        // Positional PST: based on window participation + center bias + lower gravity control
        for (int c = 0; c < W; ++c) {
            int col_center = 4 - std::abs(c - 4);
            for (int r = 0; r < H; ++r) {
                int row_center = 3 - std::abs(r - 3);
                cell_pst[c][r] = window_count[c][r] * 3 + col_center * 4 + row_center * 2 + (H - 1 - r);
            }
        }

        // Deterministic SplitMix64 Zobrist keys
        uint64_t seed = 0x9E3779B97F4A7C15ULL;
        auto next_rand = [&]() -> uint64_t {
            seed += 0x9E3779B97F4A7C15ULL;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        for (int p = 0; p < 2; ++p) {
            for (int c = 0; c < W; ++c) {
                for (int r = 0; r < H; ++r) {
                    zobrist[p][c][r] = next_rand();
                }
            }
        }
    }
};

const Tables TABLES;

// Lockless 4-way Set-Associative Transposition Table (64-byte aligned buckets)
enum TTBound : uint8_t {
    TT_NONE = 0,
    TT_EXACT = 1,
    TT_LOWER = 2,
    TT_UPPER = 3
};

struct TTEntry {
    uint64_t key_xor;
    uint64_t data;
};

static inline uint64_t pack_tt_data(int32_t score, int8_t depth, uint8_t bound, uint8_t gen, uint8_t best_move) {
    uint64_t u_score = static_cast<uint32_t>(score);
    uint64_t u_depth = static_cast<uint8_t>(depth);
    uint64_t bg = static_cast<uint8_t>((bound & 0x03) | ((gen & 0x3F) << 2));
    uint64_t u_move = best_move;
    return u_score | (u_depth << 32) | (bg << 40) | (u_move << 48);
}

static inline void unpack_tt_data(uint64_t data, int32_t& score, int8_t& depth, uint8_t& bound, uint8_t& gen, uint8_t& best_move) {
    score = static_cast<int32_t>(static_cast<uint32_t>(data & 0xFFFFFFFFULL));
    depth = static_cast<int8_t>(static_cast<uint8_t>((data >> 32) & 0xFF));
    uint8_t bg = static_cast<uint8_t>((data >> 40) & 0xFF);
    bound = bg & 0x03;
    gen = (bg >> 2) & 0x3F;
    best_move = static_cast<uint8_t>((data >> 48) & 0xFF);
}

struct alignas(64) TTBucket {
    TTEntry slots[4];
};

class TranspositionTable {
public:
    explicit TranspositionTable(size_t mb = 128) {
        resize(mb);
    }

    void resize(size_t mb) {
        size_t bytes = std::max<size_t>(mb, 4) * 1024ULL * 1024ULL;
        size_t num_buckets = bytes / sizeof(TTBucket);
        // Round down to power of 2
        size_t p2 = 1;
        while ((p2 << 1) <= num_buckets) p2 <<= 1;
        buckets_.assign(p2, TTBucket{});
        mask_ = p2 - 1;
        gen_ = 1;
    }

    void clear() {
        std::memset(buckets_.data(), 0, buckets_.size() * sizeof(TTBucket));
        gen_ = 1;
    }

    void next_generation() {
        gen_ = static_cast<uint8_t>((gen_ + 1) & 0x3F);
        if (gen_ == 0) gen_ = 1;
    }

    inline bool probe(uint64_t key, int ply, int8_t& out_depth, int32_t& out_score, uint8_t& out_bound, uint8_t& out_move) const {
        const TTBucket& bucket = buckets_[key & mask_];
        for (int i = 0; i < 4; ++i) {
            uint64_t d = bucket.slots[i].data;
            uint64_t kx = bucket.slots[i].key_xor;
            if ((kx ^ d) == key) {
                uint8_t g = 0;
                unpack_tt_data(d, out_score, out_depth, out_bound, g, out_move);
                if (out_bound == TT_NONE) continue;
                if (out_score >= MATE_BOUND) out_score -= ply;
                else if (out_score <= -MATE_BOUND) out_score += ply;
                return true;
            }
        }
        return false;
    }

    inline void store(uint64_t key, int ply, int32_t score, int8_t depth, uint8_t bound, uint8_t best_move) {
        int32_t stored_score = score;
        if (stored_score >= MATE_BOUND) stored_score += ply;
        else if (stored_score <= -MATE_BOUND) stored_score -= ply;

        TTBucket& bucket = buckets_[key & mask_];
        int replace_idx = 0;
        int worst_value = 1000000;
        for (int i = 0; i < 4; ++i) {
            uint64_t d = bucket.slots[i].data;
            uint64_t kx = bucket.slots[i].key_xor;
            if ((kx ^ d) == key) {
                int32_t es = 0;
                int8_t ed = 0;
                uint8_t eb = 0, eg = 0, em = 0;
                unpack_tt_data(d, es, ed, eb, eg, em);
                if (bound != TT_EXACT && ed > depth + 1 && eg == gen_) {
                    return;
                }
                if (best_move >= W) best_move = em;
                replace_idx = i;
                break;
            }
            if (d == 0) {
                replace_idx = i;
                break;
            }
            int32_t es = 0;
            int8_t ed = 0;
            uint8_t eb = 0, eg = 0, em = 0;
            unpack_tt_data(d, es, ed, eb, eg, em);
            int val = static_cast<int>(ed) + (eg == gen_ ? 64 : 0) + (eb == TT_EXACT ? 8 : 0);
            if (val < worst_value) {
                worst_value = val;
                replace_idx = i;
            }
        }
        uint64_t nd = pack_tt_data(stored_score, depth, bound, gen_, best_move);
        bucket.slots[replace_idx].data = nd;
        bucket.slots[replace_idx].key_xor = key ^ nd;
    }

private:
    std::vector<TTBucket> buckets_;
    size_t mask_ = 0;
    uint8_t gen_ = 1;
};

struct Position {
    u128 bb[2]{0, 0};
    uint8_t heights[W]{};
    uint64_t hash = 0;
    uint64_t mirror_hash = 0;
    int ply = 0;
    int to_move = 0;
    int pst_diff[2]{0, 0};
    int last_move = -1;

    void reset() {
        bb[0] = 0;
        bb[1] = 0;
        std::memset(heights, 0, sizeof(heights));
        hash = 0;
        mirror_hash = 0;
        ply = 0;
        to_move = 0;
        pst_diff[0] = 0;
        pst_diff[1] = 0;
        last_move = -1;
    }

    inline bool can_play(int col) const {
        return col >= 0 && col < W && heights[col] < H;
    }

    inline void make_move(int col) {
        int r = heights[col];
        u128 b = bit_at(col, r);
        bb[to_move] |= b;
        heights[col]++;
        hash ^= TABLES.zobrist[to_move][col][r];
        mirror_hash ^= TABLES.zobrist[to_move][W - 1 - col][r];
        pst_diff[to_move] += TABLES.cell_pst[col][r];
        to_move ^= 1;
        ply++;
        last_move = col;
    }

    inline void unmake_move(int col, int prev_last_move) {
        to_move ^= 1;
        ply--;
        heights[col]--;
        int r = heights[col];
        u128 b = bit_at(col, r);
        bb[to_move] ^= b;
        hash ^= TABLES.zobrist[to_move][col][r];
        mirror_hash ^= TABLES.zobrist[to_move][W - 1 - col][r];
        pst_diff[to_move] -= TABLES.cell_pst[col][r];
        last_move = prev_last_move;
    }

    inline uint64_t canonical_key(bool& is_mirrored) const {
        if (mirror_hash < hash) {
            is_mirrored = true;
            return mirror_hash ^ (static_cast<uint64_t>(to_move) * 0xA0761D6478BD642FULL);
        }
        is_mirrored = false;
        return hash ^ (static_cast<uint64_t>(to_move) * 0xA0761D6478BD642FULL);
    }
};

// Fast static evaluation from perspective of pos.to_move
// Assumes neither player has an immediate 5-in-a-row win and opponent has 0 playable winning moves.
inline int evaluate(const Position& pos, u128 my_threats, u128 opp_threats) {
    const int me_idx = pos.to_move;
    const int opp_idx = me_idx ^ 1;
    const u128 me = pos.bb[me_idx];
    const u128 opp = pos.bb[opp_idx];
    const u128 empty = BOARD_MASK ^ (me | opp);

    // First-player parity alignment:
    // On 9x7 (63 cells), First Player (X, idx=0) aligns naturally with odd 1-based rows (0-indexed even rows: 0,2,4,6),
    // Second Player (O, idx=1) aligns naturally with even 1-based rows (0-indexed odd rows: 1,3,5).
    const int me_par = me_idx;     // 0 if X (prefers r&1 == 0), 1 if O (prefers r&1 == 1)
    const int opp_par = opp_idx;

    int score = (pos.pst_diff[me_idx] - pos.pst_diff[opp_idx]);

    // Tempo & slight sharpness bonus
    score += 24;

    // Threat matrix + Allis column-lowest parity dominance across columns
    static constexpr int DIST_VAL[7] = {395, 230, 140, 86, 54, 34, 22};
    int my_threat_cols = 0;
    int opp_threat_cols = 0;
    int my_stacked = 0;
    int opp_stacked = 0;
    int my_dom_par_cols = 0;
    int opp_dom_par_cols = 0;

    for (int c = 0; c < W; ++c) {
        const int shift = c * STRIDE;
        uint32_t mt = static_cast<uint32_t>((my_threats >> shift) & 0x7FU);
        uint32_t ot = static_cast<uint32_t>((opp_threats >> shift) & 0x7FU);
        if ((mt | ot) == 0) continue;

        const int h = pos.heights[c];
        int my_low = mt ? __builtin_ctz(mt) : 99;
        int opp_low = ot ? __builtin_ctz(ot) : 99;

        // Vertical stacked threats in same column (r and r+1 both threats)
        uint32_t m_stack = mt & (mt >> 1);
        if (m_stack) {
            my_stacked++;
            int sr = __builtin_ctz(m_stack);
            int d = std::max(0, sr - h);
            score += 680 + (d <= 1 ? 360 : (d == 2 ? 200 : 0));
        }
        uint32_t o_stack = ot & (ot >> 1);
        if (o_stack) {
            opp_stacked++;
            int sr = __builtin_ctz(o_stack);
            int d = std::max(0, sr - h);
            score -= 680 + (d <= 1 ? 360 : (d == 2 ? 200 : 0));
        }

        if (mt) {
            my_threat_cols++;
            if (my_low < opp_low && (my_low & 1) == me_par) {
                my_dom_par_cols++;
            }
            uint32_t tmp = mt;
            while (tmp) {
                int r = __builtin_ctz(tmp);
                tmp &= tmp - 1;
                int dist = r - h;
                int v = (dist >= 0 && dist < 7) ? DIST_VAL[dist] : 20;
                if ((r & 1) == me_par) {
                    v += (r == my_low) ? 155 : 70;
                }
                if (opp_low < r) {
                    v = (v * 50) / 100;
                }
                score += v;
            }
        }

        if (ot) {
            opp_threat_cols++;
            if (opp_low < my_low && (opp_low & 1) == opp_par) {
                opp_dom_par_cols++;
            }
            uint32_t tmp = ot;
            while (tmp) {
                int r = __builtin_ctz(tmp);
                tmp &= tmp - 1;
                int dist = r - h;
                int v = (dist >= 0 && dist < 7) ? DIST_VAL[dist] : 20;
                if ((r & 1) == opp_par) {
                    v += (r == opp_low) ? 155 : 70;
                }
                if (my_low < r) {
                    v = (v * 50) / 100;
                }
                score -= v;
            }
        }
    }

    if (my_threat_cols >= 2) score += 95 * my_threat_cols;
    if (opp_threat_cols >= 2) score -= 95 * opp_threat_cols;
    if (my_dom_par_cols >= 2 && opp_dom_par_cols == 0) score += 260;
    else if (my_dom_par_cols >= 1 && opp_dom_par_cols == 0) score += 90;
    if (opp_dom_par_cols >= 2 && my_dom_par_cols == 0) score -= 260;
    else if (opp_dom_par_cols >= 1 && my_dom_par_cols == 0) score -= 90;

    if (my_stacked > 0 && opp_stacked == 0) score += 220;
    if (opp_stacked > 0 && my_stacked == 0) score -= 220;

    // Open-window potential + 3x3 fork-intersection bitmasks (L1-resident 92 windows)
    int my_3s = 0;
    int opp_3s = 0;
    u128 my_3_empty = 0;
    u128 my_3_overlap = 0;
    u128 opp_3_empty = 0;
    u128 opp_3_overlap = 0;

    for (int i = 0; i < NUM_WINDOWS; ++i) {
        const u128 w = TABLES.win_masks[i];
        const u128 mw = me & w;
        const u128 ow = opp & w;
        if (mw && ow) continue; // blocked window
        if (mw) {
            int cnt = popcount128(mw);
            if (cnt == 3) {
                my_3s++;
                u128 e = w & empty;
                my_3_overlap |= (my_3_empty & e);
                my_3_empty |= e;

                int i1 = ctz128(e);
                e &= (e - 1);
                int i2 = ctz128(e);
                int c1 = i1 >> 3, r1 = i1 & 7;
                int c2 = i2 >> 3, r2 = i2 & 7;
                int d1 = r1 - pos.heights[c1];
                int d2 = r2 - pos.heights[c2];
                int val = 76 + TABLES.window_center_weight[i] * 3;
                if (d1 == 0 && d2 == 0) val += 145;
                else if (d1 <= 1 && d2 <= 1) val += 65;
                if ((r1 & 1) == me_par || (r2 & 1) == me_par) val += 26;
                score += val;
            } else if (cnt == 2) {
                score += 18 + TABLES.window_center_weight[i];
            } else if (cnt == 1) {
                score += 3;
            }
        } else if (ow) {
            int cnt = popcount128(ow);
            if (cnt == 3) {
                opp_3s++;
                u128 e = w & empty;
                opp_3_overlap |= (opp_3_empty & e);
                opp_3_empty |= e;

                int i1 = ctz128(e);
                e &= (e - 1);
                int i2 = ctz128(e);
                int c1 = i1 >> 3, r1 = i1 & 7;
                int c2 = i2 >> 3, r2 = i2 & 7;
                int d1 = r1 - pos.heights[c1];
                int d2 = r2 - pos.heights[c2];
                int val = 76 + TABLES.window_center_weight[i] * 3;
                if (d1 == 0 && d2 == 0) val += 145;
                else if (d1 <= 1 && d2 <= 1) val += 65;
                if ((r1 & 1) == opp_par || (r2 & 1) == opp_par) val += 26;
                score -= val;
            } else if (cnt == 2) {
                score -= 18 + TABLES.window_center_weight[i];
            } else if (cnt == 1) {
                score -= 3;
            }
        }
    }

    // 3x3 double-threat latent intersection squares
    if (my_3_overlap) {
        u128 playable_now = ((me | opp) + BOTTOM_MASK) & empty;
        score += popcount128(my_3_overlap) * 65;
        if (my_3_overlap & playable_now) score += 160;
    }
    if (opp_3_overlap) {
        u128 playable_now = ((me | opp) + BOTTOM_MASK) & empty;
        score -= popcount128(opp_3_overlap) * 65;
        if (opp_3_overlap & playable_now) score -= 140;
    }

    score += (my_3s - opp_3s) * 22;
    return score;
}

struct SearchLimits {
    Clock::time_point start_time;
    int64_t hard_limit_ms = 5500;
    int max_depth = 64;
};

struct SharedControl {
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> total_nodes{0};
    std::atomic<uint64_t> total_qnodes{0};
    SearchLimits limits;
};

struct SearchWorker {
    int tid = 0;
    Position pos;
    TranspositionTable* tt = nullptr;
    SharedControl* ctrl = nullptr;
    uint64_t local_nodes = 0;
    uint64_t local_qnodes = 0;
    int killers[MAX_PLY + 4][2]{};
    int history[2][W][H]{};
    int countermove[W][H]{};

    SearchWorker() {
        clear_heuristics();
    }

    void clear_heuristics() {
        std::memset(killers, -1, sizeof(killers));
        std::memset(history, 0, sizeof(history));
        std::memset(countermove, -1, sizeof(countermove));
    }

    void age_history() {
        for (int p = 0; p < 2; ++p)
            for (int c = 0; c < W; ++c)
                for (int r = 0; r < H; ++r)
                    history[p][c][r] >>= 1;
    }

    inline bool check_time() {
        if ((local_nodes & 2047ULL) == 0) {
            if (ctrl->stop.load(std::memory_order_relaxed)) return true;
            if (tid == 0) {
                auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                    Clock::now() - ctrl->limits.start_time).count();
                if (elapsed >= ctrl->limits.hard_limit_ms) {
                    ctrl->stop.store(true, std::memory_order_relaxed);
                    return true;
                }
            }
        }
        return ctrl->stop.load(std::memory_order_relaxed);
    }

    // Forcing threat quiescence search with TT caching
    int qsearch(int alpha, int beta, int ply, int qply) {
        local_nodes++;
        local_qnodes++;
        if (check_time()) return 0;
        if (pos.ply >= CELLS) return 0;

        const u128 me = pos.bb[pos.to_move];
        const u128 opp = pos.bb[pos.to_move ^ 1];
        const u128 occ = me | opp;
        const u128 empty = BOARD_MASK ^ occ;
        const u128 playable = (occ + BOTTOM_MASK) & empty;
        const u128 my_threats = compute_threats(me, empty);

        // Immediate win-in-1
        if (my_threats & playable) {
            return MATE - ply;
        }

        const u128 opp_threats = compute_threats(opp, empty);
        const u128 opp_winning = opp_threats & playable;
        const int opp_win_cnt = popcount128(opp_winning);

        if (opp_win_cnt >= 2) {
            return -(MATE - (ply + 1));
        }

        // Single forced block must be explored regardless of stand-pat!
        if (opp_win_cnt == 1) {
            if (opp_winning & (opp_threats >> 1)) {
                return -(MATE - (ply + 1));
            }
            if (qply >= 16 || ply >= MAX_PLY - 1) {
                return evaluate(pos, my_threats, opp_threats) - 180;
            }
            int sq = ctz128(opp_winning);
            int c = sq >> 3;
            int prev_last = pos.last_move;
            pos.make_move(c);
            int score = -qsearch(-beta, -alpha, ply + 1, qply + 1);
            pos.unmake_move(c, prev_last);
            return score;
        }

        // TT probe at depth 0 for quiet/forcing nodes
        bool is_mirrored = false;
        const uint64_t key = pos.canonical_key(is_mirrored);
        int32_t tt_score = 0;
        int8_t tt_depth = -1;
        uint8_t tt_bound = TT_NONE;
        uint8_t tt_raw_move = 255;
        if (tt->probe(key, ply, tt_depth, tt_score, tt_bound, tt_raw_move)) {
            if (tt_depth >= 0) {
                if (tt_bound == TT_EXACT) return tt_score;
                if (tt_bound == TT_LOWER && tt_score >= beta) return tt_score;
                if (tt_bound == TT_UPPER && tt_score <= alpha) return tt_score;
            }
        }

        const int orig_alpha = alpha;

        // Stand-pat when not under immediate check
        int stand_pat = evaluate(pos, my_threats, opp_threats);
        if (stand_pat >= beta) {
            tt->store(key, ply, beta, 0, TT_LOWER, 255);
            return beta;
        }
        if (stand_pat > alpha) alpha = stand_pat;

        if (qply >= 7 || ply >= MAX_PLY - 2) {
            return alpha;
        }

        const u128 safe = playable & ~(opp_threats >> 1);
        if (safe == 0) {
            return -(MATE - (ply + 1));
        }

        // Generate forcing threat moves (create a playable winning square or unblockable double threat)
        int forcing_cols[W];
        int forcing_scores[W];
        int nf = 0;

        for (int i = 0; i < W; ++i) {
            int c = COL_ORDER[i];
            if (!pos.can_play(c)) continue;
            int r = pos.heights[c];
            u128 m = bit_at(c, r);
            if ((safe & m) == 0) continue;

            u128 new_me = me | m;
            u128 new_occ = occ | m;
            u128 new_empty = empty ^ m;
            u128 new_playable = (new_occ + BOTTOM_MASK) & new_empty;
            u128 new_my_t = compute_threats(new_me, new_empty);
            u128 new_my_play_t = new_my_t & new_playable;
            int play_cnt = popcount128(new_my_play_t);

            if (play_cnt >= 2) {
                int win_sc = MATE - (ply + 2);
                uint8_t sm = static_cast<uint8_t>(is_mirrored ? (W - 1 - c) : c);
                tt->store(key, ply, win_sc, 0, TT_EXACT, sm);
                return win_sc;
            }
            if (play_cnt == 1) {
                forcing_cols[nf] = c;
                forcing_scores[nf] = 10000 + (4 - std::abs(c - 4)) * 10;
                nf++;
            } else if (qply == 0) {
                u128 new_stack = new_my_t & (new_my_t >> 1);
                if (new_stack & ~my_threats) {
                    forcing_cols[nf] = c;
                    forcing_scores[nf] = 2000 + (4 - std::abs(c - 4)) * 10;
                    nf++;
                }
            }
        }

        for (int i = 1; i < nf; ++i) {
            int kc = forcing_cols[i];
            int ks = forcing_scores[i];
            int j = i - 1;
            while (j >= 0 && forcing_scores[j] < ks) {
                forcing_cols[j + 1] = forcing_cols[j];
                forcing_scores[j + 1] = forcing_scores[j];
                j--;
            }
            forcing_cols[j + 1] = kc;
            forcing_scores[j + 1] = ks;
        }

        int best_score = stand_pat;
        int best_move = 255;

        for (int i = 0; i < nf; ++i) {
            int c = forcing_cols[i];
            int prev_last = pos.last_move;
            pos.make_move(c);
            int score = -qsearch(-beta, -alpha, ply + 1, qply + 1);
            pos.unmake_move(c, prev_last);
            if (ctrl->stop.load(std::memory_order_relaxed)) return 0;
            if (score > best_score) {
                best_score = score;
                best_move = c;
                if (score >= beta) {
                    uint8_t sm = static_cast<uint8_t>(is_mirrored ? (W - 1 - c) : c);
                    tt->store(key, ply, beta, 0, TT_LOWER, sm);
                    return beta;
                }
                if (score > alpha) alpha = score;
            }
        }

        uint8_t bound = (best_score <= orig_alpha) ? TT_UPPER : TT_EXACT;
        uint8_t sm = (best_move < W) ? static_cast<uint8_t>(is_mirrored ? (W - 1 - best_move) : best_move) : 255;
        tt->store(key, ply, alpha, 0, bound, sm);
        return alpha;
    }

    int negamax(int depth, int alpha, int beta, int ply, int ext_used, bool is_pv) {
        if (check_time()) return 0;
        if (pos.ply >= CELLS) return 0;

        // Mate distance pruning
        alpha = std::max(alpha, -MATE + ply);
        beta = std::min(beta, MATE - ply - 1);
        if (alpha >= beta) return alpha;

        if (depth <= 0 || ply >= MAX_PLY - 1) {
            return qsearch(alpha, beta, ply, 0);
        }

        local_nodes++;

        const u128 me = pos.bb[pos.to_move];
        const u128 opp = pos.bb[pos.to_move ^ 1];
        const u128 occ = me | opp;
        const u128 empty = BOARD_MASK ^ occ;
        const u128 playable = (occ + BOTTOM_MASK) & empty;
        const u128 my_threats = compute_threats(me, empty);

        // Immediate win-in-1
        if (my_threats & playable) {
            return MATE - ply;
        }

        const u128 opp_threats = compute_threats(opp, empty);
        const u128 opp_winning = opp_threats & playable;
        const int opp_win_cnt = popcount128(opp_winning);

        if (opp_win_cnt >= 2) {
            return -(MATE - (ply + 1));
        }

        // Canonical TT probe (with horizontal mirror symmetry)
        bool is_mirrored = false;
        const uint64_t key = pos.canonical_key(is_mirrored);
        int32_t tt_score = 0;
        int8_t tt_depth = -1;
        uint8_t tt_bound = TT_NONE;
        uint8_t tt_raw_move = 255;
        int tt_move = -1;

        if (tt->probe(key, ply, tt_depth, tt_score, tt_bound, tt_raw_move)) {
            if (tt_raw_move < W) {
                tt_move = is_mirrored ? (W - 1 - tt_raw_move) : tt_raw_move;
            }
            if (!is_pv && tt_depth >= depth) {
                if (tt_bound == TT_EXACT) return tt_score;
                if (tt_bound == TT_LOWER && tt_score >= beta) return tt_score;
                if (tt_bound == TT_UPPER && tt_score <= alpha) return tt_score;
            }
        }

        // Forced single block
        if (opp_win_cnt == 1) {
            if (opp_winning & (opp_threats >> 1)) {
                return -(MATE - (ply + 1));
            }
            int sq = ctz128(opp_winning);
            int forced_c = sq >> 3;
            int next_depth = (ext_used < 12) ? depth : (depth - 1);
            int next_ext = ext_used + (next_depth == depth ? 1 : 0);
            int prev_last = pos.last_move;
            pos.make_move(forced_c);
            int score = -negamax(next_depth, -beta, -alpha, ply + 1, next_ext, is_pv);
            pos.unmake_move(forced_c, prev_last);
            if (ctrl->stop.load(std::memory_order_relaxed)) return 0;

            uint8_t store_move = static_cast<uint8_t>(is_mirrored ? (W - 1 - forced_c) : forced_c);
            uint8_t bound = (score <= alpha) ? TT_UPPER : (score >= beta ? TT_LOWER : TT_EXACT);
            tt->store(key, ply, score, static_cast<int8_t>(depth), bound, store_move);
            return score;
        }

        const u128 safe = playable & ~(opp_threats >> 1);
        if (safe == 0) {
            return -(MATE - (ply + 1));
        }

        // Generate safe legal moves, detect immediate double-threat forks & order moves
        int moves[W];
        int move_scores[W];
        bool is_forcing[W];
        int nm = 0;

        int cm = -1;
        if (pos.last_move >= 0 && pos.heights[pos.last_move] > 0) {
            cm = countermove[pos.last_move][pos.heights[pos.last_move] - 1];
        }

        const int orig_alpha = alpha;

        for (int i = 0; i < W; ++i) {
            int c = COL_ORDER[i];
            if (!pos.can_play(c)) continue;
            int r = pos.heights[c];
            u128 m = bit_at(c, r);
            if ((safe & m) == 0) continue;

            // Check if this move creates a winning double-threat fork (win at ply+2)
            u128 new_me = me | m;
            u128 new_occ = occ | m;
            u128 new_empty = empty ^ m;
            u128 new_playable = (new_occ + BOTTOM_MASK) & new_empty;
            u128 new_my_t = compute_threats(new_me, new_empty);
            u128 new_play_t = new_my_t & new_playable;
            int play_t_cnt = popcount128(new_play_t);

            if (play_t_cnt >= 2) {
                int win_score = MATE - (ply + 2);
                uint8_t store_move = static_cast<uint8_t>(is_mirrored ? (W - 1 - c) : c);
                tt->store(key, ply, win_score, static_cast<int8_t>(depth), TT_EXACT, store_move);
                return win_score;
            }

            int sc = 0;
            if (c == tt_move) sc += 10000000;
            else if (c == killers[ply][0]) sc += 600000;
            else if (c == killers[ply][1]) sc += 450000;
            else if (c == cm) sc += 300000;

            bool forcing = (play_t_cnt == 1);
            if (forcing) sc += 220000;

            // Threat directly above playable (blocking enemy indirect setup or preparing stacked threat)
            if ((m << 1) & opp_threats) sc += 60000;
            if ((m << 1) & my_threats) sc += 50000;

            sc += history[pos.to_move][c][r];
            sc += (4 - std::abs(c - 4)) * 120 + TABLES.cell_pst[c][r] * 4;

            // Slight thread diversity on helper threads to decorrelate Lazy SMP trees
            if (tid > 0 && c != tt_move) {
                sc += ((tid * 131 + c * 37 + ply * 17) & 31);
            }

            moves[nm] = c;
            move_scores[nm] = sc;
            is_forcing[nm] = forcing;
            nm++;
        }

        // Insertion sort moves descending
        for (int i = 1; i < nm; ++i) {
            int mc = moves[i], ms = move_scores[i];
            bool mf = is_forcing[i];
            int j = i - 1;
            while (j >= 0 && move_scores[j] < ms) {
                moves[j + 1] = moves[j];
                move_scores[j + 1] = move_scores[j];
                is_forcing[j + 1] = is_forcing[j];
                j--;
            }
            moves[j + 1] = mc;
            move_scores[j + 1] = ms;
            is_forcing[j + 1] = mf;
        }

        int best_score = -MATE - 100;
        int best_move = moves[0];

        for (int i = 0; i < nm; ++i) {
            int c = moves[i];
            int r = pos.heights[c];
            int prev_last = pos.last_move;
            pos.make_move(c);

            int score = 0;
            if (i == 0) {
                score = -negamax(depth - 1, -beta, -alpha, ply + 1, ext_used, is_pv);
            } else {
                // Late Move Reduction (never reduce forcing threats or threat-adjacent moves by 2)
                int reduction = 0;
                bool near_threat = ((bit_at(c, r) << 1) & (opp_threats | my_threats)) != 0;
                if (depth >= 3 && i >= 2 && !is_forcing[i] && c != killers[ply][0] && c != killers[ply][1]) {
                    reduction = 1;
                    if (depth >= 7 && i >= 5 && !is_pv && !near_threat) reduction = 2;
                }
                int reduced_depth = std::max(0, depth - 1 - reduction);
                score = -negamax(reduced_depth, -alpha - 1, -alpha, ply + 1, ext_used, false);
                if (reduction > 0 && score > alpha) {
                    score = -negamax(depth - 1, -alpha - 1, -alpha, ply + 1, ext_used, false);
                }
                if (is_pv && score > alpha && score < beta) {
                    score = -negamax(depth - 1, -beta, -alpha, ply + 1, ext_used, true);
                }
            }

            pos.unmake_move(c, prev_last);
            if (ctrl->stop.load(std::memory_order_relaxed)) return 0;

            if (score > best_score) {
                best_score = score;
                best_move = c;
                if (score > alpha) {
                    alpha = score;
                    if (alpha >= beta) {
                        if (killers[ply][0] != c) {
                            killers[ply][1] = killers[ply][0];
                            killers[ply][0] = c;
                        }
                        history[pos.to_move][c][r] += depth * depth * 4;
                        if (prev_last >= 0 && pos.heights[prev_last] > 0) {
                            countermove[prev_last][pos.heights[prev_last] - 1] = c;
                        }
                        break;
                    }
                }
            }
        }

        uint8_t bound = (best_score <= orig_alpha) ? TT_UPPER : (best_score >= beta ? TT_LOWER : TT_EXACT);
        uint8_t store_move = static_cast<uint8_t>(is_mirrored ? (W - 1 - best_move) : best_move);
        tt->store(key, ply, best_score, static_cast<int8_t>(depth), bound, store_move);
        return best_score;
    }
};

struct SearchResult {
    int best_move = 4;
    int score = 0;
    int depth = 0;
    uint64_t nodes = 0;
    uint64_t qnodes = 0;
    int64_t elapsed_ms = 0;
    uint64_t nps = 0;
    std::string source = "search";
};

class Engine {
public:
    Engine(size_t tt_mb = 128, int threads = 0)
        : tt_(tt_mb) {
        if (threads <= 0) {
            int hw = static_cast<int>(std::thread::hardware_concurrency());
            num_threads_ = std::max(1, std::min(8, hw > 0 ? hw : 4));
        } else {
            num_threads_ = std::max(1, std::min(16, threads));
        }
    }

    void clear_tt() {
        tt_.clear();
    }

    bool load_book(const std::string& path) {
        std::ifstream in(path);
        if (!in.is_open()) return false;
        book_.clear();
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string seq;
            int mv = -1;
            int sc = 0;
            int dp = 0;
            if (iss >> seq >> mv) {
                if (!(iss >> sc)) sc = 0;
                if (!(iss >> dp)) dp = 0;
                if (mv >= 0 && mv < W) {
                    book_[seq] = {mv, sc, dp};
                }
            }
        }
        return true;
    }

    void set_threads(int t) {
        num_threads_ = std::max(1, std::min(16, t));
    }

    int num_threads() const { return num_threads_; }

    static std::string canonical_moves_key(const std::vector<int>& moves, bool& mirrored) {
        if (moves.empty()) {
            mirrored = false;
            return "-";
        }
        // Canonicalize sequence lexicographically under horizontal reflection (c <-> 8-c)
        std::string a, b;
        a.reserve(moves.size());
        b.reserve(moves.size());
        for (int c : moves) {
            a.push_back(static_cast<char>('0' + c));
            b.push_back(static_cast<char>('0' + (W - 1 - c)));
        }
        if (b < a) {
            mirrored = true;
            return b;
        }
        mirrored = false;
        return a;
    }

    SearchResult search(const Position& root_pos, const std::vector<int>& moves, int budget_ms, int max_depth = 64, bool use_book = true) {
        SearchResult res;
        auto start_time = Clock::now();

        // Legal moves check
        std::vector<int> legal;
        for (int i = 0; i < W; ++i) {
            int c = COL_ORDER[i];
            if (root_pos.can_play(c)) legal.push_back(c);
        }
        if (legal.empty()) {
            res.best_move = -1;
            return res;
        }
        res.best_move = legal[0];
        if (legal.size() == 1) {
            res.source = "forced_single_legal";
            return res;
        }

        const u128 me = root_pos.bb[root_pos.to_move];
        const u128 opp = root_pos.bb[root_pos.to_move ^ 1];
        const u128 occ = me | opp;
        const u128 empty = BOARD_MASK ^ occ;
        const u128 playable = (occ + BOTTOM_MASK) & empty;
        const u128 my_threats = compute_threats(me, empty);

        // Instant win-in-1
        u128 my_win = my_threats & playable;
        if (my_win) {
            int sq = ctz128(my_win);
            res.best_move = sq >> 3;
            res.score = MATE;
            res.depth = 1;
            res.nodes = 1;
            res.source = "win_in_1";
            return res;
        }

        const u128 opp_threats = compute_threats(opp, empty);
        const u128 opp_win = opp_threats & playable;
        int opp_win_cnt = popcount128(opp_win);

        // Instant forced block (check book? No, forced block is mandatory!)
        if (opp_win_cnt == 1) {
            int sq = ctz128(opp_win);
            int forced_c = sq >> 3;
            res.best_move = forced_c;
            res.score = (opp_win & (opp_threats >> 1)) ? -(MATE - 1) : 0;
            res.depth = 1;
            res.nodes = 1;
            res.source = "forced_block";
            return res;
        }

        // Opening book lookup (only if neither immediate win nor forced single block)
        if (use_book && !book_.empty()) {
            bool mirrored = false;
            std::string bkey = canonical_moves_key(moves, mirrored);
            auto it = book_.find(bkey);
            if (it != book_.end()) {
                int mv = mirrored ? (W - 1 - it->second.move) : it->second.move;
                if (root_pos.can_play(mv)) {
                    res.best_move = mv;
                    res.score = it->second.score;
                    res.depth = it->second.depth;
                    res.nodes = 1;
                    res.source = "opening_book";
                    return res;
                }
            }
        }

        // Filter non-losing moves at root (unless all lose)
        const u128 safe = playable & ~(opp_threats >> 1);
        std::vector<int> root_moves;
        for (int c : legal) {
            if (safe & bit_at(c, root_pos.heights[c])) {
                root_moves.push_back(c);
            }
        }
        if (root_moves.empty()) {
            root_moves = legal; // All moves lose, pick best delaying move
        } else {
            // Check root double-threat fork (instant win-in-3)
            for (int c : root_moves) {
                u128 m = bit_at(c, root_pos.heights[c]);
                u128 new_me = me | m;
                u128 new_occ = occ | m;
                u128 new_empty = empty ^ m;
                u128 new_playable = (new_occ + BOTTOM_MASK) & new_empty;
                u128 new_my_t = compute_threats(new_me, new_empty);
                if (popcount128(new_my_t & new_playable) >= 2) {
                    res.best_move = c;
                    res.score = MATE - 2;
                    res.depth = 3;
                    res.nodes = 1;
                    res.source = "double_threat_fork";
                    return res;
                }
            }
        }

        if (root_moves.size() == 1 && opp_win_cnt == 0) {
            // Only 1 safe move exists! Return fast after quick depth check? Still search briefly or return directly
            res.best_move = root_moves[0];
            res.source = "only_safe_move";
            return res;
        }

        tt_.next_generation();

        SharedControl ctrl;
        ctrl.limits.start_time = start_time;
        ctrl.limits.hard_limit_ms = std::max(10, budget_ms);
        ctrl.limits.max_depth = max_depth;

        std::vector<SearchWorker> workers(num_threads_);
        for (int t = 0; t < num_threads_; ++t) {
            workers[t].tid = t;
            workers[t].pos = root_pos;
            workers[t].tt = &tt_;
            workers[t].ctrl = &ctrl;
        }

        // Spawn helper Lazy SMP threads (1..N-1)
        std::vector<std::thread> threads;
        for (int t = 1; t < num_threads_; ++t) {
            threads.emplace_back([&, t]() {
                SearchWorker& w = workers[t];
                int start_d = 1 + (t & 1);
                for (int d = start_d; d <= max_depth; d += 1) {
                    if (ctrl.stop.load(std::memory_order_relaxed)) break;
                    w.negamax(d, -MATE - 50, MATE + 50, 0, 0, true);
                    if (ctrl.stop.load(std::memory_order_relaxed)) break;
                }
            });
        }

        // Thread 0: Master Iterative Deepening + Aspiration Windows + Root PV Move Ordering
        SearchWorker& master = workers[0];
        int completed_depth = 0;
        int best_move = root_moves[0];
        int best_score = 0;

        // Track scores for root moves to maintain PV ordering across iterations
        std::vector<int> ordered_root = root_moves;

        for (int d = 1; d <= max_depth; ++d) {
            if (ctrl.stop.load(std::memory_order_relaxed)) break;

            int delta = (d >= 5) ? 65 : (MATE * 2);
            int alpha = (d >= 5) ? std::max(-MATE - 50, best_score - delta) : (-MATE - 50);
            int beta  = (d >= 5) ? std::min(MATE + 50, best_score + delta) : (MATE + 50);

            int iter_best_move = ordered_root[0];
            int iter_best_score = -MATE - 100;

            while (true) {
                int a = alpha;
                int b = beta;
                iter_best_score = -MATE - 100;
                iter_best_move = ordered_root[0];

                for (size_t i = 0; i < ordered_root.size(); ++i) {
                    int c = ordered_root[i];
                    int prev_last = master.pos.last_move;
                    master.pos.make_move(c);

                    int sc = 0;
                    if (i == 0) {
                        sc = -master.negamax(d - 1, -b, -a, 1, 0, true);
                    } else {
                        sc = -master.negamax(d - 1, -a - 1, -a, 1, 0, false);
                        if (!ctrl.stop.load(std::memory_order_relaxed) && sc > a && sc < b) {
                            sc = -master.negamax(d - 1, -b, -a, 1, 0, true);
                        }
                    }

                    master.pos.unmake_move(c, prev_last);

                    if (ctrl.stop.load(std::memory_order_relaxed)) break;

                    if (sc > iter_best_score) {
                        iter_best_score = sc;
                        iter_best_move = c;
                        if (sc > a) {
                            a = sc;
                            if (a >= b) break;
                        }
                    }
                }

                if (ctrl.stop.load(std::memory_order_relaxed)) break;

                if (iter_best_score <= alpha && alpha > -MATE - 50) {
                    delta *= 3;
                    alpha = std::max(-MATE - 50, iter_best_score - delta);
                    beta = std::min(MATE + 50, alpha + delta * 2);
                } else if (iter_best_score >= beta && beta < MATE + 50) {
                    delta *= 3;
                    beta = std::min(MATE + 50, iter_best_score + delta);
                } else {
                    break;
                }
            }

            if (ctrl.stop.load(std::memory_order_relaxed)) break;

            completed_depth = d;
            best_move = iter_best_move;
            best_score = iter_best_score;

            // Move best_move to front of ordered_root
            auto it = std::find(ordered_root.begin(), ordered_root.end(), best_move);
            if (it != ordered_root.end() && it != ordered_root.begin()) {
                std::rotate(ordered_root.begin(), it, it + 1);
            }

            // Store root in TT
            bool is_mir = false;
            uint64_t rkey = master.pos.canonical_key(is_mir);
            uint8_t sm = static_cast<uint8_t>(is_mir ? (W - 1 - best_move) : best_move);
            tt_.store(rkey, 0, best_score, static_cast<int8_t>(d), TT_EXACT, sm);

            // Stop early if forced mate is proven
            if (best_score >= MATE_BOUND || best_score <= -MATE_BOUND) {
                break;
            }
            // Allow full time when score is sharp/negative, stop early at 78% otherwise
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                Clock::now() - start_time).count();
            int pct = (best_score < -80) ? 88 : 78;
            if (elapsed * 100 >= budget_ms * pct && d >= 6) {
                break;
            }
            if (d + root_pos.ply >= CELLS) {
                break;
            }
        }

        ctrl.stop.store(true, std::memory_order_relaxed);
        for (auto& th : threads) th.join();

        uint64_t nodes = 0;
        uint64_t qnodes = 0;
        for (const auto& w : workers) {
            nodes += w.local_nodes;
            qnodes += w.local_qnodes;
        }
        auto elapsed_ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
            Clock::now() - start_time).count());

        res.best_move = best_move;
        res.score = best_score;
        res.depth = completed_depth;
        res.nodes = nodes;
        res.qnodes = qnodes;
        res.elapsed_ms = elapsed_ms;
        res.nps = (nodes * 1000ULL) / static_cast<uint64_t>(elapsed_ms);
        res.source = "search";
        return res;
    }

private:
    struct BookEntry {
        int move = 4;
        int score = 0;
        int depth = 0;
    };
    TranspositionTable tt_;
    int num_threads_ = 4;
    std::unordered_map<std::string, BookEntry> book_;
};

// Brute-force reference rule checks for differential testing
bool ref_has_won(const int board[CELLS], int player_val) {
    for (int i = 0; i < NUM_WINDOWS; ++i) {
        bool all = true;
        for (int k = 0; k < CONNECT; ++k) {
            if (board[TABLES.win_cells[i][k]] != player_val) {
                all = false;
                break;
            }
        }
        if (all) return true;
    }
    return false;
}

u128 ref_compute_threats(const int board[CELLS], int player_val) {
    u128 threats = 0;
    for (int i = 0; i < NUM_WINDOWS; ++i) {
        int pcnt = 0;
        int empty_sq = -1;
        for (int k = 0; k < CONNECT; ++k) {
            int sq = TABLES.win_cells[i][k];
            if (board[sq] == player_val) pcnt++;
            else if (board[sq] == 0) empty_sq = sq;
        }
        if (pcnt == 4 && empty_sq >= 0) {
            int c = empty_sq / H;
            int r = empty_sq % H;
            threats |= bit_at(c, r);
        }
    }
    return threats;
}

int run_selftest() {
    uint64_t rng = 0x123456789ABCDEF0ULL;
    auto rnd = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 0x2545F4914F6CDD1DULL;
    };

    // 1. Differential bitboard vs 92-window reference across 20,000 random valid positions
    for (int iter = 0; iter < 20000; ++iter) {
        Position pos;
        int board[CELLS]{};
        int steps = static_cast<int>(rnd() % 56);
        for (int s = 0; s < steps; ++s) {
            std::vector<int> leg;
            for (int c = 0; c < W; ++c) if (pos.can_play(c)) leg.push_back(c);
            if (leg.empty()) break;
            int c = leg[rnd() % leg.size()];
            int r = pos.heights[c];
            int pval = pos.to_move + 1;
            board[c * H + r] = pval;
            pos.make_move(c);

            u128 empty = BOARD_MASK ^ (pos.bb[0] | pos.bb[1]);
            u128 playable = ((pos.bb[0] | pos.bb[1]) + BOTTOM_MASK) & empty;

            // Check playable mask
            u128 ref_play = 0;
            for (int cc = 0; cc < W; ++cc) {
                if (pos.heights[cc] < H) ref_play |= bit_at(cc, pos.heights[cc]);
            }
            if (playable != ref_play) {
                std::cerr << "FAIL playable mismatch at iter " << iter << "\n";
                return 1;
            }

            if (has_won(pos.bb[0]) != ref_has_won(board, 1) ||
                has_won(pos.bb[1]) != ref_has_won(board, 2)) {
                std::cerr << "FAIL has_won mismatch at iter " << iter << "\n";
                return 1;
            }

            if (compute_threats(pos.bb[0], empty) != ref_compute_threats(board, 1) ||
                compute_threats(pos.bb[1], empty) != ref_compute_threats(board, 2)) {
                std::cerr << "FAIL compute_threats mismatch at iter " << iter << "\n";
                return 1;
            }

            if (has_won(pos.bb[0]) || has_won(pos.bb[1])) break;
        }
    }

    // 2. Tactical Puzzle Suite
    Engine eng(32, 4);
    auto play_seq = [](const std::vector<int>& mv) {
        Position p;
        for (int c : mv) p.make_move(c);
        return p;
    };

    // Puzzle A: Immediate horizontal win-in-1 (X has 1,2,3,4 on row 0; plays 5)
    {
        std::vector<int> mv = {1, 1, 2, 2, 3, 3, 4, 8};
        Position p = play_seq(mv);
        auto r = eng.search(p, mv, 500, 12, false);
        if (r.best_move != 5 && r.best_move != 0) {
            std::cerr << "FAIL Puzzle A: expected 0 or 5, got " << r.best_move << "\n";
            return 1;
        }
    }

    // Puzzle B: Forced block against O's 4-in-a-row threat on col 6
    {
        std::vector<int> mv = {0, 2, 0, 3, 0, 4, 1, 5, 1};
        Position p = play_seq(mv);
        auto r = eng.search(p, mv, 500, 12, false);
        if (r.best_move != 6) {
            std::cerr << "FAIL Puzzle B (forced block): expected 6, got " << r.best_move << "\n";
            return 1;
        }
    }

    // Puzzle C: Vertical 4-stack block
    {
        std::vector<int> mv = {4, 3, 4, 3, 4, 3, 4, 2};
        // X has 4 in col 4! O's move (Wait: last move 2 was O, so X is to move and wins in col 4!)
        Position p = play_seq(mv);
        auto r = eng.search(p, mv, 500, 12, false);
        if (r.best_move != 4) {
            std::cerr << "FAIL Puzzle C (vertical win): expected 4, got " << r.best_move << "\n";
            return 1;
        }
    }

    // Puzzle D: Double-threat fork setup (X has 2,3,4 on row 0, O played randomly far; X plays 5 or 1 to create open 4)
    {
        std::vector<int> mv = {2, 8, 3, 8, 4, 8};
        Position p = play_seq(mv);
        auto r = eng.search(p, mv, 500, 12, false);
        if (r.best_move != 1 && r.best_move != 5) {
            std::cerr << "FAIL Puzzle D (open-4 fork): expected 1 or 5, got " << r.best_move << "\n";
            return 1;
        }
    }

    // Puzzle E: Exact Mirror symmetry check (eval, canonical key, and full-width search)
    {
        Engine sym_eng(16, 1);
        std::vector<int> mv1 = {4, 3, 4, 2, 5};
        std::vector<int> mv2 = {4, 5, 4, 6, 3};
        Position p1 = play_seq(mv1);
        Position p2 = play_seq(mv2);
        bool m1 = false, m2 = false;
        if (p1.canonical_key(m1) != p2.canonical_key(m2) || m1 == m2) {
            std::cerr << "FAIL Puzzle E (canonical key mismatch)\n";
            return 1;
        }
        u128 e1 = BOARD_MASK ^ (p1.bb[0] | p1.bb[1]);
        u128 e2 = BOARD_MASK ^ (p2.bb[0] | p2.bb[1]);
        int ev1 = evaluate(p1, compute_threats(p1.bb[p1.to_move], e1), compute_threats(p1.bb[p1.to_move ^ 1], e1));
        int ev2 = evaluate(p2, compute_threats(p2.bb[p2.to_move], e2), compute_threats(p2.bb[p2.to_move ^ 1], e2));
        if (ev1 != ev2) {
            std::cerr << "FAIL Puzzle E (eval symmetry): " << ev1 << " vs " << ev2 << "\n";
            return 1;
        }
        auto r1 = sym_eng.search(p1, mv1, 5000, 2, false);
        sym_eng.clear_tt();
        auto r2 = sym_eng.search(p2, mv2, 5000, 2, false);
        if (r1.score != r2.score || r1.best_move != 8 - r2.best_move) {
            std::cerr << "FAIL Puzzle E (depth-2 symmetry): " << r1.best_move << "(" << r1.score
                      << ") vs " << r2.best_move << "(" << r2.score << ")\n";
            return 1;
        }
    }

    std::cout << "SELFTEST_OK 20000_positions=PASS puzzles=5/5\n";
    return 0;
}

std::vector<int> parse_moves_csv(const std::string& s) {
    std::vector<int> out;
    if (s == "-" || s == "empty" || s.empty()) return out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        out.push_back(std::stoi(item));
    }
    return out;
}

} // namespace c5

int main(int argc, char** argv) {
    using namespace c5;
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    size_t tt_mb = 128;
    if (const char* env_tt = std::getenv("C5_TT_MB")) {
        int val = std::atoi(env_tt);
        if (val >= 4 && val <= 1024) tt_mb = static_cast<size_t>(val);
    }

    int threads = 0;
    if (const char* env_th = std::getenv("C5_THREADS")) {
        int val = std::atoi(env_th);
        if (val >= 1 && val <= 16) threads = val;
    }

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--selftest") {
            return run_selftest();
        }
        if (arg == "--bench") {
            Engine eng(tt_mb, threads);
            Position p;
            std::vector<int> mv = {4, 4, 3, 5, 4, 3, 2, 5};
            for (int c : mv) p.make_move(c);
            auto r = eng.search(p, mv, 2000, 64, false);
            std::cout << "BENCH move=" << r.best_move << " score=" << r.score
                      << " depth=" << r.depth << " nodes=" << r.nodes
                      << " qnodes=" << r.qnodes << " nps=" << r.nps
                      << " ms=" << r.elapsed_ms << " threads=" << eng.num_threads() << "\n";
            return 0;
        }
        if (arg == "--genbook" && i + 2 < argc) {
            std::string out_path = argv[i + 1];
            int ms_per_pos = std::atoi(argv[i + 2]);
            Engine eng(tt_mb, threads);
            std::ofstream out(out_path);
            auto eval_seq = [&](const std::vector<int>& mv) {
                Position p;
                for (int c : mv) p.make_move(c);
                auto r = eng.search(p, mv, ms_per_pos, 64, false);
                bool mir = false;
                std::string k = Engine::canonical_moves_key(mv, mir);
                int bm = mir ? (W - 1 - r.best_move) : r.best_move;
                out << k << " " << bm << " " << r.score << " " << r.depth << "\n";
                out.flush();
                std::cout << "BOOK key=" << (k.empty() ? "-" : k) << " move=" << bm
                          << " score=" << r.score << " depth=" << r.depth
                          << " nps=" << r.nps << "\n";
            };
            // Empty board
            {
                Position p;
                auto r = eng.search(p, {}, ms_per_pos, 64, false);
                out << "- " << r.best_move << " " << r.score << " " << r.depth << "\n";
                out.flush();
                std::cout << "BOOK key=- move=" << r.best_move << " score=" << r.score
                          << " depth=" << r.depth << " nps=" << r.nps << "\n";
            }
            // Canonical ply-1 responses (cols 0..4 cover all 0..8 via mirror symmetry)
            for (int c1 = 0; c1 <= 4; ++c1) {
                eval_seq({c1});
            }
            // Canonical ply-2 responses for core openings (X=4, 3, 2; covers 5, 6 via mirror)
            for (int c2 = 0; c2 < W; ++c2) {
                eval_seq({4, c2});
            }
            for (int c2 = 0; c2 < W; ++c2) {
                eval_seq({3, c2});
            }
            for (int c2 = 0; c2 < W; ++c2) {
                eval_seq({2, c2});
            }
            // Ply-3 sharp mainlines after E1-E2 and E1-D1
            for (int c3 = 0; c3 < W; ++c3) {
                eval_seq({4, 4, c3});
            }
            for (int c3 = 0; c3 < W; ++c3) {
                eval_seq({4, 3, c3});
            }
            return 0;
        }
    }

    Engine engine(tt_mb, threads);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "PING" || cmd == "READY") {
            std::cout << "OK READY threads=" << engine.num_threads() << "\n" << std::flush;
        } else if (cmd == "CLEAR") {
            engine.clear_tt();
            std::cout << "OK CLEARED\n" << std::flush;
        } else if (cmd == "BOOKLOAD") {
            std::string path;
            iss >> path;
            bool ok = engine.load_book(path);
            std::cout << (ok ? "OK BOOKLOADED\n" : "ERR BOOK_NOT_FOUND\n") << std::flush;
        } else if (cmd == "SETOPTION") {
            std::string key;
            int val = 0;
            iss >> key >> val;
            if (key == "threads") engine.set_threads(val);
            std::cout << "OK\n" << std::flush;
        } else if (cmd == "GO") {
            std::string moves_csv;
            int budget_ms = 5200;
            int max_depth = 64;
            iss >> moves_csv;
            if (!(iss >> budget_ms)) budget_ms = 5200;
            if (!(iss >> max_depth)) max_depth = 64;

            std::vector<int> moves;
            bool valid = true;
            Position pos;
            try {
                moves = parse_moves_csv(moves_csv);
                for (int c : moves) {
                    if (!pos.can_play(c) || has_won(pos.bb[0]) || has_won(pos.bb[1])) {
                        valid = false;
                        break;
                    }
                    pos.make_move(c);
                }
            } catch (...) {
                valid = false;
            }
            if (!valid || has_won(pos.bb[0]) || has_won(pos.bb[1]) || pos.ply >= CELLS) {
                std::cout << "ERR INVALID_OR_TERMINAL\n" << std::flush;
                continue;
            }
            auto r = engine.search(pos, moves, budget_ms, max_depth, true);
            std::cout << "BESTMOVE " << r.best_move
                      << " score=" << r.score
                      << " depth=" << r.depth
                      << " nodes=" << r.nodes
                      << " qnodes=" << r.qnodes
                      << " nps=" << r.nps
                      << " ms=" << r.elapsed_ms
                      << " src=" << r.source << "\n" << std::flush;
        } else if (cmd == "QUIT") {
            break;
        } else {
            std::cout << "ERR UNKNOWN_CMD\n" << std::flush;
        }
    }
    return 0;
}
