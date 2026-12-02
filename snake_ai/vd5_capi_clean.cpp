#include <new>
#include <limits>
#include <cstdint>
#include <cstdlib>
#include <cmath>

#ifndef VD5_MAX_HIDDEN
#define VD5_MAX_HIDDEN 512
#endif

// ── QNetwork::forward_inference: zero-alloc forward pass, dùng stack buffers ──
int QNetwork::forward_inference(const float* s, float* out_q) const {
    if (s == nullptr) return -3;
    if (l1.out_dim <= 0 || l2.out_dim <= 0 || l3.out_dim <= 0) return -2;
    if (l1.out_dim > VD5_MAX_HIDDEN || l2.out_dim > VD5_MAX_HIDDEN) return -2;
    if (l3.out_dim > 4) return -2;

    float h1[VD5_MAX_HIDDEN];
    float h2[VD5_MAX_HIDDEN];

    for (int o = 0; o < l1.out_dim; ++o) {
        float acc = l1.b[o];
        const float* w = &l1.W[static_cast<size_t>(o) * l1.in_dim];
        for (int i = 0; i < l1.in_dim; ++i) acc += w[i] * s[i];
        h1[o] = acc > 0.0f ? acc : 0.0f;
    }

    for (int o = 0; o < l2.out_dim; ++o) {
        float acc = l2.b[o];
        const float* w = &l2.W[static_cast<size_t>(o) * l2.in_dim];
        for (int i = 0; i < l2.in_dim; ++i) acc += w[i] * h1[i];
        h2[o] = acc > 0.0f ? acc : 0.0f;
    }

    int best_a = 0;
    float best_q = std::numeric_limits<float>::lowest();

    for (int o = 0; o < l3.out_dim; ++o) {
        float acc = l3.b[o];
        const float* w = &l3.W[static_cast<size_t>(o) * l3.in_dim];
        for (int i = 0; i < l3.in_dim; ++i) acc += w[i] * h2[i];
        if (out_q) out_q[o] = acc;
        if (acc > best_q) {
            best_q = acc;
            best_a = o;
        }
    }
    return best_a;
}

// ════════════════════════════════════════════════════════════════════════════
// Hằng số nội bộ cho vd5_step_all / vd5_encode (không phụ thuộc SnakeEnv)
// ════════════════════════════════════════════════════════════════════════════
static constexpr int VD5_BOARD_SZ  = 20;
static constexpr int VD5_FF_CAP    = 40;
static constexpr int VD5_STRIDE    = 6;   // bytes per snake trong heads[]

// UDLR delta, PHẢI khớp DELTA[] trong vd5_dqn.cpp
static constexpr int8_t VD5_DR[4] = {-1,  1,  0, 0};
static constexpr int8_t VD5_DC[4] = { 0,  0, -1, 1};

// ── Schema hash ──────────────────────────────────────────────────────────────
// Hash cho format state 27-dim (thêm 12 chiều enemy info so với bản 15-dim cũ)
// => python: 0x2B1A4C8E — PHẢI khớp VD5_SCHEMA_HASH_PY trong dqn_agent.py
static constexpr uint32_t VD5_SCHEMA_HASH = 0x2B1A4C8Eu;

// ── Struct handle cho vd5_* API mới ─────────────────────────────────────────
struct Vd5Handle {
    QNetwork* net = nullptr;
    int hidden    = 0;
};

// ════════════════════════════════════════════════════════════════════════════
// Hàm nội bộ dùng chung cho encode và step_all
// ════════════════════════════════════════════════════════════════════════════

// Kiểm tra ô bị chặn theo quy ước board encoding.
// board[r*20+c]: 0=rỗng, 1=thân rắn, 2=mồi (passable)
// Loại trừ ô đuôi riêng của snake đang tính (tr,tc).
// tr<0 → không loại trừ ô nào.
static inline bool vd5_cell_blocked(const int8_t* board,
                                    int r, int c,
                                    int8_t tr, int8_t tc) noexcept {
    if (r < 0 || r >= VD5_BOARD_SZ || c < 0 || c >= VD5_BOARD_SZ) return true;
    if (board[r * VD5_BOARD_SZ + c] == 1) {
        if (tr >= 0 && r == static_cast<int>(tr) && c == static_cast<int>(tc)) return false;
        return true;
    }
    return false;  // 0 (rỗng) hoặc 2 (mồi) đều không chặn
}

// BFS flood-fill, trả về số ô trống liên thông (cap VD5_FF_CAP).
static int vd5_flood(const int8_t* board,
                     int8_t sr, int8_t sc,
                     int8_t tr, int8_t tc) noexcept {
    if (vd5_cell_blocked(board, sr, sc, tr, tc)) return 0;
    bool   vis[VD5_BOARD_SZ * VD5_BOARD_SZ] = {};
    int8_t qr [VD5_BOARD_SZ * VD5_BOARD_SZ];
    int8_t qc [VD5_BOARD_SZ * VD5_BOARD_SZ];
    int qhead = 0, qtail = 0, count = 0;
    int idx0 = sr * VD5_BOARD_SZ + sc;
    vis[idx0] = true;
    qr[qtail] = sr; qc[qtail] = sc; qtail++;
    while (qhead < qtail && count < VD5_FF_CAP) {
        int8_t cr = qr[qhead], cc = qc[qhead]; qhead++;
        count++;
        for (int a = 0; a < 4; a++) {
            int8_t nr = static_cast<int8_t>(cr + VD5_DR[a]);
            int8_t nc = static_cast<int8_t>(cc + VD5_DC[a]);
            if (nr < 0 || nr >= VD5_BOARD_SZ || nc < 0 || nc >= VD5_BOARD_SZ) continue;
            int nidx = nr * VD5_BOARD_SZ + nc;
            if (vis[nidx]) continue;
            if (vd5_cell_blocked(board, nr, nc, tr, tc)) continue;
            vis[nidx] = true;
            qr[qtail] = nr; qc[qtail] = nc; qtail++;
        }
    }
    return count;
}

// Giải mã heads[i*6..]: trả false nếu rắn chết (head_r < 0)
// ĐỊNH NGHĨA Ở ĐÂY (trước vd5_encode_one) để tránh forward-declaration
static bool vd5_unpack_head(const int8_t* heads, int i,
                             int8_t& hr, int8_t& hc,
                             int8_t& tr, int8_t& tc,
                             uint16_t& len) noexcept {
    const int8_t* hi = heads + i * VD5_STRIDE;
    hr = hi[0]; hc = hi[1];
    if (hr < 0) return false;
    tr = hi[2]; tc = hi[3];
    len = static_cast<uint16_t>(
        (static_cast<uint8_t>(hi[4])) |
        (static_cast<uint16_t>(static_cast<uint8_t>(hi[5])) << 8));
    return true;
}

// Mã hoá state 27 chiều cho 1 con rắn vào out_s[STATE_DIM].
// Dùng chung bởi vd5_encode và vd5_step_all.
// my_idx: index của rắn này trong heads[] (để bỏ qua khi tìm enemy)
// n_snakes: tổng số rắn trong heads[]
// heads: nullable — nếu null, 12 chiều enemy info sẽ là 0
// hunger: steps_since_food / 100.0 (clamp [0,1]), truyền 0.0 nếu không có
static void vd5_encode_one(const int8_t* board,
                            int8_t hr, int8_t hc,
                            int8_t tr, int8_t tc,
                            uint16_t len,
                            int my_idx,
                            int n_snakes,
                            const int8_t* heads,
                            float hunger,
                            float* out_s) noexcept {
    // Tìm mồi gần nhất
    int8_t fr = VD5_BOARD_SZ / 2, fc = VD5_BOARD_SZ / 2;
    int best_d = 0x7FFFFFFF;
    for (int r = 0; r < VD5_BOARD_SZ; r++) {
        for (int c = 0; c < VD5_BOARD_SZ; c++) {
            if (board[r * VD5_BOARD_SZ + c] == 2) {
                int d = abs(r - hr) + abs(c - hc);
                if (d < best_d) { best_d = d; fr = static_cast<int8_t>(r); fc = static_cast<int8_t>(c); }
            }
        }
    }

    // [0:4] nguy hiểm 4 hướng UDLR
    for (int a = 0; a < 4; a++) {
        int8_t nr = static_cast<int8_t>(hr + VD5_DR[a]);
        int8_t nc = static_cast<int8_t>(hc + VD5_DC[a]);
        out_s[a] = vd5_cell_blocked(board, nr, nc, tr, tc) ? 1.0f : 0.0f;
    }

    // [4:8] hướng mồi nhị phân UDLR
    out_s[4] = (fr < hr) ? 1.0f : 0.0f;
    out_s[5] = (fr > hr) ? 1.0f : 0.0f;
    out_s[6] = (fc < hc) ? 1.0f : 0.0f;
    out_s[7] = (fc > hc) ? 1.0f : 0.0f;

    // [8:9] khoảng cách mồi chuẩn hoá
    out_s[8] = std::fabsf(static_cast<float>(fr - hr)) / VD5_BOARD_SZ;
    out_s[9] = std::fabsf(static_cast<float>(fc - hc)) / VD5_BOARD_SZ;

    // [10:14] không gian trống flood-fill 4 hướng
    for (int a = 0; a < 4; a++) {
        int8_t nr = static_cast<int8_t>(hr + VD5_DR[a]);
        int8_t nc = static_cast<int8_t>(hc + VD5_DC[a]);
        if (vd5_cell_blocked(board, nr, nc, tr, tc)) {
            out_s[10 + a] = 0.0f;
        } else {
            int space = vd5_flood(board, nr, nc, tr, tc);
            out_s[10 + a] = static_cast<float>(space) / VD5_FF_CAP;
        }
    }

    // [14] độ dài rắn chuẩn hoá
    out_s[14] = static_cast<float>(len) / static_cast<float>(VD5_BOARD_SZ * VD5_BOARD_SZ);

    // ── NEW dims 15-26: enemy info ──────────────────────────────────────────
    int ne_dr = 0, ne_dc = 0, ne_dist = VD5_BOARD_SZ * 2, ne_len = 1;
    int n_alive_e = 0;
    if (heads != nullptr && n_snakes > 0) {
        for (int j = 0; j < n_snakes; j++) {
            if (j == my_idx) continue;
            int8_t ehr, ehc, etr, etc; uint16_t elen;
            if (!vd5_unpack_head(heads, j, ehr, ehc, etr, etc, elen)) continue;
            n_alive_e++;
            int d = abs(static_cast<int>(ehr) - static_cast<int>(hr)) +
                    abs(static_cast<int>(ehc) - static_cast<int>(hc));
            if (d < ne_dist) {
                ne_dist = d;
                ne_dr   = static_cast<int>(ehr) - static_cast<int>(hr);
                ne_dc   = static_cast<int>(ehc) - static_cast<int>(hc);
                ne_len  = static_cast<int>(elen);
            }
        }
    }

    // dim 15-16: nearest enemy direction (signed, normalized)
    out_s[15] = static_cast<float>(ne_dr) / VD5_BOARD_SZ;
    out_s[16] = static_cast<float>(ne_dc) / VD5_BOARD_SZ;

    // dim 17: nearest enemy distance (normalized)
    out_s[17] = static_cast<float>(ne_dist) / static_cast<float>(VD5_BOARD_SZ * 2);

    // dim 18: nearest enemy length (normalized)
    out_s[18] = static_cast<float>(ne_len) / static_cast<float>(VD5_BOARD_SZ * VD5_BOARD_SZ);

    // dim 19: length ratio my/enemy (capped at 2.0, /2.0 → [0,1])
    out_s[19] = std::fminf(static_cast<float>(len) / std::fmaxf(1.f, static_cast<float>(ne_len)), 2.0f) * 0.5f;

    // dim 20: any enemy head adjacent
    out_s[20] = 0.f;
    if (heads != nullptr) {
        for (int j = 0; j < n_snakes; j++) {
            if (j == my_idx) continue;
            int8_t ehr, ehc, etr, etc; uint16_t elen;
            if (!vd5_unpack_head(heads, j, ehr, ehc, etr, etc, elen)) continue;
            if (abs(static_cast<int>(ehr) - static_cast<int>(hr)) +
                abs(static_cast<int>(ehc) - static_cast<int>(hc)) == 1) {
                out_s[20] = 1.f; break;
            }
        }
    }

    // dims 21-24: h2h threat per direction (enemy head within 1 step AND >= my length)
    for (int a = 0; a < 4; a++) {
        int8_t nx_r = static_cast<int8_t>(hr + VD5_DR[a]);
        int8_t nx_c = static_cast<int8_t>(hc + VD5_DC[a]);
        out_s[21 + a] = 0.f;
        if (heads != nullptr) {
            for (int j = 0; j < n_snakes; j++) {
                if (j == my_idx) continue;
                int8_t ehr, ehc, etr, etc; uint16_t elen;
                if (!vd5_unpack_head(heads, j, ehr, ehc, etr, etc, elen)) continue;
                if (abs(static_cast<int>(ehr) - static_cast<int>(nx_r)) +
                    abs(static_cast<int>(ehc) - static_cast<int>(nx_c)) == 1 &&
                    static_cast<int>(elen) >= static_cast<int>(len)) {
                    out_s[21 + a] = 1.f; break;
                }
            }
        }
    }

    // dim 25: board crowding (alive enemies / 11)
    out_s[25] = static_cast<float>(n_alive_e) / 11.f;

    // dim 26: hunger (steps_since_food / 100, clamp [0,1])
    out_s[26] = std::fminf(hunger, 1.0f);
}

extern "C" {

// ════════════════════════════════════════════════════════════════════════════
// API CŨ (giữ nguyên để tương thích ngược)
// ════════════════════════════════════════════════════════════════════════════

void* dqn_create(const char* model_path, int hidden) {
    try {
        if (model_path == nullptr) return nullptr;
        if (hidden <= 0 || hidden > VD5_MAX_HIDDEN) return nullptr;

        std::mt19937 rng(0u);
        QNetwork* net = new (std::nothrow) QNetwork(STATE_DIM, hidden, N_ACTIONS, rng);
        if (net == nullptr) return nullptr;
        if (!net->load_auto(model_path, hidden)) {
            delete net;
            return nullptr;
        }
        return static_cast<void*>(net);
    } catch (...) {
        return nullptr;
    }
}

int dqn_act(void* h, const float* s, float* out_q) noexcept {
    if (h == nullptr) return -1;
    return static_cast<const QNetwork*>(h)->forward_inference(s, out_q);
}

void dqn_free(void* h) noexcept {
    delete static_cast<QNetwork*>(h);
}

int dqn_state_dim()   noexcept { return STATE_DIM; }
int dqn_n_actions()   noexcept { return N_ACTIONS; }
int dqn_abi_version() noexcept { return 1; }

// ════════════════════════════════════════════════════════════════════════════
// API MỚI — vd5_* (thay subprocess trong dqn_agent.py)
// ════════════════════════════════════════════════════════════════════════════

// vd5_create: nạp model (tự phát hiện hidden), trả về handle.
// Trả nullptr nếu lỗi. Không gọi exit()/abort().
void* vd5_create(const char* model_path) noexcept {
    if (model_path == nullptr) return nullptr;
    try {
        std::mt19937 rng(0u);
        QNetwork* net = new (std::nothrow) QNetwork(STATE_DIM, 1, N_ACTIONS, rng);
        if (!net) return nullptr;
        if (!net->load_auto(model_path)) {
            delete net;
            return nullptr;
        }
        int hidden = net->l1.out_dim;
        if (hidden <= 0 || hidden > VD5_MAX_HIDDEN) {
            delete net;
            return nullptr;
        }
        Vd5Handle* hd = new (std::nothrow) Vd5Handle{net, hidden};
        if (!hd) { delete net; return nullptr; }
        return static_cast<void*>(hd);
    } catch (...) {
        return nullptr;
    }
}

// vd5_destroy: giải phóng handle từ vd5_create.
void vd5_destroy(void* h) noexcept {
    if (!h) return;
    auto* hd = static_cast<Vd5Handle*>(h);
    delete hd->net;
    delete hd;
}

// vd5_config: đọc cấu hình từ handle (truyền nullptr cho tham số không cần).
void vd5_config(void* h, int* hidden_out, int* board_out, int* n_snakes_out) noexcept {
    if (!h) {
        if (hidden_out)   *hidden_out   = 0;
        if (board_out)    *board_out    = 0;
        if (n_snakes_out) *n_snakes_out = 0;
        return;
    }
    auto* hd = static_cast<Vd5Handle*>(h);
    if (hidden_out)   *hidden_out   = hd->hidden;
    if (board_out)    *board_out    = VD5_BOARD_SZ;
    if (n_snakes_out) *n_snakes_out = N_AGENTS;
}

// vd5_schema_hash: hằng số kiểm tra quy ước mã hoá.
// Python so giá trị này khi khởi động; lệch → raise ngay.
uint32_t vd5_schema_hash() noexcept { return VD5_SCHEMA_HASH; }

// vd5_encode: mã hoá state 15 chiều cho n_snakes rắn vào out_states[n*15].
//
// board[r*20+c]: 0=rỗng, 1=thân rắn, 2=mồi
// heads[i*6+0..5]: head_r, head_c, tail_r, tail_c, len_lo, len_hi
//   head_r < 0 → rắn chết, out_states[i*15..i*15+14] không được viết
// out_states: float[n_snakes * 15], caller cấp phát
//
// Trả 0 thành công, giá trị âm nếu tham số lỗi.
int vd5_encode(void*         h,
               const int8_t* board,
               int           n_snakes,
               const int8_t* heads,
               float*        out_states) noexcept {
    if (!h || !board || !heads || !out_states || n_snakes <= 0) return -1;
    if (n_snakes > N_AGENTS) return -2;

    for (int i = 0; i < n_snakes; i++) {
        int8_t hr, hc, tr, tc; uint16_t len;
        if (!vd5_unpack_head(heads, i, hr, hc, tr, tc, len)) {
            // rắn chết: để nguyên out_states[i*27..] (caller tự khởi tạo)
            continue;
        }
        vd5_encode_one(board, hr, hc, tr, tc, len, i, n_snakes, heads, 0.0f,
                       out_states + i * STATE_DIM);
    }
    return 0;
}

// vd5_step_all: tính action tốt nhất cho tất cả n_snakes trong 1 lần gọi.
//
// board, heads: giống vd5_encode
// out_actions: int8_t[n_snakes], 0=U 1=D 2=L 3=R, -1=rắn chết
//
// Trả 0 thành công, giá trị âm nếu tham số lỗi.
int vd5_step_all(void*        h,
                 const int8_t* board,
                 int           n_snakes,
                 const int8_t* heads,
                 int8_t*       out_actions) noexcept {
    if (!h || !board || !heads || !out_actions || n_snakes <= 0) return -1;
    if (n_snakes > N_AGENTS) return -2;

    auto* hd = static_cast<const Vd5Handle*>(h);
    if (!hd->net) return -1;

    for (int i = 0; i < n_snakes; i++) {
        int8_t hr, hc, tr, tc; uint16_t len;
        if (!vd5_unpack_head(heads, i, hr, hc, tr, tc, len)) {
            out_actions[i] = -1;
            continue;
        }

        float s[STATE_DIM] = {};
        vd5_encode_one(board, hr, hc, tr, tc, len, i, n_snakes, heads, 0.0f, s);

        float q_vals[N_ACTIONS] = {};
        int best_a = hd->net->forward_inference(s, q_vals);
        out_actions[i] = (best_a >= 0) ? static_cast<int8_t>(best_a) : 0;
    }
    return 0;
}

} // extern "C"
