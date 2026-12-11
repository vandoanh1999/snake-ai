/**
 * ╔══════════════════════════════════════════════════════════════════════════════╗
 * ║  vd5_dqn.cpp  —  Snake Reinforcement Learning Engine (Deep Q-Network)        ║
 * ║  Thay thế HOÀN TOÀN cơ chế charlm/gen (character-language-model imitation)  ║
 * ║  bằng Reinforcement Learning đúng nghĩa: Bellman update trên reward thật.   ║
 * ╠══════════════════════════════════════════════════════════════════════════════╣
 * ║  TẠI SAO THAY:                                                              ║
 * ║  Bản cũ (VD5_UNIFIED*.cpp mode charlm/gen) coi state-string là "văn bản"    ║
 * ║  và coi nước đi là "ký tự tiếp theo" → cross-entropy loss, học bắt chước    ║
 * ║  bề mặt, không có value function, không có credit assignment qua nhiều     ║
 * ║  bước. Bản này thay bằng DQN chuẩn: state là vector số, mạng dự đoán       ║
 * ║  Q(s,a), cập nhật theo phương trình Bellman với reward thật từ môi trường. ║
 * ╠══════════════════════════════════════════════════════════════════════════════╣
 * ║  KIẾN TRÚC:                                                                  ║
 * ║  • State: vector 15 chiều (nguy hiểm 4 hướng, hướng mồi 4 hướng,            ║
 * ║    khoảng cách mồi chuẩn hoá, không gian trống 4 hướng qua flood-fill,      ║
 * ║    độ dài rắn chuẩn hoá)                                                    ║
 * ║  • Q-network: MLP 15→64→64→4 (ReLU), tự viết forward/backward, Adam        ║
 * ║  • Target network: copy trọng số mỗi TARGET_SYNC bước → chống unstable    ║
 * ║  • Experience Replay: buffer vòng, sample minibatch ngẫu nhiên             ║
 * ║  • Epsilon-greedy: epsilon giảm dần tuyến tính theo episode                ║
 * ║  • Reward: +10 ăn mồi, -10 chết, +0.1 tiến gần mồi, -0.11 rời xa,          ║
 * ║    cắt episode ở max_steps để tránh vòng lặp vô hạn không có mồi           ║
 * ╠══════════════════════════════════════════════════════════════════════════════╣
 * ║  COMPILE:                                                                    ║
 * ║    g++ -O3 -std=c++17 vd5_dqn.cpp -o vd5_dqn                               ║
 * ║    # ARM/Termux:                                                             ║
 * ║    clang++ -O3 -std=c++17 -march=armv8.4-a vd5_dqn.cpp -o vd5_dqn          ║
 * ╠══════════════════════════════════════════════════════════════════════════════╣
 * ║  MODES:                                                                      ║
 * ║    ./vd5_dqn train  --episodes=5000 --board=20 --out=model_dqn.bin         ║
 * ║        [--hidden=64] [--lr=1e-3] [--gamma=0.95] [--seed=42]                ║
 * ║        [--eps_start=1.0] [--eps_end=0.05] [--eps_decay_episodes=3000]      ║
 * ║        [--buffer=50000] [--batch=64] [--target_sync=500] [--log_every=100] ║
 * ║        [ARENA-PARITY] môi trường giờ luôn là 12 rắn thật (khớp STARTS      ║
 * ║          trong battle_final.py), cùng luật va chạm game_step_local — KHÔNG ║
 * ║          còn --min_start_len/--max_start_len/--n_obstacles/--obstacle_len  ║
 * ║          (đã gỡ, không còn tác dụng nếu truyền vào)                        ║
 * ║        [--space_penalty=0.15] [--space_bonus=0.02]                         ║
 * ║          → thưởng/phạt giữ không gian sống (chống tự nhốt mình)            ║
 * ║        [--unmask_prob=0.05]                                                ║
 * ║          → tỉ lệ để mạng tự chọn hành động không lọc an toàn, học hậu quả  ║
 * ║            thật (kể cả chết) thay vì chỉ dựa vào lưới an toàn bên ngoài    ║
 * ║        [--eval_every=500] [--eval_episodes=30] [--out_best=<out>.best]     ║
 * ║          → cứ mỗi eval_every episode, chấm điểm GREEDY thật (không nhiễu   ║
 * ║            epsilon) và tự lưu bản tốt nhất từ trước tới giờ sang out_best  ║
 * ║            — model CUỐI (--out) KHÔNG đảm bảo là bản tốt nhất, dùng lệnh   ║
 * ║            `eval` để so 2 file trước khi đưa vào trận. --eval_every=0 tắt  ║
 * ║                                                                              ║
 * ║    ./vd5_dqn infer  model_dqn.bin --state="f1,f2,...,f15"                  ║
 * ║        → in ra 1 ký tự action (U/D/L/R) trên stdout, dùng để tích hợp      ║
 * ║          vào game engine Python hiện có (thay cho lệnh `gen`)              ║
 * ║                                                                              ║
 * ║    ./vd5_dqn eval   model_dqn.bin --episodes=200 --board=20                ║
 * ║        → so sánh DQN vs random-move vs greedy(flood-fill) baseline,        ║
 * ║          in bảng điểm trung bình + win breakdown, dữ liệu thật đo được     ║
 * ║                                                                              ║
 * ║    ./vd5_dqn duel   model_opponent.bin model_challenger.bin                ║
 * ║        [--episodes=40] [--board=20] [--hidden=32] [--split=6]              ║
 * ║        → đấu 2 model trực tiếp trong SnakeEnv::step_all thật (12 rắn,      ║
 * ║          split=K nghĩa là K slot đầu vs (12-K) slot sau, đảo phe mỗi ván   ║
 * ║          lẻ để công bằng vị trí xuất phát), dùng bởi league_trainer.py.    ║
 * ║          In ra dòng "CHALLENGER_WINRATE=<0..1>" để script Python parse.    ║
 * ╚══════════════════════════════════════════════════════════════════════════════╝
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

// ════════════════════════════════════════════════════════════════════════════
// §0 — CLI ARG PARSING
// ════════════════════════════════════════════════════════════════════════════
static string get_arg(int argc, char** argv, const string& key, const string& def) {
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        string prefix = "--" + key + "=";
        if (a.rfind(prefix, 0) == 0) return a.substr(prefix.size());
    }
    return def;
}
static double get_arg_d(int argc, char** argv, const string& key, double def) {
    string v = get_arg(argc, argv, key, "");
    return v.empty() ? def : stod(v);
}
static int get_arg_i(int argc, char** argv, const string& key, int def) {
    string v = get_arg(argc, argv, key, "");
    return v.empty() ? def : stoi(v);
}

// ════════════════════════════════════════════════════════════════════════════
// §1 — SNAKE ENVIRONMENT (single-agent, chuẩn hoá, dùng cho train/eval)
//       Đây là môi trường "sạch" độc lập — không phụ thuộc engine Python,
//       để training loop chạy tốc độ tối đa trong tiến trình C++.
// ════════════════════════════════════════════════════════════════════════════
struct Pos { int r, c; bool operator==(const Pos& o) const { return r == o.r && c == o.c; } };

enum DeathReason : int8_t { DR_ALIVE=0, DR_WALL, DR_SELF, DR_BODY, DR_HEAD, DR_STARVE };

static const int STATE_DIM = 27;  // was 15: thêm 12 chiều enemy info
static const int N_ACTIONS = 4;              // U D L R
static const array<Pos, 4> DELTA = {{{-1,0},{1,0},{0,-1},{0,1}}};
static const array<char, 4> ACTION_CHAR = {'U','D','L','R'};

// ════════════════════════════════════════════════════════════════════════════
// §1 — SNAKE ENVIRONMENT (multi-agent, KHỚP 1:1 với game_step_local trong
//       battle_final.py — 12 rắn, cùng luật va chạm, cùng hằng số bàn/mồi).
//       KHÔNG còn "vật cản tĩnh" giả lập nữa: đối thủ là 11 rắn thật, di
//       chuyển, ăn mồi, có thể chết — dùng đúng thứ tự 4 pha xử lý va chạm
//       của đấu trường thật (xem lại bản gốc battle_final.py dòng 595-686):
//         Pha 1: tường + tự đâm (loại trừ đầu(0) và đuôi(-1) khỏi nguy hiểm —
//                CỐ Ý giữ nguyên "lỗ hổng đuôi-khi-ăn" của đấu trường thật:
//                nếu rắn ăn mồi ở bước này, đuôi thực ra không dời đi, nhưng
//                luật vẫn coi ô đuôi cũ là an toàn — agent SẼ học cách khai
//                thác việc này vì đó là hành vi thắng thật trong đấu trường
//                hiện tại, không phải bug cần vá ở phía training).
//         Pha 2: va chạm thân đối thủ — dùng body[:-1] nếu đối thủ đang di
//                chuyển bước này (đuôi họ sắp dời đi), dùng body đầy đủ nếu
//                đối thủ đứng yên/đã chết.
//         Pha 3: đâm đầu-đầu — cả hai cùng chết.
//         Pha 4: advance, ăn mồi, xác chết (ô đầu rắn vừa chết) biến thành mồi
//                mới nếu ô đó còn trống.
//       Ego (agent huấn luyện) luôn là index 0. Đối thủ index 1..11 dùng
//       heuristic_move() — CHƯA phải bản port đầy đủ của bot_chatgpt/
//       bot_owen/bot_gemini/bot_deepseek/bot_claude (đó là việc kế tiếp,
//       ngoài phạm vi lần sửa này) — mà là an toàn + tham lam-mồi bằng
//       flood-fill, đóng vai trò đối thủ động "tạm" nhưng THẬT về mặt vật lý.
// ════════════════════════════════════════════════════════════════════════════
static const int N_AGENTS  = 12;
static const int MAX_FOODS = 6;

struct SnakeEnv {
    int board;
    int max_steps;
    int steps_taken = 0;
    bool alive = true;                  // = ego (index 0) còn sống
    static const int ego = 0;
    array<deque<Pos>, N_AGENTS> snakes; // deque rỗng = đã chết
    deque<Pos>& snake;   // tương thích ngược: alias tới snakes[ego], để các
                          // chỗ gọi cũ (env.snake.front()/.size()) khỏi phải sửa
    vector<Pos> foods;
    mt19937 rng;
    int last_len = 3; // độ dài ego lúc chết/kết thúc — vì snakes[ego] bị clear()
    uint8_t occ[400];   // occ[r*board+c] = tổng số đốt thân của mọi rắn tại ô đó
                       // ngay khi chết (khớp ns[i]=None của game_step_local thật),
                       // dùng biến này để log avg_len không bị mất thông tin.

    // [FIX-REWARD] trọng số thưởng/phạt giữ không gian sống — giữ nguyên ý
    // nghĩa như bản cũ, áp dụng riêng cho ego.
    float space_penalty = 0.15f;
    float space_bonus   = 0.02f;

    array<int, N_AGENTS> steps_since_food{};  // hunger proxy cho dim 26

    // Vị trí khởi tạo — COPY Y HỆT hằng số STARTS trong battle_final.py để
    // đảm bảo phân bố trạng thái ban đầu giống đấu trường thật 100%. Board
    // cố định 20x20 khớp BOARD=20 bên đó (constructor vẫn nhận board_size để
    // không phá vỡ chữ ký cũ, nhưng STARTS chỉ đúng khi board==20 — cảnh báo
    // nếu gọi với board khác).
    static const array<array<Pos,3>, N_AGENTS>& starts() {
        // KHỚP CHÍNH XÁC STARTS trong battle_final.py dòng 108-121 (Alpha..Grok).
        static const array<array<Pos,3>, N_AGENTS> S = {{
            {{{1,1},   {1,2},   {1,3}}},    // Alpha
            {{{1,17},  {1,16},  {1,15}}},   // Beta
            {{{10,1},  {10,2},  {10,3}}},   // Gamma
            {{{10,17}, {10,16}, {10,15}}},  // Delta
            {{{18,1},  {18,2},  {18,3}}},   // Echo
            {{{18,17}, {18,16}, {18,15}}},  // Zeta
            {{{1,9},   {1,10},  {1,11}}},   // ChatGPT
            {{{18,9},  {18,10}, {18,11}}},  // OWEN
            {{{5,9},   {5,10},  {5,11}}},   // Gemini
            {{{10,9},  {10,10}, {10,11}}},  // Deepseek
            {{{14,9},  {14,10}, {14,11}}},  // CLAUDE
            {{{4,4},   {4,5},   {4,6}}},    // Grok
        }};
        return S;
    }

    SnakeEnv(int board_size, int max_steps_, uint32_t seed,
             int /*legacy min_start_len, không dùng nữa*/ = 3,
             int /*legacy max_start_len, không dùng nữa*/ = 3,
             int /*legacy n_obstacles, không dùng nữa*/ = 0,
             int /*legacy obstacle_len, không dùng nữa*/ = 0)
        : board(board_size), max_steps(max_steps_), snake(snakes[ego]), rng(seed) {
        if (board != 20) {
            cerr << "[CẢNH BÁO] SnakeEnv đa tác nhân được hiệu chỉnh STARTS cho "
                    "board=20 (khớp battle_final.py). board=" << board
                 << " sẽ khiến vị trí khởi tạo không còn khớp đấu trường thật.\n";
        }
        reset();
    }

    bool in_bounds(Pos p) const { return p.r >= 0 && p.r < board && p.c >= 0 && p.c < board; }

    void build_occ() {
        memset(occ, 0, sizeof(occ));
        for (int i = 0; i < N_AGENTS; i++)
            for (auto& p : snakes[i])
                occ[p.r * board + p.c]++;
    }

    void reset() {
        auto& S = starts();
        for (int i = 0; i < N_AGENTS; i++) {
            snakes[i].clear();
            for (auto& p : S[i]) snakes[i].push_back(p);
        }
        foods.clear();
        steps_taken = 0;
        alive = true;
        steps_since_food.fill(0);
        refill_food();
        build_occ();
    }

    bool cell_occupied_any(Pos p) const {
        for (int i = 0; i < N_AGENTS; i++)
            for (auto& c : snakes[i]) if (c == p) return true;
        for (auto& f : foods) if (f == p) return true;
        return false;
    }

    void refill_food() {
        int tries = 0;
        while ((int)foods.size() < MAX_FOODS && tries < board * board * 4) {
            tries++;
            uniform_int_distribution<int> dr(0, board - 1), dc(0, board - 1);
            Pos p{dr(rng), dc(rng)};
            if (!cell_occupied_any(p)) foods.push_back(p);
        }
    }

    Pos nearest_food(Pos hd) const {
        if (foods.empty()) return Pos{board / 2, board / 2};
        Pos best = foods[0];
        int bd = abs(hd.r - best.r) + abs(hd.c - best.c);
        for (auto& f : foods) {
            int d = abs(hd.r - f.r) + abs(hd.c - f.c);
            if (d < bd) { bd = d; best = f; }
        }
        return best;
    }

    // Khớp _safe_moves_local: thân MÌNH loại trừ đầu(0) và đuôi(-1); thân
    // ĐỐI THỦ tính đầy đủ (không loại trừ đuôi đối thủ) — đây là lưới an toàn
    // dùng để MASKING lúc chọn hành động (bảo thủ hơn game_step_local thật
    // một chút ở phần đối thủ, giống hệt cách battle_final.py tự làm).
    bool blocked_for(int agent, Pos p) const {
        int cnt = occ[p.r * board + p.c];
        // Trừ đuôi của chính agent (giống bản gốc: index n-1 được phép đi qua)
        if (!snakes[agent].empty() && snakes[agent].back() == p) cnt--;
        return cnt > 0;
    }

    int flood_fill_for(int agent, Pos start, int cap = 40) const {
        if (!in_bounds(start) || blocked_for(agent, start)) return 0;
        bool visited[400] = {};
        Pos queue[400];
        int qhead = 0, qtail = 0;
        visited[start.r * board + start.c] = true;
        queue[qtail++] = start;
        int vis_count = 1;
        while (qhead < qtail && vis_count < cap) {
            Pos cur = queue[qhead++];
            for (auto& d : DELTA) {
                Pos nx{cur.r + d.r, cur.c + d.c};
                if (!in_bounds(nx) || blocked_for(agent, nx)) continue;
                int nidx = nx.r * board + nx.c;
                if (!visited[nidx]) {
                    visited[nidx] = true;
                    queue[qtail++] = nx;
                    vis_count++;
                }
            }
        }
        return vis_count;
    }
    int flood_fill(Pos start, int cap = 40) const { return flood_fill_for(ego, start, cap); }

    vector<int> safe_actions_for(int agent) const {
        vector<int> out;
        if (snakes[agent].empty()) return out;
        Pos hd = snakes[agent].front();
        for (int a = 0; a < N_ACTIONS; a++) {
            Pos nx{hd.r + DELTA[a].r, hd.c + DELTA[a].c};
            if (in_bounds(nx) && !blocked_for(agent, nx)) out.push_back(a);
        }
        return out;
    }
    vector<int> safe_actions() const { return safe_actions_for(ego); }

    // BRUTAL heuristic — 4 phong cách đối kháng xoay vòng theo agent index:
    //   HUNTER (slot 6,7):  săn rắn ngắn hơn, phạt vào ô sát đầu địch dài hơn
    //   AGGRESSIVE (slot 8,9): tối đa kill + mồi, chấp nhận rủi ro
    //   DEFENSIVE (slot 10): tối đa không gian + đuổi đuôi
    //   FOOD (slot 11): BFS thẳng mồi, không quan tâm địch
    // Tất cả đều phạt nặng khi đi vào ô nguy hiểm h2h với rắn >= độ dài mình.
    int heuristic_move(int agent) const {
        if (snakes[agent].empty()) return -1;
        auto safe = safe_actions_for(agent);
        if (safe.empty()) return 0;
        Pos hd = snakes[agent].front();
        int my_len = (int)snakes[agent].size();
        Pos food = nearest_food(hd);

        // Tìm địch gần nhất + địch ngắn hơn gần nhất
        int ne_idx = -1, ne_dist = 9999;
        int prey_idx = -1, prey_dist = 9999;
        for (int j = 0; j < N_AGENTS; j++) {
            if (j == agent || snakes[j].empty()) continue;
            Pos ej = snakes[j].front();
            int d = abs(ej.r - hd.r) + abs(ej.c - hd.c);
            if (d < ne_dist) { ne_dist = d; ne_idx = j; }
            if ((int)snakes[j].size() < my_len - 1 && d < prey_dist) {
                prey_dist = d; prey_idx = j;
            }
        }

        int style = agent % 4; // 0=hunter,1=aggressive,2=defensive,3=food
        int best = safe[0]; float best_score = -1e9f;

        for (int a : safe) {
            Pos nx{hd.r + DELTA[a].r, hd.c + DELTA[a].c};
            int space = flood_fill_for(agent, nx);
            float food_dist = (float)(abs(food.r - nx.r) + abs(food.c - nx.c));
            float score = 0.f;

            // --- Phạt nặng: đi vào ô sát đầu địch dài hơn / bằng (h2h nguy hiểm)
            for (int j = 0; j < N_AGENTS; j++) {
                if (j == agent || snakes[j].empty()) continue;
                if ((int)snakes[j].size() >= my_len) {
                    Pos ej = snakes[j].front();
                    if (abs(ej.r - nx.r) + abs(ej.c - nx.c) == 1)
                        score -= 80.f; // ngăn đâm đầu vào rắn to hơn
                }
            }

            switch (style) {
            case 0: // HUNTER: không gian + săn con mồi
                score += (float)space * 8.f - 1.5f * food_dist;
                if (prey_idx >= 0) {
                    Pos prey = snakes[prey_idx].front();
                    float d2prey = (float)(abs(prey.r - nx.r) + abs(prey.c - nx.c));
                    score += (20.f - d2prey) * 3.f; // tiến sát mồi
                }
                break;
            case 1: // AGGRESSIVE: giết + mồi, không gian thứ yếu
                score += (float)space * 5.f - 2.f * food_dist;
                if (prey_idx >= 0) {
                    Pos prey = snakes[prey_idx].front();
                    // bonus nếu ô mới sát đầu prey (cơ hội kill h2h)
                    if (abs(prey.r - nx.r) + abs(prey.c - nx.c) == 1)
                        score += 60.f;
                }
                break;
            case 2: { // DEFENSIVE: không gian max + đuổi đuôi mình
                score += (float)space * 15.f;
                // đuổi đuôi mình khi no (space preservation)
                Pos tail = snakes[agent].back();
                float tail_dist = (float)(abs(tail.r - nx.r) + abs(tail.c - nx.c));
                if (my_len >= 5) score += (10.f - tail_dist) * 2.f;
                score -= 1.f * food_dist;
                break;
            }
            case 3: // FOOD SEEKER: BFS thẳng mồi
                score -= 4.f * food_dist;
                score += (float)space * 3.f;
                break;
            }

            if (score > best_score) { best_score = score; best = a; }
        }
        return best;
    }

    // step_all: đúng 4 pha của game_step_local. actions[i] = -1 nếu rắn i đã
    // chết (không có hành động). Trả về ate[]/died[] cho toàn bộ 12 rắn, và
    // killer[victim] = index kẻ đã gây ra cái chết đó qua va chạm thân/đầu
    // (-1 nếu chết do tường/tự đâm — không ai được "công" cho cái chết đó,
    // khớp game_step_local thật chỉ phát event ('kill', killer, victim) cho
    // va chạm thân/đầu-đầu, còn ('wall',i)/('self',i) không có killer).
    void step_all(const array<int, N_AGENTS>& actions, array<bool, N_AGENTS>& ate,
                  array<bool, N_AGENTS>& died, array<int, N_AGENTS>& killer,
                  array<DeathReason, N_AGENTS>* death_reasons = nullptr) {
        array<Pos, N_AGENTS> new_head{};
        array<bool, N_AGENTS> moving{};
        for (int i = 0; i < N_AGENTS; i++) killer[i] = -1;
        if (death_reasons) death_reasons->fill(DR_ALIVE);
        for (int i = 0; i < N_AGENTS; i++) {
            moving[i] = !snakes[i].empty() && actions[i] >= 0;
            if (moving[i]) {
                Pos hd = snakes[i].front();
                new_head[i] = Pos{hd.r + DELTA[actions[i]].r, hd.c + DELTA[actions[i]].c};
            }
        }
        array<bool, N_AGENTS> dead{};
        vector<Pos> corpse_cells;

        // Pha 1: tường + tự đâm (loại trừ đầu và đuôi — giữ nguyên "lỗ hổng
        // đuôi-khi-ăn" của đấu trường thật, xem chú thích đầu file).
        for (int i = 0; i < N_AGENTS; i++) {
            if (!moving[i]) continue;
            Pos hd = new_head[i];
            if (!in_bounds(hd)) {
                dead[i] = true;
                if (death_reasons) (*death_reasons)[i] = DR_WALL;
                corpse_cells.push_back(snakes[i].front());
                continue;
            }
            int n = (int)snakes[i].size();
            for (int k = 1; k < n - 1; k++) {
                if (snakes[i][k] == hd) {
                    dead[i] = true;
                    if (death_reasons) (*death_reasons)[i] = DR_SELF;
                    break;
                }
            }
            if (dead[i]) corpse_cells.push_back(snakes[i].front());
        }

        // Pha 2: va chạm thân đối thủ — trừ đuôi đối thủ CHỈ nếu đối thủ đó
        // đang di chuyển bước này.
        for (int i = 0; i < N_AGENTS; i++) {
            if (dead[i] || !moving[i]) continue;
            Pos hd = new_head[i];
            for (int j = 0; j < N_AGENTS; j++) {
                if (j == i || snakes[j].empty()) continue;
                int n = (int)snakes[j].size();
                int limit = moving[j] ? n - 1 : n;
                bool hit = false;
                for (int k = 0; k < limit; k++) if (snakes[j][k] == hd) { hit = true; break; }
                if (hit) {
                    dead[i] = true; killer[i] = j;
                    if (death_reasons) (*death_reasons)[i] = DR_BODY;
                    corpse_cells.push_back(snakes[i].front());
                    break;
                }
            }
        }

        // Pha 3: đâm đầu-đầu — cả hai cùng chết, cùng "công" cho nhau (khớp
        // 2 event ('kill',ib,ia) + ('kill',ia,ib) mà game_step_local phát ra).
        vector<int> alive_moving;
        for (int i = 0; i < N_AGENTS; i++) if (!dead[i] && moving[i]) alive_moving.push_back(i);
        for (size_t a = 0; a < alive_moving.size(); a++) {
            for (size_t b = a + 1; b < alive_moving.size(); b++) {
                int ia = alive_moving[a], ib = alive_moving[b];
                if (dead[ia] || dead[ib]) continue;
                if (new_head[ia] == new_head[ib]) {
                    dead[ia] = true; killer[ia] = ib;
                    if (death_reasons) (*death_reasons)[ia] = DR_HEAD;
                    corpse_cells.push_back(snakes[ia].front());
                    dead[ib] = true; killer[ib] = ia;
                    if (death_reasons) (*death_reasons)[ib] = DR_HEAD;
                    corpse_cells.push_back(snakes[ib].front());
                }
            }
        }

        // Pha 4: advance + ăn mồi.
        for (int i = 0; i < N_AGENTS; i++) {
            died[i] = dead[i];
            ate[i] = false;
            if (dead[i]) {
                if (i == ego) last_len = (int)snakes[i].size();
                snakes[i].clear();
                continue;
            }
            if (!moving[i]) continue;
            Pos hd = new_head[i];
            snakes[i].push_front(hd);
            bool eaten = false;
            for (size_t k = 0; k < foods.size(); k++) {
                if (foods[k] == hd) { eaten = true; foods.erase(foods.begin() + k); break; }
            }
            if (eaten) {
                ate[i] = true;
                steps_since_food[i] = 0;
            } else {
                snakes[i].pop_back();
                steps_since_food[i]++;
            }
        }

        // Xác chết -> mồi mới (nếu ô còn trống), rồi bổ sung cho đủ MAX_FOODS.
        for (auto& c : corpse_cells) {
            if ((int)foods.size() >= MAX_FOODS) break;
            if (!cell_occupied_any(c)) foods.push_back(c);
        }
        refill_food();
        steps_taken++;
        build_occ();
    }

    // encode_state_for: bản tổng quát của encode_state, tính cho BẤT KỲ agent
    // nào (không chỉ ego) — 27 chiều: 15 chiều cũ + 12 chiều enemy info mới.
    array<float, STATE_DIM> encode_state_for(int agent) const {
        array<float, STATE_DIM> s{};
        if (snakes[agent].empty()) return s;
        Pos hd = snakes[agent].front();

        // dims 0-3: danger 4 dirs
        for (int a = 0; a < 4; a++) {
            Pos nx{hd.r + DELTA[a].r, hd.c + DELTA[a].c};
            s[a] = (!in_bounds(nx) || blocked_for(agent, nx)) ? 1.f : 0.f;
        }

        // dims 4-9: food direction + distance
        Pos food = nearest_food(hd);
        s[4] = food.r < hd.r ? 1.f : 0.f;
        s[5] = food.r > hd.r ? 1.f : 0.f;
        s[6] = food.c < hd.c ? 1.f : 0.f;
        s[7] = food.c > hd.c ? 1.f : 0.f;
        s[8] = fabsf((float)(food.r - hd.r)) / board;
        s[9] = fabsf((float)(food.c - hd.c)) / board;

        // dims 10-13: flood-fill 4 dirs
        for (int a = 0; a < 4; a++) {
            Pos nx{hd.r + DELTA[a].r, hd.c + DELTA[a].c};
            int space = (in_bounds(nx) && !blocked_for(agent, nx)) ? flood_fill_for(agent, nx) : 0;
            s[10 + a] = (float)space / 40.f;
        }

        // dim 14: own length
        int my_len = (int)snakes[agent].size();
        s[14] = (float)my_len / (float)(board * board);

        // ── NEW dims 15-26 ──────────────────────────────────────────────────
        // Find nearest enemy
        int ne_dr = 0, ne_dc = 0, ne_dist = board * 2, ne_len = 1;
        for (int j = 0; j < N_AGENTS; j++) {
            if (j == agent || snakes[j].empty()) continue;
            Pos ej = snakes[j].front();
            int d = abs(ej.r - hd.r) + abs(ej.c - hd.c);
            if (d < ne_dist) {
                ne_dist = d;
                ne_dr   = ej.r - hd.r;
                ne_dc   = ej.c - hd.c;
                ne_len  = (int)snakes[j].size();
            }
        }

        // dim 15-16: nearest enemy direction (signed, normalized)
        s[15] = (float)ne_dr / board;
        s[16] = (float)ne_dc / board;

        // dim 17: nearest enemy distance (normalized)
        s[17] = (float)ne_dist / (float)(board * 2);

        // dim 18: nearest enemy length (normalized)
        s[18] = (float)ne_len / (float)(board * board);

        // dim 19: length ratio my/enemy (capped at 2.0, /2.0 → [0,1])
        s[19] = fminf((float)my_len / fmaxf(1.f, (float)ne_len), 2.0f) * 0.5f;

        // dim 20: any enemy head adjacent (imminent h2h threat)
        s[20] = 0.f;
        for (int j = 0; j < N_AGENTS; j++) {
            if (j == agent || snakes[j].empty()) continue;
            Pos ej = snakes[j].front();
            if (abs(ej.r - hd.r) + abs(ej.c - hd.c) == 1) { s[20] = 1.f; break; }
        }

        // dims 21-24: h2h threat per direction (enemy head within 1 step AND >= my length)
        for (int a = 0; a < 4; a++) {
            Pos nx{hd.r + DELTA[a].r, hd.c + DELTA[a].c};
            s[21 + a] = 0.f;
            for (int j = 0; j < N_AGENTS; j++) {
                if (j == agent || snakes[j].empty()) continue;
                Pos ej = snakes[j].front();
                if (abs(ej.r - nx.r) + abs(ej.c - nx.c) == 1 &&
                    (int)snakes[j].size() >= my_len) {
                    s[21 + a] = 1.f; break;
                }
            }
        }

        // dim 25: board crowding (alive enemies / (N_AGENTS-1))
        int n_alive_e = 0;
        for (int j = 0; j < N_AGENTS; j++)
            if (j != agent && !snakes[j].empty()) n_alive_e++;
        s[25] = (float)n_alive_e / (float)(N_AGENTS - 1);

        // dim 26: hunger (steps since last food, capped at 100)
        s[26] = fminf((float)steps_since_food[agent] / 100.0f, 1.0f);

        return s;
    }

    // encode_state: GIỮ NGUYÊN 15 chiều để không phải sửa dqn_agent.py phía
    // infer — chỉ khác là occupied/space giờ quét qua cả 12 rắn thay vì
    // 1 rắn + vật cản tĩnh.
    array<float, STATE_DIM> encode_state() const { return encode_state_for(ego); }

    // step: hành động của ego; đối thủ dùng heuristic_move(). Trả (reward, done).
    pair<float, bool> step(int action) {
        Pos hd_before = snakes[ego].front();
        Pos food_before = nearest_food(hd_before);
        int dist_before = abs(food_before.r - hd_before.r) + abs(food_before.c - hd_before.c);
        int space_before = flood_fill_for(ego, hd_before);

        array<int, N_AGENTS> actions{};
        for (int i = 0; i < N_AGENTS; i++) {
            if (snakes[i].empty()) { actions[i] = -1; continue; }
            actions[i] = (i == ego) ? action : heuristic_move(i);
        }
        array<bool, N_AGENTS> ate{}, died{};
        array<int, N_AGENTS> killer{};
        array<DeathReason, N_AGENTS> dreasons{};
        step_all(actions, ate, died, killer, &dreasons);

        int ego_kills = 0;
        for (int i = 0; i < N_AGENTS; i++) if (died[i] && killer[i] == ego) ego_kills++;

        float reward;
        bool done = false;

        if (died[ego]) {
            // Chết ngu (tự đâm/tường) = phạt nặng nhất → buộc thoát bản năng tự hủy
            // Chết vì đấu trí (h2h khi ngắn hơn) = phạt nhẹ → khuyến khích rủi ro
            float death_penalty;
            switch (dreasons[ego]) {
                case DR_SELF:  death_penalty = 20.f; break; // tự đâm: thảm họa
                case DR_WALL:  death_penalty = 15.f; break; // đâm tường: ngu
                case DR_HEAD:  death_penalty =  8.f; break; // h2h thua: chấp nhận
                default:       death_penalty = 10.f; break;
            }
            reward = -death_penalty + 25.f * ego_kills; // kill reward: 15→25
            done = true;
        } else {
            Pos hd_after = snakes[ego].front();
            reward = ate[ego] ? 15.f : -0.11f; // ăn mồi: 10→15
            reward += 25.f * ego_kills;         // kill reward: 15→25

            if (!ate[ego]) {
                Pos food_after = nearest_food(hd_after);
                int dist_after = abs(food_after.r - hd_after.r) + abs(food_after.c - hd_after.c);
                reward += (dist_after < dist_before) ? 0.15f : -0.05f; // tiến/lùi mồi
                int space_after = flood_fill_for(ego, hd_after);
                if (space_after < space_before)
                    reward -= space_penalty * (space_before - space_after) / (float)max(1, space_before);
                else
                    reward += space_bonus;

                // Phần thưởng độ dài hơn địch: mỗi bước sống, +0.1 / địch ngắn hơn
                // → buộc tích cực ăn để lớn, không né tránh rồi lười biếng
                int my_len_now = (int)snakes[ego].size();
                for (int j = 1; j < N_AGENTS; j++)
                    if (!snakes[j].empty() && (int)snakes[j].size() < my_len_now)
                        reward += 0.1f;

                // Phạt lì một chỗ: không ăn > 60 bước + không gian rộng → đang lãng phí
                if (steps_since_food[ego] > 60 && space_before > 50)
                    reward -= 0.5f;
            }

            int n_alive = 0;
            for (int i = 0; i < N_AGENTS; i++) if (!snakes[i].empty()) n_alive++;
            if (n_alive <= 1) {
                reward += 100.f; // WINNER: 40→100 — phần thưởng sinh tử tối thượng
                done = true;
            } else if (steps_taken >= max_steps) {
                reward += 20.f;  // survive timeout: 50→20 — đừng học "sống bằng cách né"
                done = true;
            }
        }

        if (!died[ego]) last_len = (int)snakes[ego].size();
        alive = !done;
        return {reward, done};
    }
};

// ════════════════════════════════════════════════════════════════════════════
// §2 — Q-NETWORK: MLP nhỏ, tự viết forward/backward + Adam
// ════════════════════════════════════════════════════════════════════════════
struct DenseLayer {
    int in_dim, out_dim;
    vector<float> W, b;          // W: out_dim*in_dim, b: out_dim
    vector<float> mW, vW, mb, vb; // Adam moments

    // ── [EWC] Elastic Weight Consolidation: chống quên lãng thật sự ──────────
    // W_star/b_star: giá trị trọng số tại thời điểm "consolidate" (chốt lại
    // kiến thức cũ). W_fisher/b_fisher: ước lượng Fisher information (bình
    // phương gradient trung bình trên tập elite) — trọng số nào càng quan
    // trọng cho hành vi cũ thì Fisher càng lớn, càng bị "khoá" chặt khi
    // finetune trên dữ liệu mới. Khác Elite Memory (chỉ replay lại dữ liệu),
    // EWC phạt trực tiếp việc trọng số trôi xa khỏi giá trị cũ, nên bảo vệ
    // được cả những phản xạ hiếm khi không có đủ mẫu elite để replay lại.
    vector<float> W_star, b_star;
    vector<float> W_fisher, b_fisher;
    bool has_anchor = false;

    vector<float> last_input, last_z;

    DenseLayer(int in_d, int out_d, mt19937& rng) : in_dim(in_d), out_dim(out_d) {
        float scale = sqrtf(2.f / in_dim); // He init (phù hợp ReLU)
        normal_distribution<float> nd(0.f, scale);
        W.resize((size_t)out_dim * in_dim);
        b.assign(out_dim, 0.f);
        for (auto& w : W) w = nd(rng);
        mW.assign(W.size(), 0.f); vW.assign(W.size(), 0.f);
        mb.assign(out_dim, 0.f); vb.assign(out_dim, 0.f);
    }

    // Chốt "điểm neo" EWC tại trạng thái trọng số hiện tại, reset Fisher về 0
    // để tích luỹ lại từ đầu (gọi trước khi tích Fisher trên tập elite mới).
    void ewc_set_anchor() {
        W_star = W; b_star = b;
        W_fisher.assign(W.size(), 0.f);
        b_fisher.assign((size_t)out_dim, 0.f);
        has_anchor = true;
    }

    // Tích luỹ Fisher information (bình phương gradient) từ 1 mẫu — KHÔNG cập
    // nhật trọng số, chỉ dùng để đo "trọng số này quan trọng tới đâu với hành
    // vi cũ". grad_out có ý nghĩa giống hệt tham số cùng tên trong backward().
    vector<float> accumulate_fisher(const vector<float>& grad_out, bool relu) {
        vector<float> dz(out_dim);
        for (int o = 0; o < out_dim; o++) {
            float g = grad_out[o];
            if (relu) g *= (last_z[o] > 0.f) ? 1.f : 0.f;
            dz[o] = g;
        }
        vector<float> dx(in_dim, 0.f);
        for (int o = 0; o < out_dim; o++) {
            float g = dz[o];
            const float* wr = &W[(size_t)o * in_dim];
            for (int i = 0; i < in_dim; i++) {
                dx[i] += wr[i] * g;
                float grad_w = g * last_input[i];
                W_fisher[(size_t)o * in_dim + i] += grad_w * grad_w;
            }
            b_fisher[o] += g * g;
        }
        return dx;
    }

    // Chia trung bình Fisher sau khi tích luỹ xong trên toàn bộ tập elite.
    void ewc_finalize(float n_samples) {
        if (n_samples <= 0.f) return;
        for (auto& v : W_fisher) v /= n_samples;
        for (auto& v : b_fisher) v /= n_samples;
    }

    vector<float> forward(const vector<float>& x, bool relu) {
        last_input = x;
        last_z.assign(out_dim, 0.f);
        for (int o = 0; o < out_dim; o++) {
            float acc = b[o];
            const float* wr = &W[(size_t)o * in_dim];
            for (int i = 0; i < in_dim; i++) acc += wr[i] * x[i];
            last_z[o] = acc;
        }
        vector<float> out = last_z;
        if (relu) for (auto& v : out) v = max(0.f, v);
        return out;
    }

    // grad_out: dL/d(output post-activation). Trả về dL/d(input) để lan truyền tiếp.
    // bc1/bc2 = 1/(1-beta1^t), 1/(1-beta2^t) — tính SẴN một lần bên ngoài (không phụ thuộc
    // trọng số) để tránh gọi powf() hàng nghìn lần mỗi bước train — đây là fix hiệu năng
    // quan trọng, nếu không mạng nhỏ vẫn chạy chậm bất thường.
    // ewc_lambda=0 (mặc định) → hành vi giữ NGUYÊN như bản gốc, không đổi kết
    // quả train nếu người dùng không bật EWC. >0 và has_anchor=true → cộng
    // thêm gradient phạt lambda*Fisher*(W-W_star) trước khi đưa vào Adam, kéo
    // trọng số quan trọng về gần giá trị cũ trong lúc vẫn học nhiệm vụ mới.
    vector<float> backward(const vector<float>& grad_out, bool relu, float lr,
                            float beta1, float beta2, float eps, float bc1, float bc2,
                            float ewc_lambda = 0.f) {
        vector<float> dz(out_dim);
        for (int o = 0; o < out_dim; o++) {
            float g = grad_out[o];
            if (relu) g *= (last_z[o] > 0.f) ? 1.f : 0.f;
            dz[o] = g;
        }
        bool do_ewc = ewc_lambda > 0.f && has_anchor;
        vector<float> dx(in_dim, 0.f);
        for (int o = 0; o < out_dim; o++) {
            float g = dz[o];
            float* wr = &W[(size_t)o * in_dim];
            for (int i = 0; i < in_dim; i++) {
                dx[i] += wr[i] * g;
                float grad_w = g * last_input[i];
                size_t idx = (size_t)o * in_dim + i;
                if (do_ewc) grad_w += ewc_lambda * W_fisher[idx] * (wr[i] - W_star[idx]);
                mW[idx] = beta1 * mW[idx] + (1 - beta1) * grad_w;
                vW[idx] = beta2 * vW[idx] + (1 - beta2) * grad_w * grad_w;
                float mhat = mW[idx] * bc1;
                float vhat = vW[idx] * bc2;
                wr[i] -= lr * mhat / (sqrtf(vhat) + eps);
            }
            float grad_b = g;
            if (do_ewc) grad_b += ewc_lambda * b_fisher[o] * (b[o] - b_star[o]);
            mb[o] = beta1 * mb[o] + (1 - beta1) * grad_b;
            vb[o] = beta2 * vb[o] + (1 - beta2) * grad_b * grad_b;
            float mhat = mb[o] * bc1;
            float vhat = vb[o] * bc2;
            b[o] -= lr * mhat / (sqrtf(vhat) + eps);
        }
        return dx;
    }

    vector<float> grad_W_acc, grad_b_acc;

    void zero_grad() {
        grad_W_acc.assign(W.size(), 0.f);
        grad_b_acc.assign(out_dim, 0.f);
    }

    vector<float> backward_accum(const vector<float>& grad_out, bool relu) {
        if (grad_W_acc.size() != W.size()) grad_W_acc.assign(W.size(), 0.f);
        if ((int)grad_b_acc.size() != out_dim) grad_b_acc.assign(out_dim, 0.f);
        vector<float> dz(out_dim);
        for (int o = 0; o < out_dim; o++) {
            float g = grad_out[o];
            if (relu) g *= (last_z[o] > 0.f) ? 1.f : 0.f;
            dz[o] = g;
        }
        vector<float> dx(in_dim, 0.f);
        for (int o = 0; o < out_dim; o++) {
            float g = dz[o];
            const float* wr = &W[(size_t)o * in_dim];
            for (int i = 0; i < in_dim; i++) {
                dx[i] += wr[i] * g;
                grad_W_acc[(size_t)o * in_dim + i] += g * last_input[i];
            }
            grad_b_acc[o] += g;
        }
        return dx;
    }

    void apply_adam_accumulated(int n_samples, float lr, float beta1, float beta2, float eps,
                                 float bc1, float bc2, float ewc_lambda = 0.f) {
        if (n_samples <= 0) return;
        float inv_n = 1.f / (float)n_samples;
        bool do_ewc = ewc_lambda > 0.f && has_anchor;
        for (int o = 0; o < out_dim; o++) {
            for (int i = 0; i < in_dim; i++) {
                size_t idx = (size_t)o * in_dim + i;
                float gw = grad_W_acc[idx] * inv_n;
                if (do_ewc) gw += ewc_lambda * W_fisher[idx] * (W[idx] - W_star[idx]);
                mW[idx] = beta1 * mW[idx] + (1.f-beta1) * gw;
                vW[idx] = beta2 * vW[idx] + (1.f-beta2) * gw * gw;
                float mhat = mW[idx] * bc1, vhat = vW[idx] * bc2;
                W[idx] -= lr * mhat / (sqrtf(vhat) + eps);
            }
            float gb = grad_b_acc[o] * inv_n;
            if (do_ewc) gb += ewc_lambda * b_fisher[o] * (b[o] - b_star[o]);
            mb[o] = beta1 * mb[o] + (1.f-beta1) * gb;
            vb[o] = beta2 * vb[o] + (1.f-beta2) * gb * gb;
            float mhat = mb[o] * bc1, vhat = vb[o] * bc2;
            b[o] -= lr * mhat / (sqrtf(vhat) + eps);
        }
    }
};

struct Transition; // khai báo trước — định nghĩa đầy đủ ở §3, QNetwork::ewc_consolidate cần dùng

struct QNetwork {
    DenseLayer l1, l2, l3;
    int adam_t = 0;

    // [EWC] tắt theo mặc định (ewc_lambda=0) — không đổi hành vi train/finetune
    // hiện có nếu người dùng không chủ động bật bằng --ewc_lambda > 0.
    bool ewc_enabled = false;
    float ewc_lambda = 0.f;

    QNetwork(int in_dim, int hidden, int out_dim, mt19937& rng)
        : l1(in_dim, hidden, rng), l2(hidden, hidden, rng), l3(hidden, out_dim, rng) {}

    vector<float> forward(const vector<float>& x) {
        auto h1 = l1.forward(x, true);
        auto h2 = l2.forward(h1, true);
        auto out = l3.forward(h2, false);
        return out;
    }

    // train_step: cập nhật mạng để Q(s,a_taken) tiến gần target_value (Bellman target)
    void train_step(const vector<float>& state, int action, float target_value, float lr) {
        adam_t++;
        const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
        // Tính bias-correction 1 lần cho toàn bộ train_step, không phải mỗi trọng số
        float bc1 = 1.f / (1.f - powf(beta1, (float)adam_t));
        float bc2 = 1.f / (1.f - powf(beta2, (float)adam_t));

        vector<float> q = forward(state); // cache forward qua l1/l2/l3
        vector<float> grad_out(q.size(), 0.f);
        // Chỉ lan truyền lỗi cho action đã thực hiện (MSE trên 1 thành phần)
        grad_out[action] = 2.f * (q[action] - target_value);
        float lam = ewc_enabled ? ewc_lambda : 0.f;
        auto d2 = l3.backward(grad_out, false, lr, beta1, beta2, eps, bc1, bc2, lam);
        auto d1 = l2.backward(d2, true, lr, beta1, beta2, eps, bc1, bc2, lam);
        l1.backward(d1, true, lr, beta1, beta2, eps, bc1, bc2, lam);
    }

    // train_batch: định nghĩa ngoài lớp sau struct Transition (cần kiểu đầy đủ)
    void train_batch(const vector<Transition>& minibatch, float gamma,
                     QNetwork& target_net, float lr);

    void copy_from(const QNetwork& src) {
        l1.W = src.l1.W; l1.b = src.l1.b;
        l2.W = src.l2.W; l2.b = src.l2.b;
        l3.W = src.l3.W; l3.b = src.l3.b;
    }

    // ── [EWC] Chốt điểm neo + tính Fisher information trên tập "elite" ───────
    // Gọi TRƯỚC khi finetune trên dữ liệu mới. Chạy forward/backward như bình
    // thường trên từng transition elite để lấy gradient, nhưng KHÔNG cập nhật
    // trọng số — chỉ dùng gradient đó (bình phương) làm ước lượng Fisher.
    // target_net dùng để tính Bellman target giống hệt vòng train chính, để
    // Fisher phản ánh đúng "trọng số nào quan trọng cho Q-value cũ".
    // Định nghĩa đầy đủ đặt SAU struct Transition (§3), vì cần kiểu hoàn chỉnh
    // để duyệt qua các trường tr.s/tr.a/tr.r/tr.s2/tr.done.
    void ewc_consolidate(const vector<Transition>& elite_samples, QNetwork& target_net, float gamma);

    bool save(const string& path) const {
        ofstream f(path, ios::binary);
        if (!f) return false;
        auto write_layer = [&](const DenseLayer& l) {
            f.write((char*)&l.in_dim, sizeof(int));
            f.write((char*)&l.out_dim, sizeof(int));
            f.write((char*)l.W.data(), l.W.size() * sizeof(float));
            f.write((char*)l.b.data(), l.b.size() * sizeof(float));
        };
        const char magic[8] = {'V','D','5','D','Q','N','0','1'};
        f.write(magic, 8);
        write_layer(l1); write_layer(l2); write_layer(l3);
        return true;
    }

    bool load(const string& path) {
        ifstream f(path, ios::binary);
        if (!f) return false;
        char magic[8];
        f.read(magic, 8);
        if (strncmp(magic, "VD5DQN01", 8) != 0) return false;
        auto read_layer = [&](DenseLayer& l) {
            int in_d, out_d;
            f.read((char*)&in_d, sizeof(int));
            f.read((char*)&out_d, sizeof(int));
            if (in_d != l.in_dim || out_d != l.out_dim) throw runtime_error("Kích thước layer không khớp model");
            f.read((char*)l.W.data(), l.W.size() * sizeof(float));
            f.read((char*)l.b.data(), l.b.size() * sizeof(float));
        };
        read_layer(l1); read_layer(l2); read_layer(l3);
        return true;
    }

    // load_auto: đọc in_dim/out_dim của từng layer từ file trước, dựng mạng
    // đúng kích thước, sau đó nạp trọng số. expected_hidden=-1 → không cảnh báo.
    bool load_auto(const string& path, int expected_hidden = -1) {
        ifstream f(path, ios::binary);
        if (!f) return false;
        char magic[8];
        f.read(magic, 8);
        if (strncmp(magic, "VD5DQN01", 8) != 0) return false;
        // Bước 1: đọc 3 cặp (in_d, out_d), skip weights
        struct LD { int in_d, out_d; };
        LD dims[3];
        for (int i = 0; i < 3; i++) {
            f.read((char*)&dims[i].in_d, sizeof(int));
            f.read((char*)&dims[i].out_d, sizeof(int));
            size_t ws = (size_t)dims[i].in_d * dims[i].out_d * sizeof(float)
                      + (size_t)dims[i].out_d * sizeof(float);
            f.seekg(ws, ios::cur);
        }
        if (!f) return false;
        // Cảnh báo nếu hidden không khớp
        if (expected_hidden > 0 && dims[0].out_d != expected_hidden) {
            cerr << "[CẢNH BÁO] --hidden=" << expected_hidden
                 << " không khớp kích thước trong file (hidden=" << dims[0].out_d
                 << ") — dùng kích thước trong file.\n";
        }
        // Điều chỉnh kích thước layers nếu cần
        auto resize_layer = [](DenseLayer& l, int ni, int no) {
            l.in_dim = ni; l.out_dim = no;
            l.W.resize((size_t)no * ni);
            l.b.resize(no);
            l.mW.assign(l.W.size(), 0.f); l.vW.assign(l.W.size(), 0.f);
            l.mb.assign(no, 0.f);         l.vb.assign(no, 0.f);
            l.W_star.clear(); l.b_star.clear();
            l.W_fisher.clear(); l.b_fisher.clear();
            l.has_anchor = false;
            l.last_input.clear(); l.last_z.clear();
        };
        resize_layer(l1, dims[0].in_d, dims[0].out_d);
        resize_layer(l2, dims[1].in_d, dims[1].out_d);
        resize_layer(l3, dims[2].in_d, dims[2].out_d);
        // Bước 2: quay lại đọc trọng số (không kiểm tra dims vì đã resize đúng)
        f.seekg(8); // sau magic
        auto read_w = [&](DenseLayer& l) {
            int in_d, out_d;
            f.read((char*)&in_d, sizeof(int));
            f.read((char*)&out_d, sizeof(int));
            f.read((char*)l.W.data(), l.W.size() * sizeof(float));
            f.read((char*)l.b.data(), l.b.size() * sizeof(float));
        };
        read_w(l1); read_w(l2); read_w(l3);
        return (bool)f;
    }

    // Định nghĩa trong vd5_capi_clean.cpp (C-API, stack-based inference)
    int forward_inference(const float* s, float* out_q) const;
};

// ════════════════════════════════════════════════════════════════════════════
// §3 — EXPERIENCE REPLAY BUFFER
// ════════════════════════════════════════════════════════════════════════════
struct Transition {
    array<float, STATE_DIM> s, s2;
    int a;
    float r;
    bool done;
    bool truncated = false; // true nếu kết thúc do timeout (max_steps), cần bootstrap
};

struct ReplayBuffer {
    vector<Transition> buf;
    size_t cap, pos = 0;
    mt19937 rng;
    ReplayBuffer(size_t capacity, uint32_t seed) : cap(capacity), rng(seed) { buf.reserve(capacity); }

    void push(const Transition& t) {
        if (buf.size() < cap) buf.push_back(t);
        else buf[pos] = t;
        pos = (pos + 1) % cap;
    }

    vector<Transition> sample(int batch) {
        vector<Transition> out;
        if (buf.empty()) return out;
        uniform_int_distribution<size_t> d(0, buf.size() - 1);
        out.reserve(batch);
        for (int i = 0; i < batch; i++) out.push_back(buf[d(rng)]);
        return out;
    }

    size_t size() const { return buf.size(); }
};

// [EWC] Định nghĩa ngoài lớp — cần Transition đã đầy đủ (tr.s/tr.a/tr.r/tr.s2/tr.done).
// Chạy forward/backward như bình thường trên từng transition elite để lấy
// gradient, nhưng KHÔNG cập nhật trọng số — chỉ dùng bình phương gradient đó
// làm ước lượng Fisher. target_net dùng để tính Bellman target giống hệt vòng
// train chính, để Fisher phản ánh đúng "trọng số nào quan trọng cho Q-value cũ".
void QNetwork::ewc_consolidate(const vector<Transition>& elite_samples, QNetwork& target_net, float gamma) {
    l1.ewc_set_anchor(); l2.ewc_set_anchor(); l3.ewc_set_anchor();
    for (const auto& tr : elite_samples) {
        vector<float> s(tr.s.begin(), tr.s.end());
        vector<float> s2(tr.s2.begin(), tr.s2.end());
        vector<float> q = forward(s); // cache last_input/last_z qua l1/l2/l3
        vector<float> q_next = target_net.forward(s2);
        float max_q_next = *max_element(q_next.begin(), q_next.end());
        float target = tr.r + (tr.done ? 0.f : gamma * max_q_next);
        vector<float> grad_out(q.size(), 0.f);
        grad_out[tr.a] = 2.f * (q[tr.a] - target);
        auto d2 = l3.accumulate_fisher(grad_out, false);
        auto d1 = l2.accumulate_fisher(d2, true);
        l1.accumulate_fisher(d1, true);
    }
    float n = (float)elite_samples.size();
    l1.ewc_finalize(n); l2.ewc_finalize(n); l3.ewc_finalize(n);
    ewc_enabled = !elite_samples.empty();
}

// train_batch: định nghĩa ngoài lớp — cần Transition đầy đủ.
// Cộng dồn gradient qua tất cả mẫu, chia cho batch size, thực hiện MỘT bước Adam.
void QNetwork::train_batch(const vector<Transition>& minibatch, float gamma,
                            QNetwork& target_net, float lr) {
    if (minibatch.empty()) return;
    adam_t++;
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.f/(1.f-powf(beta1,(float)adam_t));
    float bc2 = 1.f/(1.f-powf(beta2,(float)adam_t));
    float lam = ewc_enabled ? ewc_lambda : 0.f;
    l1.zero_grad(); l2.zero_grad(); l3.zero_grad();
    for (const auto& tr : minibatch) {
        vector<float> s2(tr.s2.begin(), tr.s2.end());
        vector<float> q_next = target_net.forward(s2);
        float max_q_next = *max_element(q_next.begin(), q_next.end());
        float target_val = tr.r + ((tr.done && !tr.truncated) ? 0.f : gamma * max_q_next);
        vector<float> s(tr.s.begin(), tr.s.end());
        vector<float> q = forward(s);
        vector<float> grad_out(q.size(), 0.f);
        grad_out[tr.a] = 2.f * (q[tr.a] - target_val);
        auto d2 = l3.backward_accum(grad_out, false);
        auto d1 = l2.backward_accum(d2, true);
        l1.backward_accum(d1, true);
    }
    int n = (int)minibatch.size();
    l1.apply_adam_accumulated(n, lr, beta1, beta2, eps, bc1, bc2, lam);
    l2.apply_adam_accumulated(n, lr, beta1, beta2, eps, bc1, bc2, lam);
    l3.apply_adam_accumulated(n, lr, beta1, beta2, eps, bc1, bc2, lam);
}

// ════════════════════════════════════════════════════════════════════════════
// §3b — ELITE MEMORY: chống catastrophic forgetting khi finetune liên tục
//       Vấn đề: mode_finetune() chỉ nhìn transition trong 1 cửa sổ gần nhất
//       (rolling window phía Python). Sau nhiều trận, model có thể "quên"
//       những bài học quan trọng của các trận trước — điển hình: quên cách
//       né tường/tự cắn đuôi mà nó từng học tốt, vì gần đây toàn transition
//       tầm thường (+0.1/-0.11 di chuyển vặt) lấn át.
//       Giải pháp: một file CSV riêng, TÁCH BIỆT khỏi rolling window, chỉ
//       lưu các transition "đáng nhớ" — ăn mồi (r>=1) hoặc kết thúc ván
//       (done=true, thường là chết) — và được TRỘN vào mỗi lần finetune,
//       không bị cửa sổ gần nhất che khuất. Định dạng dòng giống hệt CSV
//       transitions thường (s,a,r,s2,done) để tái dùng toàn bộ code parse.
// ════════════════════════════════════════════════════════════════════════════
vector<Transition> load_transitions_csv(const string& path) {
    vector<Transition> out;
    ifstream f(path);
    if (!f) return out;
    string line;
    while (getline(f, line)) {
        if (line.empty()) continue;
        stringstream ss(line);
        string tok;
        vector<float> vals;
        vals.reserve(STATE_DIM * 2 + 3);
        while (getline(ss, tok, ',')) {
            try { vals.push_back(stof(tok)); } catch (...) { vals.clear(); break; }
        }
        if ((int)vals.size() != STATE_DIM * 2 + 3) continue; // bỏ dòng lỗi/hỏng, không crash
        Transition t;
        int p = 0;
        for (int i = 0; i < STATE_DIM; i++) t.s[i] = vals[p++];
        t.a = (int)vals[p++];
        t.r = vals[p++];
        for (int i = 0; i < STATE_DIM; i++) t.s2[i] = vals[p++];
        t.done = vals[p++] > 0.5f;
        if (t.a < 0 || t.a >= N_ACTIONS) continue;
        out.push_back(t);
    }
    return out;
}

void write_transitions_csv(const string& path, const vector<Transition>& data) {
    ofstream f(path, ios::trunc);
    if (!f) return;
    f << fixed << setprecision(6);
    for (auto& t : data) {
        for (int i = 0; i < STATE_DIM; i++) f << t.s[i] << ",";
        f << t.a << "," << t.r << ",";
        for (int i = 0; i < STATE_DIM; i++) f << t.s2[i] << ",";
        f << (t.done ? 1 : 0) << "\n";
    }
}

// Lọc ra các transition "đáng nhớ dài hạn": ăn mồi hoặc kết thúc ván.
// Cố tình BỎ QUA transition di chuyển vặt (+0.1/-0.11) vì chúng chiếm đa số
// và không phải loại kiến thức dễ mất — cái dễ mất là phản xạ với tình huống
// hiếm (mồi, chết), nên chỉ elite hoá đúng nhóm này.
vector<Transition> select_memorable(const vector<Transition>& data) {
    vector<Transition> out;
    for (auto& t : data) if (t.r >= 1.0f || t.done) out.push_back(t);
    return out;
}

// Trộn elite buffer cũ với batch transition "đáng nhớ" mới, cap kích thước,
// ưu tiên giữ đa dạng bằng cách random-evict thay vì chỉ cắt đuôi theo thời
// gian (tránh việc elite buffer chỉ còn toàn transition rất gần đây).
void update_elite_buffer(const string& elite_path, const vector<Transition>& new_data,
                          size_t cap, mt19937& rng) {
    vector<Transition> elite = load_transitions_csv(elite_path);
    vector<Transition> memorable = select_memorable(new_data);
    for (auto& t : memorable) elite.push_back(t);
    if (elite.size() > cap) {
        shuffle(elite.begin(), elite.end(), rng);
        elite.resize(cap);
    }
    write_transitions_csv(elite_path, elite);
}

// ════════════════════════════════════════════════════════════════════════════
// §4 — BASELINE POLICIES (dùng cho eval, để chứng minh DQN học được gì đó thật)
// ════════════════════════════════════════════════════════════════════════════
int policy_random(SnakeEnv& env, mt19937& rng) {
    auto safe = env.safe_actions();
    if (safe.empty()) return 0; // chết chắc, action bất kỳ
    uniform_int_distribution<int> d(0, (int)safe.size() - 1);
    return safe[d(rng)];
}

// Greedy có flood-fill: chọn hành động an toàn tối đa hoá (không gian trống - khoảng cách mồi)
int policy_greedy_flood(SnakeEnv& env) {
    auto safe = env.safe_actions();
    if (safe.empty()) return 0;
    Pos hd = env.snake.front();
    int best_a = safe[0];
    float best_score = -1e9f;
    for (int a : safe) {
        Pos nx{hd.r + DELTA[a].r, hd.c + DELTA[a].c};
        int space = env.flood_fill(nx);
        Pos fd = env.nearest_food(hd);
        float dist = fabs(float(fd.r - nx.r)) + fabs(float(fd.c - nx.c));
        float score = space * 2.f - dist;
        if (score > best_score) { best_score = score; best_a = a; }
    }
    return best_a;
}

int policy_dqn(QNetwork& net, const array<float, STATE_DIM>& state, const vector<int>& safe) {
    vector<float> s(state.begin(), state.end());
    vector<float> q = net.forward(s);
    if (safe.empty()) return 0;
    int best_a = safe[0];
    float best_q = -1e9f;
    for (int a : safe) if (q[a] > best_q) { best_q = q[a]; best_a = a; }
    return best_a;
}

// [FIX-BLIND-SPOT] argmax KHÔNG lọc qua safe_actions() — dùng để thỉnh
// thoảng (unmask_prob) để mạng tự chọn hành động, kể cả hành động nguy
// hiểm, và thực sự NHẬN reward -10 nếu sai. Trước đây policy_dqn() luôn bị
// giới hạn trong `safe` (tính từ trạng thái bàn thật, không phải từ Q-value
// mạng dự đoán) — nghĩa là Q(s, hành_động_nguy_hiểm) gần như không bao giờ
// được cập nhật bằng trải nghiệm thật, chỉ dựa vào 4 cờ nguy hiểm đã có sẵn
// trong state. Cho mạng tự chọn (và tự trả giá) một tỉ lệ nhỏ giúp nó thực
// sự "biết" hậu quả, thay vì chỉ dựa hoàn toàn vào lưới an toàn bên ngoài.
int policy_dqn_unmasked(QNetwork& net, const array<float, STATE_DIM>& state) {
    vector<float> s(state.begin(), state.end());
    vector<float> q = net.forward(s);
    int best_a = 0;
    for (int a = 1; a < N_ACTIONS; a++) if (q[a] > q[best_a]) best_a = a;
    return best_a;
}

// [MULTI-LEARNER] Công thức reward y hệt SnakeEnv::step(), tách ra thành hàm
// tự do để tính được cho BẤT KỲ agent nào sau khi step_all() đã chạy — cần
// thiết để nhiều slot ML (self-play, cùng 1 policy_net) học chung 1 lượt mô
// phỏng thay vì chỉ ego (index 0) như trước.
float reward_for_agent(SnakeEnv& env, int agent, int dist_before, int space_before,
                        const array<bool, N_AGENTS>& ate, const array<bool, N_AGENTS>& died,
                        const array<int, N_AGENTS>& killer, bool& done_out,
                        const array<DeathReason, N_AGENTS>* dreasons = nullptr) {
    int kills = 0;
    for (int j = 0; j < N_AGENTS; j++) if (died[j] && killer[j] == agent) kills++;

    if (died[agent]) {
        done_out = true;
        float death_penalty = 10.f;
        if (dreasons) {
            switch ((*dreasons)[agent]) {
                case DR_SELF: death_penalty = 20.f; break;
                case DR_WALL: death_penalty = 15.f; break;
                case DR_HEAD: death_penalty =  8.f; break;
                default:      death_penalty = 10.f; break;
            }
        }
        return -death_penalty + 25.f * kills;
    }
    float reward = ate[agent] ? 15.f : -0.11f;
    reward += 25.f * kills;
    if (!ate[agent]) {
        Pos hd_after = env.snakes[agent].front();
        Pos food_after = env.nearest_food(hd_after);
        int dist_after = abs(food_after.r - hd_after.r) + abs(food_after.c - hd_after.c);
        reward += (dist_after < dist_before) ? 0.15f : -0.05f;
        int space_after = env.flood_fill_for(agent, hd_after);
        if (space_after < space_before)
            reward -= env.space_penalty * (space_before - space_after) / (float)max(1, space_before);
        else
            reward += env.space_bonus;
        // length lead bonus
        int my_len = (int)env.snakes[agent].size();
        for (int j = 0; j < N_AGENTS; j++)
            if (!env.snakes[j].empty() && j != agent && (int)env.snakes[j].size() < my_len)
                reward += 0.1f;
        // lì một chỗ penalty
        if (env.steps_since_food[agent] > 60 && space_before > 50)
            reward -= 0.5f;
    }
    int n_alive = 0;
    for (int i = 0; i < N_AGENTS; i++) if (!env.snakes[i].empty()) n_alive++;
    done_out = false;
    if (n_alive <= 1) { reward += 100.f; done_out = true; }
    else if (env.steps_taken >= env.max_steps) { reward += 20.f; done_out = true; }
    return reward;
}

// [MULTI-LEARNER] pick_learner_action: gộp lại logic chọn hành động (epsilon
// -greedy + unmask_prob) từng dùng inline trong mode_train, giờ dùng chung
// cho từng learner trong vòng lặp nhiều-slot.
int pick_learner_action(QNetwork& net, const array<float, STATE_DIM>& state,
                         const vector<int>& safe, float eps, float unmask_prob, mt19937& rng) {
    if (safe.empty()) return 0;
    uniform_real_distribution<float> u(0.f, 1.f);
    if (u(rng) < eps) {
        uniform_int_distribution<int> d(0, (int)safe.size() - 1);
        return safe[d(rng)];
    }
    if (unmask_prob > 0.f && u(rng) < unmask_prob) return policy_dqn_unmasked(net, state);
    return policy_dqn(net, state, safe);
}

// [FIX-BEST-CHECKPOINT] Đánh giá chính sách hiện tại theo kiểu GREEDY tuyệt
// đối (không epsilon, không unmask_prob — dùng đúng cách sẽ chơi lúc đấu
// thật) trên vài chục ván MỚI. avg_reward(last200) trong log train vẫn còn
// lẫn nhiễu từ epsilon-exploration + các nước "học kiểu unmask_prob cố ý
// đâm để lấy dữ liệu", nên KHÔNG phản ánh đúng sức mạnh thật của policy tại
// một thời điểm — quick_eval() mới là con số đáng tin để quyết định lưu
// checkpoint nào. n_learners: chấm điểm ĐÚNG chế độ mà model đang được train
// (1 = ego đơn độc vs 11 heuristic; >1 = tự đấu với chính nó ở nhiều slot,
// khớp cách nó sẽ được triển khai thật nếu dùng 1 model cho cả 6 slot ML).
float quick_eval(QNetwork& net, int board, int max_steps, uint32_t seed, int episodes,
                  int n_learners = 1) {
    n_learners = max(1, min(n_learners, N_AGENTS));
    double total = 0.0;
    for (int ep = 0; ep < episodes; ep++) {
        SnakeEnv e(board, max_steps, seed + (uint32_t)ep + 1);
        array<double, N_AGENTS> ep_r{};
        array<bool, N_AGENTS> alive_learner{};
        for (int i = 0; i < n_learners; i++) alive_learner[i] = true;

        while (true) {
            bool any_alive = false;
            for (int i = 0; i < n_learners; i++)
                if (alive_learner[i] && !e.snakes[i].empty()) any_alive = true;
            if (!any_alive || e.steps_taken >= e.max_steps) break;

            array<int, N_AGENTS> actions{};
            array<int, N_AGENTS> dist_before{}, space_before{};
            for (int i = 0; i < N_AGENTS; i++) {
                if (e.snakes[i].empty()) { actions[i] = -1; continue; }
                if (i < n_learners) {
                    auto s = e.encode_state_for(i);
                    auto safe = e.safe_actions_for(i);
                    Pos hd = e.snakes[i].front();
                    Pos fd = e.nearest_food(hd);
                    dist_before[i] = abs(fd.r - hd.r) + abs(fd.c - hd.c);
                    space_before[i] = e.flood_fill_for(i, hd);
                    actions[i] = safe.empty() ? 0 : policy_dqn(net, s, safe);
                } else {
                    actions[i] = e.heuristic_move(i);
                }
            }
            array<bool, N_AGENTS> ate{}, died{};
            array<int, N_AGENTS> killer{};
            e.step_all(actions, ate, died, killer); // quick_eval: no dreasons needed

            for (int i = 0; i < n_learners; i++) {
                if (!alive_learner[i]) continue;
                bool done_i;
                float r = reward_for_agent(e, i, dist_before[i], space_before[i], ate, died, killer, done_i, nullptr);
                ep_r[i] += r;
                if (done_i) alive_learner[i] = false;
            }
        }
        double avg_this_ep = 0.0;
        for (int i = 0; i < n_learners; i++) avg_this_ep += ep_r[i];
        total += avg_this_ep / n_learners;
    }
    return (float)(total / max(1, episodes));
}

// ════════════════════════════════════════════════════════════════════════════
// §5 — TRAIN MODE
// ════════════════════════════════════════════════════════════════════════════
void mode_train(int argc, char** argv) {
    int episodes   = get_arg_i(argc, argv, "episodes", 5000);
    int board      = get_arg_i(argc, argv, "board", 20);
    int hidden     = get_arg_i(argc, argv, "hidden", 64);
    float lr       = (float)get_arg_d(argc, argv, "lr", 1e-3);
    float gamma    = (float)get_arg_d(argc, argv, "gamma", 0.95);
    int seed       = get_arg_i(argc, argv, "seed", 42);
    float eps_start = (float)get_arg_d(argc, argv, "eps_start", 1.0);
    float eps_end   = (float)get_arg_d(argc, argv, "eps_end", 0.05);
    int eps_decay_ep = get_arg_i(argc, argv, "eps_decay_episodes", (int)(episodes * 0.6));
    size_t buffer_cap = (size_t)get_arg_i(argc, argv, "buffer", 50000);
    int batch      = get_arg_i(argc, argv, "batch", 64);
    int target_sync = get_arg_i(argc, argv, "target_sync", 500);
    int train_every = get_arg_i(argc, argv, "train_every", 1); // 1 = mỗi bước (chuẩn nhất, chậm nhất)
    int log_every  = get_arg_i(argc, argv, "log_every", 100);
    string out     = get_arg(argc, argv, "out", "model_dqn.bin");
    int max_steps  = get_arg_i(argc, argv, "max_steps", board * board * 3);
    double time_budget_sec = get_arg_d(argc, argv, "time_budget_sec", -1.0); // -1 = không giới hạn

    // [ĐÃ GỠ BỎ] min_start_len/max_start_len/n_obstacles/obstacle_len không
    // còn ý nghĩa — môi trường giờ luôn là 12 rắn thật (khớp battle_final.py
    // STARTS), không còn "vật cản tĩnh" hay random start length. Các cờ CLI
    // tương ứng bị bỏ hẳn để tránh ảo tưởng rằng chúng còn tác dụng.
    float space_penalty = (float)get_arg_d(argc, argv, "space_penalty", 0.15);
    float space_bonus   = (float)get_arg_d(argc, argv, "space_bonus", 0.02);
    // [FIX-BLIND-SPOT] tỉ lệ (trên các bước KHÔNG explore ngẫu nhiên) mà
    // mạng được tự chọn hành động không bị lọc qua safe_actions() — để nó
    // thực sự trải nghiệm hậu quả của hành động sai, không chỉ dựa vào lưới
    // an toàn bên ngoài. 0 = tắt hoàn toàn (hành vi cũ).
    float unmask_prob = (float)get_arg_d(argc, argv, "unmask_prob", 0.05);

    // [MULTI-LEARNER] Số slot ML (index 0..n_learners-1) cùng dùng CHUNG
    // policy_net đang train trong một lượt mô phỏng — tức tự đấu (self-play)
    // với chính bản sao hiện tại của mình, thay vì chỉ 1 ego vs 11 heuristic.
    // Mặc định 6, khớp N_ML=6 trong battle_final.py (agent_a..agent_f).
    // Lợi ích: mỗi bước mô phỏng thu được gấp n_learners lần transition, và
    // "đối thủ" giờ là một chính sách đang học thật thay vì heuristic tĩnh —
    // sát với đấu trường thật hơn. --n_learners=1 = hành vi cũ (1 ego).
    int n_learners = get_arg_i(argc, argv, "n_learners", 6);
    n_learners = max(1, min(n_learners, 11)); // để lại >=1 slot heuristic làm "nhiễu đối kháng"

    // [FIX-BEST-CHECKPOINT] Trước đây train chỉ save() ĐÚNG 1 LẦN, ở episode
    // cuối — nếu đường cong reward vừa dip đúng lúc kết thúc, file .bin nhận
    // được là điểm TỆ NHẤT trên đồ thị, không phải đỉnh cao nhất nó từng đạt.
    // Giờ cứ mỗi eval_every episode, chấm điểm greedy thật (quick_eval) và tự
    // lưu sang out_best nếu đó là điểm tốt nhất từ trước tới giờ.
    int eval_every    = get_arg_i(argc, argv, "eval_every", 500);   // 0 = tắt tính năng này
    int eval_episodes = get_arg_i(argc, argv, "eval_episodes", 30);
    string out_best   = get_arg(argc, argv, "out_best", out + ".best");

    auto t_start = chrono::steady_clock::now();
    auto elapsed_sec = [&]() {
        return chrono::duration<double>(chrono::steady_clock::now() - t_start).count();
    };

    string finetune_from = get_arg(argc, argv, "finetune_from", "");

    mt19937 rng(seed);
    QNetwork policy_net(STATE_DIM, hidden, N_ACTIONS, rng);
    QNetwork target_net(STATE_DIM, hidden, N_ACTIONS, rng);

    if (!finetune_from.empty()) {
        if (policy_net.load_auto(finetune_from, hidden)) {
            cout << "  [finetune_from] Loaded weights từ: " << finetune_from << "\n";
        } else {
            cerr << "  [WARN] Không load được: " << finetune_from << " — bắt đầu fresh\n";
        }
    }
    target_net.copy_from(policy_net);

    ReplayBuffer replay(buffer_cap, seed + 1);
    SnakeEnv env(board, max_steps, seed + 2); // 12 rắn thật, khớp battle_final.py
    env.space_penalty = space_penalty;
    env.space_bonus = space_bonus;

    deque<float> recent_rewards, recent_lengths;
    int global_step = 0;

    cout << fixed << setprecision(3);
    cout << "== VD5-DQN TRAIN (arena-parity, 12 agents) == board=" << board << " hidden=" << hidden
         << " episodes=" << episodes << " gamma=" << gamma << " lr=" << lr << "\n";
    cout << "   [self-play] n_learners=" << n_learners << " slot (index 0.." << (n_learners - 1)
         << ") dùng CHUNG 1 policy_net đang train  |  " << (N_AGENTS - n_learners)
         << " slot còn lại dùng heuristic_move()\n";
    cout << "   unmask_prob=" << unmask_prob
         << "  space_penalty=" << space_penalty << "  space_bonus=" << space_bonus << "\n";

    int completed_episodes = 0;
    float best_eval = -1e18f;
    bool has_best = false;
    for (int ep = 0; ep < episodes; ep++) {
        if (time_budget_sec > 0 && elapsed_sec() > time_budget_sec) {
            cout << "\n⏱  Hết ngân sách thời gian (" << time_budget_sec
                 << "s) sau " << ep << " episode — dừng sớm, lưu model hiện tại.\n";
            cout.flush();
            break;
        }
        env.reset();
        float eps = eps_end + max(0.f, (eps_start - eps_end) * (1.f - float(ep) / max(1, eps_decay_ep)));

        array<double, N_AGENTS> ep_reward_arr{};
        array<int, N_AGENTS> final_len_arr{};
        array<bool, N_AGENTS> learner_alive{};
        for (int i = 0; i < n_learners; i++) { learner_alive[i] = true; final_len_arr[i] = 3; }

        while (true) {
            bool any_alive = false;
            for (int i = 0; i < n_learners; i++)
                if (learner_alive[i] && !env.snakes[i].empty()) any_alive = true;
            if (!any_alive || env.steps_taken >= max_steps) break;

            // 1. chọn hành động: n_learners slot đầu dùng CHUNG policy_net
            //    đang train (self-play), các slot còn lại dùng heuristic.
            array<int, N_AGENTS> actions{};
            array<array<float, STATE_DIM>, N_AGENTS> state_before{};
            array<int, N_AGENTS> dist_before{}, space_before{};
            for (int i = 0; i < N_AGENTS; i++) {
                if (env.snakes[i].empty()) { actions[i] = -1; continue; }
                if (i < n_learners) {
                    state_before[i] = env.encode_state_for(i);
                    auto safe = env.safe_actions_for(i);
                    Pos hd = env.snakes[i].front();
                    Pos fd = env.nearest_food(hd);
                    dist_before[i]  = abs(fd.r - hd.r) + abs(fd.c - hd.c);
                    space_before[i] = env.flood_fill_for(i, hd);
                    actions[i] = pick_learner_action(policy_net, state_before[i], safe, eps, unmask_prob, rng);
                } else {
                    actions[i] = env.heuristic_move(i);
                }
            }

            // 2. tiến 1 bước mô phỏng cho CẢ 12 rắn cùng lúc
            array<bool, N_AGENTS> ate{}, died{};
            array<int, N_AGENTS> killer{};
            array<DeathReason, N_AGENTS> dreasons{};
            env.step_all(actions, ate, died, killer, &dreasons);

            // 3. mỗi learner còn sống trước bước này -> 1 transition riêng,
            //    tất cả đổ chung vào 1 replay buffer / học chung 1 policy_net.
            for (int i = 0; i < n_learners; i++) {
                if (!learner_alive[i]) continue;
                bool done_i;
                float reward = reward_for_agent(env, i, dist_before[i], space_before[i], ate, died, killer, done_i, &dreasons);
                ep_reward_arr[i] += reward;
                final_len_arr[i] = died[i] ? final_len_arr[i] : (int)env.snakes[i].size();

                auto next_state = died[i] ? state_before[i] : env.encode_state_for(i); // done=true -> s2 không dùng để bootstrap

                bool is_truncated = done_i && !died[i] && (env.steps_taken >= max_steps);
                Transition t;
                t.s = state_before[i]; t.s2 = next_state; t.a = actions[i]; t.r = reward; t.done = done_i;
                t.truncated = is_truncated;
                replay.push(t);

                global_step++;
                if (replay.size() >= (size_t)max(batch, 200) && global_step % train_every == 0) {
                    auto mb = replay.sample(batch);
                    policy_net.train_batch(mb, gamma, target_net, lr);
                }
                if (global_step % target_sync == 0) target_net.copy_from(policy_net);

                if (done_i) learner_alive[i] = false;
            }
        }

        double ep_reward_avg = 0.0, ep_len_avg = 0.0;
        for (int i = 0; i < n_learners; i++) { ep_reward_avg += ep_reward_arr[i]; ep_len_avg += final_len_arr[i]; }
        ep_reward_avg /= n_learners; ep_len_avg /= n_learners;

        recent_rewards.push_back((float)ep_reward_avg);
        recent_lengths.push_back((float)ep_len_avg);
        if (recent_rewards.size() > 200) { recent_rewards.pop_front(); recent_lengths.pop_front(); }
        completed_episodes = ep + 1;

        if ((ep + 1) % log_every == 0 || ep == episodes - 1) {
            float avg_r = 0.f, avg_len = 0.f;
            for (float v : recent_rewards) avg_r += v;
            for (float v : recent_lengths) avg_len += v;
            avg_r /= recent_rewards.size();
            avg_len /= recent_lengths.size();
            cout << "ep " << setw(6) << (ep + 1) << "/" << episodes
                 << "  eps=" << setw(5) << eps
                 << "  avg_reward(last" << recent_rewards.size() << ")=" << setw(8) << avg_r
                 << "  avg_len=" << setw(6) << avg_len << "\n";
            cout.flush();
        }

        // [FIX-BEST-CHECKPOINT] Chấm điểm greedy thật định kỳ, KHÔNG dùng
        // avg_reward(lastN) ở trên (nó lẫn nhiễu epsilon/unmask_prob).
        if (eval_every > 0 && (ep + 1) % eval_every == 0) {
            float score = quick_eval(policy_net, board, max_steps,
                                      (uint32_t)(seed + 90000 + ep), eval_episodes, n_learners);
            bool improved = !has_best || score > best_eval;
            cout << "   [eval greedy x" << eval_episodes << "] ep=" << (ep + 1)
                 << "  avg_reward=" << score;
            if (improved) {
                best_eval = score; has_best = true;
                if (policy_net.save(out_best)) {
                    cout << "  -> ĐIỂM TỐT NHẤT TỪ TRƯỚC TỚI GIỜ, đã lưu vào " << out_best;
                }
            } else {
                cout << "  (chưa vượt best=" << best_eval << ")";
            }
            cout << "\n";
            cout.flush();
        }
    }

    if (policy_net.save(out)) {
        cout << "\n✓ Model CUỐI đã lưu: " << out
             << "  (hoàn thành " << completed_episodes << "/" << episodes << " episode, "
             << fixed << setprecision(1) << elapsed_sec() << "s)\n";
    } else {
        cout << "\n✗ Lỗi lưu model tại " << out << "\n";
    }

    // [FIX-BEST-CHECKPOINT] Model CUỐI không đảm bảo là model TỐT NHẤT nếu
    // đường cong vừa dip lúc gần kết thúc — dưới đây là điểm greedy thật đo
    // được dọc đường train, dùng để bạn tự quyết đúng câu hỏi "nên lấy lần
    // nào" thay vì đoán qua hình dạng đồ thị.
    if (has_best) {
        cout << "📌 Checkpoint TỐT NHẤT trong lúc train: " << out_best
             << "  (avg_reward=" << best_eval << ", đo greedy trên " << eval_episodes
             << " ván mỗi lần eval)\n"
             << "   Nếu đường cong log của bạn kết thúc bằng dip, RẤT có thể " << out_best
             << " tốt hơn " << out << ".\n"
             << "   So trực tiếp trước khi đưa vào trận thật:\n"
             << "     ./vd5_dqn eval " << out_best << " --board=" << board << " --hidden=" << hidden
             << " --episodes=200\n"
             << "     ./vd5_dqn eval " << out      << " --board=" << board << " --hidden=" << hidden
             << " --episodes=200\n"
             << "   Model nào có avg_reward/avg_length cao hơn ở đây (không phải nhìn đồ thị train) mới là bản nên dùng.\n";
    }
}

// ════════════════════════════════════════════════════════════════════════════
// §5b — FINETUNE MODE — học tiếp từ transition THẬT lấy từ ván đấu multi-agent
//       (không phải self-play mô phỏng trong SnakeEnv như mode_train).
//       Input: file CSV mỗi dòng = 15 float (s), action, reward, 15 float (s2), done
//       Được sinh ra bởi battle10_2*.py khi agent chơi thật (ăn mồi/né/chết).
// ════════════════════════════════════════════════════════════════════════════
void mode_finetune(int argc, char** argv) {
    if (argc < 4) {
        cerr << "usage: vd5_dqn finetune <model.bin> <transitions.csv> "
                "[--out=path] [--hidden=32] [--epochs=3] [--lr=5e-4] [--gamma=0.95] "
                "[--replay=elite.csv] [--replay_ratio=0.3] [--replay_cap=3000] "
                "[--ewc_lambda=0]\n"
                "  --ewc_lambda>0 : bật EWC (Elastic Weight Consolidation) — phạt trọng số\n"
                "                   trôi xa khỏi giá trị cũ, tỉ lệ theo mức độ quan trọng\n"
                "                   (Fisher) đo trên chính tập --replay. =0 (mặc định) thì\n"
                "                   hành vi finetune giữ NGUYÊN như trước, không đổi gì.\n";
        return;
    }
    string model_path = argv[2];
    string data_path  = argv[3];
    string out    = get_arg(argc, argv, "out", model_path);
    int hidden    = get_arg_i(argc, argv, "hidden", 32);
    float lr      = (float)get_arg_d(argc, argv, "lr", 5e-4);
    float gamma   = (float)get_arg_d(argc, argv, "gamma", 0.95);
    int epochs    = get_arg_i(argc, argv, "epochs", 3);
    // [MEMORY] elite replay: file riêng lưu transition "đáng nhớ" (ăn mồi/chết),
    // sống lâu hơn rolling window phía Python, chống catastrophic forgetting.
    string replay_path = get_arg(argc, argv, "replay", "");
    float replay_ratio = (float)get_arg_d(argc, argv, "replay_ratio", 0.3);
    size_t replay_cap  = (size_t)get_arg_i(argc, argv, "replay_cap", 3000);
    // [EWC] mặc định 0 = tắt hẳn, không ảnh hưởng pipeline cũ của bro.
    float ewc_lambda = (float)get_arg_d(argc, argv, "ewc_lambda", 0.0);

    mt19937 rng(1234);
    QNetwork policy_net(STATE_DIM, hidden, N_ACTIONS, rng);
    if (!policy_net.load_auto(model_path, hidden)) {
        cerr << "không load được model: " << model_path
             << " (kiểm tra --hidden có khớp lúc train không)\n";
        return;
    }
    QNetwork target_net(STATE_DIM, policy_net.l1.out_dim, N_ACTIONS, rng);
    target_net.copy_from(policy_net);

    vector<Transition> data = load_transitions_csv(data_path);
    if (data.empty()) {
        cerr << "không có transition hợp lệ trong " << data_path << "\n";
        return;
    }

    // [MEMORY] Trộn thêm mẫu từ elite buffer vào tập train của MỌI epoch, để
    // những bài học cũ (ăn mồi, né chết) luôn hiện diện, không bị lấn át bởi
    // dữ liệu mới. Không trộn 100% elite (tránh model chỉ học lại quá khứ,
    // không thích nghi tình huống mới) — mặc định 30% kích thước data mới.
    vector<Transition> elite;
    if (!replay_path.empty()) {
        elite = load_transitions_csv(replay_path);
        if (!elite.empty()) {
            size_t take = min(elite.size(), (size_t)(data.size() * replay_ratio));
            if (take > 0) {
                mt19937 pick_rng(4242);
                shuffle(elite.begin(), elite.end(), pick_rng);
                data.insert(data.end(), elite.begin(), elite.begin() + take);
            }
        }
    }

    // [EWC] Nếu bật (--ewc_lambda>0) và có elite buffer: chốt trọng số hiện tại
    // làm "điểm neo", đo Fisher information trên chính tập elite (transition
    // đáng nhớ nhất, đã lọc sẵn ở update_elite_buffer), rồi khoá các trọng số
    // quan trọng lại trong lúc train tiếp bên dưới. Nếu không có elite (lần
    // finetune đầu tiên, chưa có gì để "nhớ"), tự động bỏ qua — không lỗi.
    if (ewc_lambda > 0.f) {
        if (!elite.empty()) {
            policy_net.ewc_lambda = ewc_lambda;
            policy_net.ewc_consolidate(elite, target_net, gamma);
            cout << "[EWC] Đã chốt " << elite.size() << " transition elite làm điểm neo, "
                 << "lambda=" << ewc_lambda << "\n";
        } else {
            cout << "[EWC] Bỏ qua: chưa có --replay hoặc elite buffer rỗng "
                    "(chưa có gì để chống quên).\n";
        }
    }

    mt19937 shuf_rng(999);
    int global_step = 0;
    int ft_batch = get_arg_i(argc, argv, "batch", 32);
    for (int ep = 0; ep < epochs; ep++) {
        shuffle(data.begin(), data.end(), shuf_rng);
        for (size_t start = 0; start < data.size(); start += ft_batch) {
            size_t end = min(start + (size_t)ft_batch, data.size());
            vector<Transition> mb(data.begin() + start, data.begin() + end);
            policy_net.train_batch(mb, gamma, target_net, lr);
            global_step++;
            if (global_step % 200 == 0) target_net.copy_from(policy_net);
        }
    }
    target_net.copy_from(policy_net);

    if (policy_net.save(out)) {
        cout << "✓ Model đã cập nhật (finetune): " << out
             << "  (" << data.size() << " transitions thật [gồm " << elite.size()
             << " elite có sẵn], " << epochs << " epoch)\n";
    } else {
        cout << "✗ Lỗi lưu model tại " << out << "\n";
        return;
    }

    // [MEMORY] Cập nhật elite buffer SAU khi train xong, dùng data gốc từ
    // trận này (chưa gồm phần elite vừa trộn, tránh nhân bản dồn tích).
    if (!replay_path.empty()) {
        vector<Transition> fresh = load_transitions_csv(data_path);
        mt19937 evict_rng(7777);
        update_elite_buffer(replay_path, fresh, replay_cap, evict_rng);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// §5c — DUEL MODE — đấu 2 model trực tiếp trong đúng đấu trường 12-rắn thật
//       (SnakeEnv::step_all), dùng bởi league_trainer.py (League.evaluate_
//       challenger) để quyết định có promote challenger vào pool hay không.
//       --split=K: K slot đầu (0..K-1) và (N_AGENTS-K) slot còn lại (K..11)
//       thuộc 2 phe khác nhau; MỖI slot đều do 1 trong 2 model điều khiển —
//       không còn slot heuristic nào (khớp cách league_trainer gọi
//       --split=6 → đúng 6 vs 6, phủ hết 12 agent).
//       Vì STARTS (vị trí xuất phát) không đối xứng tuyệt đối giữa 2 nửa,
//       ván lẻ (ep lẻ) ĐẢO phe giữa 2 nửa slot để triệt tiêu thiên lệch vị
//       trí xuất phát — mỗi model luân phiên chơi ở cả 2 cụm vị trí.
//       Thắng/thua mỗi ván: nhiều "sống sót" hơn (số slot phe mình còn sống
//       lúc kết thúc ván) thắng; hoà sống sót → tổng chiều dài cao hơn
//       thắng; hoà tuyệt đối → 0.5 điểm mỗi bên. In ra CHALLENGER_WINRATE=
//       để league_trainer.py parse bằng regex (_WINRATE_RE).
// ════════════════════════════════════════════════════════════════════════════
void mode_duel(int argc, char** argv) {
    if (argc < 4) {
        cerr << "usage: vd5_dqn duel <model_doi_thu.bin> <model_challenger.bin> "
                "[--episodes=40] [--board=20] [--hidden=32] [--split=6] "
                "[--seed=555] [--max_steps=<board*board*3>]\n";
        return;
    }
    string opp_path = argv[2];
    string chal_path = argv[3];
    int episodes  = get_arg_i(argc, argv, "episodes", 200);
    int board     = get_arg_i(argc, argv, "board", 20);
    int hidden    = get_arg_i(argc, argv, "hidden", 32);
    int split     = get_arg_i(argc, argv, "split", 6);
    split = max(1, min(split, N_AGENTS - 1));
    int max_steps = get_arg_i(argc, argv, "max_steps", board * board * 3);
    uint32_t seed = (uint32_t)get_arg_i(argc, argv, "seed", 555);

    mt19937 net_rng(0);
    QNetwork net_opp(STATE_DIM, hidden, N_ACTIONS, net_rng);
    if (!net_opp.load_auto(opp_path, hidden)) {
        cerr << "không load được model đối thủ: " << opp_path
             << " (kiểm tra --hidden có khớp lúc train không)\n";
        return;
    }
    QNetwork net_chal(STATE_DIM, hidden, N_ACTIONS, net_rng);
    if (!net_chal.load_auto(chal_path, hidden)) {
        cerr << "không load được model challenger: " << chal_path
             << " (kiểm tra --hidden có khớp lúc train không)\n";
        return;
    }

    cout << fixed << setprecision(3);
    cout << "== DUEL (arena-parity, 12 agents, " << split << "v" << (N_AGENTS - split)
         << ") == episodes=" << episodes << " board=" << board << " hidden=" << hidden << "\n";
    cout << "   opponent=" << opp_path << "\n   challenger=" << chal_path << "\n\n";

    double challenger_wins = 0.0;
    double total_chal_reward = 0.0, total_opp_reward = 0.0;
    double total_chal_len = 0.0, total_opp_len = 0.0;
    int n_opp_slots = N_AGENTS - split;

    for (int ep = 0; ep < episodes; ep++) {
        bool swap = (ep % 2) == 1; // đảo phe giữa 2 cụm slot để công bằng vị trí xuất phát
        array<bool, N_AGENTS> is_chal{};
        for (int i = 0; i < N_AGENTS; i++) {
            bool first_half = i < split;
            is_chal[i] = swap ? !first_half : first_half;
        }

        SnakeEnv env(board, max_steps, seed + (uint32_t)ep * 97u + 1u);
        array<double, N_AGENTS> ep_reward{};
        array<int, N_AGENTS> final_len{};
        array<bool, N_AGENTS> learner_alive{};
        for (int i = 0; i < N_AGENTS; i++) { learner_alive[i] = true; final_len[i] = 3; }

        while (true) {
            bool any_alive = false;
            for (int i = 0; i < N_AGENTS; i++)
                if (learner_alive[i] && !env.snakes[i].empty()) any_alive = true;
            if (!any_alive || env.steps_taken >= max_steps) break;

            array<int, N_AGENTS> actions{};
            array<int, N_AGENTS> dist_before{}, space_before{};
            for (int i = 0; i < N_AGENTS; i++) {
                if (env.snakes[i].empty()) { actions[i] = -1; continue; }
                auto s = env.encode_state_for(i);
                auto safe = env.safe_actions_for(i);
                Pos hd = env.snakes[i].front();
                Pos fd = env.nearest_food(hd);
                dist_before[i]  = abs(fd.r - hd.r) + abs(fd.c - hd.c);
                space_before[i] = env.flood_fill_for(i, hd);
                QNetwork& net = is_chal[i] ? net_chal : net_opp;
                actions[i] = safe.empty() ? 0 : policy_dqn(net, s, safe);
            }
            array<bool, N_AGENTS> ate{}, died{};
            array<int, N_AGENTS> killer{};
            env.step_all(actions, ate, died, killer); // duel mode: no dreasons

            for (int i = 0; i < N_AGENTS; i++) {
                if (!learner_alive[i]) continue;
                bool done_i;
                float r = reward_for_agent(env, i, dist_before[i], space_before[i], ate, died, killer, done_i, nullptr);
                ep_reward[i] += r;
                if (!died[i]) final_len[i] = (int)env.snakes[i].size();
                if (done_i) learner_alive[i] = false;
            }
        }

        double chal_reward = 0, opp_reward = 0, chal_len = 0, opp_len = 0;
        int chal_survivors = 0, opp_survivors = 0;
        for (int i = 0; i < N_AGENTS; i++) {
            if (is_chal[i]) {
                chal_reward += ep_reward[i]; chal_len += final_len[i];
                if (!env.snakes[i].empty()) chal_survivors++;
            } else {
                opp_reward += ep_reward[i]; opp_len += final_len[i];
                if (!env.snakes[i].empty()) opp_survivors++;
            }
        }
        total_chal_reward += chal_reward; total_opp_reward += opp_reward;
        total_chal_len += chal_len; total_opp_len += opp_len;

        double win_score;
        if (chal_survivors != opp_survivors) win_score = (chal_survivors > opp_survivors) ? 1.0 : 0.0;
        else if (chal_len != opp_len) win_score = (chal_len > opp_len) ? 1.0 : 0.0;
        else win_score = 0.5;
        challenger_wins += win_score;

        cout << "  [ep " << setw(3) << ep << "]" << (swap ? " (swap)" : "       ")
             << " chal_survivors=" << chal_survivors << "/" << split
             << " opp_survivors=" << opp_survivors << "/" << n_opp_slots
             << "  chal_avg_len=" << setprecision(1) << (chal_len / max(1, split))
             << " opp_avg_len=" << (opp_len / max(1, n_opp_slots))
             << " -> " << (win_score == 1.0 ? "CHALLENGER" : (win_score == 0.0 ? "OPPONENT" : "DRAW")) << "\n";
    }

    double winrate = challenger_wins / max(1, episodes);
    cout << "\n== DUEL KẾT QUẢ ==\n";
    cout << fixed << setprecision(4);
    cout << "challenger_avg_reward=" << (total_chal_reward / episodes)
         << "  opp_avg_reward=" << (total_opp_reward / episodes) << "\n";
    cout << "challenger_avg_len=" << (total_chal_len / (episodes * (double)split))
         << "  opp_avg_len=" << (total_opp_len / (episodes * (double)n_opp_slots)) << "\n";
    // Dòng này BẮT BUỘC giữ đúng định dạng — league_trainer.py parse bằng
    // regex CHALLENGER_WINRATE=([\d.]+) (xem _WINRATE_RE).
    cout << "CHALLENGER_WINRATE=" << winrate << "\n";
    // Wilson 95% lower bound (z=1.96)
    int n_ep = max(1, episodes);
    double z = 1.96, phat = winrate, z2 = z*z;
    double num = phat + z2/(2*n_ep) - z*sqrt(phat*(1-phat)/n_ep + z2/(4.0*n_ep*n_ep));
    double den = 1 + z2/n_ep;
    double wilson_lo = num / den;
    cout << "CHALLENGER_WILSON_LO=" << fixed << setprecision(4) << wilson_lo << "\n";
    cout << "PROMOTE=" << (wilson_lo > 0.5 ? 1 : 0) << "\n";
}

// ════════════════════════════════════════════════════════════════════════════
// §6 — INFER MODE (tích hợp trực tiếp thay cho `vd5 gen`)
// ════════════════════════════════════════════════════════════════════════════
void mode_infer(int argc, char** argv) {
    if (argc < 3) { cerr << "usage: vd5_dqn infer <model.bin> --state=\"f1,f2,...,f15\"\n"; return; }
    string model_path = argv[2];
    int hidden = get_arg_i(argc, argv, "hidden", 64);
    string state_str = get_arg(argc, argv, "state", "");
    if (state_str.empty()) { cerr << "thiếu --state\n"; return; }

    mt19937 rng(0);
    QNetwork net(STATE_DIM, hidden, N_ACTIONS, rng);
    if (!net.load_auto(model_path, hidden)) { cerr << "không load được model: " << model_path << "\n"; return; }

    vector<float> state;
    stringstream ss(state_str);
    string tok;
    while (getline(ss, tok, ',')) state.push_back(stof(tok));
    if ((int)state.size() != STATE_DIM) {
        cerr << "state phải có " << STATE_DIM << " giá trị, nhận được " << state.size() << "\n";
        return;
    }

    vector<float> q = net.forward(state);
    int best_a = 0;
    for (int a = 1; a < N_ACTIONS; a++) if (q[a] > q[best_a]) best_a = a;
    cout << "action:" << ACTION_CHAR[best_a] << " q:";
    for (int a = 0; a < N_ACTIONS; a++) cout << ACTION_CHAR[a] << "=" << q[a] << (a < 3 ? "," : "\n");
}

// ════════════════════════════════════════════════════════════════════════════
// §7 — EVAL MODE (so sánh DQN vs baseline — bằng chứng đo được, không phải claim)
// ════════════════════════════════════════════════════════════════════════════
void run_eval_policy(const string& name, int episodes, int board, int max_steps, uint32_t seed,
                      function<int(SnakeEnv&, mt19937&)> pick_action) {
    mt19937 rng(seed);
    double total_reward = 0, total_len = 0;
    int wins_over_20 = 0; // số ván đạt chiều dài >= 20 (mốc tham chiếu, board 20x20)
    for (int ep = 0; ep < episodes; ep++) {
        SnakeEnv env(board, max_steps, seed + ep + 1); // 12 rắn thật, khớp battle_final.py
        float ep_reward = 0.f;
        while (env.alive) {
            int a = pick_action(env, rng);
            auto [r, done] = env.step(a);
            ep_reward += r;
            if (done) break;
        }
        total_reward += ep_reward;
        total_len += (double)env.last_len;
        if (env.last_len >= 20) wins_over_20++;
    }
    cout << setw(18) << left << name
         << "avg_reward=" << setw(10) << right << fixed << setprecision(2) << (total_reward / episodes)
         << "  avg_length=" << setw(8) << (total_len / episodes)
         << "  ep>=len20=" << wins_over_20 << "/" << episodes << "\n";
}

// run_eval_policy_multi: eval với n_learners > 1 (multi-agent loop khớp quick_eval)
void run_eval_policy_multi(const string& name, int episodes, int board, int max_steps,
                            uint32_t seed, int n_learners,
                            function<int(SnakeEnv&, int, mt19937&)> pick_for_agent) {
    n_learners = max(1, min(n_learners, N_AGENTS));
    double total_reward = 0, total_len = 0;
    int wins_over_20 = 0;
    mt19937 rng(seed);
    for (int ep = 0; ep < episodes; ep++) {
        SnakeEnv e(board, max_steps, seed + ep + 1);
        array<double, N_AGENTS> ep_r{};
        array<bool, N_AGENTS> alive_l{};
        array<int, N_AGENTS> last_len_l{};
        for (int i = 0; i < n_learners; i++) { alive_l[i] = true; last_len_l[i] = 3; }
        while (true) {
            bool any = false;
            for (int i = 0; i < n_learners; i++)
                if (alive_l[i] && !e.snakes[i].empty()) any = true;
            if (!any || e.steps_taken >= max_steps) break;
            array<int, N_AGENTS> actions{};
            array<int, N_AGENTS> dist_b{}, space_b{};
            for (int i = 0; i < N_AGENTS; i++) {
                if (e.snakes[i].empty()) { actions[i] = -1; continue; }
                if (i < n_learners) {
                    Pos hd = e.snakes[i].front();
                    Pos fd = e.nearest_food(hd);
                    dist_b[i]  = abs(fd.r-hd.r)+abs(fd.c-hd.c);
                    space_b[i] = e.flood_fill_for(i, hd);
                    actions[i] = pick_for_agent(e, i, rng);
                } else {
                    actions[i] = e.heuristic_move(i);
                }
            }
            array<bool, N_AGENTS> ate{}, died{};
            array<int, N_AGENTS> killer{};
            array<DeathReason, N_AGENTS> dreasons_fb{};
            e.step_all(actions, ate, died, killer, &dreasons_fb);
            for (int i = 0; i < n_learners; i++) {
                if (!alive_l[i]) continue;
                bool done_i;
                float r = reward_for_agent(e, i, dist_b[i], space_b[i], ate, died, killer, done_i, &dreasons_fb);
                ep_r[i] += r;
                if (!died[i]) last_len_l[i] = (int)e.snakes[i].size();
                if (done_i) alive_l[i] = false;
            }
        }
        double avg_r = 0, avg_l = 0;
        for (int i = 0; i < n_learners; i++) { avg_r += ep_r[i]; avg_l += last_len_l[i]; }
        avg_r /= n_learners; avg_l /= n_learners;
        total_reward += avg_r; total_len += avg_l;
        if (avg_l >= 20) wins_over_20++;
    }
    cout << setw(18) << left << name
         << "avg_reward=" << setw(10) << right << fixed << setprecision(2) << (total_reward/episodes)
         << "  avg_length=" << setw(8) << (total_len/episodes)
         << "  ep>=len20=" << wins_over_20 << "/" << episodes << "\n";
}

void mode_eval(int argc, char** argv) {
    if (argc < 3) {
        cerr << "usage: vd5_dqn eval <model.bin> [--episodes=200] [--board=20]\n";
        return;
    }
    string model_path = argv[2];
    int episodes = get_arg_i(argc, argv, "episodes", 200);
    int board    = get_arg_i(argc, argv, "board", 20);
    int hidden   = get_arg_i(argc, argv, "hidden", 64);
    int max_steps = get_arg_i(argc, argv, "max_steps", board * board * 3);
    uint32_t seed = (uint32_t)get_arg_i(argc, argv, "seed", 777);

    mt19937 rng0(0);
    QNetwork net(STATE_DIM, hidden, N_ACTIONS, rng0);
    if (!net.load_auto(model_path, hidden)) { cerr << "không load được model: " << model_path << "\n"; return; }

    int n_learners = get_arg_i(argc, argv, "n_learners", 6);
    n_learners = max(1, min(n_learners, N_AGENTS));
    cout << "== EVAL (arena-parity, 12 agents, n_learners=" << n_learners
         << ") == episodes=" << episodes << " board=" << board << "\n";
    cout << "(so sánh trên cùng seed range để công bằng)\n\n";

    if (n_learners == 1) {
        run_eval_policy("random", episodes, board, max_steps, seed,
            [](SnakeEnv& e, mt19937& r) { return policy_random(e, r); });
        run_eval_policy("greedy_floodfill", episodes, board, max_steps, seed,
            [](SnakeEnv& e, mt19937&) { return policy_greedy_flood(e); });
        run_eval_policy("dqn", episodes, board, max_steps, seed,
            [&](SnakeEnv& e, mt19937&) {
                auto s = e.encode_state();
                auto safe = e.safe_actions();
                return policy_dqn(net, s, safe);
            });
    } else {
        run_eval_policy_multi("random", episodes, board, max_steps, seed, n_learners,
            [](SnakeEnv& e, int i, mt19937& r) {
                auto safe = e.safe_actions_for(i);
                if (safe.empty()) return 0;
                uniform_int_distribution<int> d(0,(int)safe.size()-1);
                return safe[d(r)];
            });
        run_eval_policy_multi("greedy_floodfill", episodes, board, max_steps, seed, n_learners,
            [](SnakeEnv& e, int i, mt19937&) {
                auto safe = e.safe_actions_for(i);
                if (safe.empty()) return 0;
                Pos hd = e.snakes[i].front();
                int best_a = safe[0]; float best_s = -1e9f;
                for (int a : safe) {
                    Pos nx{hd.r+DELTA[a].r, hd.c+DELTA[a].c};
                    int sp = e.flood_fill_for(i, nx);
                    Pos fd = e.nearest_food(hd);
                    float dist = fabs(float(fd.r-nx.r))+fabs(float(fd.c-nx.c));
                    float score = sp*2.f - dist;
                    if (score > best_s) { best_s = score; best_a = a; }
                }
                return best_a;
            });
        run_eval_policy_multi("dqn", episodes, board, max_steps, seed, n_learners,
            [&](SnakeEnv& e, int i, mt19937&) {
                auto s = e.encode_state_for(i);
                auto safe = e.safe_actions_for(i);
                return policy_dqn(net, s, safe);
            });
    }
}

// ════════════════════════════════════════════════════════════════════════════
// §8 — MAIN
// ════════════════════════════════════════════════════════════════════════════
#include "vd5_capi_clean.cpp"

 int main(int argc, char** argv) {
    if (argc < 2) {
        cerr << "usage: vd5_dqn <train|infer|eval|finetune|duel> ...\n";
        return 1;
    }
    string mode = argv[1];
    try {
        if (mode == "train") mode_train(argc, argv);
        else if (mode == "infer") mode_infer(argc, argv);
        else if (mode == "eval") mode_eval(argc, argv);
        else if (mode == "finetune") mode_finetune(argc, argv);
        else if (mode == "duel") mode_duel(argc, argv);
        else { cerr << "mode không hợp lệ: " << mode << "\n"; return 1; }
    } catch (exception& e) {
        cerr << "Lỗi: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
