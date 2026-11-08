// tests/equiv_test.cpp — Kiểm tra tương đương bản cũ vs bản mới (occ grid)
//
// Biên dịch:
//   clang++ -O3 -std=c++17 -march=armv8.4-a -DTEST_OLD equiv_test.cpp -o equiv_old
//   clang++ -O3 -std=c++17 -march=armv8.4-a           equiv_test.cpp -o equiv_new
//
// Kiểm tra:
//   ./equiv_old > old.txt 2>old_speed.txt
//   ./equiv_new > new.txt 2>new_speed.txt
//   diff old.txt new.txt && echo "TƯƠNG ĐƯƠNG" || echo "KHÁC NHAU"
//
// Mỗi bước in ra stdout (để diff):
//   dòng 1: 15 đặc trưng trạng thái (float, cách nhau dấu phẩy)
//   dòng 2: safe_actions (4 bit 0/1 liền nhau)
//   dòng 3: flood_fill 4 hướng (cách nhau dấu phẩy)
//   dòng 4: reward,done
// Tốc độ (steps/s) in ra stderr.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
using namespace std;

static const int STATE_DIM = 15;
static const int N_ACTIONS = 4;
struct Pos { int r, c; bool operator==(const Pos& o) const { return r == o.r && c == o.c; } };
static const array<Pos, 4> DELTA = {{{-1,0},{1,0},{0,-1},{0,1}}};
static const int N_AGENTS  = 12;
static const int MAX_FOODS = 6;

struct SnakeEnv {
    int board;
    int max_steps;
    int steps_taken = 0;
    bool alive = true;
    static const int ego = 0;
    array<deque<Pos>, N_AGENTS> snakes;
    deque<Pos>& snake;
    vector<Pos> foods;
    mt19937 rng;
    int last_len = 3;
    float space_penalty = 0.15f;
    float space_bonus   = 0.02f;

#ifndef TEST_OLD
    uint8_t occ[400];
    void build_occ() {
        memset(occ, 0, sizeof(occ));
        for (int i = 0; i < N_AGENTS; i++)
            for (auto& p : snakes[i])
                occ[p.r * board + p.c]++;
    }
#endif

    static const array<array<Pos,3>, N_AGENTS>& starts() {
        static const array<array<Pos,3>, N_AGENTS> S = {{
            {{{1,1},{1,2},{1,3}}},       {{{1,17},{1,16},{1,15}}},
            {{{10,1},{10,2},{10,3}}},    {{{10,17},{10,16},{10,15}}},
            {{{18,1},{18,2},{18,3}}},    {{{18,17},{18,16},{18,15}}},
            {{{1,9},{1,10},{1,11}}},     {{{18,9},{18,10},{18,11}}},
            {{{5,9},{5,10},{5,11}}},     {{{10,9},{10,10},{10,11}}},
            {{{14,9},{14,10},{14,11}}},  {{{4,4},{4,5},{4,6}}},
        }};
        return S;
    }

    SnakeEnv(int board_size, int max_steps_, uint32_t seed)
        : board(board_size), max_steps(max_steps_), snake(snakes[ego]), rng(seed) {
        reset();
    }

    bool in_bounds(Pos p) const { return p.r >= 0 && p.r < board && p.c >= 0 && p.c < board; }

    void reset() {
        auto& S = starts();
        for (int i = 0; i < N_AGENTS; i++) {
            snakes[i].clear();
            for (auto& p : S[i]) snakes[i].push_back(p);
        }
        foods.clear();
        steps_taken = 0;
        alive = true;
        refill_food();
#ifndef TEST_OLD
        build_occ();
#endif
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
            uniform_int_distribution<int> dr(0, board-1), dc(0, board-1);
            Pos p{dr(rng), dc(rng)};
            if (!cell_occupied_any(p)) foods.push_back(p);
        }
    }

    Pos nearest_food(Pos hd) const {
        if (foods.empty()) return Pos{board/2, board/2};
        Pos best = foods[0];
        int bd = abs(hd.r-best.r)+abs(hd.c-best.c);
        for (auto& f : foods) { int d=abs(hd.r-f.r)+abs(hd.c-f.c); if(d<bd){bd=d;best=f;} }
        return best;
    }

#ifdef TEST_OLD
    bool blocked_for(int agent, Pos p) const {
        int n = (int)snakes[agent].size();
        for (int k = 0; k < n-1; k++) if (snakes[agent][k]==p) return true;
        for (int j = 0; j < N_AGENTS; j++) {
            if (j==agent || snakes[j].empty()) continue;
            for (auto& c : snakes[j]) if (c==p) return true;
        }
        return false;
    }
    int flood_fill_for(int agent, Pos start, int cap=40) const {
        if (!in_bounds(start)||blocked_for(agent,start)) return 0;
        vector<Pos> vis; vis.reserve(cap);
        vis.push_back(start);
        size_t head=0;
        while (head<vis.size()&&(int)vis.size()<cap) {
            Pos cur=vis[head++];
            for (auto& d:DELTA) {
                Pos nx{cur.r+d.r,cur.c+d.c};
                if (!in_bounds(nx)||blocked_for(agent,nx)) continue;
                bool seen=false;
                for (auto& v:vis) if(v==nx){seen=true;break;}
                if (!seen) vis.push_back(nx);
            }
        }
        return (int)vis.size();
    }
#else
    bool blocked_for(int agent, Pos p) const {
        int cnt = occ[p.r * board + p.c];
        if (!snakes[agent].empty() && snakes[agent].back()==p) cnt--;
        return cnt > 0;
    }
    int flood_fill_for(int agent, Pos start, int cap=40) const {
        if (!in_bounds(start)||blocked_for(agent,start)) return 0;
        bool visited[400]={};
        Pos queue[400];
        int qhead=0, qtail=0;
        visited[start.r*board+start.c]=true;
        queue[qtail++]=start;
        int vis_count=1;
        while (qhead<qtail&&vis_count<cap) {
            Pos cur=queue[qhead++];
            for (auto& d:DELTA) {
                Pos nx{cur.r+d.r,cur.c+d.c};
                if (!in_bounds(nx)||blocked_for(agent,nx)) continue;
                int nidx=nx.r*board+nx.c;
                if (!visited[nidx]) {
                    visited[nidx]=true;
                    queue[qtail++]=nx;
                    vis_count++;
                }
            }
        }
        return vis_count;
    }
#endif

    vector<int> safe_actions_for(int agent) const {
        vector<int> out;
        if (snakes[agent].empty()) return out;
        Pos hd=snakes[agent].front();
        for (int a=0;a<N_ACTIONS;a++) {
            Pos nx{hd.r+DELTA[a].r,hd.c+DELTA[a].c};
            if (in_bounds(nx)&&!blocked_for(agent,nx)) out.push_back(a);
        }
        return out;
    }

    int heuristic_move(int agent) const {
        if (snakes[agent].empty()) return -1;
        auto safe=safe_actions_for(agent);
        Pos hd=snakes[agent].front();
        if (safe.empty()) return 0;
        Pos food=nearest_food(hd);
        int best=safe[0]; float best_score=-1e9f;
        for (int a:safe) {
            Pos nx{hd.r+DELTA[a].r,hd.c+DELTA[a].c};
            int space=flood_fill_for(agent,nx);
            float dist=(float)(abs(food.r-nx.r)+abs(food.c-nx.c));
            float score=(float)space-2.f*dist;
            if (score>best_score){best_score=score;best=a;}
        }
        return best;
    }

    void step_all(const array<int,N_AGENTS>& actions, array<bool,N_AGENTS>& ate,
                  array<bool,N_AGENTS>& died, array<int,N_AGENTS>& killer) {
        array<Pos,N_AGENTS> new_head{};
        array<bool,N_AGENTS> moving{};
        for (int i=0;i<N_AGENTS;i++) killer[i]=-1;
        for (int i=0;i<N_AGENTS;i++) {
            moving[i]=!snakes[i].empty()&&actions[i]>=0;
            if (moving[i]) { Pos hd=snakes[i].front(); new_head[i]={hd.r+DELTA[actions[i]].r,hd.c+DELTA[actions[i]].c}; }
        }
        array<bool,N_AGENTS> dead{};
        vector<Pos> corpse_cells;
        for (int i=0;i<N_AGENTS;i++) {
            if (!moving[i]) continue;
            Pos hd=new_head[i];
            if (!in_bounds(hd)){dead[i]=true;corpse_cells.push_back(snakes[i].front());continue;}
            int n=(int)snakes[i].size();
            for (int k=1;k<n-1;k++) if(snakes[i][k]==hd){dead[i]=true;break;}
            if (dead[i]) corpse_cells.push_back(snakes[i].front());
        }
        for (int i=0;i<N_AGENTS;i++) {
            if (dead[i]||!moving[i]) continue;
            Pos hd=new_head[i];
            for (int j=0;j<N_AGENTS;j++) {
                if (j==i||snakes[j].empty()) continue;
                int n=(int)snakes[j].size();
                int limit=moving[j]?n-1:n;
                bool hit=false;
                for (int k=0;k<limit;k++) if(snakes[j][k]==hd){hit=true;break;}
                if (hit){dead[i]=true;killer[i]=j;corpse_cells.push_back(snakes[i].front());break;}
            }
        }
        vector<int> alive_moving;
        for (int i=0;i<N_AGENTS;i++) if(!dead[i]&&moving[i]) alive_moving.push_back(i);
        for (size_t a=0;a<alive_moving.size();a++)
            for (size_t b=a+1;b<alive_moving.size();b++) {
                int ia=alive_moving[a],ib=alive_moving[b];
                if(dead[ia]||dead[ib]) continue;
                if(new_head[ia]==new_head[ib]){
                    dead[ia]=true;killer[ia]=ib;corpse_cells.push_back(snakes[ia].front());
                    dead[ib]=true;killer[ib]=ia;corpse_cells.push_back(snakes[ib].front());
                }
            }
        for (int i=0;i<N_AGENTS;i++) {
            died[i]=dead[i]; ate[i]=false;
            if (dead[i]){snakes[i].clear();continue;}
            if (!moving[i]) continue;
            Pos hd=new_head[i]; snakes[i].push_front(hd);
            bool eaten=false;
            for (size_t k=0;k<foods.size();k++) if(foods[k]==hd){eaten=true;foods.erase(foods.begin()+k);break;}
            if (eaten) ate[i]=true; else snakes[i].pop_back();
        }
        for (auto& c:corpse_cells) {
            if ((int)foods.size()>=MAX_FOODS) break;
            if (!cell_occupied_any(c)) foods.push_back(c);
        }
        refill_food();
        steps_taken++;
#ifndef TEST_OLD
        build_occ();
#endif
    }

    array<float,STATE_DIM> encode_state_for(int agent) const {
        array<float,STATE_DIM> s{};
        Pos hd=snakes[agent].front();
        Pos food=nearest_food(hd);
        for (int a=0;a<4;a++) {
            Pos nx{hd.r+DELTA[a].r,hd.c+DELTA[a].c};
            s[a]=(!in_bounds(nx)||blocked_for(agent,nx))?1.f:0.f;
        }
        s[4]=food.r<hd.r?1.f:0.f; s[5]=food.r>hd.r?1.f:0.f;
        s[6]=food.c<hd.c?1.f:0.f; s[7]=food.c>hd.c?1.f:0.f;
        s[8]=fabsf((float)(food.r-hd.r))/(float)board;
        s[9]=fabsf((float)(food.c-hd.c))/(float)board;
        for (int a=0;a<4;a++) {
            Pos nx{hd.r+DELTA[a].r,hd.c+DELTA[a].c};
            int space=(in_bounds(nx)&&!blocked_for(agent,nx))?flood_fill_for(agent,nx):0;
            s[10+a]=(float)space/40.f;
        }
        s[14]=(float)snakes[agent].size()/(float)(board*board);
        return s;
    }

    pair<float,bool> step(int action) {
        Pos hd_before=snakes[ego].front();
        Pos food_before=nearest_food(hd_before);
        int dist_before=abs(food_before.r-hd_before.r)+abs(food_before.c-hd_before.c);
        int space_before=flood_fill_for(ego,hd_before);
        array<int,N_AGENTS> actions{};
        for (int i=0;i<N_AGENTS;i++) {
            if (snakes[i].empty()){actions[i]=-1;continue;}
            actions[i]=(i==ego)?action:heuristic_move(i);
        }
        array<bool,N_AGENTS> ate{},died{};
        array<int,N_AGENTS> killer{};
        step_all(actions,ate,died,killer);
        int ego_kills=0;
        for (int i=0;i<N_AGENTS;i++) if(died[i]&&killer[i]==ego) ego_kills++;
        float reward; bool done=false;
        if (died[ego]) {
            reward=-10.f+10.f*ego_kills; done=true;
        } else {
            Pos hd_after=snakes[ego].front();
            reward=ate[ego]?10.f:-0.11f;
            reward+=10.f*ego_kills;
            if (!ate[ego]) {
                Pos food_after=nearest_food(hd_after);
                int dist_after=abs(food_after.r-hd_after.r)+abs(food_after.c-hd_after.c);
                reward+=(dist_after<dist_before)?0.1f:0.f;
                int space_after=flood_fill_for(ego,hd_after);
                if (space_after<space_before) reward-=space_penalty*(space_before-space_after)/(float)max(1,space_before);
                else reward+=space_bonus;
            }
            int n_alive=0;
            for (int i=0;i<N_AGENTS;i++) if(!snakes[i].empty()) n_alive++;
            if (n_alive<=1){reward+=40.f;done=true;}
            else if (steps_taken>=max_steps){reward+=50.f;done=true;}
        }
        alive=!done;
        return {reward,done};
    }
};

int main() {
    const int N_STEPS = 100000;
    const int BOARD   = 20;
    const int MAX_S   = 2000;

    cout << fixed << setprecision(8);

    SnakeEnv env(BOARD, MAX_S, 42u);
    mt19937 action_rng(1234u);
    uniform_int_distribution<int> act_dist(0, N_ACTIONS-1);

    int step = 0;
    while (step < N_STEPS) {
        // 15 đặc trưng trạng thái
        auto st = env.encode_state_for(env.ego);
        for (int i = 0; i < STATE_DIM; i++) cout << st[i] << (i+1<STATE_DIM?",":"\n");

        // safe_actions (4 bit liền nhau)
        auto sa = env.safe_actions_for(env.ego);
        for (int a = 0; a < N_ACTIONS; a++)
            cout << (find(sa.begin(),sa.end(),a)!=sa.end()?1:0);
        cout << "\n";

        // flood_fill 4 hướng
        if (!env.snakes[env.ego].empty()) {
            Pos hd = env.snakes[env.ego].front();
            for (int a = 0; a < N_ACTIONS; a++) {
                Pos nx{hd.r+DELTA[a].r, hd.c+DELTA[a].c};
                int ff = env.in_bounds(nx) ? env.flood_fill_for(env.ego, nx) : 0;
                cout << ff << (a+1<N_ACTIONS?",":"\n");
            }
        } else {
            cout << "0,0,0,0\n";
        }

        int action = act_dist(action_rng);
        auto [reward, done] = env.step(action);
        cout << reward << "," << (int)done << "\n";
        step++;

        if (done) env.reset();
    }

    // Đo tốc độ: 1 giây liên tục
    auto t0 = chrono::steady_clock::now();
    int speed_steps = 0;
    env.reset();
    while (true) {
        auto elapsed = chrono::duration_cast<chrono::milliseconds>(
            chrono::steady_clock::now() - t0).count();
        if (elapsed >= 1000) break;
        int action = act_dist(action_rng);
        auto [reward, done] = env.step(action);
        speed_steps++;
        if (done) env.reset();
    }
    cerr << "speed: " << speed_steps << " steps/s\n";

    return 0;
}
