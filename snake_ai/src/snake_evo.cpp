/**
 * snake_evo.cpp — Snake AI Evolution Engine
 * ══════════════════════════════════════════
 * Population-Based Training + MAP-Elites + Actor-Critic + World Model
 *
 * Compile:
 *   clang++ -O3 -std=c++17 -march=armv8.4-a snake_evo.cpp -o snake_evo
 *
 * Modes:
 *   snake_evo evo_train  --pop=16 --episodes=50000 --out_dir=models/evo
 *   snake_evo evo_eval   --archive=models/evo/archive.bin --episodes=200
 *   snake_evo evo_duel   model_a.evo model_b.evo --episodes=200
 *   snake_evo evo_infer  model.evo --state="f1,...,f27"
 *   snake_evo evo_archive --archive=models/evo/archive.bin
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
// §1 — SNAKE ENVIRONMENT (khớp 1:1 battle_final.py)
// ════════════════════════════════════════════════════════════════════════════
struct Pos { int r, c; bool operator==(const Pos& o) const { return r==o.r && c==o.c; } };
enum DeathReason : int8_t { DR_ALIVE=0, DR_WALL, DR_SELF, DR_BODY, DR_HEAD, DR_STARVE };
static const int STATE_DIM = 48;  // 27 cũ + 21 dims mới (enemies, lookahead, meta)
static const int N_ACTIONS = 4;
static const int N_AGENTS  = 12;
static const int MAX_FOODS = 6;
static const array<Pos, 4> DELTA = {{{-1,0},{1,0},{0,-1},{0,1}}};
static const array<char, 4> ACTION_CHAR = {'U','D','L','R'};

struct SnakeEnv {
    int board, max_steps, steps_taken = 0;
    bool alive = true;
    static const int ego = 0;
    array<deque<Pos>, N_AGENTS> snakes;
    deque<Pos>& snake;
    vector<Pos> foods;
    mt19937 rng;
    int last_len = 3;
    uint8_t occ[400];
    float space_penalty = 0.15f, space_bonus = 0.02f;
    array<int, N_AGENTS> steps_since_food{};

    static const array<array<Pos,3>, N_AGENTS>& starts() {
        static const array<array<Pos,3>, N_AGENTS> S = {{
            {{{1,1},   {1,2},   {1,3}}},
            {{{1,17},  {1,16},  {1,15}}},
            {{{10,1},  {10,2},  {10,3}}},
            {{{10,17}, {10,16}, {10,15}}},
            {{{18,1},  {18,2},  {18,3}}},
            {{{18,17}, {18,16}, {18,15}}},
            {{{1,9},   {1,10},  {1,11}}},
            {{{18,9},  {18,10}, {18,11}}},
            {{{5,9},   {5,10},  {5,11}}},
            {{{10,9},  {10,10}, {10,11}}},
            {{{14,9},  {14,10}, {14,11}}},
            {{{4,4},   {4,5},   {4,6}}},
        }};
        return S;
    }

    SnakeEnv(int board_size, int max_steps_, uint32_t seed)
        : board(board_size), max_steps(max_steps_), snake(snakes[ego]), rng(seed) {
        reset();
    }

    bool in_bounds(Pos p) const { return p.r>=0 && p.r<board && p.c>=0 && p.c<board; }

    void build_occ() {
        memset(occ, 0, sizeof(occ));
        for (int i = 0; i < N_AGENTS; i++)
            for (auto& p : snakes[i]) occ[p.r*board+p.c]++;
    }

    void reset() {
        auto& S = starts();
        for (int i = 0; i < N_AGENTS; i++) {
            snakes[i].clear();
            for (auto& p : S[i]) snakes[i].push_back(p);
        }
        foods.clear(); steps_taken = 0; alive = true;
        steps_since_food.fill(0);
        refill_food(); build_occ();
    }

    bool cell_occupied_any(Pos p) const {
        for (int i = 0; i < N_AGENTS; i++)
            for (auto& c : snakes[i]) if (c==p) return true;
        for (auto& f : foods) if (f==p) return true;
        return false;
    }

    void refill_food() {
        int tries = 0;
        while ((int)foods.size() < MAX_FOODS && tries < board*board*4) {
            tries++;
            uniform_int_distribution<int> dr(0,board-1), dc(0,board-1);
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

    bool blocked_for(int agent, Pos p) const {
        int cnt = occ[p.r*board+p.c];
        if (!snakes[agent].empty() && snakes[agent].back()==p) cnt--;
        return cnt > 0;
    }

    int flood_fill_for(int agent, Pos start, int cap=40) const {
        if (!in_bounds(start)||blocked_for(agent,start)) return 0;
        bool visited[400]={};
        Pos queue[400]; int qh=0, qt=0;
        visited[start.r*board+start.c]=true; queue[qt++]=start;
        int vis=1;
        while (qh<qt && vis<cap) {
            Pos cur=queue[qh++];
            for (auto& d : DELTA) {
                Pos nx{cur.r+d.r, cur.c+d.c};
                if (!in_bounds(nx)||blocked_for(agent,nx)) continue;
                int ni=nx.r*board+nx.c;
                if (!visited[ni]) { visited[ni]=true; queue[qt++]=nx; vis++; }
            }
        }
        return vis;
    }
    int flood_fill(Pos s, int cap=40) const { return flood_fill_for(ego,s,cap); }

    vector<int> safe_actions_for(int agent) const {
        vector<int> out;
        if (snakes[agent].empty()) return out;
        Pos hd = snakes[agent].front();
        for (int a=0; a<N_ACTIONS; a++) {
            Pos nx{hd.r+DELTA[a].r, hd.c+DELTA[a].c};
            if (in_bounds(nx)&&!blocked_for(agent,nx)) out.push_back(a);
        }
        return out;
    }
    vector<int> safe_actions() const { return safe_actions_for(ego); }

    int heuristic_move(int agent) const {
        if (snakes[agent].empty()) return -1;
        auto safe = safe_actions_for(agent);
        if (safe.empty()) return 0;
        Pos hd = snakes[agent].front();
        int my_len = (int)snakes[agent].size();
        Pos food = nearest_food(hd);
        int ne_idx=-1, ne_dist=9999, prey_idx=-1, prey_dist=9999;
        for (int j=0; j<N_AGENTS; j++) {
            if (j==agent||snakes[j].empty()) continue;
            Pos ej=snakes[j].front();
            int d=abs(ej.r-hd.r)+abs(ej.c-hd.c);
            if (d<ne_dist){ne_dist=d;ne_idx=j;}
            if ((int)snakes[j].size()<my_len-1&&d<prey_dist){prey_dist=d;prey_idx=j;}
        }
        int style=agent%4; int best=safe[0]; float best_score=-1e9f;
        for (int a : safe) {
            Pos nx{hd.r+DELTA[a].r, hd.c+DELTA[a].c};
            int space=flood_fill_for(agent,nx);
            float food_dist=(float)(abs(food.r-nx.r)+abs(food.c-nx.c));
            float score=0.f;
            for (int j=0; j<N_AGENTS; j++) {
                if (j==agent||snakes[j].empty()) continue;
                if ((int)snakes[j].size()>=my_len) {
                    Pos ej=snakes[j].front();
                    if (abs(ej.r-nx.r)+abs(ej.c-nx.c)==1) score-=80.f;
                }
            }
            switch (style) {
            case 0: score+=(float)space*8.f-1.5f*food_dist;
                if(prey_idx>=0){Pos p=snakes[prey_idx].front();score+=(20.f-(float)(abs(p.r-nx.r)+abs(p.c-nx.c)))*3.f;} break;
            case 1: score+=(float)space*5.f-2.f*food_dist;
                if(prey_idx>=0){Pos p=snakes[prey_idx].front();if(abs(p.r-nx.r)+abs(p.c-nx.c)==1)score+=60.f;} break;
            case 2: { score+=(float)space*15.f;
                Pos tail=snakes[agent].back();
                if(my_len>=5)score+=(10.f-(float)(abs(tail.r-nx.r)+abs(tail.c-nx.c)))*2.f;
                score-=1.f*food_dist; break; }
            case 3: score-=4.f*food_dist; score+=(float)space*3.f; break;
            }
            if (score>best_score){best_score=score;best=a;}
        }
        return best;
    }

    void step_all(const array<int,N_AGENTS>& actions, array<bool,N_AGENTS>& ate,
                  array<bool,N_AGENTS>& died, array<int,N_AGENTS>& killer,
                  array<DeathReason,N_AGENTS>* dreasons=nullptr) {
        array<Pos,N_AGENTS> new_head{};
        array<bool,N_AGENTS> moving{};
        for (int i=0;i<N_AGENTS;i++) killer[i]=-1;
        if (dreasons) dreasons->fill(DR_ALIVE);
        for (int i=0;i<N_AGENTS;i++) {
            moving[i]=!snakes[i].empty()&&actions[i]>=0;
            if (moving[i]) { Pos hd=snakes[i].front(); new_head[i]={hd.r+DELTA[actions[i]].r,hd.c+DELTA[actions[i]].c}; }
        }
        array<bool,N_AGENTS> dead{};
        vector<Pos> corpse_cells;

        for (int i=0;i<N_AGENTS;i++) {
            if (!moving[i]) continue;
            Pos hd=new_head[i];
            if (!in_bounds(hd)){dead[i]=true;if(dreasons)(*dreasons)[i]=DR_WALL;corpse_cells.push_back(snakes[i].front());continue;}
            int n=(int)snakes[i].size();
            for (int k=1;k<n-1;k++) if(snakes[i][k]==hd){dead[i]=true;if(dreasons)(*dreasons)[i]=DR_SELF;break;}
            if (dead[i]) corpse_cells.push_back(snakes[i].front());
        }
        for (int i=0;i<N_AGENTS;i++) {
            if (dead[i]||!moving[i]) continue;
            Pos hd=new_head[i];
            for (int j=0;j<N_AGENTS;j++) {
                if (j==i||snakes[j].empty()) continue;
                int n=(int)snakes[j].size(); int limit=moving[j]?n-1:n;
                bool hit=false; for(int k=0;k<limit;k++) if(snakes[j][k]==hd){hit=true;break;}
                if (hit){dead[i]=true;killer[i]=j;if(dreasons)(*dreasons)[i]=DR_BODY;corpse_cells.push_back(snakes[i].front());break;}
            }
        }
        vector<int> am; for(int i=0;i<N_AGENTS;i++) if(!dead[i]&&moving[i]) am.push_back(i);
        for (size_t a=0;a<am.size();a++) for(size_t b=a+1;b<am.size();b++) {
            int ia=am[a],ib=am[b]; if(dead[ia]||dead[ib]) continue;
            if (new_head[ia]==new_head[ib]) {
                dead[ia]=true;killer[ia]=ib;if(dreasons)(*dreasons)[ia]=DR_HEAD;corpse_cells.push_back(snakes[ia].front());
                dead[ib]=true;killer[ib]=ia;if(dreasons)(*dreasons)[ib]=DR_HEAD;corpse_cells.push_back(snakes[ib].front());
            }
        }
        for (int i=0;i<N_AGENTS;i++) {
            died[i]=dead[i]; ate[i]=false;
            if (dead[i]){if(i==ego)last_len=(int)snakes[i].size();snakes[i].clear();continue;}
            if (!moving[i]) continue;
            Pos hd=new_head[i]; snakes[i].push_front(hd);
            bool eaten=false;
            for (size_t k=0;k<foods.size();k++) if(foods[k]==hd){eaten=true;foods.erase(foods.begin()+k);break;}
            if (eaten){ate[i]=true;steps_since_food[i]=0;}
            else{snakes[i].pop_back();steps_since_food[i]++;}
        }
        for (auto& c:corpse_cells) if((int)foods.size()<MAX_FOODS&&!cell_occupied_any(c)) foods.push_back(c);
        refill_food(); steps_taken++; build_occ();
    }

    array<float,STATE_DIM> encode_state_for(int agent) const {
        array<float,STATE_DIM> s{};
        if (snakes[agent].empty()) return s;
        Pos hd=snakes[agent].front();
        for (int a=0;a<4;a++){Pos nx{hd.r+DELTA[a].r,hd.c+DELTA[a].c};s[a]=(!in_bounds(nx)||blocked_for(agent,nx))?1.f:0.f;}
        Pos food=nearest_food(hd);
        s[4]=food.r<hd.r?1.f:0.f; s[5]=food.r>hd.r?1.f:0.f;
        s[6]=food.c<hd.c?1.f:0.f; s[7]=food.c>hd.c?1.f:0.f;
        s[8]=fabsf((float)(food.r-hd.r))/board; s[9]=fabsf((float)(food.c-hd.c))/board;
        for (int a=0;a<4;a++){Pos nx{hd.r+DELTA[a].r,hd.c+DELTA[a].c};int sp=(in_bounds(nx)&&!blocked_for(agent,nx))?flood_fill_for(agent,nx):0;s[10+a]=(float)sp/40.f;}
        int my_len=(int)snakes[agent].size(); s[14]=(float)my_len/(float)(board*board);
        int ne_dr=0,ne_dc=0,ne_dist=board*2,ne_len=1;
        for (int j=0;j<N_AGENTS;j++){if(j==agent||snakes[j].empty())continue;Pos ej=snakes[j].front();int d=abs(ej.r-hd.r)+abs(ej.c-hd.c);if(d<ne_dist){ne_dist=d;ne_dr=ej.r-hd.r;ne_dc=ej.c-hd.c;ne_len=(int)snakes[j].size();}}
        s[15]=(float)ne_dr/board; s[16]=(float)ne_dc/board;
        s[17]=(float)ne_dist/(float)(board*2); s[18]=(float)ne_len/(float)(board*board);
        s[19]=fminf((float)my_len/fmaxf(1.f,(float)ne_len),2.f)*0.5f;
        s[20]=0.f;
        for(int j=0;j<N_AGENTS;j++){if(j==agent||snakes[j].empty())continue;Pos ej=snakes[j].front();if(abs(ej.r-hd.r)+abs(ej.c-hd.c)==1){s[20]=1.f;break;}}
        for(int a=0;a<4;a++){Pos nx{hd.r+DELTA[a].r,hd.c+DELTA[a].c};s[21+a]=0.f;for(int j=0;j<N_AGENTS;j++){if(j==agent||snakes[j].empty())continue;Pos ej=snakes[j].front();if(abs(ej.r-nx.r)+abs(ej.c-nx.c)==1&&(int)snakes[j].size()>=my_len){s[21+a]=1.f;break;}}}
        int n_alive_e=0; for(int j=0;j<N_AGENTS;j++) if(j!=agent&&!snakes[j].empty()) n_alive_e++;
        s[25]=(float)n_alive_e/(float)(N_AGENTS-1);
        s[26]=fminf((float)steps_since_food[agent]/100.f,1.f);

        // ── NEW dims 27-47 ────────────────────────────────────────────────
        // Collect all enemies sorted by distance
        struct EI { int dist,dr,dc,len; };
        vector<EI> enemies;
        for(int j=0;j<N_AGENTS;j++){
            if(j==agent||snakes[j].empty()) continue;
            Pos ej=snakes[j].front();
            int d=abs(ej.r-hd.r)+abs(ej.c-hd.c);
            enemies.push_back({d,ej.r-hd.r,ej.c-hd.c,(int)snakes[j].size()});
        }
        sort(enemies.begin(),enemies.end(),[](auto& a,auto& b){return a.dist<b.dist;});

        // dims 27-30: 2nd nearest enemy
        // dims 31-34: 3rd nearest enemy
        for(int k=1;k<=2;k++){
            int base=27+(k-1)*4;
            if(k<(int)enemies.size()){
                auto& e=enemies[k];
                s[base]=(float)e.dist/(float)(board*2);
                s[base+1]=(float)e.dr/board;
                s[base+2]=(float)e.dc/board;
                s[base+3]=fminf((float)my_len/fmaxf(1.f,(float)e.len),2.f)*0.5f;
            } else {
                s[base]=1.f; s[base+1]=0.f; s[base+2]=0.f; s[base+3]=0.5f;
            }
        }

        // dims 35-38: food competition UDLR
        // 1.0 if any enemy is closer to nearest food than us after moving that way
        {
            Pos best_food=nearest_food(hd);
            for(int a=0;a<4;a++){
                s[35+a]=0.f;
                Pos nx{hd.r+DELTA[a].r,hd.c+DELTA[a].c};
                if(!in_bounds(nx)||blocked_for(agent,nx)) continue;
                int my_new_d=abs(best_food.r-nx.r)+abs(best_food.c-nx.c);
                for(int j=0;j<N_AGENTS;j++){
                    if(j==agent||snakes[j].empty()) continue;
                    Pos ej=snakes[j].front();
                    if(abs(best_food.r-ej.r)+abs(best_food.c-ej.c)<my_new_d){s[35+a]=1.f;break;}
                }
            }
        }

        // dims 39-42: deep space lookahead (flood from 2 steps in UDLR dir)
        for(int a=0;a<4;a++){
            Pos nx{hd.r+DELTA[a].r,hd.c+DELTA[a].c};
            if(!in_bounds(nx)||blocked_for(agent,nx)){s[39+a]=0.f;continue;}
            Pos nx2{nx.r+DELTA[a].r,nx.c+DELTA[a].c};
            int sp=(in_bounds(nx2)&&!blocked_for(agent,nx2))?flood_fill_for(agent,nx2,80):0;
            s[39+a]=(float)sp/80.f;
        }

        // dim 43: total board occupation ratio
        {
            int tb=0; for(int i=0;i<N_AGENTS;i++) tb+=(int)snakes[i].size();
            s[43]=(float)tb/(float)(board*board);
        }

        // dim 44: our len / avg enemy len
        {
            float sum=0.f; int ne=0;
            for(int j=0;j<N_AGENTS;j++){if(j==agent||snakes[j].empty())continue;sum+=(float)snakes[j].size();ne++;}
            float avg=(ne>0)?sum/ne:1.f;
            s[44]=fminf((float)my_len/fmaxf(1.f,avg),2.f)*0.5f;
        }

        // dim 45: food density
        s[45]=(float)foods.size()/(float)MAX_FOODS;

        // dim 46: game progress
        s[46]=(float)steps_taken/(float)max(1,max_steps);

        // dim 47: distance from head to our own tail
        if((int)snakes[agent].size()>1){
            Pos tail=snakes[agent].back();
            s[47]=(float)(abs(hd.r-tail.r)+abs(hd.c-tail.c))/(float)(board*2);
        }
        return s;
    }
    array<float,STATE_DIM> encode_state() const { return encode_state_for(ego); }
};

// ════════════════════════════════════════════════════════════════════════════
// §2 — DENSE LAYER + ADAM (gradient accumulation support)
// ════════════════════════════════════════════════════════════════════════════
struct DenseLayer {
    int in_dim, out_dim;
    vector<float> W, b, mW, vW, mb, vb;
    vector<float> last_input, last_z;
    vector<float> grad_W_acc, grad_b_acc;

    DenseLayer() : in_dim(0), out_dim(0) {}
    DenseLayer(int in_d, int out_d, mt19937& rng) : in_dim(in_d), out_dim(out_d) {
        float scale = sqrtf(2.f/in_dim);
        normal_distribution<float> nd(0.f, scale);
        W.resize((size_t)out_dim*in_dim); b.assign(out_dim,0.f);
        for (auto& w:W) w=nd(rng);
        mW.assign(W.size(),0.f); vW.assign(W.size(),0.f);
        mb.assign(out_dim,0.f); vb.assign(out_dim,0.f);
    }

    vector<float> forward(const vector<float>& x, bool relu) {
        last_input=x; last_z.assign(out_dim,0.f);
        for (int o=0;o<out_dim;o++) {
            float acc=b[o]; const float* wr=&W[(size_t)o*in_dim];
            for (int i=0;i<in_dim;i++) acc+=wr[i]*x[i];
            last_z[o]=acc;
        }
        vector<float> out=last_z;
        if (relu) for(auto& v:out) v=max(0.f,v);
        return out;
    }

    // Single-sample backward with Adam update
    vector<float> backward(const vector<float>& grad_out, bool relu, float lr,
                            float bc1, float bc2,
                            float beta1=0.9f, float beta2=0.999f, float eps=1e-8f) {
        vector<float> dz(out_dim);
        for (int o=0;o<out_dim;o++) { float g=grad_out[o]; if(relu)g*=(last_z[o]>0.f)?1.f:0.f; dz[o]=g; }
        vector<float> dx(in_dim,0.f);
        for (int o=0;o<out_dim;o++) {
            float g=dz[o]; float* wr=&W[(size_t)o*in_dim];
            for (int i=0;i<in_dim;i++) {
                dx[i]+=wr[i]*g;
                float gw=g*last_input[i];
                size_t idx=(size_t)o*in_dim+i;
                mW[idx]=beta1*mW[idx]+(1-beta1)*gw; vW[idx]=beta2*vW[idx]+(1-beta2)*gw*gw;
                wr[i]-=lr*(mW[idx]*bc1)/(sqrtf(vW[idx]*bc2)+eps);
            }
            float gb=g;
            mb[o]=beta1*mb[o]+(1-beta1)*gb; vb[o]=beta2*vb[o]+(1-beta2)*gb*gb;
            b[o]-=lr*(mb[o]*bc1)/(sqrtf(vb[o]*bc2)+eps);
        }
        return dx;
    }

    void zero_grad() {
        grad_W_acc.assign(W.size(),0.f); grad_b_acc.assign(out_dim,0.f);
    }

    vector<float> backward_accum(const vector<float>& grad_out, bool relu) {
        if (grad_W_acc.size()!=W.size()) grad_W_acc.assign(W.size(),0.f);
        if ((int)grad_b_acc.size()!=out_dim) grad_b_acc.assign(out_dim,0.f);
        vector<float> dz(out_dim);
        for (int o=0;o<out_dim;o++) { float g=grad_out[o]; if(relu)g*=(last_z[o]>0.f)?1.f:0.f; dz[o]=g; }
        vector<float> dx(in_dim,0.f);
        for (int o=0;o<out_dim;o++) {
            float g=dz[o]; const float* wr=&W[(size_t)o*in_dim];
            for (int i=0;i<in_dim;i++) { dx[i]+=wr[i]*g; grad_W_acc[(size_t)o*in_dim+i]+=g*last_input[i]; }
            grad_b_acc[o]+=g;
        }
        return dx;
    }

    void apply_adam_accumulated(int n, float lr, float bc1, float bc2,
                                 float beta1=0.9f, float beta2=0.999f, float eps=1e-8f) {
        if (n<=0) return;
        float inv=(float)1.f/n;
        for (int o=0;o<out_dim;o++) {
            for (int i=0;i<in_dim;i++) {
                size_t idx=(size_t)o*in_dim+i; float gw=grad_W_acc[idx]*inv;
                mW[idx]=beta1*mW[idx]+(1-beta1)*gw; vW[idx]=beta2*vW[idx]+(1-beta2)*gw*gw;
                W[idx]-=lr*(mW[idx]*bc1)/(sqrtf(vW[idx]*bc2)+eps);
            }
            float gb=grad_b_acc[o]*inv;
            mb[o]=beta1*mb[o]+(1-beta1)*gb; vb[o]=beta2*vb[o]+(1-beta2)*gb*gb;
            b[o]-=lr*(mb[o]*bc1)/(sqrtf(vb[o]*bc2)+eps);
        }
    }

    void save(ofstream& f) const {
        int a=in_dim,b_=out_dim; f.write((char*)&a,4); f.write((char*)&b_,4);
        f.write((char*)W.data(), W.size()*4);
        f.write((char*)b.data(), b.size()*4);
    }
    void load(ifstream& f) {
        int a,b_; f.read((char*)&a,4); f.read((char*)&b_,4);
        in_dim=a; out_dim=b_;
        W.resize((size_t)a*b_); b.assign(b_,0.f);
        f.read((char*)W.data(), W.size()*4);
        f.read((char*)b.data(), b.size()*4);
        mW.assign(W.size(),0.f); vW.assign(W.size(),0.f);
        mb.assign(b_,0.f); vb.assign(b_,0.f);
    }
};

// ════════════════════════════════════════════════════════════════════════════
// §3 — ACTOR-CRITIC NETWORK (PolicyValueNet)
// ════════════════════════════════════════════════════════════════════════════
struct PolicyValueNet {
    DenseLayer enc1, enc2, policy_head, value_head;
    int step_count = 0;

    PolicyValueNet() {}
    PolicyValueNet(int state_dim, int hidden, mt19937& rng)
        : enc1(state_dim, hidden, rng), enc2(hidden, hidden, rng),
          policy_head(hidden, N_ACTIONS, rng), value_head(hidden, 1, rng) {}

    // Forward: returns probs[4] and value
    pair<array<float,N_ACTIONS>, float> forward(const array<float,STATE_DIM>& s) {
        vector<float> sv(s.begin(), s.end());
        auto h1 = enc1.forward(sv, true);
        auto h2 = enc2.forward(h1, true);
        auto logits = policy_head.forward(h2, false);
        auto val    = value_head.forward(h2, false);

        // Softmax
        float mx = *max_element(logits.begin(), logits.end());
        float sum = 0.f;
        array<float,N_ACTIONS> probs{};
        for (int a=0;a<N_ACTIONS;a++) { probs[a]=expf(logits[a]-mx); sum+=probs[a]; }
        for (auto& p:probs) p/=sum;
        return {probs, val[0]};
    }

    // Backward accumulate: computes gradients for one (s,a,advantage,return) sample
    void backward_step(const array<float,STATE_DIM>& s, int action,
                       float advantage, float ret,
                       float entropy_coef, float value_coef) {
        // Re-forward to restore last_input/last_z
        vector<float> sv(s.begin(), s.end());
        auto h1 = enc1.forward(sv, true);
        auto h2 = enc2.forward(h1, true);
        auto logits = policy_head.forward(h2, false);
        auto val    = value_head.forward(h2, false);

        // Softmax + entropy
        float mx = *max_element(logits.begin(), logits.end());
        float sum_exp = 0.f;
        array<float,N_ACTIONS> probs{};
        for (int a=0;a<N_ACTIONS;a++) { probs[a]=expf(logits[a]-mx); sum_exp+=probs[a]; }
        for (auto& p:probs) p/=sum_exp;
        float H = 0.f;
        for (auto& p:probs) H -= p*logf(p+1e-8f);

        // Gradient at policy logits: policy gradient + entropy regularization
        // dL/dlogits[i] = adv*(pi[i] - 1(i==a)) + entropy_coef * pi[i]*(log pi[i] + H)
        vector<float> g_logits(N_ACTIONS);
        for (int a=0;a<N_ACTIONS;a++) {
            float one_hot = (a==action) ? 1.f : 0.f;
            g_logits[a] = advantage*(probs[a]-one_hot)
                        + entropy_coef*probs[a]*(logf(probs[a]+1e-8f)+H);
        }

        // Gradient at value head: dL/dvalue = 2 * value_coef * (value - return)
        vector<float> g_val = {2.f*value_coef*(val[0]-ret)};

        // Backward through heads (accumulate)
        auto g_h2_p = policy_head.backward_accum(g_logits, false);
        auto g_h2_v = value_head.backward_accum(g_val, false);

        // Sum gradients from both heads
        vector<float> g_h2(h2.size(), 0.f);
        for (int i=0;i<(int)h2.size();i++) g_h2[i]=g_h2_p[i]+g_h2_v[i];

        auto g_h1 = enc2.backward_accum(g_h2, true);
        enc1.backward_accum(g_h1, true);
    }

    // Apply accumulated Adam updates
    void apply_adam(int n, float lr) {
        step_count++;
        float bc1 = 1.f/(1.f-powf(0.9f,step_count));
        float bc2 = 1.f/(1.f-powf(0.999f,step_count));
        enc1.apply_adam_accumulated(n,lr,bc1,bc2);
        enc2.apply_adam_accumulated(n,lr,bc1,bc2);
        policy_head.apply_adam_accumulated(n,lr,bc1,bc2);
        value_head.apply_adam_accumulated(n,lr,bc1,bc2);
    }

    void zero_grad() {
        enc1.zero_grad(); enc2.zero_grad();
        policy_head.zero_grad(); value_head.zero_grad();
    }

    // Greedy action (argmax over probs)
    int greedy_action(const array<float,STATE_DIM>& s) {
        auto [probs, val] = forward(s);
        int best=0; for(int a=1;a<N_ACTIONS;a++) if(probs[a]>probs[best]) best=a;
        return best;
    }

    // Masked greedy (only safe actions)
    int masked_greedy(const array<float,STATE_DIM>& s, const vector<int>& safe) {
        if (safe.empty()) return 0;
        auto [probs, val] = forward(s);
        int best=safe[0];
        for (int a:safe) if(probs[a]>probs[best]) best=a;
        return best;
    }

    void save(ofstream& f) const {
        const char magic[4]={'E','V','O','1'};
        f.write(magic,4);
        enc1.save(f); enc2.save(f); policy_head.save(f); value_head.save(f);
    }
    bool load(ifstream& f) {
        char magic[4]; f.read(magic,4);
        if (strncmp(magic,"EVO1",4)!=0) return false;
        enc1.load(f); enc2.load(f); policy_head.load(f); value_head.load(f);
        return true;
    }
};

// ════════════════════════════════════════════════════════════════════════════
// §4 — WORLD MODEL (predict next state + outcome probabilities)
// ════════════════════════════════════════════════════════════════════════════
struct WorldModel {
    DenseLayer enc1, enc2, state_head, outcome_head;
    int step_count = 0;

    WorldModel() {}
    WorldModel(int state_dim, int hidden, mt19937& rng)
        : enc1(state_dim+N_ACTIONS, hidden, rng),
          enc2(hidden, hidden, rng),
          state_head(hidden, state_dim, rng),   // predict delta
          outcome_head(hidden, 3, rng) {}        // death, food, space_loss probs

    struct WMPred {
        array<float,STATE_DIM> next_state;  // s + predicted delta
        float death_prob, food_prob, space_loss_prob;
    };

    WMPred forward(const array<float,STATE_DIM>& s, int action) {
        // Build input: state + action onehot
        vector<float> x(STATE_DIM+N_ACTIONS, 0.f);
        for (int i=0;i<STATE_DIM;i++) x[i]=s[i];
        x[STATE_DIM+action]=1.f;

        auto h1 = enc1.forward(x, true);
        auto h2 = enc2.forward(h1, true);
        auto delta = state_head.forward(h2, false);
        auto out   = outcome_head.forward(h2, false);

        WMPred pred;
        for (int i=0;i<STATE_DIM;i++) pred.next_state[i]=s[i]+tanhf(delta[i]);
        // Sigmoid for binary outcomes
        pred.death_prob      = 1.f/(1.f+expf(-out[0]));
        pred.food_prob       = 1.f/(1.f+expf(-out[1]));
        pred.space_loss_prob = 1.f/(1.f+expf(-out[2]));
        return pred;
    }

    // Update world model given actual transition
    // Returns total loss for logging
    float update(const array<float,STATE_DIM>& s, int action,
                 const array<float,STATE_DIM>& s_next,
                 bool died, bool ate_food, bool lost_space,
                 float lr) {
        step_count++;
        float bc1=1.f/(1.f-powf(0.9f,step_count));
        float bc2=1.f/(1.f-powf(0.999f,step_count));

        vector<float> x(STATE_DIM+N_ACTIONS,0.f);
        for(int i=0;i<STATE_DIM;i++) x[i]=s[i];
        x[STATE_DIM+action]=1.f;

        auto h1=enc1.forward(x,true);
        auto h2=enc2.forward(h1,true);
        auto raw_delta=state_head.forward(h2,false);
        auto raw_out=outcome_head.forward(h2,false);

        // Compute deltas
        vector<float> g_delta(STATE_DIM);
        float state_loss=0.f;
        for(int i=0;i<STATE_DIM;i++){
            float pred=s[i]+tanhf(raw_delta[i]);
            float err=pred-s_next[i];
            state_loss+=err*err;
            // gradient of tanh: (1-tanh^2)*grad
            float tanh_v=tanhf(raw_delta[i]);
            g_delta[i]=2.f*err*(1.f-tanh_v*tanh_v);
        }

        float labels[3]={(float)died,(float)ate_food,(float)lost_space};
        float g_out[3];
        float ce_loss=0.f;
        for(int k=0;k<3;k++){
            float p=1.f/(1.f+expf(-raw_out[k]));
            ce_loss-=labels[k]*logf(p+1e-8f)+(1.f-labels[k])*logf(1.f-p+1e-8f);
            g_out[k]=p-labels[k]; // BCE gradient
        }

        vector<float> gout_state(g_delta.begin(),g_delta.end());
        vector<float> gout_outcome(g_out,g_out+3);

        auto g_h2_s=state_head.backward(gout_state,false,lr,bc1,bc2);
        auto g_h2_o=outcome_head.backward(gout_outcome,false,lr,bc1,bc2);
        vector<float> g_h2(h2.size());
        for(int i=0;i<(int)h2.size();i++) g_h2[i]=g_h2_s[i]+g_h2_o[i];
        auto g_h1=enc2.backward(g_h2,true,lr,bc1,bc2);
        enc1.backward(g_h1,true,lr,bc1,bc2);

        return state_loss/STATE_DIM + ce_loss/3.f;
    }

    void save(ofstream& f) const {
        const char magic[4]={'W','M','0','1'};
        f.write(magic,4);
        enc1.save(f); enc2.save(f); state_head.save(f); outcome_head.save(f);
    }
    bool load(ifstream& f) {
        char magic[4]; f.read(magic,4);
        if (strncmp(magic,"WM01",4)!=0) return false;
        enc1.load(f); enc2.load(f); state_head.load(f); outcome_head.load(f);
        return true;
    }
};

// ════════════════════════════════════════════════════════════════════════════
// §5 — BASELINE POLICIES
// ════════════════════════════════════════════════════════════════════════════
int policy_random(SnakeEnv& env, mt19937& rng) {
    auto safe=env.safe_actions();
    if (safe.empty()) return 0;
    uniform_int_distribution<int> d(0,(int)safe.size()-1);
    return safe[d(rng)];
}

int policy_greedy_flood(SnakeEnv& env) {
    auto safe=env.safe_actions();
    if (safe.empty()) return 0;
    Pos hd=env.snake.front(); int best_a=safe[0]; float best_s=-1e9f;
    for (int a:safe){
        Pos nx{hd.r+DELTA[a].r,hd.c+DELTA[a].c};
        int space=env.flood_fill(nx); Pos fd=env.nearest_food(hd);
        float dist=fabsf(float(fd.r-nx.r))+fabsf(float(fd.c-nx.c));
        float s=space*2.f-dist;
        if(s>best_s){best_s=s;best_a=a;}
    }
    return best_a;
}

float reward_for_agent(SnakeEnv& env, int agent, int /*dist_before*/, int /*space_before*/,
                        const array<bool,N_AGENTS>& ate, const array<bool,N_AGENTS>& died,
                        const array<int,N_AGENTS>& killer, bool& done_out,
                        const array<DeathReason,N_AGENTS>* /*dreasons*/=nullptr) {
    // Simplified reward: +1 food, -1 death, -0.01/step, +1 kill
    // Removed: type-specific death penalties, space shaping, distance shaping,
    //          starvation penalty, length-advantage bonus, win/timeout bonus.
    // Rationale: complex shaping created reward-hacking incentives and
    //   misaligned the value function with actual food-collection objective.
    int kills=0;
    for(int j=0;j<N_AGENTS;j++) if(died[j]&&killer[j]==agent) kills++;
    if (died[agent]) {
        done_out=true;
        return -1.f + 1.f*kills;
    }
    float r = ate[agent] ? 1.f : -0.01f;
    r += 1.f * kills;
    int na=0; for(int i=0;i<N_AGENTS;i++) if(!env.snakes[i].empty()) na++;
    done_out=false;
    if(na<=1){done_out=true;}
    else if(env.steps_taken>=env.max_steps){done_out=true;}
    return r;
}

// ════════════════════════════════════════════════════════════════════════════
// §6 — TRAJECTORY BUFFER + GAE
// ════════════════════════════════════════════════════════════════════════════
struct Step {
    array<float,STATE_DIM> state;
    int action;
    float reward, value, log_prob;
    bool done;
};

struct Trajectory {
    vector<Step> steps;
    float last_value = 0.f;  // bootstrap value at end
    int foods_eaten = 0;
    int alive_steps = 0;
};

// Compute GAE advantages and lambda-returns
pair<vector<float>,vector<float>> compute_gae(const Trajectory& traj,
                                               float gamma=0.97f, float lam=0.95f) {
    int T=(int)traj.steps.size();
    vector<float> adv(T,0.f), ret(T,0.f);
    float gae=0.f;
    for (int t=T-1;t>=0;t--) {
        float next_val = (t==T-1) ? (traj.steps[t].done?0.f:traj.last_value)
                                  : (traj.steps[t].done?0.f:traj.steps[t+1].value);
        float delta=traj.steps[t].reward+gamma*next_val-traj.steps[t].value;
        gae=delta+gamma*lam*(traj.steps[t].done?0.f:gae);
        adv[t]=gae;
        ret[t]=adv[t]+traj.steps[t].value;
    }
    return {adv, ret};
}

// ════════════════════════════════════════════════════════════════════════════
// §7 — PPO UPDATE (Proximal Policy Optimization)
// ════════════════════════════════════════════════════════════════════════════
struct A2CStats {
    float policy_loss=0.f, value_loss=0.f, entropy=0.f, wm_loss=0.f;
    int n=0;
};

A2CStats update_agent(PolicyValueNet& net, WorldModel& wm,
                      const Trajectory& traj,
                      float lr, float entropy_coef, float value_coef, float wm_coef,
                      float gamma=0.97f, float lam=0.95f,
                      int ppo_epochs=4, float clip_eps=0.2f) {
    auto [adv, ret] = compute_gae(traj, gamma, lam);
    int T=(int)traj.steps.size();
    if (T==0) return {};

    // Normalize advantages
    float mean=0.f, var=0.f;
    for (auto v:adv) mean+=v; mean/=T;
    for (auto v:adv) var+=(v-mean)*(v-mean); var/=T;
    float std_adv=sqrtf(var+1e-8f);
    for (auto& v:adv) v=(v-mean)/std_adv;

    // Store old log probs and old values from trajectory (collected with old policy)
    vector<float> old_log_probs(T), old_vals(T);
    for (int t=0;t<T;t++) {
        old_log_probs[t] = traj.steps[t].log_prob;
        old_vals[t]      = traj.steps[t].value;
    }

    // Build shuffled index array for mini-batch PPO
    static const int MINI_BATCH = 8;
    vector<int> idx(T);
    for (int i=0;i<T;i++) idx[i]=i;

    A2CStats stats; stats.n=T;

    // PPO epochs
    for (int epoch=0; epoch<ppo_epochs; epoch++) {
        // Shuffle indices each epoch
        for (int i=T-1;i>0;i--) {
            uniform_int_distribution<int> d(0,i);
            // use a simple LCG-like swap deterministically per epoch+i
            int j = (i * 1664525 + 1013904223 + epoch * 22695477) % (i+1);
            swap(idx[i], idx[j]);
        }

        net.zero_grad();

        // Process mini-batches
        for (int mb_start=0; mb_start<T; mb_start+=MINI_BATCH) {
            int mb_end = min(mb_start+MINI_BATCH, T);
            for (int mi=mb_start; mi<mb_end; mi++) {
                int t = idx[mi];
                const Step& s = traj.steps[t];

                // Forward pass to get current policy probs and value
                auto [probs, val_v] = net.forward(s.state);
                float cur_val = val_v;

                // Compute ratio = new_prob / old_prob
                float new_log_prob = logf(probs[s.action]+1e-8f);
                float ratio = expf(new_log_prob - old_log_probs[t]);

                // Clipped PPO objective: min(ratio*adv, clip(ratio, 1-eps, 1+eps)*adv)
                float ratio_clipped = max(1.f-clip_eps, min(1.f+clip_eps, ratio));
                float ppo_obj = min(ratio*adv[t], ratio_clipped*adv[t]);
                // gradient of -ppo_obj w.r.t. logits via policy gradient
                // If ratio < clip, gradient flows; if clipped on wrong side, gradient = 0
                float grad_scale;
                if (ratio*adv[t] <= ratio_clipped*adv[t]) {
                    // unclipped path: gradient via ratio
                    grad_scale = adv[t];
                } else {
                    // clipped path: no gradient
                    grad_scale = 0.f;
                }

                // Value clip: clip cur_val to [old_val - 0.5, old_val + 0.5]
                float val_clipped = max(old_vals[t]-0.5f, min(old_vals[t]+0.5f, cur_val));
                float val_loss_unclipped = (cur_val - ret[t])*(cur_val - ret[t]);
                float val_loss_clipped   = (val_clipped - ret[t])*(val_clipped - ret[t]);
                // Use max of both for conservative value update
                float eff_val_ret = (val_loss_clipped >= val_loss_unclipped) ? ret[t] :
                                     (cur_val < old_vals[t]-0.5f ? old_vals[t]-0.5f :
                                      cur_val > old_vals[t]+0.5f ? old_vals[t]+0.5f :
                                      ret[t]);

                // Entropy
                float H=0.f; for(auto& p:probs) H-=p*logf(p+1e-8f);

                // Accumulate gradients via backward_step (uses grad_scale as advantage)
                net.backward_step(s.state, s.action, grad_scale, eff_val_ret, entropy_coef, value_coef);

                // Track stats (last epoch only to avoid duplicate counting)
                if (epoch == ppo_epochs-1) {
                    stats.entropy += H;
                    stats.policy_loss += -ppo_obj;
                    stats.value_loss  += val_loss_unclipped;
                }
            }
        }

        // Apply Adam after each epoch
        net.apply_adam(T, lr);
    }

    // World model update: single pass (no epochs), after PPO
    for (int t=0;t<T-1;t++) {
        const Step& s  = traj.steps[t];
        const Step& sn = traj.steps[t+1];
        if (wm_coef>0.f) {
            bool lost_space=(sn.state[9+0]<s.state[9+0]-0.1f||
                             sn.state[9+1]<s.state[9+1]-0.1f);
            float wl=wm.update(s.state, s.action, sn.state,
                               s.done, s.reward>5.f, lost_space, lr*wm_coef);
            stats.wm_loss+=wl;
        }
    }

    stats.policy_loss/=T; stats.value_loss/=T;
    stats.entropy/=T; stats.wm_loss/=max(1,T-1);
    return stats;
}

// Forward declaration (defined in §7b)
struct MCTSNode;
int mcts_action(PolicyValueNet& net, WorldModel& wm,
                const array<float,STATE_DIM>& root_state,
                const vector<int>& safe,
                int n_sims=50, int depth=3, float c_puct=1.5f, float gamma=0.97f);

// Collect trajectory for one agent (T steps or until episode done)
// opponents: list of opponent networks (nullptr=use heuristic for all opponents)
// use_mcts: use MCTS search instead of policy directly (slower but stronger)
Trajectory collect_trajectory(PolicyValueNet& net, SnakeEnv& env,
                               int T, mt19937& rng, float epsilon=0.f,
                               const vector<PolicyValueNet*>* opponents=nullptr,
                               WorldModel* wm_for_mcts=nullptr,
                               int mcts_sims=0) {
    Trajectory traj;
    bool ep_done=false;
    int foods=0; int steps_alive=0;

    for (int t=0;t<T;t++) {
        if (!env.alive) { env.reset(); }

        auto s=env.encode_state_for(env.ego);
        auto [probs,val]=net.forward(s);
        auto safe=env.safe_actions_for(env.ego);

        // Choose ego action
        int action;
        if (safe.empty()) {
            action=0;
        } else if (mcts_sims>0 && wm_for_mcts) {
            // MCTS search
            action = mcts_action(net, *wm_for_mcts, s, safe, mcts_sims);
        } else if (epsilon>0.f) {
            uniform_real_distribution<float> u(0.f,1.f);
            if (u(rng)<epsilon) {
                uniform_int_distribution<int> d(0,(int)safe.size()-1);
                action=safe[d(rng)];
            } else {
                action=net.masked_greedy(s,safe);
            }
        } else {
            // Sample from policy (entropy = natural exploration)
            discrete_distribution<int> dd(probs.begin(),probs.end());
            action=dd(rng);
            if (find(safe.begin(),safe.end(),action)==safe.end()&&!safe.empty())
                action=net.masked_greedy(s,safe);
        }

        float log_prob=logf(probs[action]+1e-8f);

        // Pre-step state for reward computation
        Pos hd=env.snakes[env.ego].front();
        Pos fd=env.nearest_food(hd);
        int dist_before=abs(fd.r-hd.r)+abs(fd.c-hd.c);
        int space_before=env.flood_fill_for(env.ego,hd);

        // Build actions for all agents
        array<int,N_AGENTS> actions{};
        for(int i=0;i<N_AGENTS;i++){
            if(env.snakes[i].empty()){actions[i]=-1;continue;}
            if(i==env.ego){ actions[i]=action; continue; }
            // Self-play: use opponent network if provided
            if(opponents && (i-1)<(int)opponents->size() && (*opponents)[i-1]){
                auto ops=env.encode_state_for(i);
                auto osafe=env.safe_actions_for(i);
                actions[i]=(*opponents)[i-1]->masked_greedy(ops,osafe);
            } else {
                actions[i]=env.heuristic_move(i);
            }
        }

        array<bool,N_AGENTS> ate{},died{};
        array<int,N_AGENTS> killer{};
        array<DeathReason,N_AGENTS> dreasons{};
        env.step_all(actions,ate,died,killer,&dreasons);

        bool done_i=false;
        float r=reward_for_agent(env,env.ego,dist_before,space_before,ate,died,killer,done_i,&dreasons);

        if(ate[env.ego]) foods++;
        steps_alive++;
        if(done_i) env.alive=false;

        traj.steps.push_back({s,action,r,val,log_prob,done_i});
        if(done_i) { ep_done=true; break; }
    }

    if (!ep_done && env.alive) {
        auto s=env.encode_state_for(env.ego);
        auto [p,v]=net.forward(s);
        traj.last_value=v;
    } else {
        traj.last_value=0.f;
    }
    traj.foods_eaten=foods;
    traj.alive_steps=steps_alive;
    return traj;
}

// ════════════════════════════════════════════════════════════════════════════
// §7b — MCTS WITH WORLD MODEL
// ════════════════════════════════════════════════════════════════════════════
struct MCTSNode {
    array<float,N_ACTIONS> prior{};    // from policy network
    array<float,N_ACTIONS> q_sum{};   // accumulated Q-values
    array<int,N_ACTIONS>   visits{};  // visit count per action
    int total_visits = 1;

    int select(float c_puct=1.5f) const {
        int best=0; float best_u=-1e9f;
        for(int a=0;a<N_ACTIONS;a++){
            int n=visits[a];
            float q=(n>0)?q_sum[a]/n:0.f;
            float u=c_puct*prior[a]*sqrtf((float)total_visits)/max(1,n+1);
            if(q+u>best_u){best_u=q+u;best=a;}
        }
        return best;
    }
};

// AlphaZero-style MCTS using WorldModel for rollout at depth D
// Returns best action index
int mcts_action(PolicyValueNet& net, WorldModel& wm,
                const array<float,STATE_DIM>& root_state,
                const vector<int>& safe,
                int n_sims, int depth, float c_puct, float gamma) {
    MCTSNode root;
    auto [root_probs, root_v] = net.forward(root_state);
    root.prior = root_probs;

    for(int sim=0;sim<n_sims;sim++){
        // Traverse depth steps using world model
        array<float,STATE_DIM> s = root_state;
        float cumulative_discount = 1.f;
        float total_value = 0.f;
        bool dead = false;

        // Track actions taken at each depth level (only first level affects root)
        int first_action = root.select(c_puct);

        // Mask unsafe actions at root
        if(!safe.empty()){
            if(find(safe.begin(),safe.end(),first_action)==safe.end()){
                // Reselect from safe actions using prior
                first_action=safe[0];
                float best_p=root.prior[first_action];
                for(int a:safe) if(root.prior[a]>best_p){best_p=root.prior[a];first_action=a;}
            }
        }

        // Rollout from root using world model
        int action_at_root = first_action;
        for(int d=0;d<depth&&!dead;d++){
            int act = (d==0) ? action_at_root : [&](){
                auto [p,v]=net.forward(s);
                int ba=0; for(int a=1;a<N_ACTIONS;a++) if(p[a]>p[ba]) ba=a;
                return ba;
            }();

            auto pred = wm.forward(s, act);

            // Value at this step
            float step_value;
            if(pred.death_prob > 0.7f){
                step_value = -1.f; dead = true;
            } else {
                step_value = pred.food_prob*0.5f - pred.space_loss_prob*0.2f - pred.death_prob*0.5f;
                s = pred.next_state;
            }
            total_value += cumulative_discount * step_value;
            cumulative_discount *= gamma;
        }

        // Bootstrap leaf value
        if(!dead){
            auto [lp,lv] = net.forward(s);
            total_value += cumulative_discount * lv;
        }

        // Backprop to root
        root.q_sum[action_at_root] += total_value;
        root.visits[action_at_root]++;
        root.total_visits++;
    }

    // Select most visited action (robust to Q-value noise)
    int best=0;
    if(!safe.empty()){
        best=safe[0];
        for(int a:safe) if(root.visits[a]>root.visits[best]) best=a;
    } else {
        for(int a=1;a<N_ACTIONS;a++) if(root.visits[a]>root.visits[best]) best=a;
    }
    return best;
}

// ════════════════════════════════════════════════════════════════════════════
// §7c — NOVELTY ARCHIVE (behavioral diversity, anti-collapse)
// ════════════════════════════════════════════════════════════════════════════
struct NoveltyArchive {
    struct BD { float x, y; };   // behavioral descriptor (food_eff, surv_rate)
    vector<BD> archive;
    static const int MAX_SIZE = 2000;
    static const int K_NEAREST = 5;

    float novelty(float x, float y) const {
        if(archive.empty()) return 1.f;
        vector<float> dists;
        dists.reserve(archive.size());
        for(auto& b:archive) dists.push_back(hypotf(x-b.x, y-b.y));
        sort(dists.begin(), dists.end());
        float sum=0.f;
        int k=min(K_NEAREST,(int)dists.size());
        for(int i=0;i<k;i++) sum+=dists[i];
        return sum/k;
    }

    void add(float x, float y) {
        archive.push_back({x,y});
        if((int)archive.size()>MAX_SIZE)
            archive.erase(archive.begin());
    }
};

// ════════════════════════════════════════════════════════════════════════════
// §8 — MAP-ELITES ARCHIVE
// ════════════════════════════════════════════════════════════════════════════
struct MAPElites {
    static const int GRID = 10;

    struct Cell {
        bool occupied = false;
        float fitness = -1e30f;
        float bc_x = 0.f;  // food_efficiency (foods/steps, 0..0.1 → bin 0..9)
        float bc_y = 0.f;  // survival_rate (steps/max_steps, 0..1 → bin 0..9)
        PolicyValueNet net;
    };

    array<array<Cell,GRID>,GRID> grid{};
    int n_occupied = 0;
    int total_insertions = 0;
    int total_improvements = 0;

    static int x_bin(float x) { return min(GRID-1, max(0, (int)(x*GRID*10))); }
    static int y_bin(float y) { return min(GRID-1, max(0, (int)(y*GRID)));     }

    bool try_insert(const PolicyValueNet& net, float fitness, float bc_x, float bc_y) {
        int xi=x_bin(bc_x), yi=y_bin(bc_y);
        auto& cell=grid[xi][yi];
        total_insertions++;
        if (!cell.occupied || fitness>cell.fitness) {
            bool new_cell=!cell.occupied;
            cell.occupied=true;
            cell.fitness=fitness;
            cell.bc_x=bc_x; cell.bc_y=bc_y;
            cell.net=net;
            if (new_cell) n_occupied++;
            else total_improvements++;
            return true;
        }
        return false;
    }

    // Sample a random occupied cell's network (for opponent selection)
    const PolicyValueNet* sample_random(mt19937& rng) const {
        vector<const PolicyValueNet*> occupied;
        for (auto& row:grid) for(auto& c:row) if(c.occupied) occupied.push_back(&c.net);
        if (occupied.empty()) return nullptr;
        uniform_int_distribution<int> d(0,(int)occupied.size()-1);
        return occupied[d(rng)];
    }

    // Best cell by fitness
    const Cell* best_cell() const {
        const Cell* best=nullptr;
        for (auto& row:grid) for(auto& c:row) if(c.occupied&&(!best||c.fitness>best->fitness)) best=&c;
        return best;
    }

    // ASCII art visualization (10x10 grid)
    string to_ascii() const {
        string out="MAP-Elites (x=food_eff, y=survival)\n";
        out+="    ";
        for(int x=0;x<GRID;x++){char buf[8];snprintf(buf,8,"%3d%%",(x*10));out+=buf;}
        out+="\n";
        for(int y=GRID-1;y>=0;y--){
            char buf[8]; snprintf(buf,8,"%3d%%",(y*10)); out+=buf; out+=" ";
            for(int x=0;x<GRID;x++){
                auto& c=grid[x][y];
                if(!c.occupied){out+="  .  ";}
                else{char b2[8];snprintf(b2,8," %3.0f ",c.fitness);out+=b2;}
            }
            out+="\n";
        }
        return out;
    }

    void save(ofstream& f) const {
        const char magic[4]={'M','A','P','1'};
        f.write(magic,4);
        f.write((char*)&n_occupied,4);
        for(int x=0;x<GRID;x++) for(int y=0;y<GRID;y++){
            auto& c=grid[x][y];
            f.write((char*)&c.occupied,1);
            f.write((char*)&c.fitness,4);
            f.write((char*)&c.bc_x,4);
            f.write((char*)&c.bc_y,4);
            if(c.occupied) c.net.save(f);
        }
    }

    bool load(ifstream& f) {
        char magic[4]; f.read(magic,4);
        if(strncmp(magic,"MAP1",4)!=0) return false;
        f.read((char*)&n_occupied,4);
        for(int x=0;x<GRID;x++) for(int y=0;y<GRID;y++){
            auto& c=grid[x][y];
            f.read((char*)&c.occupied,1);
            f.read((char*)&c.fitness,4);
            f.read((char*)&c.bc_x,4);
            f.read((char*)&c.bc_y,4);
            if(c.occupied) c.net.load(f);
        }
        return true;
    }
};

static const int POP_SIZE = 16;

// ════════════════════════════════════════════════════════════════════════════
// §9 — AGENT + POPULATION + PBT
// ════════════════════════════════════════════════════════════════════════════
struct Agent {
    PolicyValueNet net;
    WorldModel wm;
    int id = 0;

    // Hyperparams (evolved by PBT)
    float lr = 1e-3f;
    float gamma = 0.97f;
    float entropy_coef = 0.01f;
    float value_coef = 0.5f;
    float wm_coef = 0.1f;

    // PPO hyperparams
    int   ppo_epochs = 4;
    float clip_eps   = 0.2f;

    // Stats (rolling average over last 100 episodes)
    float elo = 1500.f;
    float avg_reward = 0.f;
    float avg_food = 0.f;
    float avg_survival = 0.f;
    int total_episodes = 0;
    int generation = 0;
    int parent_id = -1;

    // MAP-Elites: full-episode behavioral descriptor tracking
    int   ep_steps_acc = 0;   // accumulated steps in current episode
    int   ep_food_acc  = 0;   // accumulated foods in current episode
    float real_avg_survival = 0.f;  // EMA of full-episode survival
    float real_avg_food_eff = 0.f;  // EMA of full-episode food efficiency

    // Fitness for PBT ranking
    float fitness() const { return avg_food + 0.1f*avg_survival; }

    Agent() {}
    Agent(int id_, int state_dim, int hidden, mt19937& rng)
        : net(state_dim, hidden, rng), wm(state_dim, hidden, rng), id(id_) {}

    void update_stats(float episode_reward, float food_eff, float surv_rate) {
        float alpha = 0.05f;  // EMA
        avg_reward  = (1-alpha)*avg_reward  + alpha*episode_reward;
        avg_food    = (1-alpha)*avg_food    + alpha*food_eff;
        avg_survival= (1-alpha)*avg_survival+ alpha*surv_rate;
        total_episodes++;
    }
};

// ════════════════════════════════════════════════════════════════════════════
// §9b — META-CONTROLLER (adaptive LR, entropy annealing, MCTS curriculum)
// ════════════════════════════════════════════════════════════════════════════
struct MetaController {
    static const int HIST = 3;
    struct AgentMeta {
        float fitness_hist[HIST] = {};
        int   hist_idx = 0;
        int   plateau_count = 0;
        bool  full = false;

        void record(float fit) {
            fitness_hist[hist_idx % HIST] = fit;
            hist_idx++;
            if (hist_idx >= HIST) full = true;
        }
        float trend() const {
            if (!full) return 0.f;
            float old_avg = 0.f, new_avg = 0.f;
            for (int i = 0; i < HIST/2; i++) old_avg += fitness_hist[i];
            for (int i = HIST/2; i < HIST; i++) new_avg += fitness_hist[i];
            old_avg /= max(1, HIST/2);
            new_avg /= max(1, HIST - HIST/2);
            return new_avg - old_avg;
        }
    };
    array<AgentMeta, POP_SIZE> meta;
    int mcts_sims = 0;
    float selfplay_ratio = 0.0f;
    int selfplay_start_ep = 5000;

    void record_fitness(int agent_id, float fit) {
        meta[agent_id % POP_SIZE].record(fit);
    }

    void adapt_hyperparams(array<Agent, POP_SIZE>& agents, int actual_pop, mt19937& /*rng*/) {
        for (int i = 0; i < actual_pop; i++) {
            float t = meta[i].trend();
            Agent& a = agents[i];
            if (t > 0.01f) {
                a.entropy_coef = clamp(a.entropy_coef * 0.97f, 1e-4f, 0.1f);
                a.lr = clamp(a.lr * 1.02f, 1e-4f, 1e-2f);
                meta[i].plateau_count = 0;
            } else if (t < -0.005f) {
                a.entropy_coef = clamp(a.entropy_coef * 1.10f, 1e-4f, 0.1f);
                a.lr = clamp(a.lr * 0.92f, 1e-4f, 1e-2f);
                meta[i].plateau_count++;
            } else {
                a.entropy_coef = clamp(a.entropy_coef * 1.03f, 1e-4f, 0.1f);
                a.lr = clamp(a.lr * 0.98f, 1e-4f, 1e-2f);
                meta[i].plateau_count++;
            }
        }
    }

    void update_curriculum(int archive_cells, int global_ep) {
        if (global_ep < selfplay_start_ep) { selfplay_ratio = 0.f; return; }
        if (archive_cells >= 80) { selfplay_ratio = 0.7f; mcts_sims = 20; }
        else if (archive_cells >= 50) { selfplay_ratio = 0.5f; mcts_sims = 10; }
        else if (archive_cells >= 20) { selfplay_ratio = 0.3f; mcts_sims = 0; }
        else { selfplay_ratio = 0.1f; mcts_sims = 0; }
    }
};

struct Population {
    array<Agent, POP_SIZE> agents;
    MAPElites archive;
    NoveltyArchive novelty_archive;
    mt19937 rng;
    int global_episode = 0;

    Population(uint32_t seed, int hidden=128) : rng(seed) {
        mt19937 init_rng(seed);
        for (int i=0;i<POP_SIZE;i++) {
            agents[i]=Agent(i, STATE_DIM, hidden, init_rng);
            // Diversify initial hyperparams
            uniform_real_distribution<float> ulr(5e-4f,2e-3f);
            uniform_real_distribution<float> ugamma(0.95f,0.99f);
            uniform_real_distribution<float> uent(0.005f,0.05f);
            agents[i].lr=ulr(init_rng);
            agents[i].gamma=ugamma(init_rng);
            agents[i].entropy_coef=uent(init_rng);
        }
    }

    // PBT: truncation selection + perturbation
    void pbt_step() {
        // Sort by fitness
        array<int,POP_SIZE> idx; for(int i=0;i<POP_SIZE;i++) idx[i]=i;
        sort(idx.begin(),idx.end(),[&](int a,int b){return agents[a].fitness()>agents[b].fitness();});

        int n_replace = POP_SIZE/4;  // bottom 25%
        // bottom n_replace copies from top n_replace
        for (int k=0;k<n_replace;k++) {
            int src=idx[k];
            int dst=idx[POP_SIZE-1-k];
            int dst_id=agents[dst].id;
            int dst_gen=agents[dst].generation;
            // Copy network weights
            agents[dst].net = agents[src].net;
            agents[dst].wm  = agents[src].wm;
            // Perturb hyperparams ×U(0.8, 1.2)
            uniform_real_distribution<float> u(0.8f,1.2f);
            agents[dst].lr           = clamp(agents[src].lr*u(rng), 1e-4f, 1e-2f);
            agents[dst].gamma        = clamp(agents[src].gamma*u(rng), 0.9f, 0.999f);
            agents[dst].entropy_coef = clamp(agents[src].entropy_coef*u(rng), 1e-4f, 0.1f);
            agents[dst].value_coef   = clamp(agents[src].value_coef*u(rng), 0.1f, 1.f);
            agents[dst].id           = dst_id;
            agents[dst].generation   = dst_gen+1;
            agents[dst].parent_id    = src;
            agents[dst].avg_reward=0.f; agents[dst].avg_food=0.f; agents[dst].avg_survival=0.f;
        }
    }
};

// ════════════════════════════════════════════════════════════════════════════
// §10 — SERIALIZATION
// ════════════════════════════════════════════════════════════════════════════
bool save_agent(const Agent& a, const string& path) {
    ofstream f(path, ios::binary);
    if (!f) return false;
    const char magic[8]="SNKEVO1";
    f.write(magic,8);
    a.net.save(f); a.wm.save(f);
    f.write((char*)&a.lr,4); f.write((char*)&a.gamma,4);
    f.write((char*)&a.entropy_coef,4); f.write((char*)&a.value_coef,4);
    f.write((char*)&a.elo,4); f.write((char*)&a.avg_food,4);
    f.write((char*)&a.avg_survival,4);
    int g=a.generation; f.write((char*)&g,4);
    return true;
}

bool load_agent(Agent& a, const string& path) {
    ifstream f(path, ios::binary);
    if (!f) return false;
    char magic[8]; f.read(magic,8);
    if (strncmp(magic,"SNKEVO1",7)!=0) return false;
    if (!a.net.load(f)) return false;
    if (!a.wm.load(f))  return false;
    f.read((char*)&a.lr,4); f.read((char*)&a.gamma,4);
    f.read((char*)&a.entropy_coef,4); f.read((char*)&a.value_coef,4);
    f.read((char*)&a.elo,4); f.read((char*)&a.avg_food,4);
    f.read((char*)&a.avg_survival,4);
    int g; f.read((char*)&g,4); a.generation=g;
    return true;
}

// Quick eval: average reward over N episodes (greedy policy)
float eval_agent(PolicyValueNet& net, int board, int max_steps, uint32_t seed, int episodes) {
    double total=0.0;
    for (int ep=0;ep<episodes;ep++) {
        SnakeEnv e(board, max_steps, seed+(uint32_t)ep+1);
        double ep_r=0.0;
        while (e.alive) {
            auto s=e.encode_state_for(e.ego);
            auto safe=e.safe_actions_for(e.ego);
            int a=net.masked_greedy(s,safe);
            Pos hd=e.snakes[e.ego].front(); Pos fd=e.nearest_food(hd);
            int db=abs(fd.r-hd.r)+abs(fd.c-hd.c); int sb=e.flood_fill_for(e.ego,hd);
            array<int,N_AGENTS> actions{};
            for(int i=0;i<N_AGENTS;i++) actions[i]=e.snakes[i].empty()?-1:(i==e.ego?a:e.heuristic_move(i));
            array<bool,N_AGENTS> ate{},died{}; array<int,N_AGENTS> killer{};
            e.step_all(actions,ate,died,killer);
            bool done; float r=reward_for_agent(e,e.ego,db,sb,ate,died,killer,done);
            ep_r+=r; if(done) e.alive=false;
        }
        total+=ep_r;
    }
    return (float)(total/max(1,episodes));
}

// ════════════════════════════════════════════════════════════════════════════
// §11 — MODE: evo_train
// ════════════════════════════════════════════════════════════════════════════
void mode_evo_train(int argc, char** argv) {
    int pop_size     = get_arg_i(argc,argv,"pop",POP_SIZE);
    int episodes     = get_arg_i(argc,argv,"episodes",50000);
    int board        = get_arg_i(argc,argv,"board",20);
    int max_steps    = get_arg_i(argc,argv,"max_steps",400);
    int hidden       = get_arg_i(argc,argv,"hidden",128);
    int traj_len     = get_arg_i(argc,argv,"traj_len",128);
    int pbt_every    = get_arg_i(argc,argv,"pbt_every",500);
    int eval_every   = get_arg_i(argc,argv,"eval_every",1000);
    int eval_eps     = get_arg_i(argc,argv,"eval_eps",20);
    int log_every    = get_arg_i(argc,argv,"log_every",100);
    int seed         = get_arg_i(argc,argv,"seed",42);
    int selfplay_start = get_arg_i(argc,argv,"selfplay_start",5000);
    float selfplay_ratio = (float)get_arg_d(argc,argv,"selfplay_ratio",0.5);
    float novelty_coef = (float)get_arg_d(argc,argv,"novelty_coef",0.05);
    string out_dir   = get_arg(argc,argv,"out_dir","models/evo");

    system(("mkdir -p " + out_dir).c_str());

    cerr << "╔══════════════════════════════════════════════╗\n";
    cerr << "║  snake_evo — Population-Based Training v2    ║\n";
    cerr << "╠══════════════════════════════════════════════╣\n";
    cerr << "║  pop=" << pop_size << " episodes=" << episodes << " hidden=" << hidden << "\n";
    cerr << "║  board=" << board << " state_dim=" << STATE_DIM << " selfplay_start=" << selfplay_start << "\n";
    cerr << "╚══════════════════════════════════════════════╝\n";

    Population pop((uint32_t)seed, hidden);
    int actual_pop = min(pop_size, POP_SIZE);
    MetaController meta_ctrl;
    meta_ctrl.selfplay_start_ep = selfplay_start;

    vector<SnakeEnv> envs;
    for (int i=0;i<actual_pop;i++) envs.emplace_back(board,max_steps,(uint32_t)(seed+i+1));

    float best_eval = -1e9f;
    string best_path = out_dir+"/best.evo";
    auto t_start = chrono::steady_clock::now();

    // Training journal (CSV for analysis)
    string journal_path = out_dir+"/train_log.csv";
    ofstream journal(journal_path);
    if(journal) journal << "ep,agent,fitness,food_eff,surv_rate,archive_cells,mode,mcts_sims\n";

    for (int ep=0; ep<episodes; ep++) {
        int agent_idx = ep % actual_pop;
        Agent& agent = pop.agents[agent_idx];
        SnakeEnv& env = envs[agent_idx];

        // Meta-curriculum: auto-advance based on archive + episode count
        meta_ctrl.update_curriculum(pop.archive.n_occupied, ep);

        // Curriculum: select opponents from MAP-Elites archive
        vector<PolicyValueNet*> opponent_nets;
        bool use_selfplay = (meta_ctrl.selfplay_ratio > 0.f && pop.archive.n_occupied > 0);
        if(use_selfplay){
            int n_selfplay = max(1, (int)((N_AGENTS-1)*meta_ctrl.selfplay_ratio));
            for(int i=0;i<N_AGENTS-1;i++){
                if(i < n_selfplay){
                    const PolicyValueNet* opp = pop.archive.sample_random(pop.rng);
                    opponent_nets.push_back(const_cast<PolicyValueNet*>(opp));
                } else {
                    opponent_nets.push_back(nullptr);
                }
            }
        }

        // Collect trajectory (with MCTS if meta_ctrl prescribes it)
        const vector<PolicyValueNet*>* opp_ptr = use_selfplay ? &opponent_nets : nullptr;
        Trajectory traj = collect_trajectory(agent.net, env, traj_len, pop.rng, 0.f, opp_ptr,
                                              &agent.wm, meta_ctrl.mcts_sims);

        // PPO update
        A2CStats stats = update_agent(agent.net, agent.wm, traj,
                                       agent.lr, agent.entropy_coef,
                                       agent.value_coef, agent.wm_coef,
                                       agent.gamma, 0.95f,
                                       agent.ppo_epochs, agent.clip_eps);

        // Update agent stats
        float ep_r=0.f; for(auto& s:traj.steps) ep_r+=s.reward;
        float food_eff = (float)traj.foods_eaten / max(1,traj.alive_steps);
        float surv_rate = (float)traj.alive_steps / max_steps;
        agent.update_stats(ep_r, food_eff, surv_rate);

        // MAP-Elites full-episode behavioral descriptor tracking
        agent.ep_steps_acc += traj.alive_steps;
        agent.ep_food_acc  += traj.foods_eaten;
        bool ep_ended = !traj.steps.empty() && traj.steps.back().done;
        if (ep_ended) {
            float real_surv = (float)agent.ep_steps_acc / max(1, max_steps);
            float real_food = (float)agent.ep_food_acc  / max(1, agent.ep_steps_acc);
            float ema_alpha = 0.1f;
            agent.real_avg_survival = (1.f-ema_alpha)*agent.real_avg_survival + ema_alpha*real_surv;
            agent.real_avg_food_eff = (1.f-ema_alpha)*agent.real_avg_food_eff + ema_alpha*real_food;
            agent.ep_steps_acc = 0;
            agent.ep_food_acc  = 0;
        }

        // Novelty score + MAP-Elites insert
        // Use real full-episode BDs for archive diversity
        float bc_x = agent.real_avg_food_eff;    // full-episode food efficiency EMA
        float bc_y = agent.real_avg_survival;    // full-episode survival rate EMA
        float novelty = pop.novelty_archive.novelty(bc_x, bc_y);
        pop.novelty_archive.add(bc_x, bc_y);
        // Fitness = food + survival + novelty bonus
        float fit = traj.foods_eaten + 0.1f*surv_rate + novelty_coef*novelty;
        pop.archive.try_insert(agent.net, fit, bc_x, bc_y);
        meta_ctrl.record_fitness(agent_idx, fit);

        // Write to journal
        if(journal){
            string mode_str = use_selfplay ? "selfplay" : "heuristic";
            journal << (ep+1) << "," << agent_idx << ","
                    << fixed << setprecision(4) << fit << ","
                    << food_eff << "," << surv_rate << ","
                    << pop.archive.n_occupied << "," << mode_str << ","
                    << meta_ctrl.mcts_sims << "\n";
        }

        // PBT step + meta adapt
        if ((ep+1) % pbt_every == 0) {
            pop.pbt_step();
            meta_ctrl.adapt_hyperparams(pop.agents, actual_pop, pop.rng);
            cerr << "[PBT ep=" << (ep+1) << "] archive=" << pop.archive.n_occupied
                 << "/100 mcts=" << meta_ctrl.mcts_sims
                 << " selfplay=" << fixed << setprecision(2) << meta_ctrl.selfplay_ratio << "\n";
        }

        // Eval best agent
        if ((ep+1) % eval_every == 0) {
            // Find best agent in population by fitness
            int best_idx=0;
            for(int i=1;i<actual_pop;i++) if(pop.agents[i].fitness()>pop.agents[best_idx].fitness()) best_idx=i;
            float eval_r = eval_agent(pop.agents[best_idx].net, board, max_steps, (uint32_t)seed+99999, eval_eps);
            cerr << "[EVAL ep=" << (ep+1) << "] best_agent=" << best_idx << " eval_r=" << fixed << setprecision(2) << eval_r;
            if (eval_r > best_eval) {
                best_eval = eval_r;
                save_agent(pop.agents[best_idx], best_path);
                cerr << " ★ BEST";
            }
            cerr << " archive=" << pop.archive.n_occupied << "/100\n";
        }

        // Log
        if ((ep+1) % log_every == 0) {
            auto t_now = chrono::steady_clock::now();
            double elapsed = chrono::duration<double>(t_now-t_start).count();
            cerr << "[ep=" << setw(6) << (ep+1) << " " << fixed << setprecision(1) << elapsed << "s]";
            // Print fitness for each agent
            for(int i=0;i<actual_pop;i++) {
                cerr << " a" << i << "=" << fixed << setprecision(2) << pop.agents[i].fitness();
            }
            cerr << " arch=" << pop.archive.n_occupied << "\n";

            // Save checkpoint for best agent
            int best_i=0;
            for(int i=1;i<actual_pop;i++) if(pop.agents[i].fitness()>pop.agents[best_i].fitness()) best_i=i;
            string ckpt=out_dir+"/ckpt_ep"+to_string(ep+1)+"_a"+to_string(best_i)+".evo";
            save_agent(pop.agents[best_i], ckpt);
        }
    }

    // Save final archive
    string arch_path = out_dir+"/archive.map";
    ofstream f(arch_path, ios::binary);
    if(f) pop.archive.save(f);
    cerr << "\nFinal archive saved to " << arch_path << "\n";
    cerr << pop.archive.to_ascii();

    // Save each agent
    for(int i=0;i<actual_pop;i++) {
        string ap=out_dir+"/agent_"+to_string(i)+"_gen"+to_string(pop.agents[i].generation)+".evo";
        save_agent(pop.agents[i], ap);
    }
    cerr << "Done. Best eval_r=" << best_eval << "\n";
}

// ════════════════════════════════════════════════════════════════════════════
// §12 — MODE: evo_eval
// ════════════════════════════════════════════════════════════════════════════
void mode_evo_eval(int argc, char** argv) {
    string model_path = (argc>2) ? argv[2] : "";
    int episodes = get_arg_i(argc,argv,"episodes",200);
    int board    = get_arg_i(argc,argv,"board",20);
    int max_steps= get_arg_i(argc,argv,"max_steps",400);
    int seed     = get_arg_i(argc,argv,"seed",42);

    if(model_path.empty()){cerr<<"Usage: snake_evo evo_eval model.evo [--episodes=200]\n";return;}

    mt19937 rng((uint32_t)seed);
    Agent agent; agent.net=PolicyValueNet(STATE_DIM,128,rng); agent.wm=WorldModel(STATE_DIM,128,rng);
    if(!load_agent(agent,model_path)){cerr<<"Failed to load " << model_path << "\n";return;}

    cerr << "Evaluating " << model_path << " over " << episodes << " episodes...\n";

    // Compare vs baselines
    double dqn_r=0, greedy_r=0, random_r=0;
    for(int ep=0;ep<episodes;ep++){
        {   // A2C agent
            SnakeEnv e(board,max_steps,(uint32_t)(seed+ep+1));
            while(e.alive){
                auto s=e.encode_state_for(e.ego); auto safe=e.safe_actions_for(e.ego);
                int a=agent.net.masked_greedy(s,safe);
                Pos hd=e.snakes[e.ego].front();Pos fd=e.nearest_food(hd);
                int db=abs(fd.r-hd.r)+abs(fd.c-hd.c);int sb=e.flood_fill_for(e.ego,hd);
                array<int,N_AGENTS> acts{}; for(int i=0;i<N_AGENTS;i++) acts[i]=e.snakes[i].empty()?-1:(i==e.ego?a:e.heuristic_move(i));
                array<bool,N_AGENTS> ate{},died{};array<int,N_AGENTS> killer{};
                e.step_all(acts,ate,died,killer);
                bool done;float r=reward_for_agent(e,e.ego,db,sb,ate,died,killer,done);
                dqn_r+=r;if(done)e.alive=false;
            }
        }
        {   // Greedy flood baseline
            SnakeEnv e(board,max_steps,(uint32_t)(seed+ep+1));
            while(e.alive){
                int a=policy_greedy_flood(e);
                Pos hd=e.snakes[e.ego].front();Pos fd=e.nearest_food(hd);
                int db=abs(fd.r-hd.r)+abs(fd.c-hd.c);int sb=e.flood_fill_for(e.ego,hd);
                array<int,N_AGENTS> acts{}; for(int i=0;i<N_AGENTS;i++) acts[i]=e.snakes[i].empty()?-1:(i==e.ego?a:e.heuristic_move(i));
                array<bool,N_AGENTS> ate{},died{};array<int,N_AGENTS> killer{};
                e.step_all(acts,ate,died,killer);
                bool done;float r=reward_for_agent(e,e.ego,db,sb,ate,died,killer,done);
                greedy_r+=r;if(done)e.alive=false;
            }
        }
        {   // Random
            SnakeEnv e(board,max_steps,(uint32_t)(seed+ep+1));
            mt19937 rr((uint32_t)(seed+ep));
            while(e.alive){
                int a=policy_random(e,rr);
                Pos hd=e.snakes[e.ego].front();Pos fd=e.nearest_food(hd);
                int db=abs(fd.r-hd.r)+abs(fd.c-hd.c);int sb=e.flood_fill_for(e.ego,hd);
                array<int,N_AGENTS> acts{}; for(int i=0;i<N_AGENTS;i++) acts[i]=e.snakes[i].empty()?-1:(i==e.ego?a:e.heuristic_move(i));
                array<bool,N_AGENTS> ate{},died{};array<int,N_AGENTS> killer{};
                e.step_all(acts,ate,died,killer);
                bool done;float r=reward_for_agent(e,e.ego,db,sb,ate,died,killer,done);
                random_r+=r;if(done)e.alive=false;
            }
        }
    }
    cout << fixed << setprecision(2);
    cout << "╔════════════════════════════════╗\n";
    cout << "║  EVAL RESULTS (" << episodes << " episodes)\n";
    cout << "╠════════════════════════════════╣\n";
    cout << "║  A2C agent:    " << setw(8) << dqn_r/episodes    << " avg_reward\n";
    cout << "║  Greedy flood: " << setw(8) << greedy_r/episodes << " avg_reward\n";
    cout << "║  Random:       " << setw(8) << random_r/episodes << " avg_reward\n";
    cout << "╚════════════════════════════════╝\n";
}

// ════════════════════════════════════════════════════════════════════════════
// §13 — MODE: evo_duel
// ════════════════════════════════════════════════════════════════════════════
void mode_evo_duel(int argc, char** argv) {
    if (argc < 4) { cerr << "Usage: snake_evo evo_duel model_a.evo model_b.evo [--episodes=200]\n"; return; }
    string path_a=argv[2], path_b=argv[3];
    int episodes = get_arg_i(argc,argv,"episodes",200);
    int board    = get_arg_i(argc,argv,"board",20);
    int max_steps= get_arg_i(argc,argv,"max_steps",400);
    int seed     = get_arg_i(argc,argv,"seed",42);
    int split    = get_arg_i(argc,argv,"split",6);  // first `split` slots = agent A

    mt19937 rng((uint32_t)seed);
    Agent a_agent; a_agent.net=PolicyValueNet(STATE_DIM,128,rng); a_agent.wm=WorldModel(STATE_DIM,128,rng);
    Agent b_agent; b_agent.net=PolicyValueNet(STATE_DIM,128,rng); b_agent.wm=WorldModel(STATE_DIM,128,rng);
    if(!load_agent(a_agent,path_a)){cerr<<"Failed to load A: "<<path_a<<"\n";return;}
    if(!load_agent(b_agent,path_b)){cerr<<"Failed to load B: "<<path_b<<"\n";return;}

    int a_wins=0, b_wins=0, ties=0;
    double a_total_r=0, b_total_r=0;

    for (int ep=0; ep<episodes; ep++) {
        // Alternate: even episodes A is ego side, odd episodes B is ego side
        bool a_is_ego = (ep%2==0);
        PolicyValueNet& ego_net   = a_is_ego ? a_agent.net : b_agent.net;
        PolicyValueNet& opp_net   = a_is_ego ? b_agent.net : a_agent.net;

        SnakeEnv e(board,max_steps,(uint32_t)(seed+ep+1));
        double ego_r=0, opp_r=0;
        array<bool,N_AGENTS> alive_track{}; alive_track.fill(true);

        while (true) {
            bool any=false;
            for(int i=0;i<N_AGENTS;i++) if(alive_track[i]&&!e.snakes[i].empty()) {any=true;break;}
            if(!any||e.steps_taken>=e.max_steps) break;

            array<int,N_AGENTS> actions{};
            array<int,N_AGENTS> db{},sb{};
            for(int i=0;i<N_AGENTS;i++){
                if(e.snakes[i].empty()){actions[i]=-1;continue;}
                auto s=e.encode_state_for(i);
                auto safe=e.safe_actions_for(i);
                Pos hd=e.snakes[i].front();Pos fd=e.nearest_food(hd);
                db[i]=abs(fd.r-hd.r)+abs(fd.c-hd.c);sb[i]=e.flood_fill_for(i,hd);
                if(i<split) actions[i]=ego_net.masked_greedy(s,safe);
                else        actions[i]=opp_net.masked_greedy(s,safe);
            }
            array<bool,N_AGENTS> ate{},died{};array<int,N_AGENTS> killer{};
            e.step_all(actions,ate,died,killer);

            for(int i=0;i<N_AGENTS;i++){
                if(!alive_track[i]) continue;
                bool done; float r=reward_for_agent(e,i,db[i],sb[i],ate,died,killer,done);
                if(i<split) ego_r+=r; else opp_r+=r;
                if(done) alive_track[i]=false;
            }
        }

        // Determine winner by reward
        if(ego_r>opp_r+0.1f){ if(a_is_ego) a_wins++; else b_wins++; }
        else if(opp_r>ego_r+0.1f){ if(a_is_ego) b_wins++; else a_wins++; }
        else ties++;

        if(a_is_ego){ a_total_r+=ego_r; b_total_r+=opp_r; }
        else        { b_total_r+=ego_r; a_total_r+=opp_r; }
    }

    float a_wr=(float)a_wins/episodes;
    // Wilson 95% lower bound for challenger (B)
    float bw=(float)b_wins/episodes;
    float z=1.96f;
    float wilson_lo=(bw+z*z/(2*episodes)-z*sqrtf(bw*(1-bw)/episodes+z*z/(4.f*episodes*episodes)))/(1+z*z/episodes);

    cout << fixed << setprecision(4);
    cout << "CHALLENGER_WINRATE=" << (1.f-a_wr) << "\n";
    cout << "CHALLENGER_WILSON_LO=" << wilson_lo << "\n";
    cout << (wilson_lo>0.5f?"PROMOTE=1":"PROMOTE=0") << "\n";
    cerr << "A wins=" << a_wins << " B wins=" << b_wins << " ties=" << ties << "\n";
    cerr << "A avg_r=" << a_total_r/episodes << " B avg_r=" << b_total_r/episodes << "\n";
}

// ════════════════════════════════════════════════════════════════════════════
// §14 — MODE: evo_infer (backward compat — outputs single char action)
// ════════════════════════════════════════════════════════════════════════════
void mode_evo_infer(int argc, char** argv) {
    if (argc < 3) { cerr << "Usage: snake_evo evo_infer model.evo --state=f1,...,f27\n"; return; }
    string model_path = argv[2];
    string state_str  = get_arg(argc,argv,"state","");
    if (state_str.empty()) { cerr << "Missing --state=\n"; return; }

    mt19937 rng(0);
    Agent agent; agent.net=PolicyValueNet(STATE_DIM,128,rng); agent.wm=WorldModel(STATE_DIM,128,rng);
    if (!load_agent(agent, model_path)) {
        cerr << "Failed to load " << model_path << "\n"; return;
    }

    array<float,STATE_DIM> s{};
    stringstream ss(state_str);
    string tok; int i=0;
    while(getline(ss,tok,',')&&i<STATE_DIM) { try{s[i]=stof(tok);}catch(...){} i++; }

    auto [probs, val] = agent.net.forward(s);
    int best=0; for(int a=1;a<N_ACTIONS;a++) if(probs[a]>probs[best]) best=a;
    cout << ACTION_CHAR[best] << "\n";
}

// ════════════════════════════════════════════════════════════════════════════
// §15 — MODE: evo_archive (print MAP-Elites stats)
// ════════════════════════════════════════════════════════════════════════════
void mode_evo_archive(int argc, char** argv) {
    string arch_path = get_arg(argc,argv,"archive","models/evo/archive.map");
    ifstream f(arch_path, ios::binary);
    if(!f){cerr<<"Cannot open "<<arch_path<<"\n";return;}
    MAPElites archive;
    if(!archive.load(f)){cerr<<"Invalid archive format\n";return;}
    cout << archive.to_ascii();
    cout << "Occupied cells: " << archive.n_occupied << " / " << (MAPElites::GRID*MAPElites::GRID) << "\n";
    auto best=archive.best_cell();
    if(best) cout << "Best fitness: " << best->fitness << " at bc=(" << best->bc_x << "," << best->bc_y << ")\n";
}

// ════════════════════════════════════════════════════════════════════════════
// §16 — MODE: evo_mcts (play with MCTS search at test time)
// ════════════════════════════════════════════════════════════════════════════
void mode_evo_mcts(int argc, char** argv) {
    if (argc < 3) { cerr << "Usage: snake_evo evo_mcts model.evo [--episodes=50] [--sims=50]\n"; return; }
    string model_path = argv[2];
    int episodes  = get_arg_i(argc,argv,"episodes",50);
    int sims      = get_arg_i(argc,argv,"sims",50);
    int depth     = get_arg_i(argc,argv,"depth",3);
    int board     = get_arg_i(argc,argv,"board",20);
    int max_steps = get_arg_i(argc,argv,"max_steps",400);
    int seed      = get_arg_i(argc,argv,"seed",42);

    mt19937 rng((uint32_t)seed);
    Agent agent; agent.net=PolicyValueNet(STATE_DIM,128,rng); agent.wm=WorldModel(STATE_DIM,128,rng);
    if(!load_agent(agent,model_path)){cerr<<"Failed: "<<model_path<<"\n";return;}

    cerr << "MCTS eval: sims=" << sims << " depth=" << depth << " episodes=" << episodes << "\n";

    double mcts_r=0, policy_r=0;
    for(int ep=0;ep<episodes;ep++){
        // MCTS run
        {
            SnakeEnv e(board,max_steps,(uint32_t)(seed+ep+1));
            while(e.alive){
                auto s=e.encode_state_for(e.ego);
                auto safe=e.safe_actions_for(e.ego);
                int a=mcts_action(agent.net,agent.wm,s,safe,sims,depth,1.5f,0.97f);
                Pos hd=e.snakes[e.ego].front();Pos fd=e.nearest_food(hd);
                int db=abs(fd.r-hd.r)+abs(fd.c-hd.c);int sb=e.flood_fill_for(e.ego,hd);
                array<int,N_AGENTS> acts{}; for(int i=0;i<N_AGENTS;i++) acts[i]=e.snakes[i].empty()?-1:(i==e.ego?a:e.heuristic_move(i));
                array<bool,N_AGENTS> ate{},died{};array<int,N_AGENTS> killer{};
                e.step_all(acts,ate,died,killer);
                bool done;float r=reward_for_agent(e,e.ego,db,sb,ate,died,killer,done);
                mcts_r+=r;if(done)e.alive=false;
            }
        }
        // Policy-only run (baseline)
        {
            SnakeEnv e(board,max_steps,(uint32_t)(seed+ep+1));
            while(e.alive){
                auto s=e.encode_state_for(e.ego);
                auto safe=e.safe_actions_for(e.ego);
                int a=agent.net.masked_greedy(s,safe);
                Pos hd=e.snakes[e.ego].front();Pos fd=e.nearest_food(hd);
                int db=abs(fd.r-hd.r)+abs(fd.c-hd.c);int sb=e.flood_fill_for(e.ego,hd);
                array<int,N_AGENTS> acts{}; for(int i=0;i<N_AGENTS;i++) acts[i]=e.snakes[i].empty()?-1:(i==e.ego?a:e.heuristic_move(i));
                array<bool,N_AGENTS> ate{},died{};array<int,N_AGENTS> killer{};
                e.step_all(acts,ate,died,killer);
                bool done;float r=reward_for_agent(e,e.ego,db,sb,ate,died,killer,done);
                policy_r+=r;if(done)e.alive=false;
            }
        }
    }
    cout << fixed << setprecision(2);
    cout << "MCTS_REWARD="   << mcts_r/episodes   << "\n";
    cout << "POLICY_REWARD=" << policy_r/episodes << "\n";
    cout << "MCTS_GAIN="     << (mcts_r-policy_r)/max(1.0,abs(policy_r))*100.0 << "%\n";
}

// ════════════════════════════════════════════════════════════════════════════
// §17 — MODE: evo_benchmark (compare vs all existing models)
// ════════════════════════════════════════════════════════════════════════════
void mode_evo_benchmark(int argc, char** argv) {
    if (argc < 3) { cerr << "Usage: snake_evo evo_benchmark model.evo [--episodes=100]\n"; return; }
    string model_path = argv[2];
    int episodes  = get_arg_i(argc,argv,"episodes",100);
    int board     = get_arg_i(argc,argv,"board",20);
    int max_steps = get_arg_i(argc,argv,"max_steps",400);
    int seed      = get_arg_i(argc,argv,"seed",42);

    mt19937 rng((uint32_t)seed);
    Agent agent; agent.net=PolicyValueNet(STATE_DIM,128,rng); agent.wm=WorldModel(STATE_DIM,128,rng);
    if(!load_agent(agent,model_path)){cerr<<"Failed: "<<model_path<<"\n";return;}

    // Run ego agent vs various opponent configurations
    struct BenchResult { string name; double avg_r; int wins; int total; };
    vector<BenchResult> results;

    auto run_bench = [&](const string& name, auto action_fn) {
        double total_r=0; int wins=0;
        for(int ep=0;ep<episodes;ep++){
            SnakeEnv e(board,max_steps,(uint32_t)(seed+ep+1));
            double ep_r=0; bool ep_won=false;
            while(e.alive){
                auto s=e.encode_state_for(e.ego);
                auto safe=e.safe_actions_for(e.ego);
                int a=action_fn(s,safe,e);
                Pos hd=e.snakes[e.ego].front();Pos fd=e.nearest_food(hd);
                int db=abs(fd.r-hd.r)+abs(fd.c-hd.c);int sb=e.flood_fill_for(e.ego,hd);
                array<int,N_AGENTS> acts{}; for(int i=0;i<N_AGENTS;i++) acts[i]=e.snakes[i].empty()?-1:(i==e.ego?a:e.heuristic_move(i));
                array<bool,N_AGENTS> ate{},died{};array<int,N_AGENTS> killer{};
                e.step_all(acts,ate,died,killer);
                bool done;float r=reward_for_agent(e,e.ego,db,sb,ate,died,killer,done);
                ep_r+=r;
                // Check if ego is last survivor
                int na=0;for(int i=0;i<N_AGENTS;i++)if(!e.snakes[i].empty())na++;
                if(na<=1&&!e.snakes[e.ego].empty()) ep_won=true;
                if(done)e.alive=false;
            }
            total_r+=ep_r; if(ep_won) wins++;
        }
        results.push_back({name, total_r/episodes, wins, episodes});
    };

    run_bench("A2C-policy", [&](auto& s, auto& safe, auto& e){
        return agent.net.masked_greedy(s,safe);
    });
    run_bench("A2C-mcts20", [&](auto& s, auto& safe, auto& e){
        return mcts_action(agent.net,agent.wm,s,safe,20,3,1.5f,0.97f);
    });
    run_bench("greedy-flood", [&](auto& s, auto& safe, auto& e){
        return policy_greedy_flood(e);
    });
    run_bench("random", [&](auto& s, auto& safe, auto& e){
        mt19937 r2(42);
        return policy_random(e,r2);
    });

    // Print benchmark table
    cout << fixed << setprecision(2);
    cout << "╔═══════════════════════════════════════════╗\n";
    // extract filename from path
    string fname=model_path; auto sl=fname.rfind('/'); if(sl!=string::npos)fname=fname.substr(sl+1);
    cout << "║  BENCHMARK: " << fname << "\n";
    cout << "╠═══════════════════════════════════════════╣\n";
    for(auto& r:results){
        float wr=(float)r.wins/r.total;
        cout << "║  " << left << setw(15) << r.name
             << " avg_r=" << setw(8) << r.avg_r
             << " win%=" << setw(5) << (int)(wr*100) << "\n";
    }
    cout << "╚═══════════════════════════════════════════╝\n";
}

// ════════════════════════════════════════════════════════════════════════════
// ════════════════════════════════════════════════════════════════════════════
// §18 — MODE: evo_export (dump weights to JSON for Python/ONNX pipeline)
// ════════════════════════════════════════════════════════════════════════════
void mode_evo_export(int argc, char** argv) {
    if (argc < 3) { cerr << "Usage: snake_evo evo_export model.evo [--out=model.json]\n"; return; }
    string in_path  = argv[2];
    string out_path = get_arg(argc,argv,"out", in_path.substr(0,in_path.rfind('.'))+".json");

    mt19937 rng(0);
    Agent agent; agent.net=PolicyValueNet(STATE_DIM,128,rng); agent.wm=WorldModel(STATE_DIM,128,rng);
    if(!load_agent(agent,in_path)){cerr<<"Failed: "<<in_path<<"\n";return;}

    // Dump as JSON: {"layers":[{"W":[...],"b":[...]},...], "meta":{...}}
    auto dump_layer = [](const DenseLayer& l) {
        string s = "{\"W\":[";
        for(int i=0;i<(int)l.W.size();i++){ if(i) s+=","; s+=to_string(l.W[i]); }
        s+="],\"b\":[";
        for(int i=0;i<(int)l.b.size();i++){ if(i) s+=","; s+=to_string(l.b[i]); }
        s+="],\"in\":"+to_string(l.in_dim)+",\"out\":"+to_string(l.out_dim)+"}";
        return s;
    };

    ofstream f(out_path);
    if(!f){ cerr << "Cannot write " << out_path << "\n"; return; }
    f << "{\n";
    f << "  \"format\":\"snake_evo_v2\",\n";
    f << "  \"state_dim\":" << STATE_DIM << ",\n";
    f << "  \"n_actions\":" << N_ACTIONS << ",\n";
    f << "  \"hidden\":128,\n";
    f << "  \"elo\":" << agent.elo << ",\n";
    f << "  \"avg_food\":" << agent.avg_food << ",\n";
    f << "  \"avg_survival\":" << agent.avg_survival << ",\n";
    f << "  \"generation\":" << agent.generation << ",\n";
    f << "  \"encoder\":[\n";
    f << "    " << dump_layer(agent.net.enc1) << ",\n";
    f << "    " << dump_layer(agent.net.enc2) << "\n";
    f << "  ],\n";
    f << "  \"policy_head\":" << dump_layer(agent.net.policy_head) << ",\n";
    f << "  \"value_head\":"  << dump_layer(agent.net.value_head)  << "\n";
    f << "}\n";
    f.close();

    // Print size
    ifstream fin(out_path, ios::binary|ios::ate);
    cerr << "Exported to " << out_path << " (" << fin.tellg()/1024 << " KB)\n";
}

// forward declaration — defined after main
void mode_evo_replay(int argc, char** argv);

// ════════════════════════════════════════════════════════════════════════════
// §19 — MAIN
// ════════════════════════════════════════════════════════════════════════════
int main(int argc, char** argv) {
    if (argc < 2) {
        cerr << "snake_evo — Evolution Engine v2.0\n";
        cerr << "Usage: snake_evo <mode> [args]\n";
        cerr << "Modes:\n";
        cerr << "  evo_train     --pop=16 --episodes=50000 --out_dir=models/evo\n";
        cerr << "  evo_eval      model.evo [--episodes=200]\n";
        cerr << "  evo_duel      model_a.evo model_b.evo [--episodes=200]\n";
        cerr << "  evo_infer     model.evo --state=f1,...\n";
        cerr << "  evo_mcts      model.evo [--sims=50] [--depth=3]\n";
        cerr << "  evo_benchmark model.evo [--episodes=100]\n";
        cerr << "  evo_archive   --archive=models/evo/archive.map\n";
        cerr << "  evo_export    model.evo [--out=model.json]\n";
        cerr << "  evo_replay    [model.evo] [--rl_count=6] [--board=20] [--seed=42] [--max_steps=400]\n";
        return 1;
    }
    string mode = argv[1];
    if      (mode=="evo_train")     mode_evo_train(argc,argv);
    else if (mode=="evo_eval")      mode_evo_eval(argc,argv);
    else if (mode=="evo_duel")      mode_evo_duel(argc,argv);
    else if (mode=="evo_infer")     mode_evo_infer(argc,argv);
    else if (mode=="evo_mcts")      mode_evo_mcts(argc,argv);
    else if (mode=="evo_benchmark") mode_evo_benchmark(argc,argv);
    else if (mode=="evo_archive")   mode_evo_archive(argc,argv);
    else if (mode=="evo_export")    mode_evo_export(argc,argv);
    else if (mode=="evo_replay")    mode_evo_replay(argc,argv);
    else { cerr << "Unknown mode: " << mode << "\n"; return 1; }
    return 0;
}

// ════════════════════════════════════════════════════════════════════════════
// §19 — MODE: evo_replay — emit JSON game frames for GIF renderer
// ════════════════════════════════════════════════════════════════════════════
void mode_evo_replay(int argc, char** argv) {
    string model_path = (argc >= 3 && argv[2][0] != '-') ? argv[2] : "";
    int rl_count  = get_arg_i(argc,argv,"rl_count", 6);
    int board     = get_arg_i(argc,argv,"board",    20);
    int max_steps = get_arg_i(argc,argv,"max_steps",400);
    int seed      = get_arg_i(argc,argv,"seed",     42);

    mt19937 rng((uint32_t)seed);
    PolicyValueNet rl_net(STATE_DIM, 128, rng);

    if (!model_path.empty()) {
        Agent tmp; tmp.net=PolicyValueNet(STATE_DIM,128,rng); tmp.wm=WorldModel(STATE_DIM,128,rng);
        if (!load_agent(tmp, model_path)) {
            cerr << "Failed to load: " << model_path << "\n"; return;
        }
        rl_net = tmp.net;
    }

    SnakeEnv env(board, max_steps, (uint32_t)seed);
    int rl_count_clamped = min(rl_count, N_AGENTS);

    cout << "{\"type\":\"meta\","
         << "\"board_h\":" << board << ","
         << "\"board_w\":" << board << ","
         << "\"n_agents\":" << N_AGENTS << ","
         << "\"rl_count\":" << rl_count_clamped << "}\n";
    cout.flush();

    int step = 0;
    while (env.alive && step < max_steps) {
        cout << "{\"type\":\"state\",\"step\":" << step << ",";
        cout << "\"snakes\":[";
        for (int i = 0; i < N_AGENTS; i++) {
            if (i) cout << ",";
            cout << "[";
            bool first = true;
            for (auto& p : env.snakes[i]) {
                if (!first) cout << ",";
                cout << "[" << p.r << "," << p.c << "]";
                first = false;
            }
            cout << "]";
        }
        cout << "],\"food\":[";
        bool ff = true;
        for (auto& p : env.foods) {
            if (!ff) cout << ",";
            cout << "[" << p.r << "," << p.c << "]";
            ff = false;
        }
        cout << "]}\n";
        cout.flush();

        array<int,N_AGENTS> actions{};
        for (int i = 0; i < N_AGENTS; i++) {
            if (env.snakes[i].empty()) { actions[i] = -1; continue; }
            if (i < rl_count_clamped) {
                auto s = env.encode_state_for(i);
                auto safe = env.safe_actions_for(i);
                actions[i] = rl_net.masked_greedy(s, safe);
            } else {
                actions[i] = env.heuristic_move(i);
            }
        }

        array<bool,N_AGENTS> ate{}, died{};
        array<int,N_AGENTS> killer{};
        env.step_all(actions, ate, died, killer);

        int alive_count = 0;
        for (int i = 0; i < N_AGENTS; i++) if (!env.snakes[i].empty()) alive_count++;
        if (alive_count <= 1 || env.steps_taken >= max_steps) env.alive = false;
        step++;
    }

    cout << "{\"type\":\"done\",\"steps\":" << step << "}\n";
    cout.flush();
}
