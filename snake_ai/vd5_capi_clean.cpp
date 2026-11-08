#include <new>
#include <limits>

#ifndef VD5_MAX_HIDDEN
#define VD5_MAX_HIDDEN 512
#endif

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

extern "C" {

enum Vd5Err {
    VD5_ERR_NULL_HANDLE = -1,
    VD5_ERR_HIDDEN_TOO_BIG = -2,
    VD5_ERR_NULL_STATE = -3
};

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
    if (h == nullptr) return VD5_ERR_NULL_HANDLE;
    return static_cast<const QNetwork*>(h)->forward_inference(s, out_q);
}

void dqn_free(void* h) noexcept {
    delete static_cast<QNetwork*>(h);
}

int dqn_state_dim() noexcept { return STATE_DIM; }
int dqn_n_actions() noexcept { return N_ACTIONS; }
int dqn_abi_version() noexcept { return 1; }

}
