// Single serialized decoder. Text and Fish audio rows use the same 1-D positions.
#include "llama.h"
#include <algorithm>
#include <vector>
#include <cstdint>
#include <memory>

namespace {
constexpr int BLOCK = 512;
struct Decoder {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    llama_sampler *sampler = nullptr;
    int pos = 0;
    ~Decoder() {
        if (sampler) llama_sampler_free(sampler);
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }
};
}
extern "C" Decoder *fish_open(const char *path, int nctx) {
    llama_backend_init();
    auto d = std::make_unique<Decoder>();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    d->model = llama_model_load_from_file(path, mp);
    if (!d->model || llama_model_n_embd(d->model) != 2048) return nullptr;
    auto cp = llama_context_default_params();
    cp.n_ctx = nctx;
    cp.n_batch = cp.n_ubatch = BLOCK;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    d->ctx = llama_init_from_model(d->model, cp);
    return d->ctx ? d.release() : nullptr;
}
extern "C" void fish_close(Decoder *d) {delete d;}
extern "C" void fish_reset(Decoder *d, float temp) {
    llama_memory_clear(llama_get_memory(d->ctx),true);
    d->pos=0;
    if (d->sampler) llama_sampler_free(d->sampler);
    d->sampler=llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (temp <= 0) {
        llama_sampler_chain_add(d->sampler,llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(d->sampler,llama_sampler_init_top_k(30));
        llama_sampler_chain_add(d->sampler,llama_sampler_init_temp(temp));
        llama_sampler_chain_add(d->sampler,llama_sampler_init_top_p(0.9f,1));
        llama_sampler_chain_add(d->sampler,llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }
}
extern "C" int fish_input(Decoder *d, int32_t *tokens, float *audio, int n, int last) {
    if (n<1 || n>BLOCK || (!!tokens == !!audio) || d->pos+n > (int)llama_n_ctx(d->ctx)) return -99;
    std::vector<llama_pos> pos(4*n);
    std::vector<int8_t> logits(n,0);
    std::vector<int32_t> counts(n,1);
    llama_seq_id seq=0;
    std::vector<llama_seq_id*> ids(n,&seq);
    for (int i=0;i<n;++i)
        pos[i]=pos[i+n]=pos[i+2*n]=pos[i+3*n]=d->pos+i;
    logits[n-1]=last ? 1 : 0;
    llama_batch batch{n,tokens,audio,pos.data(),counts.data(),ids.data(),logits.data()};
    int r=llama_decode(d->ctx,batch);
    if (r==0) d->pos+=n;
    return r;
}
extern "C" int fish_next(Decoder *d) {
    return llama_sampler_sample(d->sampler,d->ctx,-1);
}
