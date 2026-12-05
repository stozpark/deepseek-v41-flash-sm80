// SPDX-License-Identifier: MIT
// Direct old/new full-span and indexed-row attention parity on one backend.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void require(bool ok, const char * msg) {
    if (!ok) { std::fprintf(stderr, "%s\n", msg); std::exit(1); }
}
static void put(ggml_tensor * t, const std::vector<float> & data) {
    require((size_t) ggml_nelements(t) == data.size(), "fixture shape");
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, data.data(), 0, data.size()*sizeof(float));
    } else {
        require(t->type == GGML_TYPE_F16, "fixture type");
        std::vector<ggml_fp16_t> h(data.size());
        for (size_t i=0; i<data.size(); ++i) h[i]=ggml_fp32_to_fp16(data[i]);
        ggml_backend_tensor_set(t,h.data(),0,h.size()*sizeof(h[0]));
    }
}
static void run(ggml_backend_t backend, int span, int live, bool rows) {
    constexpr int D=576, V=512, H=64;
    const int K=std::min(span,2048);
    ggml_context * ctx=ggml_init({size_t(16)<<20,nullptr,true});
    require(ctx!=nullptr,"ctx alloc");
    auto * q=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,D,1,H,1);
    auto * k=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,D,span,1,1);
    auto * v=ggml_view_4d(ctx,k,V,span,1,1,k->nb[1],k->nb[2],k->nb[3],0);
    auto * mask=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,span,1,1,1);
    auto * score=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,span,1);
    auto * sinks=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,H);
    auto * idx=ggml_top_k(ctx,score,K);
    auto * selected=ggml_top_k_mask(ctx,mask,idx,nullptr,nullptr,nullptr);
    auto * old=ggml_flash_attn_ext(ctx,q,k,v,selected,1.f/std::sqrt(float(D)),0.f,0.f);
    ggml_flash_attn_ext_add_sinks(old,sinks);
    ggml_flash_attn_ext_set_n_kv_max(old,K);
    ggml_prec_set_acc(old,GGML_PREC_F32);
    ggml_tensor * alt=nullptr;
    if (rows) {
        auto * r=ggml_reshape_2d(ctx,idx,K,1);
        auto * mm=ggml_reshape_2d(ctx,mask,1,span);
        auto * picked=ggml_get_rows(ctx,mm,r);
        auto * cm=ggml_reshape_4d(ctx,ggml_cast(ctx,picked,GGML_TYPE_F16),K,1,1,1);
        alt=ggml_flash_attn_ext_rows(ctx,q,k,v,cm,r,1.f/std::sqrt(float(D)),0.f,0.f);
    } else {
        require(span==K,"all-cells condition");
        alt=ggml_flash_attn_ext(ctx,q,k,v,mask,1.f/std::sqrt(float(D)),0.f,0.f);
        ggml_flash_attn_ext_set_n_kv_max(alt,K);
    }
    ggml_flash_attn_ext_add_sinks(alt,sinks);
    ggml_prec_set_acc(alt,GGML_PREC_F32);
    auto * graph=ggml_new_graph_custom(ctx,4096,false);
    ggml_build_forward_expand(graph,old);
    ggml_build_forward_expand(graph,alt);
    for (auto * t : {idx,selected,old,alt}) require(ggml_backend_supports_op(backend,t),"required op unsupported");
    auto * buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    require(buffer!=nullptr,"backend allocation");
    std::vector<float> qv(D*H), kv(size_t(D)*span), mv(span), sv(span), si(H);
    for (size_t i=0;i<qv.size();++i) qv[i]=0.25f*std::sin(i*0.017f);
    for (size_t i=0;i<kv.size();++i) kv[i]=0.3f+0.4f*std::cos(i*0.0037f);
    for (int i=0;i<span;++i) {
        // Noncontiguous holes and future/masked cells. Also run with fewer
        // live cells than K, so selected -inf entries must remain masked.
        bool valid=i<live && i%7!=0;
        mv[i]=valid ? -0.125f*(i%3) : -INFINITY;
        sv[i]=valid ? float((i*32771LL)%10000019)/10000019.f : -INFINITY;
    }
    for(int i=0;i<H;++i) si[i]=-1.f+2.f*i/H;
    put(q,qv); put(k,kv); put(mask,mv); put(score,sv); put(sinks,si);
    require(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"backend graph compute");
    std::vector<float> a(ggml_nelements(old)),b(a.size());
    ggml_backend_tensor_get(old,a.data(),0,a.size()*sizeof(float));
    ggml_backend_tensor_get(alt,b.data(),0,b.size()*sizeof(float));
    double err=0,norm=0,maxerr=0;
    for(size_t i=0;i<a.size();++i){
        require(std::isfinite(a[i])&&std::isfinite(b[i]),"nonfinite attention");
        double d=a[i]-b[i]; err+=d*d; norm+=double(a[i])*a[i]; maxerr=std::max(maxerr,std::abs(d));
    }
    require(norm>0,"degenerate attention fixture");
    double rel=std::sqrt(err/norm);
    std::printf("HY4_DSA_CASE span=%d live=%d rows=%d rel_l2=%.9g max_abs=%.9g\n",span,live,rows,rel,maxerr);
    require(rel<=0.015 && maxerr<=0.01,"DSA numerical mismatch");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}
int main(int argc,char **argv) {
    const char * dev=argc==2?argv[1]:"CPU";
    ggml_backend_load_all();
    auto * backend=ggml_backend_init_by_name(dev,nullptr);
    require(backend!=nullptr,"required backend unavailable");
    run(backend,512,331,false);
    run(backend,2048,1537,false);
    run(backend,8192,8191,true);
    run(backend,8192,1024,true);
    if(std::strcmp(dev,"CPU")!=0) run(backend,32768,29717,true);
    ggml_backend_free(backend);
    std::printf("HY4_DSA_PARITY=PASS backend=%s\n",dev);
}
