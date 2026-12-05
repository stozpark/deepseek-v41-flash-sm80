// SPDX-License-Identifier: MIT
// Independent legacy graph vs existing fused HC ops, real CPU GGML execution.
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static void require(bool ok, const char * msg) {
    if (!ok) { std::fprintf(stderr, "%s\n", msg); std::exit(1); }
}
static ggml_tensor * cast(ggml_context * ctx, ggml_tensor * t, ggml_type type) {
    return t->type == type ? t : ggml_cast(ctx, t, type);
}
static void fill(ggml_tensor * x, float phase) {
    for (int i=0; i<ggml_nelements(x); ++i) {
        ggml_set_f32_1d(x, i, std::sin(float(i)*0.013f+phase)*1.25f);
    }
}
static void compare(ggml_tensor * a, ggml_tensor * b, double limit, double max_limit) {
    require(ggml_are_same_shape(a,b), "HC output shape mismatch");
    double err=0, norm=0, maxerr=0;
    for (int i=0; i<ggml_nelements(a); ++i) {
        double x=ggml_get_f32_1d(a,i), y=ggml_get_f32_1d(b,i), d=x-y;
        require(std::isfinite(x)&&std::isfinite(y), "nonfinite HC output");
        err+=d*d; norm+=x*x; maxerr=std::fmax(maxerr,std::fabs(d));
    }
    require(norm>0, "degenerate HC fixture");
    double rel=std::sqrt(err/norm);
    std::printf("relative_l2=%.9g max_abs=%.9g\n",rel,maxerr);
    require(rel<=limit&&maxerr<=max_limit, "HC parity failure");
}
static void run(int nt, ggml_type dtype) {
    const int64_t h=6144, hc=4;
    ggml_context * ctx=ggml_init({size_t(256)<<20,nullptr,false});
    require(ctx!=nullptr,"ctx alloc failed");
    auto * orig=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,h,hc,nt);
    auto * xx=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,h,nt);
    auto * gates=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2*hc,nt);
    fill(orig,0.1f); fill(xx,0.9f); fill(gates,0.3f);
    // Noncontiguous gate views, as in Hy4's pre/post split.
    auto * pre=ggml_view_2d(ctx,gates,hc,nt,gates->nb[1],0);
    auto * post=ggml_view_2d(ctx,gates,hc,nt,gates->nb[1],hc*sizeof(float));
    auto * rf=cast(ctx,cast(ctx,orig,dtype),GGML_TYPE_F32);
    auto * xf=cast(ctx,cast(ctx,xx,dtype),GGML_TYPE_F32);
    ggml_tensor * old_pre=nullptr, *old_post=nullptr;
    for (int64_t i=0;i<hc;++i) {
        auto * r=ggml_view_2d(ctx,rf,h,nt,rf->nb[2],i*rf->nb[1]);
        auto * p=ggml_view_2d(ctx,pre,1,nt,pre->nb[1],i*pre->nb[0]);
        auto * w=ggml_view_2d(ctx,post,1,nt,post->nb[1],i*post->nb[0]);
        auto * v=ggml_mul(ctx,r,p);
        old_pre=old_pre?ggml_add(ctx,old_pre,v):v;
        auto * v2=ggml_reshape_3d(ctx,ggml_add(ctx,r,ggml_mul(ctx,xf,w)),h,1,nt);
        old_post=old_post?ggml_concat(ctx,old_post,v2,1):v2;
    }
    old_pre=cast(ctx,old_pre,dtype); old_post=cast(ctx,old_post,dtype);
    auto * new_pre=cast(ctx,ggml_dsv4_hc_pre(ctx,rf,pre),dtype);
    auto * new_post=cast(ctx,ggml_dsv4_hc_post(ctx,xf,rf,post,nullptr),dtype);
    auto * g=ggml_new_graph_custom(ctx,4096,false);
    for (auto * t : {old_pre,old_post,new_pre,new_post}) ggml_build_forward_expand(g,t);
    require(ggml_graph_compute_with_ctx(ctx,g,2)==GGML_STATUS_SUCCESS,"GGML CPU graph failed");
    std::printf("HC n_tokens=%d dtype=%s\n",nt,ggml_type_name(dtype));
    const double tol=dtype==GGML_TYPE_F32?2e-6:0.004;
    const double max_tol=dtype==GGML_TYPE_F32?1e-5:0.04;
    compare(old_pre,new_pre,tol,max_tol);
    compare(old_post,new_post,tol,max_tol);
    ggml_free(ctx);
}
int main() {
    for (int t : {1,7,128}) {
        run(t,GGML_TYPE_F32); run(t,GGML_TYPE_BF16);
    }
    std::puts("HY4_HC_CPU_PARITY=PASS");
}
