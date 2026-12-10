// Dev-only: where does a window first make a non-finite number.  Included by src/engine/window.cpp ONLY in a build with -DSTRATA_METAL_DEV_TOOLS=ON (CMake option,
// OFF by default): a release build has none of this code and reads no STRATA_METAL_NANSCAN.  See engine/metal/tools/NANSCAN.md.
//
// STRATA_METAL_NANSCAN=T: once, after the first head window of T tokens, the window's dispatch list is run again as prefixes that end at every barrier group;
// after each prefix the residual (R_), the FFN write (bo_), the normalised plane (xn_) and the attention / GDN / router buffers are scanned for NaN / Inf.
// The first group that makes one is printed with its dispatches and the weight tensors they read.  The window's buffers are cleared and the embedding
// rows are written again before every prefix (the GPU rewrites R_ in place), so a stale value of the complete window is never read as this prefix's.
// Found UD-Q8_K_XL's mixed-type hyper-connection bug (first non-finite after gr_up blk.0.hc_attn_up).
void Window::nanscan(const std::vector<mtl::Dispatch>& ds, int Tn, const int32_t* tokens) {
    bool dump_armed = false, dump_done = false;
    size_t dump_arm_at = 0;
    const size_t dump_delay = std::getenv("STRATA_EXPERT_DELAY") ? (size_t) std::atoi(std::getenv("STRATA_EXPERT_DELAY")) : 10u;
    std::map<const mtl::Pipeline*, std::string> pname;
    for (const auto& [k, v] : pcache_) pname[&v] = k.substr(0, k.find('#'));
    std::map<uint64_t, std::string> tname;
    for (const auto& [k, v] : f_.tensors) tname[v.offset] = k;
    std::vector<size_t> gs;
    for (size_t i = 0; i < ds.size(); ++i) if (i == 0 || ds[i].barrier) gs.push_back(i);
    gs.push_back(ds.size());
    auto bad = [&](const mtl::Buffer& b, size_t nfl) {
        size_t n = 0;
        if (!b.device_only) {   // shared storage: ptr is the CPU address
            const float* p = b.as<float>();
            for (size_t i = 0; i < nfl; ++i) if (!std::isfinite(p[i])) ++n;
            return n;
        }
        // Private storage (this card's alloc()): ptr is a sentinel handle, so bring the bytes back first
        std::vector<float> host(nfl, 0.0f);
        if (!cx_->read_back(b, host.data(), 0, nfl * sizeof(float))) return (size_t) 0;
        for (size_t i = 0; i < nfl; ++i) if (!std::isfinite(host[i])) ++n;
        return n;
    };
    // Private storage (this card's alloc()) has no CPU address: clear it through a staging write
    auto zero = [&](mtl::Buffer& b) {
        if (!b.device_only) { std::memset(b.ptr, 0, b.bytes); return; }
        const std::vector<uint8_t> z(std::min<size_t>(b.bytes, 65536), 0);
        for (size_t off = 0; off < b.bytes; off += z.size())
            (void) cx_->stage_write(b, z.data(), off, std::min(z.size(), b.bytes - off));
    };
    std::fprintf(stderr, "strata metal nanscan: T%d, %zu dispatches in %zu groups\n", Tn, ds.size(), gs.size() - 1);
    const gguf::Tensor& te = T("token_embd.weight");
    const size_t rb = ref::row_bytes(te.type, N);
    for (size_t j = 1; j < gs.size(); ++j) {
        zero(bo_);
        zero(xn_);
        // the routed-expert chain is cleared too, or a prefix that ends before its producer reads the previous
        // window's values and every group after 0 looks non-finite
        for (mtl::Buffer* zb : {&XA_.b, &qkvL_, &zL_, &alL_, &beL_, &XY_.b, &XF_.b, &logits_, &yg_, &ye_, &wts_, &ysh_, &sg_, &ids_, &h_, &sgu_}) zero(*zb);
        for (int t = 0; t < Tn; ++t) {
            // a pick that came out as the sampler's no-candidate sentinel (or -1) has no embedding row:
            // the window itself reads row 0 for it, so the scan must do the same or it walks off the mapping
            const int64_t tk0 = tokens[t];
            const size_t tk = (tk0 >= 0 && tk0 < n_vocab_) ? (size_t) tk0 : 0;
            float* r = R_.as<float>() + (size_t) t * HC * N;
            ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + tk * rb, r, N);
            for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
        }
        cx_->run_graph(ds, gs[j]);
        if (const char* tr = std::getenv("STRATA_EXPERT_TRACE")) {
            static bool armed = false;
            static size_t arm_at = 0;
            static int written = 0;
            const int want = std::atoi(tr);
            if (!armed) {
                float probe = 0.0f;
                if (!ye_.device_only) probe = ye_.as<float>()[0];
                else (void) cx_->read_back(ye_, &probe, 0, sizeof probe);
                if (probe != 0.0f) { armed = true; arm_at = j; }
            } else if (written < want && j > arm_at + 1) {
                std::vector<float> hb((size_t) Tn * TOPK * N, 0.0f);
                if (!ye_.device_only) std::memcpy(hb.data(), ye_.ptr, hb.size() * 4);
                else (void) cx_->read_back(ye_, hb.data(), 0, hb.size() * 4);
                char path[64];
                {
                    const size_t nn = (size_t) Tn * N;
                    auto dumpj = [&](const mtl::Buffer& b, size_t cnt, const char* tag) {
                        std::vector<float> hb(cnt, 0.0f);
                        (void) cx_->read_back(b, hb.data(), 0, cnt * 4);   // never b.ptr: stale CPU view on this port
                        char pj[64];
                        std::snprintf(pj, sizeof pj, "/tmp/%s%03zu.bin", tag, j);
                        if (std::FILE* fj = std::fopen(pj, "wb")) { std::fwrite(hb.data(), 4, cnt, fj); std::fclose(fj); }
                    };
                    {
                        std::vector<int32_t> idv((size_t) Tn * TOPK, 0);
                        std::memcpy(idv.data(), ids_.ptr, idv.size() * sizeof(int32_t));
                        char pi[64];
                        std::snprintf(pi, sizeof pi, "/tmp/tids%03zu.bin", j);
                        if (std::FILE* fi = std::fopen(pi, "wb")) { std::fwrite(idv.data(), 4, idv.size(), fi); std::fclose(fi); }
                    }
                    dumpj(XF_.b, (size_t) 4 * MAXT * N, "txf");
                    dumpj(sxr_, (size_t) Tn * N, "tsxr");
                    dumpj(wts_, (size_t) Tn * TOPK, "twts");
                    dumpj(sgu_, (size_t) Tn * TOPK * 2 * NFF, "tsgu");
                    dumpj(bo_, nn, "tbo");
                    dumpj(gated_, (size_t) Tn * 4 * N, "tgated");
                    dumpj(normW_, (size_t) Tn * 4 * N, "tnormw");
                }
                std::snprintf(path, sizeof path, "/tmp/yeg%03zu.bin", j);
                if (std::FILE* ff = std::fopen(path, "wb")) { std::fwrite(hb.data(), 4, hb.size(), ff); std::fclose(ff); }
                ++written;
            }
        }
        if (std::getenv("STRATA_EXPERT_DUMP")) {
            float probe = 0.0f;
            if (!ye_.device_only) probe = ye_.as<float>()[0];
            else (void) cx_->read_back(ye_, &probe, 0, sizeof probe);
            if (probe != 0.0f && !dump_armed) { dump_armed = true; dump_arm_at = j; }
            if (dump_armed && !dump_done && j == dump_arm_at + (size_t) dump_delay) {
                auto dumpf = [&](const mtl::Buffer& b, size_t n, const char* path) {
                    std::vector<float> hb(n, 0.0f);
                    if (!b.device_only) std::memcpy(hb.data(), b.ptr, n * sizeof(float));
                    else (void) cx_->read_back(b, hb.data(), 0, n * sizeof(float));
                    if (std::FILE* ff = std::fopen(path, "wb")) { std::fwrite(hb.data(), sizeof(float), n, ff); std::fclose(ff); }
                };
                dumpf(sgu_, (size_t) Tn * TOPK * 2 * NFF, "/tmp/sgu.bin");
                dumpf(ysh_, (size_t) Tn * N, "/tmp/ysh.bin");
                dumpf(sg_, (size_t) Tn * 4, "/tmp/sg.bin");
                dumpf(gsh_, (size_t) Tn * NFF, "/tmp/gsh.bin");
                dumpf(ush_, (size_t) Tn * NFF, "/tmp/ush.bin");
                dumpf(emb_, (size_t) Tn * N, "/tmp/emb.bin");
                dumpf(XF_.b, (size_t) 4 * MAXT * N, "/tmp/xf.bin");
                dumpf(gated_, (size_t) Tn * 4 * N, "/tmp/gated.bin");
                dumpf(normW_, (size_t) Tn * 4 * N, "/tmp/normw.bin");
                dumpf(bo_, (size_t) Tn * N, "/tmp/bo.bin");
                dumpf(sxr_, (size_t) Tn * N, "/tmp/sxr.bin");
                dumpf(ye_, (size_t) Tn * TOPK * N, "/tmp/ye.bin");
                dumpf(h_, (size_t) Tn * TOPK * NFF, "/tmp/act.bin");
                std::vector<int32_t> ids((size_t) Tn * TOPK, 0);
                std::memcpy(ids.data(), ids_.ptr, ids.size() * sizeof(int32_t));
                if (std::FILE* ff = std::fopen("/tmp/ids.bin", "wb")) { std::fwrite(ids.data(), 4, ids.size(), ff); std::fclose(ff); }
                std::vector<float> wt((size_t) Tn * TOPK, 0.0f);
                std::memcpy(wt.data(), wts_.ptr, wt.size() * sizeof(float));
                if (std::FILE* ff = std::fopen("/tmp/wts.bin", "wb")) { std::fwrite(wt.data(), 4, wt.size(), ff); std::fclose(ff); }
                dump_done = true;
                std::fprintf(stderr, "nanscan: dumped ye/act/ids at group %zu (armed %zu)\n", j, dump_arm_at);
            }
        }
        const size_t nR = bad(R_, (size_t) Tn * HC * N), nB = bad(bo_, (size_t) Tn * N), nX = bad(xn_, (size_t) Tn * HC * N);
        const size_t nXA = bad(XA_.b, (size_t) Tn * N), nQ = bad(qkvL_, (size_t) Tn * G_CONV), nZ = bad(zL_, (size_t) Tn * G_ZV), nXY = bad(XY_.b, (size_t) Tn * G_ZV),
                     nXF = bad(XF_.b, (size_t) Tn * N), nL = bad(logits_, (size_t) Tn * 256);
        // the routed-expert chain of a Qwen4 .strata file: the router, the expert write (ye), the shared expert and the gather weight
        const size_t nYe = bad(ye_, (size_t) Tn * TOPK * N), nW = bad(wts_, (size_t) Tn * TOPK), nYs = bad(ysh_, (size_t) Tn * N),
                     nSg = bad(sg_, (size_t) Tn);
        // the expert chain's own writes: gate/up (sgu), the activation (h), then the down (ye)
        const size_t nSgu = bad(sgu_, (size_t) Tn * TOPK * 2 * NFF), nH = bad(h_, (size_t) Tn * TOPK * NFF);
        if (nR + nB + nX + nXA + nQ + nZ + nXY + nXF + nL + nYe + nW + nYs + nSg + nSgu + nH == 0) continue;
        std::fprintf(stderr, "strata metal nanscan: expert chain: sgu %zu act %zu ye %zu\n", nSgu, nH, nYe);
        std::fprintf(stderr, "strata metal nanscan: non-finite counts: XA %zu qkv %zu z %zu XY %zu XF %zu router %zu ye %zu wts %zu ysh %zu sg %zu\n",
                     nXA, nQ, nZ, nXY, nXF, nL, nYe, nW, nYs, nSg);
        if (nYe) {   // which routed experts of this layer came out non-finite (id -> the pack's code bytes)
            const int32_t* idh = ids_.as<int32_t>();
            std::fprintf(stderr, "strata metal nanscan: expert picks:");
            for (int pp = 0; pp < Tn * TOPK; ++pp) {
                float v = 0.0f;
                if (!ye_.device_only) v = ye_.as<float>()[(size_t) pp * N];
                else (void) cx_->read_back(ye_, &v, (size_t) pp * N * 4, sizeof v);
                std::fprintf(stderr, " p%d(id %d%s)", pp, idh[pp], std::isfinite(v) ? "" : ", NONFINITE");
            }
            std::fprintf(stderr, "\n");
        }
        std::fprintf(stderr, "strata metal nanscan: first non-finite after group %zu (R %zu, bo %zu, xn %zu); its dispatches:\n", j - 1, nR, nB, nX);
        for (size_t i = gs[j - 1]; i < gs[j]; ++i) {
            std::string w;
            for (const auto& a : ds[i].args) if (a.buf && a.buf->handle == W_.handle) { auto it = tname.find(a.off); if (it != tname.end()) w += " " + it->second; }
            std::fprintf(stderr, "    %zu: %s%s\n", i, pname.count(ds[i].p) ? pname[ds[i].p].c_str() : "?", w.c_str());
        }
        return;
    }
    std::fprintf(stderr, "strata metal nanscan: no non-finite in R / bo / xn after any group of this window\n");
}
