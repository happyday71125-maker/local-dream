import pathlib
import textwrap


def replace_line(path_str: str, needle: str, new_line: str) -> None:
    p = pathlib.Path(path_str)
    out, hit = [], 0
    for line in p.read_text(encoding='utf-8').splitlines():
        if needle in line:
            out.append(new_line)
            hit += 1
        else:
            out.append(line)
    assert hit == 1, f'{path_str}: expected 1 line for {needle}, got {hit}'
    p.write_text('\n'.join(out) + '\n', encoding='utf-8')


def replace_once(path_str: str, old: str, new: str) -> None:
    p = pathlib.Path(path_str)
    txt = p.read_text(encoding="utf-8")
    cnt = txt.count(old)
    assert cnt == 1, f"{path_str}: expected 1 match, got {cnt} for:\n{old[:120]}"
    p.write_text(txt.replace(old, new, 1), encoding="utf-8")


# 1. Hexagon v73 hardware FP16 HMX self-probe (SM8735/SM8735P Idea Tab Gen 2, SM8635)
#    Keeps INT8 HMX active for W4A8 ConvRot DiT while routing FP16 HMX ops to HVX/CPU.
replace_once(
    "app/src/main/cpp/3rdparty/stable-diffusion.cpp/ggml/src/ggml-hexagon/htp/htp_iface.idl",
    "    AEEResult hwinfo(rout uint32 n_threads, rout uint32 n_hvx, rout uint32 n_hmx, rout uint64 vtcm_size);\n};",
    "    AEEResult hwinfo(rout uint32 n_threads, rout uint32 n_hvx, rout uint32 n_hmx, rout uint64 vtcm_size);\n"
    "    AEEResult hmx_caps(rout uint32 hmx_fp16);\n};",
)
replace_once(
    "app/src/main/cpp/3rdparty/stable-diffusion.cpp/ggml/src/ggml-hexagon/htp/htp-ctx.h",
    "    bool                   hmx_enabled;",
    "    bool                   hmx_enabled;\n    bool                   hmx_fp16;",
)
htp_main_c = "app/src/main/cpp/3rdparty/stable-diffusion.cpp/ggml/src/ggml-hexagon/htp/main.c"
replace_once(htp_main_c, '#include "hmx-queue.h"', '#include "hmx-queue.h"\n#include "hmx-utils.h"')
replace_once(
    htp_main_c,
    "static void htp_main_thread(void * context);",
    textwrap.dedent("""\
        struct hmx_fp16_probe_args { const void * act; const void * wt; const void * scl; void * out; };
        static void hmx_fp16_probe_worker(void * data) {
            const struct hmx_fp16_probe_args * p = (const struct hmx_fp16_probe_args *) data;
            asm volatile(
                HMX_CLRACC_F16() HMX_SET_BIAS("%3") HMX_LOAD_MPY_F16("%1", "%2", "%0") HMX_STORE_AFTER_F16("%4", "%5")
                :: "r"(HMX_FP16_TILE_SIZE - 1), "r"(p->act), "r"(p->wt), "r"(p->scl), "r"(p->out), "r"(0) : "memory");
        }
        static uint32_t hmx_probe_fp16_support(struct htp_context * ctx) {
            if (!ctx->hmx_enabled || !ctx->hmx_queue || ctx->vtcm_size < 4 * HMX_FP16_TILE_SIZE) return 0;
            vtcm_acquire(ctx);
            uint8_t * base = ctx->vtcm_base;
            volatile uint16_t * act = (volatile uint16_t *)(base + 0 * HMX_FP16_TILE_SIZE);
            volatile uint16_t * wt  = (volatile uint16_t *)(base + 1 * HMX_FP16_TILE_SIZE);
            volatile uint16_t * out = (volatile uint16_t *)(base + 2 * HMX_FP16_TILE_SIZE);
            volatile uint32_t * scl = (volatile uint32_t *)(base + 3 * HMX_FP16_TILE_SIZE);
            for (uint32_t i = 0; i < HMX_FP16_TILE_N_ELMS; ++i) { act[i] = 0x3c00u; wt[i] = 0x3c00u; out[i] = 0x0000u; }
            for (uint32_t i = 0; i < 32; ++i) { scl[i] = 0x00003c00u; scl[i + 32] = 0x00000000u; }
            qurt_mem_cache_clean((qurt_addr_t) base, 4 * HMX_FP16_TILE_SIZE, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
            struct hmx_fp16_probe_args args = { (const void *) act, (const void *) wt, (const void *) scl, (void *) out };
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fp16_probe_worker, &args));
            hmx_queue_flush(ctx->hmx_queue);
            hmx_queue_suspend(ctx->hmx_queue);
            hmx_queue_flush(ctx->hmx_queue);
            qurt_mem_cache_clean((qurt_addr_t) out, HMX_FP16_TILE_SIZE, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
            uint32_t ok = 1;
            for (uint32_t i = 0; i < HMX_FP16_TILE_N_ELMS; ++i) { if (out[i] != 0x5000u) { ok = 0; break; } }
            FARF(ALWAYS, "hmx-fp16 probe: out[0]=0x%04x -> %u", (unsigned) out[0], (unsigned) ok);
            vtcm_release(ctx);
            return ok;
        }
        static void htp_main_thread(void * context);"""),
)
replace_once(
    htp_main_c,
    "    ctx->work_queue = work_queue_init(wq_ptr, n_hvx, WORK_QUEUE_CAPACITY, WORK_QUEUE_STACK_SIZE);",
    "    ctx->work_queue = work_queue_init(wq_ptr, n_hvx, WORK_QUEUE_CAPACITY, WORK_QUEUE_STACK_SIZE);\n"
    "    ctx->hmx_fp16 = (hmx_probe_fp16_support(ctx) != 0);",
)
replace_once(
    htp_main_c,
    "static void htp_error_callback(dspqueue_t queue, int error, void * context) {",
    "AEEResult htp_iface_hmx_caps(remote_handle64 handle, uint32_t * hmx_fp16) {\n"
    "    struct htp_handle * h = (struct htp_handle *) handle;\n"
    "    if (!h || !h->ctx || !hmx_fp16) return AEE_EBADPARM;\n"
    "    *hmx_fp16 = h->ctx->hmx_fp16 ? 1u : 0u;\n"
    "    return AEE_SUCCESS;\n}\n\n"
    "static void htp_error_callback(dspqueue_t queue, int error, void * context) {",
)

# 2. Gate FP16 HMX ops on sess->hmx_fp16 in ggml-hexagon.cpp and expose has_hmx_fp16
hex_cpp = "app/src/main/cpp/3rdparty/stable-diffusion.cpp/ggml/src/ggml-hexagon/ggml-hexagon.cpp"
replace_once(hex_cpp, "static int    opt_nhmx    = 1;", "static int    opt_nhmx    = 1;\nstatic int    opt_hmx_fp16 = -1;")
replace_once(hex_cpp, "    uint32_t n_hmx       = 0;", "    uint32_t n_hmx       = 0;\n    bool     hmx_fp16    = false;")
replace_once(
    hex_cpp,
    "static bool mm_is_hmx_eligible(const ggml_tensor * t);\n"
    "static bool is_supported_mul_mat_nx_kernel(const ggml_tensor * src0, const struct htp_mm_kernel_params * kparams);\n"
    "static bool is_supported_mul_mat_id_nx_kernel(const ggml_tensor * src0, const struct htp_mm_kernel_params * kparams);\n"
    "static bool is_mergeable_mul_mat(const ggml_tensor * t);\n"
    "static bool is_mergeable_mul_mat_pair(const ggml_tensor * n1, const ggml_tensor * n2);\n"
    "static bool is_mergeable_mul_mat_id(const ggml_tensor * t);\n"
    "static bool is_mergeable_mul_mat_id_pair(const ggml_tensor * n1, const ggml_tensor * n2);",
    "static bool mm_is_hmx_eligible(const struct ggml_hexagon_session * sess, const ggml_tensor * t);\n"
    "static bool is_supported_mul_mat_nx_kernel(const ggml_tensor * src0, const struct htp_mm_kernel_params * kparams);\n"
    "static bool is_supported_mul_mat_id_nx_kernel(const ggml_tensor * src0, const struct htp_mm_kernel_params * kparams);\n"
    "static bool is_mergeable_mul_mat(const struct ggml_hexagon_session * sess, const ggml_tensor * t);\n"
    "static bool is_mergeable_mul_mat_pair(const struct ggml_hexagon_session * sess, const ggml_tensor * n1, const ggml_tensor * n2);\n"
    "static bool is_mergeable_mul_mat_id(const ggml_tensor * t);\n"
    "static bool is_mergeable_mul_mat_id_pair(const struct ggml_hexagon_session * sess, const ggml_tensor * n1, const ggml_tensor * n2);",
)
for anchor_fn in ("repack_conv2d_f16_hmx(tensor, data, size);", "unpack_conv2d_f16_hmx(data, tensor, size);"):
    replace_once(
        hex_cpp,
        "        ggml_hexagon_is_conv2d_hmx_weight(tensor)) {\n        GGML_ASSERT(offset == 0 && size == ggml_nbytes(tensor));\n        " + anchor_fn,
        "        sess->hmx_fp16 && ggml_hexagon_is_conv2d_hmx_weight(tensor)) {\n        GGML_ASSERT(offset == 0 && size == ggml_nbytes(tensor));\n        " + anchor_fn,
    )
replace_once(hex_cpp, "    if (ggml_hexagon_is_conv2d_hmx_weight(t)) {", "    if (sess->hmx_fp16 && ggml_hexagon_is_conv2d_hmx_weight(t)) {")
replace_once(hex_cpp, "if (!is_mergeable_mul_mat(node.node)) return false;", "if (!is_mergeable_mul_mat(sess, node.node)) return false;")
replace_once(hex_cpp, "if (!is_mergeable_mul_mat_pair(last_node.node, node.node)) {", "if (!is_mergeable_mul_mat_pair(sess, last_node.node, node.node)) {")
replace_once(hex_cpp, "if (!is_mergeable_mul_mat_id_pair(last_node.node, node.node)) {", "if (!is_mergeable_mul_mat_id_pair(sess, last_node.node, node.node)) {")
hex_txt = pathlib.Path(hex_cpp).read_text(encoding="utf-8")
for old_s, new_s in [
    ("mm_is_hmx_eligible(last_node.fused[0]) != mm_is_hmx_eligible(node.node)", "mm_is_hmx_eligible(sess, last_node.fused[0]) != mm_is_hmx_eligible(sess, node.node)"),
    ("bool hmx_enabled = (sess->n_hmx > 0) && (opt_mm_select >= 3);", "bool hmx_enabled = (sess->n_hmx > 0) && sess->hmx_fp16 && (opt_mm_select >= 3);"),
    ("if (sess->n_hmx == 0 || !weight || !src || weight->type != GGML_TYPE_F16 ||", "if (sess->n_hmx == 0 || !sess->hmx_fp16 || !weight || !src || weight->type != GGML_TYPE_F16 ||"),
    ("if (mm_is_hmx_eligible(n1) != mm_is_hmx_eligible(n2)) {", "if (mm_is_hmx_eligible(sess, n1) != mm_is_hmx_eligible(sess, n2)) {"),
]:
    assert hex_txt.count(old_s) == 2, f"expected 2 matches for {old_s}"
    hex_txt = hex_txt.replace(old_s, new_s)
pathlib.Path(hex_cpp).write_text(hex_txt, encoding="utf-8")
replace_once(
    hex_cpp,
    "    this->valid_iface = true;",
    "    this->valid_iface = true;\n"
    "    uint32_t hw_hmx_fp16 = (opt_arch >= 75) ? 1u : 0u;\n"
    "    if (this->n_hmx > 0) { uint32_t probed = 0; if (htp_iface_hmx_caps(this->handle, &probed) == 0) hw_hmx_fp16 = probed; }\n"
    "    this->hmx_fp16 = (this->n_hmx == 0) ? false : (opt_hmx_fp16 >= 0 ? (opt_hmx_fp16 != 0) : (hw_hmx_fp16 != 0));\n"
    '    GGML_LOG_INFO("ggml-hex: %s HMX FP16: %s%s\\n", this->c_name(), this->hmx_fp16 ? "supported" : "unsupported",\n'
    '                  (this->n_hmx > 0 && !this->hmx_fp16) ? " (INT8 HMX ConvRot + HVX/CPU FP16 fallback)" : "");',
)
replace_once(
    hex_cpp,
    ") {\n    if (sess->n_hmx == 0) {\n        return false;\n    }\n\n    if (opt_fa_select < 2) {",
    ") {\n    if (sess->n_hmx == 0 || !sess->hmx_fp16) {\n        return false;\n    }\n\n    if (opt_fa_select < 2) {",
)
replace_once(
    hex_cpp,
    "    const bool pad_f16_2d = wtype == GGML_TYPE_F16 && !is_matmul_id && !is_batched;\n    const int ne00_padded",
    "    const bool pad_f16_2d = sess->hmx_fp16 && wtype == GGML_TYPE_F16 && !is_matmul_id && !is_batched;\n    const int ne00_padded",
)
replace_once(
    hex_cpp,
    "static bool mm_is_hmx_eligible(const ggml_tensor * t) {\n    if (opt_nhmx == 0) { return false; }",
    "static bool mm_is_hmx_eligible(const struct ggml_hexagon_session * sess, const ggml_tensor * t) {\n    if (opt_nhmx == 0 || !sess || !sess->hmx_fp16) { return false; }",
)
replace_once(hex_cpp, "static bool is_mergeable_mul_mat(const ggml_tensor * t) {", "static bool is_mergeable_mul_mat(const struct ggml_hexagon_session * sess, const ggml_tensor * t) {")
replace_once(hex_cpp, "    if (mm_is_hmx_eligible(t)) {", "    if (mm_is_hmx_eligible(sess, t)) {")
replace_once(
    hex_cpp,
    "static bool is_mergeable_mul_mat_pair(const ggml_tensor * n1, const ggml_tensor * n2) {\n    if (!is_mergeable_mul_mat(n1) || !is_mergeable_mul_mat(n2)) {",
    "static bool is_mergeable_mul_mat_pair(const struct ggml_hexagon_session * sess, const ggml_tensor * n1, const ggml_tensor * n2) {\n    if (!is_mergeable_mul_mat(sess, n1) || !is_mergeable_mul_mat(sess, n2)) {",
)
replace_once(
    hex_cpp,
    "static bool is_mergeable_mul_mat_id_pair(const ggml_tensor * n1, const ggml_tensor * n2) {",
    "static bool is_mergeable_mul_mat_id_pair(const struct ggml_hexagon_session * sess, const ggml_tensor * n1, const ggml_tensor * n2) {",
)
replace_once(hex_cpp, 'const char * str_nhmx     = getenv("GGML_HEXAGON_NHMX");', 'const char * str_nhmx     = getenv("GGML_HEXAGON_NHMX");\n    const char * str_hmx_fp16 = getenv("GGML_HEXAGON_HMX_FP16");')
replace_once(hex_cpp, "opt_nhmx      = str_nhmx     ? atoi(str_nhmx)                         : opt_nhmx;", "opt_nhmx      = str_nhmx     ? atoi(str_nhmx)                         : opt_nhmx;\n    opt_hmx_fp16  = str_hmx_fp16 ? atoi(str_hmx_fp16)                     : opt_hmx_fp16;")
replace_once(
    hex_cpp,
    "static bool ggml_backend_hexagon_dev_get_vmem(ggml_backend_dev_t dev, int * arch, size_t * max_vmem) {\n"
    "    try {\n"
    "        auto * dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);\n"
    "        auto * sess    = dev_ctx->session();\n"
    "        *arch          = opt_arch;\n"
    "        *max_vmem      = sess->max_vmem;\n"
    "        return true;",
    "static bool ggml_backend_hexagon_dev_get_vmem(ggml_backend_dev_t dev, int * arch, size_t * max_vmem, bool * has_hmx_fp16) {\n"
    "    try {\n"
    "        auto * dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);\n"
    "        auto * sess    = dev_ctx->session();\n"
    "        *arch          = opt_arch;\n"
    "        *max_vmem      = sess->max_vmem;\n"
    "        if (has_hmx_fp16) { *has_hmx_fp16 = sess->hmx_fp16; }\n"
    "        return true;",
)

# 3. DitEngine.cpp: route VAE to CPU when !has_hmx_fp16 (replaces dead vae= check)
dit_cpp = "app/src/main/cpp/dit/DitEngine.cpp"
replace_once(
    dit_cpp,
    "#include <string>\n#include <vector>",
    "#include <string>\n#include <thread>\n#include <vector>",
)
replace_once(
    dit_cpp,
    "  int preview_interval = 0;\n};",
    "  int preview_interval = 0;\n  bool has_hmx_fp16 = true;\n};",
)
replace_once(
    dit_cpp,
    "  sd_params.n_threads = params->n_threads > 0 ? params->n_threads : 4;",
    "  sd_params.n_threads = params->n_threads > 0 ? params->n_threads : 4;\n"
    '  const char *threads_env = std::getenv("LOCALDREAM_DIT_THREADS");\n'
    "  const int user_threads = threads_env ? std::atoi(threads_env) : 0;\n"
    "  const int max_hw_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));\n"
    "  if (user_threads > 0) {\n"
    "    sd_params.n_threads = std::clamp(user_threads, 1, max_hw_threads);\n"
    "  }",
)
replace_once(
    dit_cpp,
    "struct HtpAutoBudget {\n  std::string max_vram;\n  bool params_disk = false;\n};",
    "struct HtpAutoBudget {\n  std::string max_vram;\n  bool params_disk = false;\n  bool has_hmx_fp16 = true;\n};\n\n"
    "std::string rewrite_vae_to_cpu(const char *backend) {\n"
    '  std::string spec = (backend && backend[0]) ? backend : "all=HTP0";\n'
    '  const std::string key = "vae=";\n'
    "  const size_t pos = spec.find(key);\n"
    "  if (pos != std::string::npos) {\n"
    '    const size_t s = pos + key.size(), e = spec.find(",", s);\n'
    '    spec.replace(s, e == std::string::npos ? std::string::npos : e - s, "CPU");\n'
    "    return spec;\n"
    "  }\n"
    '  return spec.find("=") != std::string::npos ? spec + ",vae=CPU" : "all=" + spec + ",vae=CPU";\n'
    "}",
)
replace_once(
    dit_cpp,
    "  using get_vmem_fn = bool (*)(ggml_backend_dev_t, int *, size_t *);\n"
    "  auto get_vmem = reinterpret_cast<get_vmem_fn>(ggml_backend_reg_get_proc_address(\n"
    '      ggml_backend_dev_backend_reg(dev), "ggml_backend_hexagon_dev_get_vmem"));\n'
    "  int arch = 0;\n"
    "  size_t vmem = 0;\n"
    "  if (!get_vmem || !get_vmem(dev, &arch, &vmem)) return false;",
    "  using get_vmem_fn = bool (*)(ggml_backend_dev_t, int *, size_t *, bool *);\n"
    "  auto get_vmem = reinterpret_cast<get_vmem_fn>(ggml_backend_reg_get_proc_address(\n"
    '      ggml_backend_dev_backend_reg(dev), "ggml_backend_hexagon_dev_get_vmem"));\n'
    "  int arch = 0;\n"
    "  size_t vmem = 0;\n"
    "  bool hmx_fp16 = true;\n"
    "  if (!get_vmem || !get_vmem(dev, &arch, &vmem, &hmx_fp16)) return false;\n"
    "  out->has_hmx_fp16 = hmx_fp16;",
)
replace_once(
    dit_cpp,
    '    if (!sd_params.backend || !std::strstr(sd_params.backend, "vae=")) {\n'
    "      if (sd_params.backend && sd_params.backend[0]) {\n"
    "        if (std::strchr(sd_params.backend, '=')) {\n"
    '          backend_override = std::string(sd_params.backend) + ",vae=CPU";\n'
    "        } else {\n"
    '          backend_override = std::string("all=") + sd_params.backend + ",vae=CPU";\n'
    "        }\n"
    "      } else {\n"
    '        backend_override = "all=HTP0,vae=CPU";\n'
    "      }\n"
    "      sd_params.backend = backend_override.c_str();\n"
    "      sd_params.vae_conv_direct = false;\n"
    '      const std::string vae_msg = "Y700/HTP-v75 fix: routing VAE to CPU (" + backend_override + ")\\n";\n'
    "      forward_log(SD_LOG_INFO, vae_msg.c_str(), nullptr);\n"
    "    }",
    "    if (!auto_budget.has_hmx_fp16) {\n"
    "      backend_override = rewrite_vae_to_cpu(sd_params.backend);\n"
    "      sd_params.backend = backend_override.c_str();\n"
    "      sd_params.vae_conv_direct = true;\n"
    "      if (user_threads <= 0 && max_hw_threads >= 6 && sd_params.n_threads < 6) {\n"
    "        sd_params.n_threads = std::min(6, max_hw_threads - 2);\n"
    "      }\n"
    '      const std::string vae_msg = "INT8-only HMX SoC: routing VAE to CPU (" + backend_override + ", direct_conv=1, threads=" + std::to_string(sd_params.n_threads) + (user_threads > 0 ? ", user" : ", auto") + ")\\n";\n'
    "      forward_log(SD_LOG_INFO, vae_msg.c_str(), nullptr);\n"
    "    }",
)

replace_once(
    dit_cpp,
    "  auto *ctx = new dit_ctx();\n  ctx->kind = params->kind;",
    "  auto *ctx = new dit_ctx();\n  ctx->kind = params->kind;\n  ctx->has_hmx_fp16 = auto_budget.has_hmx_fp16;",
)
replace_once(
    dit_cpp,
    "  if (params->vae_tile_size > 0) {\n"
    "    gen.vae_tiling_params.enabled = true;\n"
    "    gen.vae_tiling_params.tile_size_x = params->vae_tile_size;\n"
    "    gen.vae_tiling_params.tile_size_y = params->vae_tile_size;\n"
    "    gen.vae_tiling_params.target_overlap = params->vae_tile_overlap;\n"
    "  }",
    "  if (params->vae_tile_size > 0) {\n"
    "    gen.vae_tiling_params.enabled = true;\n"
    "    gen.vae_tiling_params.tile_size_x = params->vae_tile_size;\n"
    "    gen.vae_tiling_params.tile_size_y = params->vae_tile_size;\n"
    "    gen.vae_tiling_params.target_overlap = params->vae_tile_overlap;\n"
    "  } else if (!ctx->has_hmx_fp16 && static_cast<long>(params->width) * params->height > 512L * 512L) {\n"
    "    gen.vae_tiling_params.enabled = true;\n"
    "    gen.vae_tiling_params.tile_size_x = 64;\n"
    "    gen.vae_tiling_params.tile_size_y = 64;\n"
    "    gen.vae_tiling_params.target_overlap = 0.25f;\n"
    "  }",
)

# 4. Android 15/16 16KB ELF page alignment + SoC & Manifest & Version compatibility
replace_once(
    "app/src/main/cpp/dit/CMakeLists.txt",
    '"-Wl,-s"',
    '"-Wl,-z,max-page-size=16384"\n    "-Wl,-s"',
)
replace_line(
    "app/src/main/java/io/github/xororz/localdream/data/DitEngine.kt",
    "private val SM_PART_REGEX = Regex(",
    '    private val SM_PART_REGEX = Regex("(?:SM|QCS|QCM|CQ)([0-9]{4})")',
)
replace_line(
    "app/src/main/java/io/github/xororz/localdream/data/Model.kt",
    "private val QUALCOMM_SOC_REGEX = Regex(",
    'private val QUALCOMM_SOC_REGEX = Regex("(SM[0-9]{4}P?|QCS[0-9]{4}|QCM[0-9]{4}|CQ[0-9]{4}S?)")',
)
replace_once(
    "app/src/main/java/io/github/xororz/localdream/data/Model.kt",
    '    "SM8735" to "8gen2",\n    "SM8845" to "8gen2",\n    "SM8950" to "8gen2",\n    "SM8975" to "8gen2",\n)',
    '    "SM8635" to "8gen2",\n    "SM8735" to "8gen2",\n    "SM8735P" to "8gen2",\n    "SM8845" to "8gen2",\n    "SM8950" to "8gen2",\n    "SM8975" to "8gen2",\n    "CQ8725S" to "8gen2",\n)',
)
replace_once(
    "app/src/main/java/io/github/xororz/localdream/data/Model.kt",
    'private fun isSdxlCapableSoc(soc: String): Boolean = soc in setOf("SM8750", "SM8750P", "SM8850", "SM8850P", "SM8845", "SM8950", "SM8975", "SM8650")',
    'private fun isSdxlCapableSoc(soc: String): Boolean = soc in setOf("SM8750", "SM8750P", "SM8850", "SM8850P", "SM8845", "SM8950", "SM8975", "SM8650", "SM8650P", "CQ8725S")',
)
replace_once(
    "app/src/main/AndroidManifest.xml",
    '    <uses-permission android:name="android.permission.ACCESS_NETWORK_STATE" />',
    '    <uses-permission android:name="android.permission.ACCESS_NETWORK_STATE" />\n\n    <uses-feature\n        android:name="android.hardware.npu"\n        android:required="false" />',
)
replace_once(
    "app/src/main/java/io/github/xororz/localdream/service/BackendService.kt",
    'private const val RUNTIME_VERSION = "qnn_2_51_0_260929_fix5"',
    'private const val RUNTIME_VERSION = "qnn_2_51_0_260929_fix8"',
)
replace_once(
    "app/build.gradle.kts",
    '        targetSdk = 36\n        versionCode = 79\n        versionName = "3.0.0-alpha.8-y700-fix.5"',
    '        targetSdk = 37\n        versionCode = 82\n        versionName = "3.0.0-alpha.8-y700-fix.8"',
)

# 5. User-configurable DiT CPU thread count slider in Settings (for multitasking)
replace_once(
    "app/src/main/res/values/strings.xml",
    '    <string name="dit_lowram_hint">',
    '    <string name="dit_cpu_threads">DiT CPU threads</string>\n'
    '    <string name="dit_cpu_threads_auto">Auto (recommended: adapts to device)</string>\n'
    '    <string name="dit_cpu_threads_manual">%1$d / %2$d threads (lower for smoother multitasking)</string>\n'
    '    <string name="dit_soc_mode">DiT device preset</string>\n'
    '    <string name="dit_soc_mode_auto">Auto</string>\n'
    '    <string name="dit_soc_mode_8gen3">8 Gen 3</string>\n'
    '    <string name="dit_soc_mode_8sgen4">8s Gen 4</string>\n'
    '    <string name="dit_soc_mode_auto_hint">Auto-detects FP16 HMX support and optimal memory settings.</string>\n'
    '    <string name="dit_soc_mode_8gen3_hint">Snapdragon 8 Gen 3 (Y700 Gen 3): full FP16+INT8 HMX with disk streaming &amp; 512px+ tiling.</string>\n'
    '    <string name="dit_soc_mode_8sgen4_hint">Snapdragon 8s Gen 4 (Idea Tab Gen 2): INT8 HMX ConvRot + CPU direct-conv tiled VAE.</string>\n'
    '    <string name="dit_lowram_hint">',
)
replace_once(
    "app/src/main/res/values-ko/strings.xml",
    '    <string name="dit_lowram_hint">',
    '    <string name="dit_cpu_threads">DiT CPU 스레드 수</string>\n'
    '    <string name="dit_cpu_threads_auto">자동 (권장: 기기에 맞춰 자동 조절)</string>\n'
    '    <string name="dit_cpu_threads_manual">%1$d / %2$d 스레드 (낮출수록 다중 작업이 쾌적함)</string>\n'
    '    <string name="dit_soc_mode">DiT 기기 최적화 모드</string>\n'
    '    <string name="dit_soc_mode_auto">자동</string>\n'
    '    <string name="dit_soc_mode_8gen3">스냅 8 Gen 3</string>\n'
    '    <string name="dit_soc_mode_8sgen4">스냅 8s Gen 4</string>\n'
    '    <string name="dit_soc_mode_auto_hint">하드웨어 FP16 HMX 지원 여부와 메모리 설정을 자동으로 감지합니다.</string>\n'
    '    <string name="dit_soc_mode_8gen3_hint">스냅드래곤 8 Gen 3 (Y700 3세대): 풀 FP16+INT8 HMX + 디스크 스트리밍 및 512px+ 타일링 적용.</string>\n'
    '    <string name="dit_soc_mode_8sgen4_hint">스냅드래곤 8s Gen 4 (아이디어탭 젠2): INT8 전용 HMX + CPU 직접합성곱 타일링 VAE 적용.</string>\n'
    '    <string name="dit_lowram_hint">',
)
replace_once(
    "app/src/main/java/io/github/xororz/localdream/ui/screens/ModelListScreen.kt",
    """                                SwitchSettingRow(
                                    title = stringResource(R.string.dit_lowram),
                                    description = stringResource(R.string.dit_lowram_hint),
                                    checked = ditLowRam,
                                    onCheckedChange = {
                                        ditLowRam = it
                                        preferences.edit { putBoolean("dit_lowram", it) }
                                    },
                                )""",
    """                                SwitchSettingRow(
                                    title = stringResource(R.string.dit_lowram),
                                    description = stringResource(R.string.dit_lowram_hint),
                                    checked = ditLowRam,
                                    onCheckedChange = {
                                        ditLowRam = it
                                        preferences.edit { putBoolean("dit_lowram", it) }
                                    },
                                )
                                HorizontalDivider(
                                    modifier = Modifier.padding(horizontal = 16.dp),
                                )
                                Column(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(16.dp),
                                ) {
                                    val maxCores = remember {
                                        Runtime.getRuntime().availableProcessors().coerceIn(2, 12)
                                    }
                                    var ditThreads by remember {
                                        mutableFloatStateOf(
                                            preferences.getInt("dit_cpu_threads", 0)
                                                .coerceIn(0, maxCores)
                                                .toFloat(),
                                        )
                                    }
                                    val threadCount = (ditThreads + 0.5f).toInt()
                                    Text(
                                        text = stringResource(R.string.dit_cpu_threads),
                                        style = MaterialTheme.typography.titleSmall,
                                    )
                                    Text(
                                        text = if (threadCount == 0) {
                                            stringResource(R.string.dit_cpu_threads_auto)
                                        } else {
                                            stringResource(R.string.dit_cpu_threads_manual, threadCount, maxCores)
                                        },
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                    Slider(
                                        value = ditThreads,
                                        onValueChange = {
                                            ditThreads = it
                                            preferences.edit {
                                                putInt("dit_cpu_threads", (it + 0.5f).toInt())
                                            }
                                        },
                                        valueRange = 0f..maxCores.toFloat(),
                                        steps = (maxCores - 1).coerceAtLeast(0),
                                        modifier = Modifier.fillMaxWidth(),
                                    )
                                }
                                HorizontalDivider(
                                    modifier = Modifier.padding(horizontal = 16.dp),
                                )
                                Column(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(16.dp),
                                ) {
                                    var ditSocMode by remember {
                                        mutableStateOf(
                                            preferences.getString("dit_soc_mode", "auto") ?: "auto",
                                        )
                                    }
                                    Text(
                                        text = stringResource(R.string.dit_soc_mode),
                                        style = MaterialTheme.typography.titleSmall,
                                    )
                                    Text(
                                        text = when (ditSocMode) {
                                            "8gen3" -> stringResource(R.string.dit_soc_mode_8gen3_hint)
                                            "8sgen4" -> stringResource(R.string.dit_soc_mode_8sgen4_hint)
                                            else -> stringResource(R.string.dit_soc_mode_auto_hint)
                                        },
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                    Row(
                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(top = 8.dp),
                                    ) {
                                        FilterChip(
                                            selected = ditSocMode == "auto",
                                            onClick = {
                                                ditSocMode = "auto"
                                                preferences.edit { putString("dit_soc_mode", "auto") }
                                            },
                                            label = { Text(stringResource(R.string.dit_soc_mode_auto)) },
                                        )
                                        FilterChip(
                                            selected = ditSocMode == "8gen3",
                                            onClick = {
                                                ditSocMode = "8gen3"
                                                preferences.edit { putString("dit_soc_mode", "8gen3") }
                                            },
                                            label = { Text(stringResource(R.string.dit_soc_mode_8gen3)) },
                                        )
                                        FilterChip(
                                            selected = ditSocMode == "8sgen4",
                                            onClick = {
                                                ditSocMode = "8sgen4"
                                                preferences.edit { putString("dit_soc_mode", "8sgen4") }
                                            },
                                            label = { Text(stringResource(R.string.dit_soc_mode_8sgen4)) },
                                        )
                                    }
                                }""",
)
replace_once(
    "app/src/main/java/io/github/xororz/localdream/service/BackendService.kt",
    "        val ditLowRam: Boolean = false,\n    )",
    '        val ditLowRam: Boolean = false,\n        val ditCpuThreads: Int = 0,\n        val ditSocMode: String = "auto",\n    )',
)
replace_once(
    "app/src/main/java/io/github/xororz/localdream/service/BackendService.kt",
    "        return BackendConfig(modelId, backendType, width, height, listenOnAll, ditLowRam)",
    '        val ditCpuThreads = if (isDitBackend(backendType)) prefs.getInt("dit_cpu_threads", 0) else 0\n'
    '        val ditSocMode = if (isDitBackend(backendType)) (prefs.getString("dit_soc_mode", "auto") ?: "auto") else "auto"\n'
    "        return BackendConfig(modelId, backendType, width, height, listenOnAll, ditLowRam, ditCpuThreads, ditSocMode)",
)
replace_once(
    "app/src/main/java/io/github/xororz/localdream/service/BackendService.kt",
    '                if (config.ditLowRam) {\n                    command += "--dit_lowram"\n                }',
    '                if (config.ditLowRam || config.ditSocMode == "8gen3") {\n                    command += "--dit_lowram"\n                }',
)
replace_once(
    "app/src/main/java/io/github/xororz/localdream/service/BackendService.kt",
    "            val env = mutableMapOf<String, String>()",
    "            val env = mutableMapOf<String, String>()\n"
    "            if (ditEngineDir != null) {\n"
    "                if (config.ditCpuThreads > 0) {\n"
    '                    env["LOCALDREAM_DIT_THREADS"] = config.ditCpuThreads.toString()\n'
    "                }\n"
    "                when (config.ditSocMode) {\n"
    '                    "8gen3" -> {\n'
    '                        env["GGML_HEXAGON_HMX_FP16"] = "1"\n'
    '                        env["LOCALDREAM_DIT_LOWRAM"] = "1"\n'
    "                    }\n"
    '                    "8sgen4" -> {\n'
    '                        env["GGML_HEXAGON_HMX_FP16"] = "0"\n'
    "                    }\n"
    "                }\n"
    "            }",
)

print("FIX8_PATCH_OK")
