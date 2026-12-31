// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#include "roq/engine_common.h"
#include "roq/json.h"
#include "roq/mistral5_config.h"
#include "roq/mistral5_runtime.h"
#include "roq/model_registry.h"
#include "roq/tokenizer.h"
#include <fstream>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace roq;

static void check(bool cond, const char* msg) {
    if (!cond) {
        fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    printf("[PASS] %s\n", msg);
}

int main() {
    auto& reg = ModelRegistry::instance();
    auto archs = reg.list();
    check(archs.size() >= 5, "ModelRegistry lists >= 5 built-in architectures");

    const auto* q4 = reg.find(ModelArch::QWEN4);
    check(q4 != nullptr && q4->engine_ready && q4->name == "qwen4", "qwen4 registered and READY");
    check(reg.find("mistral5") != nullptr && reg.find("mistral5")->engine_ready, "mistral5 registered and READY");
    check(reg.find("inkling2") != nullptr && reg.find("inkling2")->engine_ready, "inkling2 registered and READY");
    check(reg.find("muse_glimmer") != nullptr && reg.find("muse_glimmer")->engine_ready, "muse_glimmer registered and READY");
    check(reg.find("deepseek_v4") != nullptr && reg.find("deepseek_v4")->engine_ready, "deepseek_v4 registered and READY");
    check(reg.find("hy_v4_flash") != nullptr && reg.find("hy_v4_flash")->engine_ready, "hy_v4_flash registered and READY");

    // Name parsing round-trip
    check(parse_model_arch("qwen4") == ModelArch::QWEN4, "parse_model_arch(qwen4)");
    check(parse_model_arch("mistral5") == ModelArch::MISTRAL5, "parse_model_arch(mistral5)");
    check(parse_model_arch("nemo_chonk") == ModelArch::MISTRAL5 || parse_model_arch("nemochonk") == ModelArch::MISTRAL5,
          "parse_model_arch(nemochonk alias)");
    check(parse_model_arch("inkling2") == ModelArch::INKLING2, "parse_model_arch(inkling2)");
    check(parse_model_arch("muse_glimmer") == ModelArch::MUSE_GLIMMER, "parse_model_arch(muse_glimmer)");
    check(parse_model_arch("deepseek_v4") == ModelArch::DEEPSEEK_V4, "parse_model_arch(deepseek_v4)");
    check(parse_model_arch("hy_v4_flash") == ModelArch::HY_V4_FLASH &&
          parse_model_arch("hy4.1-flash") == ModelArch::HY_V4_FLASH, "parse_model_arch(hy_v4_flash / hy4.1-flash)");

    // Synthetic JSON auto-detection
    check(ModelRegistry::detect_arch_from_json(R"({"model_type":"qwen4_moe","architectures":["Qwen4MoeForCausalLM"]})") == ModelArch::QWEN4,
          "detect_arch_from_json(qwen4)");
    check(ModelRegistry::detect_arch_from_json(R"({"model_type":"mistral5","dsa":{"topk":2048},"expert_latent_dim":768})") == ModelArch::MISTRAL5,
          "detect_arch_from_json(mistral5)");
    check(ModelRegistry::detect_arch_from_json(R"({"model_type":"inkling2_loop","architectures":["Inkling2LoopForConditionalGeneration"]})") == ModelArch::INKLING2,
          "detect_arch_from_json(inkling2)");
    check(ModelRegistry::detect_arch_from_json(R"({"model_type":"muse_glimmer","architectures":["MuseGlimmerForConditionalGeneration"]})") == ModelArch::MUSE_GLIMMER,
          "detect_arch_from_json(muse_glimmer)");
    check(ModelRegistry::detect_arch_from_json(R"({"model_type":"deepseek_v4","architectures":["DeepseekV4ForCausalLM"]})") == ModelArch::DEEPSEEK_V4,
          "detect_arch_from_json(deepseek_v4)");
    check(ModelRegistry::detect_arch_from_json(R"({"model_type":"hy_v4_flash","architectures":["HYV4FlashForConditionalGeneration"]})") == ModelArch::HY_V4_FLASH,
          "detect_arch_from_json(hy_v4_flash)");

    // Real on-disk model checkpoints / directories (tested when present)
    if (fs::exists("/mnt/models/roq/qwen4-35b-a3b-turbo.roq")) {
        check(ModelRegistry::detect_arch_from_roq("/mnt/models/roq/qwen4-35b-a3b-turbo.roq") == ModelArch::QWEN4,
              "detect_arch_from_roq(qwen4-35b-a3b-turbo.roq == QWEN4)");
    }
    if (fs::exists("/mnt/models/Qwen4-35B-A3B-BF16/config.json")) {
        check(ModelRegistry::detect_arch_from_dir("/mnt/models/Qwen4-35B-A3B-BF16") == ModelArch::QWEN4,
              "detect_arch_from_dir(Qwen4-35B-A3B-BF16 == QWEN4)");
    }
    if (fs::exists("/mnt/models/tensorfold/NemoChonk-Nano-95B-A7B-Preview/params.json")) {
        check(ModelRegistry::detect_arch_from_dir("/mnt/models/tensorfold/NemoChonk-Nano-95B-A7B-Preview") == ModelArch::MISTRAL5,
              "detect_arch_from_dir(NemoChonk-Nano-95B-A7B-Preview == MISTRAL5)");
    }
    if (fs::exists("/mnt/models/tensorfold/inkling-2-mini/config.json")) {
        check(ModelRegistry::detect_arch_from_dir("/mnt/models/tensorfold/inkling-2-mini") == ModelArch::INKLING2,
              "detect_arch_from_dir(inkling-2-mini == INKLING2)");
    }

    // Engine instantiation: READY arch succeeds, unimplemented plug-in slot throws a clear diagnostic
    auto q4_eng = reg.create_engine(ModelArch::QWEN4);
    check(q4_eng != nullptr, "create_engine(QWEN4) returns valid IModelEngine");
    auto m5_eng = reg.create_engine(ModelArch::MISTRAL5);
    check(m5_eng != nullptr, "create_engine(MISTRAL5) returns valid IModelEngine");
    auto ink2_eng = reg.create_engine(ModelArch::INKLING2);
    check(ink2_eng != nullptr, "create_engine(INKLING2) returns valid IModelEngine");
    auto mg_eng = reg.create_engine(ModelArch::MUSE_GLIMMER);
    check(mg_eng != nullptr, "create_engine(MUSE_GLIMMER) returns valid IModelEngine");

    auto ds4_eng = reg.create_engine(ModelArch::DEEPSEEK_V4);
    check(ds4_eng != nullptr, "create_engine(DEEPSEEK_V4) returns valid IModelEngine");
    auto hy4_eng = reg.create_engine(ModelArch::HY_V4_FLASH);
    check(hy4_eng != nullptr, "create_engine(HY_V4_FLASH) returns valid IModelEngine");

    // Shared gfx1201 matrix sharding helper round-trip on synthetic ROQ_L4_NF4 [4, 256]
    {
        constexpr int R = 4, C = 256;
        const size_t blk_bytes = block_bytes_for_codec(Codec::ROQ_L4_NF4);
        const int blocks_per_row = C / static_cast<int>(ROQ_BLOCK_ELEMS); // 2 blocks per row
        const size_t scale_hdr = row_scales_padded_bytes(R, Codec::ROQ_L4_NF4);
        const size_t row_bytes = static_cast<size_t>(blocks_per_row) * blk_bytes;
        std::vector<uint8_t> mat(matrix_payload_bytes(R, C, Codec::ROQ_L4_NF4), 0);

        float* scales = reinterpret_cast<float*>(mat.data());
        for (int r = 0; r < R; ++r) scales[r] = 1.5f + static_cast<float>(r) * 0.25f;
        uint8_t* body = mat.data() + scale_hdr;
        for (size_t i = 0; i < static_cast<size_t>(R) * row_bytes; ++i) {
            body[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
        }

        // Row slice: rows [1..3)
        auto rslice = slice_roq_rows(mat.data(), R, C, Codec::ROQ_L4_NF4, 1, 2);
        const size_t rslice_hdr = row_scales_padded_bytes(2, Codec::ROQ_L4_NF4);
        const float* rscales = reinterpret_cast<const float*>(rslice.data());
        bool row_ok = (rslice.size() == matrix_payload_bytes(2, C, Codec::ROQ_L4_NF4)) &&
                      (rscales[0] == scales[1]) && (rscales[1] == scales[2]) &&
                      (std::memcmp(rslice.data() + rslice_hdr, body + row_bytes, 2 * row_bytes) == 0);
        check(row_ok, "slice_roq_rows exact row-scale + block byte match");

        // Column slice: cols [128..256) (second block of every row)
        auto cslice = slice_roq_cols(mat.data(), R, C, Codec::ROQ_L4_NF4, 128, 128);
        const float* cscales = reinterpret_cast<const float*>(cslice.data());
        bool col_ok = (cslice.size() == matrix_payload_bytes(R, 128, Codec::ROQ_L4_NF4));
        for (int r = 0; r < R && col_ok; ++r) {
            if (cscales[r] != scales[r]) col_ok = false;
            const uint8_t* expect = body + (static_cast<size_t>(r) * blocks_per_row + 1) * blk_bytes;
            const uint8_t* got    = cslice.data() + scale_hdr + static_cast<size_t>(r) * blk_bytes;
            if (std::memcmp(expect, got, blk_bytes) != 0) col_ok = false;
        }
        check(col_ok, "slice_roq_cols exact row-scale + block byte match");
    }

    // Shared sampler greedy argmax check
    {
        std::mt19937 rng(42);
        std::vector<float> logits = {-1.5f, 0.2f, 4.75f, 3.1f, -0.8f};
        check(sample_token_logits(logits, 0.0f, 1.0f, rng) == 2, "sample_token_logits greedy argmax");
    }

    // JSON parser/serializer round-trip with escaped quotes & nested tool schemas
    {
        std::string sample = R"({"messages":[{"role":"user","content":"Say \"hello\"\nwith role: \"system\""}],"tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}}}}}]})";
        Json j;
        check(Json::try_parse(sample, j) && j.is_object(), "Json::try_parse nested OpenAI request");
        check(j.get("messages").as_array().size() == 1 &&
              j.get("messages").as_array()[0].get("content").as_string() == "Say \"hello\"\nwith role: \"system\"",
              "Json unescapes quotes/newlines without breaking on embedded 'role'");
    }

    // Official Qwen4 README-tokenizer.md exact token-ID parity & XML tool-call parser
    if (fs::exists("/mnt/models/Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json")) {
        auto tok = TokenizerRegistry::open("/mnt/models/Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json");
        check(tok != nullptr, "TokenizerRegistry::open loads Qwen4 tokenizer");

        ChatTemplateOptions opts;
        opts.add_generation_prompt = true;
        opts.enable_thinking = true;
        opts.reasoning_effort = "high";
        auto ids = tok->apply_chat_template({{"user", "Write a Python function to merge two sorted linked lists. <think>"}}, opts);
        const std::vector<int32_t> expected = {
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
            248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198,
            248045, 74455, 198, 248068
        };
        if (ids != expected) {
            fprintf(stderr, "Expected %zu ids, got %zu ids:\n", expected.size(), ids.size());
            for (size_t i = 0; i < std::max(expected.size(), ids.size()); ++i) {
                fprintf(stderr, "  [%2zu] exp=%d got=%d (%s)\n", i,
                        i < expected.size() ? expected[i] : -1,
                        i < ids.size() ? ids[i] : -1,
                        i < ids.size() ? tok->decode_token(ids[i]).c_str() : "");
            }
        }
        check(ids == expected, "Qwen4Tokenizer matches official README-tokenizer.md 36/36 token IDs BIT-FOR-BIT!");

        // Verify Qwen4 XML tool_call + reasoning parsing with JSON Schema type coercion
        ToolDef bash_td;
        bash_td.name = "bash";
        bash_td.param_types["command"] = "string";
        bash_td.param_types["timeout"] = "integer";
        std::string raw_resp =
            "Let me inspect the workspace first.</think>I will check Go.\n"
            "<tool_call>\n<function=bash>\n<parameter=command>\nls -la && go version\n</parameter>\n"
            "<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>";
        auto parsed = tok->parse_assistant_response(raw_resp, {bash_td});
        check(parsed.reasoning_content == "Let me inspect the workspace first.", "Qwen4 parses reasoning_content");
        check(parsed.content == "I will check Go.", "Qwen4 parses assistant content before tool_call");
        check(parsed.tool_calls.size() == 1 && parsed.tool_calls[0].name == "bash" &&
              parsed.tool_calls[0].arguments_json == R"({"command":"ls -la && go version","timeout":30})",
              "Qwen4 parses XML tool_call with typed JSON arguments");
    }

    // Mistral-5 params.json & Tekken v15 tokenizer verification
    if (fs::exists("/mnt/models/tensorfold/NemoChonk-Nano-95B-A7B-Preview/params.json")) {
        auto m5cfg = Mistral5Config::from_params_json(
            "/mnt/models/tensorfold/NemoChonk-Nano-95B-A7B-Preview/params.json");
        check(m5cfg.hidden_size == 3072 && m5cfg.vocab_size == 262144 &&
              m5cfg.blocks.size() == 40 && m5cfg.num_gdp_layers == 32 &&
              m5cfg.num_dsa_layers == 8 && m5cfg.num_moe_layers == 28 &&
              m5cfg.num_dense_layers == 4 && m5cfg.num_experts == 512 &&
              m5cfg.top_k == 10 && m5cfg.expert_latent_dim == 768,
              "Mistral5Config parses NemoChonk-Nano-95B params.json (40 blocks: 32 GDP + 8 DSA + 28 MoE + 4 Dense)");
    }
    if (fs::exists("/mnt/models/tensorfold/NemoChonk-Nano-95B-A7B-Preview/tekken.json")) {
        auto m5tok = TokenizerRegistry::open("/mnt/models/tensorfold/NemoChonk-Nano-95B-A7B-Preview");
        check(m5tok != nullptr && std::string(m5tok->format_name()) == "mistral-tekken-v15" &&
              m5tok->vocab_size() == 262144 && m5tok->eos_id() == 2,
              "TokenizerRegistry::open loads Mistral Tekken v15 tokenizer (262,144 vocab)");
        std::string sample = "The capital of France is Paris. Numbers: 1234567 and 3.14159! 🚀 café";
        auto ids = m5tok->encode(sample, false);
        check(!ids.empty() && m5tok->decode(ids) == sample,
              "TekkenTokenizer exact UTF-8 + RTL digit round-trip");

        ChatTemplateOptions opts;
        opts.enable_thinking = true;
        opts.reasoning_effort = "high";
        auto chat_ids = m5tok->apply_chat_template({{"user", "Hello"}}, opts);
        check(!chat_ids.empty() && chat_ids[0] == 1, "TekkenTokenizer chat template starts with <s> (ID 1)");

        auto parsed = m5tok->parse_assistant_response(
            "[THINK]Check files.[/THINK]Running check.[TOOL_CALLS]bashcall_1234567890abcdef[ARGS]{\"cmd\":\"ls\"}");
        check(parsed.reasoning_content == "Check files." &&
              parsed.content == "Running check." &&
              parsed.tool_calls.size() == 1 &&
              parsed.tool_calls[0].name == "bash" &&
              parsed.tool_calls[0].arguments_json == R"({"cmd":"ls"})",
              "TekkenTokenizer parses [THINK] + [TOOL_CALLS] + strips glued call_id");
    }

    // Mistral-5 Flash 422B-A24B params.json verification
    if (fs::exists("/mnt/models/NemoChonk-Flash-422B-A24B-Preview/params.json")) {
        auto fcfg = Mistral5Config::from_params_json(
            "/mnt/models/NemoChonk-Flash-422B-A24B-Preview/params.json");
        check(fcfg.hidden_size == 5632 && fcfg.vocab_size == 262144 &&
              fcfg.blocks.size() == 52 && fcfg.num_gdp_layers == 40 &&
              fcfg.num_dsa_layers == 12 && fcfg.num_moe_layers == 36 &&
              fcfg.num_dense_layers == 4 && fcfg.num_experts == 512 &&
              fcfg.top_k == 10 && fcfg.expert_latent_dim == 1536 &&
              fcfg.expert_hidden_dim == 7168 && fcfg.n_heads == 32 &&
              fcfg.ix_heads == 8 && fcfg.gdp_heads == 40 &&
              fcfg.router_bias_on_logits && fcfg.has_mtp,
              "Mistral5Config parses NemoChonk-Flash-422B params.json (52 blocks: 40 GDP + 12 DSA + 36 MoE + 4 Dense, logit bias, MTP)");
    }

    // Inkling-2 o200k_base exact token-ID parity (\p{N}{1,3}, CamelCase, contractions) & tool parser
    if (fs::exists("/mnt/models/tensorfold/inkling-2-mini/tokenizer.json")) {
        auto itok = TokenizerRegistry::open("/mnt/models/tensorfold/inkling-2-mini");
        check(itok != nullptr && itok->eos_id() == 200006,
              "TokenizerRegistry::open loads Inkling-2 tokenizer (eos=200006)");

        auto ids = itok->encode("Read lines 10 to 40 of src/server.go.", false);
        const std::vector<int32_t> expected = {
            2705, 151635, 220, 68026, 149882, 220, 68199, 149879, 152277, 14, 41217, 13, 850, 13
        };
        check(ids == expected, "Inkling-2 o200k_base matches official HF tokenizers 14/14 token IDs BIT-FOR-BIT");

        auto ver_ids = itok->encode("go version go1.24.1 linux/amd64", false);
        const std::vector<int32_t> exp_ver = {
            850, 150733, 150323, 16, 13, 68139, 13, 16, 171277, 14, 35909, 68346
        };
        check(ver_ids == exp_ver, "Inkling-2 o200k_base encodes multi-digit versions (24, 64) BIT-FOR-BIT");

        auto parsed = itok->parse_assistant_response(
            "<|message_model|><|content_thinking|>Check file.<|end_message|>"
            "<|message_model|>read_file<|content_invoke_tool_json|>"
            "{\"name\":\"read_file\",\"args\":{\"path\":\"src/server.go\",\"start_line\":10,\"end_line\":40}}"
            "<|end_message|><|content_model_end_sampling|>");
        check(parsed.reasoning_content == "Check file." &&
              parsed.tool_calls.size() == 1 &&
              parsed.tool_calls[0].name == "read_file" &&
              parsed.tool_calls[0].arguments_json.find("\"start_line\":10") != std::string::npos,
              "Inkling-2 parses <|content_thinking|> + <|content_invoke_tool_json|>");
    }

    // DeepSeek-V4.1-Flash tokenizer exact bit-for-bit token-ID parity & <｜DSML｜> tool parser
    if (fs::exists("/mnt/models/DeepSeek-V4.1-Flash-1214/tokenizer.json")) {
        auto dtok = TokenizerRegistry::open("/mnt/models/DeepSeek-V4.1-Flash-1214");
        check(dtok != nullptr && dtok->eos_id() == 1 && dtok->vocab_size() == 129280,
              "TokenizerRegistry::open loads DeepSeek-V4.1 tokenizer (vocab=129280, eos=1)");

        auto ids1 = dtok->encode("Hello, world! 1234567890", false);
        const std::vector<int32_t> exp1 = {19923, 14, 2058, 3, 223, 6895, 18009, 25744, 18};
        if (ids1 != exp1) {
            fprintf(stderr, "DSV4 tok1 mismatch: got");
            for (auto x : ids1) fprintf(stderr, " %d", x);
            fprintf(stderr, "\n");
        }
        check(ids1 == exp1, "DeepSeek-V4.1 tokenizer matches HF bit-for-bit on digits + text");

        auto ids2 = dtok->encode("def fib(n: int) -> int:\n    return n if n <= 1 else fib(n-1) + fib(n-2)\n", false);
        const std::vector<int32_t> exp2 = {3465, 10150, 3913, 28, 688, 11, 6248, 688, 1137, 361, 1354, 313, 855, 313, 8593, 223, 19, 3006, 10150, 3913, 15, 19, 11, 940, 10150, 3913, 15, 20, 682};
        if (ids2 != exp2) {
            fprintf(stderr, "DSV4 tok2 mismatch: got");
            for (auto x : ids2) fprintf(stderr, " %d", x);
            fprintf(stderr, "\n");
        }
        check(ids2 == exp2, "DeepSeek-V4.1 tokenizer matches HF bit-for-bit on Python code");

        auto ids3 = dtok->encode("<｜begin▁of▁sentence｜><｜User｜>Hello<｜Assistant｜><think>", true);
        const std::vector<int32_t> exp3 = {0, 128803, 19923, 128804, 128821};
        check(ids3 == exp3, "DeepSeek-V4.1 tokenizer matches HF special tokens bit-for-bit");

        auto ids4 = dtok->encode("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n", true);
        const std::vector<int32_t> exp4 = {30, 128825, 10699, 1018, 30, 128825, 34756, 2329, 1281, 61159, 3816};
        if (ids4 != exp4) {
            fprintf(stderr, "DSV4 tok4 mismatch: got");
            for (auto x : ids4) fprintf(stderr, " %d", x);
            fprintf(stderr, "\n");
        }
        check(ids4 == exp4, "DeepSeek-V4.1 tokenizer matches HF <｜DSML｜> special token bit-for-bit");

        auto parsed = dtok->parse_assistant_response(
            "Let me check.\n</think>Checking now.\n\n<｜DSML｜ calls>\n"
            "<｜DSML｜ invoke name=\"bash\">\n"
            "<｜DSML｜ parameter name=\"cmd\" string=\"true\">ls -la</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"timeout\" string=\"false\">30</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>");
        check(parsed.reasoning_content == "Let me check." &&
              parsed.content == "Checking now." &&
              parsed.tool_calls.size() == 1 &&
              parsed.tool_calls[0].name == "bash" &&
              parsed.tool_calls[0].arguments_json.find("\"timeout\":30") != std::string::npos,
              "DeepSeek-V4.1 parses <think> + <｜DSML｜ calls> tool calls cleanly");

        // Verify consecutive tool results merge under a single <｜User｜> token and reorder by tool_call_id
        {
            ChatMessage u{"user", "Check workspace"};
            ChatMessage a{"assistant", "Checking."};
            a.tool_calls.push_back({"call_1", "bash", R"({"command":"ls"})"});
            a.tool_calls.push_back({"call_2", "bash", R"({"command":"pwd"})"});
            ChatMessage t2{"tool", "/workspace"}; t2.tool_call_id = "call_2";
            ChatMessage t1{"tool", "README.md"};  t1.tool_call_id = "call_1";
            ChatTemplateOptions topts;
            topts.add_generation_prompt = true;
            topts.enable_thinking = false;
            auto mids = dtok->apply_chat_template({u, a, t2, t1}, topts);
            int user_tok_cnt = 0;
            for (auto id : mids) if (id == 128803) ++user_tok_cnt;
            std::string rendered = dtok->decode(mids);
            size_t p_readme = rendered.find("<tool_result>README.md</tool_result>");
            size_t p_ws     = rendered.find("<tool_result>/workspace</tool_result>");
            check(user_tok_cnt == 2 && p_readme != std::string::npos && p_ws != std::string::npos && p_readme < p_ws,
                  "DeepSeek-V4.1 merges consecutive tool results under one <｜User｜> in tool_calls order");
        }
    }

    // Tencent Hy4.1-flash tokenizer & chat/tool-call template verification
    if (fs::exists("/mnt/models/Hy4.1-flash/tokenizer.json")) {
        auto htok = TokenizerRegistry::open("/mnt/models/Hy4.1-flash");
        check(htok != nullptr && htok->eos_id() == 120025,
              "TokenizerRegistry::open loads Tencent Hy4.1-flash tokenizer (eos=120025)");
        ChatTemplateOptions opts;
        opts.add_generation_prompt = true;
        opts.enable_thinking = false;
        auto hids = htok->apply_chat_template({{"user", "Hello"}}, opts);
        check(!hids.empty() && hids[0] == 120000 && hids.back() == 120030,
              "Hy4.1-flash no_think prompt starts with <｜hy_start:opensource｜> and ends with </think:opensource>");
        auto hp = htok->parse_assistant_response(
            "Checking workspace.</think:opensource>Running command."
            "<tool_calls:opensource><tool_call:opensource>bash"
            "<arg_key:opensource>command</arg_key:opensource><arg_value:opensource>ls -la</arg_value:opensource>"
            "<arg_key:opensource>timeout</arg_key:opensource><arg_value:opensource>30</arg_value:opensource>"
            "</tool_call:opensource></tool_calls:opensource>");
        check(hp.reasoning_content == "Checking workspace." &&
              hp.content == "Running command." &&
              hp.tool_calls.size() == 1 && hp.tool_calls[0].name == "bash" &&
              hp.tool_calls[0].arguments_json.find("\"command\":\"ls -la\"") != std::string::npos,
              "Hy4.1-flash parses <think:opensource> + <tool_calls:opensource> tool calls cleanly");
    }

    // DP VRAM-balanced pipeline partitioner (2x, 3x, 4x R9700 — Flash-422B 52-block / 36-MoE profile)
    {
        std::vector<size_t> blk_b(52, 120ULL << 20); // 16 non-MoE / dense blocks (~120 MiB each)
        for (int i = 4; i < 40; ++i) blk_b[i] = 2150ULL << 20; // 36 MoE blocks (~2.15 GiB each)
        size_t s0_extra = 0; // pinned tok_emb
        size_t last_extra = (1750ULL << 20) + (2640ULL << 20); // lm_head + MTP (~4.39 GiB)
        for (int pp : {2, 3, 4}) {
            std::vector<int> starts, ends;
            compute_pp_partition(blk_b, s0_extra, last_extra, pp, starts, ends);
            bool ok = (static_cast<int>(starts.size()) == pp && static_cast<int>(ends.size()) == pp &&
                       starts.front() == 0 && ends.back() == 52);
            size_t min_load = ~size_t(0), max_load = 0;
            for (int s = 0; s < pp && ok; ++s) {
                if (starts[s] >= ends[s]) ok = false;
                if (s > 0 && starts[s] != ends[s - 1]) ok = false;
                size_t load = (s == 0 ? s0_extra : 0) + (s == pp - 1 ? last_extra : 0);
                for (int b = starts[s]; b < ends[s]; ++b) load += blk_b[b];
                min_load = std::min(min_load, load);
                max_load = std::max(max_load, load);
            }
            if (pp == 3) {
                // On 3x 32 GB R9700 (96 GB), every GPU stays well under 30 GiB pure VRAM!
                ok = ok && (max_load < (30ULL << 30)) && ((max_load - min_load) < (3ULL << 30));
            }
            char buf[160];
            snprintf(buf, sizeof(buf), "compute_pp_partition(Flash-422B, PP=%d): min=%.2f GiB max=%.2f GiB",
                     pp, min_load / double(1ULL << 30), max_load / double(1ULL << 30));
            check(ok, buf);
        }
        check(m5_eng->supports_pipeline_parallel(), "Mistral5Engine reports supports_pipeline_parallel() == true");
    }

    // Turnkey --model-dir auto-discovery (.roq + tokenizer.json + sibling *-assistant drafter)
    {
        fs::path tmp_root = fs::temp_directory_path() / "roq_test_model_dir";
        fs::path tmp_asst = fs::temp_directory_path() / "roq_test_model_dir-assistant";
        std::error_code ec;
        fs::remove_all(tmp_root, ec);
        fs::remove_all(tmp_asst, ec);
        fs::create_directories(tmp_root, ec);
        fs::create_directories(tmp_asst, ec);
        {
            std::ofstream f1(tmp_root / "small.roq", std::ios::binary); f1 << "1234";
            std::ofstream f2(tmp_root / "model-v4-turbo.roq", std::ios::binary); f2 << "0123456789abcdef";
            std::ofstream ft(tmp_root / "tokenizer.json"); ft << "{}";
            std::ofstream fd(tmp_asst / "model.safetensors", std::ios::binary); fd << "st";
        }
        std::string mp = tmp_root.string(), tp = "/nonexistent", df, vf;
        resolve_model_dir_args(mp, tp, false, df, vf);
        check(mp == (tmp_root / "model-v4-turbo.roq").string() &&
              tp == tmp_root.string() &&
              df == tmp_asst.string(),
              "resolve_model_dir_args auto-discovers largest .roq, tokenizer dir, and sibling -assistant drafter");
        fs::remove_all(tmp_root, ec);
        fs::remove_all(tmp_asst, ec);
    }

    printf("\nAll ModelRegistry & engine_common tests PASSED!\n");
    return 0;
}
