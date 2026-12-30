// Copyright (c) 2026 Will Mather
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace roq {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // JSON object string, e.g. {"command":"ls -la"}
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::vector<ToolCall> tool_calls;

    ChatMessage() = default;
    ChatMessage(std::string r, std::string c) : role(std::move(r)), content(std::move(c)) {}
};

struct ToolDef {
    std::string name;
    std::string raw_json; // Canonical {"type":"function","function":{...}} JSON line
    // Optional JSON Schema parameter types (param_name -> "string"|"integer"|"number"|"boolean"|"object"|"array"|"null")
    std::unordered_map<std::string, std::string> param_types;
};

struct ChatTemplateOptions {
    bool add_generation_prompt = true;
    bool enable_thinking = false;
    std::string reasoning_effort; // "", "off", "low", "high", "xhigh"
    bool preserve_thinking = true;
    std::vector<ToolDef> tools;
};

struct ParsedAssistantResponse {
    std::string reasoning_content;
    std::string content;
    std::vector<ToolCall> tool_calls;
};

// Model-agnostic tokenizer interface (supports HF BPE tokenizer.json, Mistral Tekken, Tiktoken, etc.)
class ITokenizer {
public:
    using Message = ChatMessage;
    virtual ~ITokenizer() = default;

    virtual const char* format_name() const = 0;
    virtual bool load(const std::string& path) = 0;
    virtual std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const = 0;
    virtual std::string decode(const std::vector<int32_t>& ids) const = 0;
    virtual std::string decode_token(int32_t id) const = 0;
    virtual std::vector<int32_t> apply_chat_template(const std::vector<ChatMessage>& messages,
                                                     bool add_generation_prompt = true,
                                                     bool enable_thinking = false) const = 0;
    virtual std::vector<int32_t> apply_chat_template(const std::vector<ChatMessage>& messages,
                                                     const ChatTemplateOptions& opts) const {
        return apply_chat_template(messages, opts.add_generation_prompt, opts.enable_thinking);
    }
    virtual ParsedAssistantResponse parse_assistant_response(const std::string& raw_text,
                                                             const std::vector<ToolDef>& tools = {}) const {
        ParsedAssistantResponse r;
        r.content = raw_text;
        return r;
    }
    virtual int32_t eos_id() const = 0;
    virtual int32_t im_end_id() const = 0;
    virtual int vocab_size() const = 0;
};

// Fast pure-C++ HuggingFace `tokenizer.json` BPE tokenizer (Qwen4 / Inkling / Muse-Glimmer / DeepSeek)
class Qwen4Tokenizer : public ITokenizer {
public:
    const char* format_name() const override { return "hf-bpe-json"; }
    bool load(const std::string& tokenizer_json_path) override;

    std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const override;
    std::string decode(const std::vector<int32_t>& ids) const override;
    std::string decode_token(int32_t id) const override;

    std::vector<int32_t> apply_chat_template(const std::vector<Message>& messages,
                                             bool add_generation_prompt = true,
                                             bool enable_thinking = false) const override;

    std::vector<int32_t> apply_chat_template(const std::vector<ChatMessage>& messages,
                                             const ChatTemplateOptions& opts) const override;

    ParsedAssistantResponse parse_assistant_response(const std::string& raw_text,
                                                     const std::vector<ToolDef>& tools = {}) const override;

    int32_t eos_id() const override { return eos_id_; }
    int32_t im_end_id() const override { return im_end_id_; }
    int vocab_size() const override { return static_cast<int>(id_to_token_.size()); }

private:
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    std::vector<std::pair<std::string, int32_t>> special_sorted_; // longest-first for deterministic matching
    std::unordered_map<uint64_t, int32_t> merge_ranks_;           // (id_a << 32) | id_b -> rank
    std::vector<std::string> byte_to_unicode_;
    std::unordered_map<std::string, uint8_t> unicode_to_byte_;

    int32_t eos_id_ = 248044;
    int32_t im_start_id_ = 248045;
    int32_t im_end_id_ = 248046;
    int32_t think_start_id_ = 248068;
    int32_t think_end_id_ = 248069;
    int32_t tool_call_start_id_ = 248058;
    int32_t tool_call_end_id_ = 248059;
    int32_t vision_start_id_ = 248053;
    int32_t vision_end_id_ = 248054;
    int32_t image_pad_id_ = 248056;

    // Inkling-2 chat template tokens (auto-detected on load when <|message_user|> is present)
    bool    is_inkling2_ = false;
    int32_t ink_msg_user_id_ = -1;
    int32_t ink_msg_model_id_ = -1;
    int32_t ink_msg_system_id_ = -1;
    int32_t ink_msg_tool_id_ = -1;
    int32_t ink_content_text_id_ = -1;
    int32_t ink_content_thinking_id_ = -1;
    int32_t ink_content_xml_id_ = -1;
    int32_t ink_content_tool_json_id_ = -1;
    int32_t ink_end_msg_id_ = -1;
    int32_t ink_end_sampling_id_ = -1;

    // Muse-Glimmer chat template tokens (auto-detected when <|start|>, <|message|>, <|eot|> are present)
    bool    is_muse_glimmer_ = false;
    int32_t mg_bos_id_ = -1;
    int32_t mg_start_id_ = -1;
    int32_t mg_message_id_ = -1;
    int32_t mg_eot_id_ = -1;
    int32_t mg_eom_id_ = -1;
    int32_t mg_patch_id_ = 200092;
    int32_t mg_video_id_ = 200091;

    // DeepSeek-V4.1 chat template tokens (auto-detected when <｜User｜> & <｜Assistant｜> are present)
    bool    is_deepseek_v4_ = false;
    int32_t ds_bos_id_ = -1;
    int32_t ds_eos_id_ = -1;
    int32_t ds_system_id_ = -1;
    int32_t ds_user_id_ = -1;
    int32_t ds_assistant_id_ = -1;
    int32_t ds_think_start_id_ = -1;
    int32_t ds_think_end_id_ = -1;
    int32_t ds_dsml_id_ = -1;
    int32_t ds_image_id_ = 129264;

    // LiquidAI LFM3 & LFM2/LFM2.5 chat template tokens (auto-detected via <|startoftext|> + <|im_start|>)
    bool    is_lfm3_ = false;
    bool    is_lfm2_ = false;
    int32_t lfm_bos_id_ = -1;
    int32_t lfm_tools_start_id_ = -1;
    int32_t lfm_image_id_ = -1;
    int32_t lfm_video_id_ = -1;
    int32_t lfm_audio_id_ = -1;
    int32_t lfm_audio_out_id_ = -1;
    int32_t lfm2_image_id_ = -1;
    int32_t lfm2_tool_call_start_id_ = -1;
    int32_t lfm2_tool_call_end_id_ = -1;

    // Tencent Hy4.1-flash special tokens (auto-detected via <｜hy_start:opensource｜> + <｜hy_middle:opensource｜>)
    bool    is_hy_v4_flash_ = false;
    int32_t hy_start_id_ = -1;
    int32_t hy_middle_id_ = -1;
    int32_t hy_end_id_ = -1;
    int32_t hy_think_start_id_ = -1;
    int32_t hy_think_end_id_ = -1;
    int32_t hy_toolcalls_start_id_ = -1;
    int32_t hy_toolcalls_end_id_ = -1;
    int32_t hy_toolcall_start_id_ = -1;
    int32_t hy_toolcall_end_id_ = -1;
    int32_t hy_argkey_start_id_ = -1;
    int32_t hy_argkey_end_id_ = -1;
    int32_t hy_argval_start_id_ = -1;
    int32_t hy_argval_end_id_ = -1;
    int32_t hy_toolresp_start_id_ = -1;
    int32_t hy_toolresp_end_id_ = -1;
    int32_t hy_reasoning_mode_id_ = -1;
    int32_t hy_img_start_id_ = 120118;
    int32_t hy_img_end_id_ = 120119;
    int32_t hy_img_pad_id_ = 120120;
    int32_t hy_vid_start_id_ = 120122;
    int32_t hy_vid_end_id_ = 120123;
    int32_t hy_vid_pad_id_ = 120124;

    void init_byte_tables();
    void encode_bpe_piece(const std::string& piece, std::vector<int32_t>& out) const;
    void append_text_sanitized(const std::string& text, std::vector<int32_t>& out, bool allow_vision_tags = false) const;
};

// Fast pure-C++ Mistral-5 Tekken v15 tokenizer (`tekken.json`: 1000 specials + 261,144 byte-BPE tokens)
class TekkenTokenizer : public ITokenizer {
public:
    const char* format_name() const override { return "mistral-tekken-v15"; }
    bool load(const std::string& tekken_json_path) override;

    std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const override;
    std::string decode(const std::vector<int32_t>& ids) const override;
    std::string decode_token(int32_t id) const override;

    std::vector<int32_t> apply_chat_template(const std::vector<Message>& messages,
                                             bool add_generation_prompt = true,
                                             bool enable_thinking = false) const override;

    std::vector<int32_t> apply_chat_template(const std::vector<ChatMessage>& messages,
                                             const ChatTemplateOptions& opts) const override;

    ParsedAssistantResponse parse_assistant_response(const std::string& raw_text,
                                                     const std::vector<ToolDef>& tools = {}) const override;

    int32_t eos_id() const override { return eos_id_; }
    int32_t im_end_id() const override { return eos_id_; }
    int vocab_size() const override { return vocab_size_; }

    // ASCII-prioritized shortlist for fast MTP draft LM head
    std::vector<uint32_t> build_ascii_shortlist(uint32_t max_short = 65536) const;

private:
    struct SpecialTok {
        uint32_t rank = 0;
        std::string str;
        bool is_control = true;
    };

    uint32_t num_special_ = 1000;
    int vocab_size_ = 262144;
    int32_t bos_id_ = 1; // <s>
    int32_t eos_id_ = 2; // </s>

    std::vector<std::string> vocab_bytes_;           // rank -> raw bytes (ID = num_special_ + rank)
    std::unordered_map<std::string, uint32_t> ranks_;// raw bytes -> rank
    std::vector<SpecialTok> specials_;               // ID 0..num_special_-1
    std::vector<SpecialTok> named_specials_;         // non-<SPECIAL_*>, sorted longest-first
    std::unordered_map<std::string, uint32_t> special_lookup_;

    void encode_plain(const std::string& text, std::vector<int32_t>& out) const;
    void bpe_merge(const std::string& piece, std::vector<int32_t>& out) const;
};

// Auto-detects and loads the right ITokenizer implementation from a tokenizer path (tokenizer.json / tekken.json)
class TokenizerRegistry {
public:
    static std::unique_ptr<ITokenizer> open(const std::string& tokenizer_path);
};

} // namespace roq
