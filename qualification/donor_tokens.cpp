// Host-only fingerprint of the donor's actual OpenAI translation, template and tokenizer.
#include "artifact/reader.h"
#ifdef DONOR_35B
#include "models/qwen4/definition.h"
#else
#include "models/qwen3_5/definition.h"
#endif
#include "models/common/qwen/frontend/prepared_prompt.h"
#ifdef DONOR_COPY
#include "serve/anthropic_messages.h"
#include "text/tokenizer.h"
#else
#include "serve/openai_chat.h"
#endif
#include "serve/translate.h"
#include <algorithm>
#include <iostream>
#include <span>
#include <stdexcept>

#ifdef DONOR_COPY
static nlohmann::json copy_case(const nlohmann::json& input,
                                const ninfer::models::qwen::Frontend& frontend,
                                const ninfer::text::Tokenizer& tokenizer) {
    auto body = input.at("body");
    auto& user_content = body["messages"][0]["content"];
    const auto user = user_content.get<std::string>();
    const auto marker = input.at("padding_marker").get<std::string>();
    const auto split = user.find(marker);
    if (split == std::string::npos) throw std::runtime_error("Missing copy padding marker");
    const auto padding = input.at("padding").get<std::vector<int>>();
    const auto depth = input.at("depth").get<std::ptrdiff_t>();
    const auto source = tokenizer.encode(input.at("source").get<std::string>(), {.parse_added_tokens = false});
    const auto seed = tokenizer.encode(body["messages"][1]["content"].get<std::string>(),
                                       {.parse_added_tokens = false});
    const auto output = body.at("max_tokens").get<std::size_t>();
    if (source.size() < seed.size() + output || !std::equal(seed.begin(), seed.end(), source.begin()))
        throw std::runtime_error("Invalid copy source or seed token boundary");
    const auto expected = tokenizer.decode(std::span(source).subspan(seed.size(), output));
    const auto prefix = user.substr(0, split);
    const auto suffix = user.substr(split + marker.size());
    std::ptrdiff_t count = 0;
    for (int attempt = 0; attempt < 10; ++attempt) {
        if (count < 0 || count > static_cast<std::ptrdiff_t>(padding.size())) break;
        user_content = prefix + tokenizer.decode(std::span(padding).first(count)) + suffix;
        const auto request = ninfer::serve::parse_anthropic_messages_request(body, {});
        const auto semantics = ninfer::serve::collect_prompt_options(request.generation, {});
        auto generation = ninfer::serve::to_prompt_input(request.generation, semantics, {});
        const auto prompt = frontend.prepare(std::move(generation));
        const auto ids = ninfer::models::qwen::PreparedPromptAccess::view(prompt).token_ids;
        if (static_cast<std::ptrdiff_t>(ids.size()) == depth) {
            return {{"body", body}, {"ids", ids}, {"padding_tokens", count}, {"expected_copy", expected}};
        }
        count += depth - static_cast<std::ptrdiff_t>(ids.size());
    }
    throw std::runtime_error("Cannot reach the requested copy context depth");
}
#endif

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const ninfer::artifact::Reader reader(argv[1]);
#ifdef DONOR_35B
    constexpr bool vision = true;
    constexpr int max_context = 262144;
    const auto definition = ninfer::models::qwen4::read_definition(
        reader, {.vision = true, .speculative = ninfer::SpeculativeBackend::DFlash2});
#else
    constexpr bool vision = false;
#ifdef DONOR_COPY
    constexpr int max_context = 133120;
#else
    constexpr int max_context = 40960;
#endif
    const auto definition = ninfer::models::qwen3_5::read_definition(reader);
#endif
    const auto& resources = definition->resources();
    const auto frontend = ninfer::models::qwen::make_frontend(resources,
        {.vision_enabled=vision, .max_context=max_context},
        ninfer::models::qwen::default_sampling_defaults(resources));
    const auto bodies = ninfer::serve::RequestJson::parse(std::cin);
    nlohmann::json rows = nlohmann::json::array();
    for (const auto& body : bodies) {
#ifdef DONOR_COPY
        rows.push_back(copy_case(body, frontend, *resources.text.tokenizer));
#else
        const auto request = ninfer::serve::parse_chat_completion_request(body, {});
        const auto semantics = ninfer::serve::collect_prompt_options(request.generation,{});
        auto input = ninfer::serve::to_prompt_input(request.generation, semantics, {});
        const auto prompt = frontend.prepare(std::move(input));
        rows.push_back(ninfer::models::qwen::PreparedPromptAccess::view(prompt).token_ids);
#endif
    }
    std::cout << rows.dump() << '\n';
}
