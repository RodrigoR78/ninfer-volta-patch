// Host-only fingerprint of the donor's actual OpenAI translation, template and tokenizer.
#include "artifact/reader.h"
#ifdef DONOR_35B
#include "models/qwen4/definition.h"
#else
#include "models/qwen3_5/definition.h"
#endif
#include "models/common/qwen/frontend/prepared_prompt.h"
#include "serve/openai_chat.h"
#include "serve/translate.h"
#include <iostream>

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
    constexpr int max_context = 40960;
    const auto definition = ninfer::models::qwen3_5::read_definition(reader);
#endif
    const auto& resources = definition->resources();
    const auto frontend = ninfer::models::qwen::make_frontend(resources,
        {.vision_enabled=vision, .max_context=max_context},
        ninfer::models::qwen::default_sampling_defaults(resources));
    const auto bodies = ninfer::serve::RequestJson::parse(std::cin);
    nlohmann::json rows = nlohmann::json::array();
    for (const auto& body : bodies) {
        const auto request = ninfer::serve::parse_chat_completion_request(body, {});
        const auto semantics = ninfer::serve::collect_prompt_options(request.generation,{});
        auto input = ninfer::serve::to_prompt_input(request.generation, semantics, {});
        const auto prompt = frontend.prepare(std::move(input));
        rows.push_back(ninfer::models::qwen::PreparedPromptAccess::view(prompt).token_ids);
    }
    std::cout << rows.dump() << '\n';
}
