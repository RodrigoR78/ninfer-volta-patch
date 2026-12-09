// Host-only fingerprint of the donor's actual OpenAI translation, template and tokenizer.
#include "artifact/reader.h"
#include "models/qwen3_5/definition.h"
#include "models/common/qwen/frontend/prepared_prompt.h"
#include "serve/openai_chat.h"
#include "serve/translate.h"
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const ninfer::artifact::Reader reader(argv[1]);
    const auto definition = ninfer::models::qwen3_5::read_definition(reader);
    const auto& resources = definition->resources();
    const auto frontend = ninfer::models::qwen::make_frontend(resources,
        {.vision_enabled=false, .max_context=40960},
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
