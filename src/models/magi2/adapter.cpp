#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"
#include "models/magi2/meta.hpp"

#include <memory>
#include <string>

namespace basalt::models::magi2 {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }

    std::string validate(const GgufFile& g) const override {
        const auto* a = g.get("general.architecture");
        if (!a || a->type != MetaType::STRING || a->s != kArch)
            return "expected general.architecture=" + std::string(kArch);
        return {};
    }

    model::ModelDesc describe(const GgufFile&) const override {
        model::ModelDesc d;
        d.arch = kArch;
        d.n_layers = kNumLayers;
        d.n_embd = kHiddenSize;
        d.n_expert = kMoeHeads * kMoeExpertsPerHead;
        d.n_expert_used = kMoeTopK;
        d.n_ff_exp = kMoeExpertFf;
        return d;
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"", ""}; }
    int max_slots() const override { return 1; }
    program::GpuModes gpu_modes() const override { return {0, 0, 0, false, false}; }
    model::TokenNames token_names() const override { return {}; }
    PreTokenizer pretokenizer() const override { return {}; }
    program::grammar::ToolForm tool_form() const override { return {}; }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::magi2
