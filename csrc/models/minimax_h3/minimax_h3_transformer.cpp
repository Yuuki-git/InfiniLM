#include "minimax_h3_transformer.hpp"

#include "../../global_state/global_state.hpp"
#include "../models_registry.hpp"

#include <infinicore/context/context.hpp>
#include <infinicore/ops/add.hpp>
#include <infinicore/ops/cast.hpp>
#include <infinicore/ops/distributed/allgather.hpp>
#include <infinicore/ops/embedding.hpp>
#include <infinicore/ops/index_copy.hpp>
#include <infinicore/ops/linear.hpp>
#include <infinicore/ops/mha.hpp>
#include <infinicore/ops/mrope.hpp>
#include <infinicore/ops/mul.hpp>
#include <infinicore/ss5_ninetoothed.hpp>
#include <infinicore/ops/silu.hpp>
#include <infinicore/ops/swiglu.hpp>
#include <infinicore/ops/timestep_embedding.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace infinilm::models::minimax_h3 {
namespace {

constexpr size_t H3_MODALITY_COUNT = 3;
constexpr size_t H3_MIN_OVERLAP_TOKENS = 2048;
constexpr size_t H3_CHUNK_ROW_ALIGNMENT = 8;

constexpr size_t h3_first_chunk(size_t tokens) {
    return (tokens / 2) & ~(H3_CHUNK_ROW_ALIGNMENT - 1);
}

// The owning rank thread enqueues every collective in the same order.
// All producers and consumers stay on the engine's compute stream.
class H3ChunkReduction {
public:
    explicit H3ChunkReduction(infinicclComm_t communicator)
        : communicator_(communicator), compute_(infinicore::context::getStream()) {
        try {
            check(infinirtStreamCreate(&communication_), "create communication stream");
            for (auto &item : events_) {
                check(infinirtEventCreateWithFlags(&item.ready, INFINIRT_EVENT_DISABLE_TIMING), "create producer event");
                check(infinirtEventCreateWithFlags(&item.done, INFINIRT_EVENT_DISABLE_TIMING), "create reduction event");
            }
        } catch (...) {
            release();
            throw;
        }
    }

    H3ChunkReduction(const H3ChunkReduction &) = delete;
    H3ChunkReduction &operator=(const H3ChunkReduction &) = delete;
    ~H3ChunkReduction() { release(); }

    void submit(infinicore::Tensor part, size_t slot) const {
        if (!part->is_contiguous() || part->dtype() != infinicore::DataType::BF16) {
            throw std::runtime_error("H3 chunk all-reduce expects a contiguous BF16 projection");
        }
        const auto &item = events_[slot];
        check(infinirtEventRecord(item.ready, compute_), "record producer event");
        check(infinirtStreamWaitEvent(communication_, item.ready), "wait on projection");
        check(infinicclAllReduce(part->data(), part->data(), part->numel(), INFINI_DTYPE_BF16,
                                 INFINICCL_SUM, communicator_, communication_), "submit chunk all-reduce");
        check(infinirtEventRecord(item.done, communication_), "record reduction event");
    }

    void wait(size_t slot) const {
        check(infinirtStreamWaitEvent(compute_, events_[slot].done), "wait on chunk all-reduce");
    }

private:
    static void check(infiniStatus_t status, const char *operation) {
        if (status != INFINI_STATUS_SUCCESS) {
            throw std::runtime_error(std::string("H3 dual-stream pipeline could not ") + operation
                                     + " (status " + std::to_string(status) + ")");
        }
    }

    void release() noexcept {
        if (communication_) {
            infinirtStreamDestroy(communication_);
        }
        for (const auto &item : events_) {
            if (item.ready) {
                infinirtEventDestroy(item.ready);
            }
            if (item.done) {
                infinirtEventDestroy(item.done);
            }
        }
    }

    struct Events {
        infinirtEvent_t ready = nullptr;
        infinirtEvent_t done = nullptr;
    };
    infinicclComm_t communicator_;
    infinirtStream_t compute_;
    infinirtStream_t communication_ = nullptr;
    std::array<Events, 4> events_{};
};

bool h3_env_enabled(const char *name, bool default_value) {
    const char *v = std::getenv(name);
    if (!v) {
        return default_value;
    }
    return std::strcmp(v, "1") == 0;
}

bool h3_master_enabled() {
    return h3_env_enabled("SS5_NT_ATTN", true) || h3_env_enabled("SS5_NT_ADALN", true);
}

bool h3_pretranspose_enabled() {
    return h3_master_enabled() && h3_env_enabled("SS5_H3_PRETRANSPOSE", true);
}

bool h3_overlap_enabled() {
    return h3_pretranspose_enabled() && h3_env_enabled("SS5_H3_OVERLAP", true);
}

bool h3_batch_adaln_enabled() {
    static const bool enabled = [] {
        const bool baseline_off =
            !h3_env_enabled("SS5_NT_ATTN", true) && !h3_env_enabled("SS5_NT_ADALN", true);
        return h3_env_enabled("SS5_H3_BATCH_ADALN", !baseline_off);
    }();
    return enabled;
}

bool h3_gather_before_proj_out_enabled() {
    static const bool enabled = [] {
        const bool baseline_off =
            !h3_env_enabled("SS5_NT_ATTN", true) && !h3_env_enabled("SS5_NT_ADALN", true);
        return h3_env_enabled("SS5_H3_GATHER_BEFORE_OUT", !baseline_off);
    }();
    return enabled;
}

infinicore::Tensor cast_to(const infinicore::Tensor &input,
                           const infinicore::DataType &dtype) {
    if (input->dtype() == dtype) {
        return input;
    }
    auto output = infinicore::Tensor::empty(input->shape(), dtype, input->device());
    infinicore::op::cast_(output, input);
    return output;
}

template <typename Linear>
infinicore::Tensor linear_forward(const std::shared_ptr<Linear> &linear,
                                  const infinicore::Tensor &input) {
    auto mutable_input = input;
    return linear->forward(mutable_input);
}

infinicore::Tensor gather_rows(const infinicore::Tensor &table,
                               const infinicore::Tensor &indices) {
    return infinicore::op::embedding(indices, table);
}

infinicore::Tensor apply_adaln(const infinicore::Tensor &normalized,
                               const infinicore::Tensor &scale,
                               const infinicore::Tensor &shift) {
    if (auto fused = infinicore::ss5_nt::adaln(normalized, scale, shift)) {
        return fused;
    }
    auto scaled = infinicore::op::mul(normalized, scale);
    return infinicore::op::add(infinicore::op::add(normalized, scaled), shift);
}

infinicore::Tensor apply_gated_residual(const infinicore::Tensor &residual,
                                       const infinicore::Tensor &branch,
                                       const infinicore::Tensor &gate) {
    if (auto fused = infinicore::ss5_nt::gated_residual(residual, branch, gate)) {
        return fused;
    }
    return infinicore::op::add(residual, infinicore::op::mul(gate, branch));
}

void require_tensor(const std::optional<infinicore::Tensor> &tensor,
                    const char *name) {
    if (!tensor.has_value() || !tensor.value()) {
        throw std::runtime_error(
            std::string("MiniMaxH3Transformer: missing input ") + name);
    }
}

size_t config_size(const std::shared_ptr<infinilm::config::ModelConfig> &config,
                   const char *primary, const char *fallback,
                   size_t default_value) {
    const auto &json = config->get_config_json();
    if (json.contains(primary)) {
        return json.at(primary).get<size_t>();
    }
    if (fallback != nullptr && json.contains(fallback)) {
        return json.at(fallback).get<size_t>();
    }
    return default_value;
}

} // namespace

MiniMaxH3Attention::MiniMaxH3Attention(size_t hidden_size, size_t num_heads,
                                       size_t head_dim, double qk_norm_eps,
                                       const infinicore::DataType &dtype,
                                       const infinicore::Device &device)
    : head_dim_(head_dim),
      scale_(1.0f / std::sqrt(static_cast<float>(head_dim))) {
    const auto &rank_info = infinilm::global_state::get_tensor_model_parallel_rank_info();
    if (num_heads % static_cast<size_t>(rank_info.tp_size) != 0) {
        throw std::runtime_error(
            "MiniMaxH3Attention: num_heads must be divisible by tp_size");
    }
    num_heads_ = num_heads / static_cast<size_t>(rank_info.tp_size);
    inner_dim_ = num_heads_ * head_dim_;

    auto register_fn = [this](const std::string &name,
                              infinicore::nn::Parameter parameter) {
        this->register_parameter(name, std::move(parameter));
    };
    qkv_proj_ = std::make_shared<infinilm::layers::linear::QKVParallelLinear>(
        hidden_size, head_dim_, num_heads, num_heads, "to_q", "to_k", "to_v",
        register_fn, nullptr, false, dtype, device, rank_info);
    INFINICORE_NN_MODULE_INIT(norm_q, head_dim_, qk_norm_eps, dtype, device);
    INFINICORE_NN_MODULE_INIT(norm_k, head_dim_, qk_norm_eps, dtype, device);
    out_proj_ = this->register_module<infinilm::layers::linear::RowParallelLinear>(
        "to_out.0", num_heads * head_dim_, hidden_size, false, dtype, device,
        rank_info.tp_rank, rank_info.tp_size, rank_info.comm);
}

MiniMaxH3Attention::Qkv MiniMaxH3Attention::project_qkv(
    const infinicore::Tensor &hidden_states,
    const std::shared_ptr<infinicore::nn::RoPE> &rope,
    const std::optional<infinicore::Tensor> &position_ids,
    const std::optional<infinicore::Tensor> &rotary_cos_sin_cache,
    const infinicore::Tensor &projection_buffer) const {
    if (hidden_states->shape().size() != 3) {
        throw std::runtime_error(
            "MiniMaxH3Attention: hidden_states must be [batch, seq, hidden]");
    }
    const size_t batch_size = hidden_states->size(0);
    const size_t sequence_length = hidden_states->size(1);

    infinicore::Tensor query, key, value;
    if (projection_buffer) {
        auto packed = qkv_proj_->weight()->permute({1, 0});
        infinicore::op::linear_packed_(projection_buffer, hidden_states, packed, std::nullopt);
        query = projection_buffer->narrow({{2, 0, inner_dim_}});
        key = projection_buffer->narrow({{2, inner_dim_, inner_dim_}});
        value = projection_buffer->narrow({{2, 2 * inner_dim_, inner_dim_}});
    } else {
        auto hidden_states_mutable = hidden_states;
        std::tie(query, key, value) = qkv_proj_->forward_split(hidden_states_mutable);
    }
    query = query->view({batch_size * sequence_length, num_heads_, head_dim_});
    key = key->view({batch_size * sequence_length, num_heads_, head_dim_});
    value = value->view({batch_size, sequence_length, num_heads_, head_dim_});

    bool fused_qk_done = false;
    if (rotary_cos_sin_cache.has_value() && position_ids.has_value()
        && batch_size == 1 && head_dim_ == 128) {
        const auto &cache = rotary_cos_sin_cache.value();
        const auto &pos = position_ids.value();
        if (cache->ndim() == 2 && cache->size(1) == 96 && pos->ndim() == 1) {
            auto cos = cache->narrow({{1, 0, 48}});
            auto sin = cache->narrow({{1, 48, 48}});
            auto [q_rot, k_rot] = infinicore::ss5_nt::qk_norm_rope(
                query, key, norm_q_->weight(), norm_k_->weight(),
                cos, sin, pos, static_cast<float>(norm_q_->eps()));
            if (q_rot && k_rot) {
                query = q_rot->view({batch_size, sequence_length, num_heads_, head_dim_});
                key = k_rot->view({batch_size, sequence_length, num_heads_, head_dim_});
                fused_qk_done = true;
            }
        }
    }

    if (!fused_qk_done) {
        query = norm_q_->forward(query);
        key = norm_k_->forward(key);
        query = query->view({batch_size, sequence_length, num_heads_, head_dim_});
        key = key->view({batch_size, sequence_length, num_heads_, head_dim_});

        if (rotary_cos_sin_cache.has_value()) {
            if (!position_ids.has_value()) {
                throw std::runtime_error(
                    "MiniMaxH3Attention: position_ids are required with a rotary cache");
            }
            if (batch_size != 1) {
                throw std::runtime_error(
                    "MiniMaxH3Attention: packed H3 RoPE currently supports batch size 1");
            }
            const auto &cache = rotary_cos_sin_cache.value();
            const size_t rotary_dim = cache->size(1);
            if (rotary_dim % (2 * H3_MODALITY_COUNT) != 0 || rotary_dim > head_dim_) {
                throw std::runtime_error("MiniMaxH3Attention: rotary cache width is "
                                         "incompatible with three-axis RoPE");
            }
            const size_t half_rotary_dim = rotary_dim / 2;
            const int section = static_cast<int>(rotary_dim / (2 * H3_MODALITY_COUNT));
            auto cos = cache->narrow({{1, 0, half_rotary_dim}});
            auto sin = cache->narrow({{1, half_rotary_dim, half_rotary_dim}});
            auto query_flat = query->squeeze(0)->view({sequence_length, num_heads_ * head_dim_});
            auto key_flat = key->squeeze(0)->view({sequence_length, num_heads_ * head_dim_});
            std::tie(query_flat, key_flat) = infinicore::op::mrope(
                query_flat, key_flat, cos, sin, position_ids.value(),
                static_cast<int>(head_dim_), static_cast<int>(rotary_dim), section,
                section, section, false);
            query = query_flat->view({batch_size, sequence_length, num_heads_, head_dim_});
            key = key_flat->view({batch_size, sequence_length, num_heads_, head_dim_});
        } else if (rope != nullptr) {
            if (!position_ids.has_value()) {
                throw std::runtime_error(
                    "MiniMaxH3Attention: position_ids are required with RoPE");
            }
            if (batch_size != 1) {
                throw std::runtime_error(
                    "MiniMaxH3Attention: packed H3 RoPE currently supports batch size 1");
            }
            auto query_squeezed = query->squeeze(0);
            auto key_squeezed = key->squeeze(0);
            std::tie(query_squeezed, key_squeezed) = rope->forward(query_squeezed, key_squeezed, position_ids.value());
            query = query_squeezed->unsqueeze(0);
            key = key_squeezed->unsqueeze(0);
        }
    }
    return {query, key, value};
}

infinicore::Tensor MiniMaxH3Attention::attend(const Qkv &qkv) const {
    const auto &[query, key, value] = qkv;
    auto output = infinicore::op::mha(query, key, value, std::nullopt, scale_, false);
    return output->view({query->size(0), query->size(1), inner_dim_});
}

infinicore::Tensor MiniMaxH3Attention::forward(
    const infinicore::Tensor &hidden_states,
    const std::shared_ptr<infinicore::nn::RoPE> &rope,
    const std::optional<infinicore::Tensor> &position_ids,
    const std::optional<infinicore::Tensor> &rotary_cos_sin_cache) const {
    return linear_forward(out_proj_, attend(project_qkv(hidden_states, rope, position_ids, rotary_cos_sin_cache)));
}

void MiniMaxH3Attention::enable_projection_pretranspose() {
    qkv_proj_->enable_transposed_weight_storage();
    out_proj_->enable_transposed_weight_storage();
}

void MiniMaxH3Attention::process_weights_after_loading() {
    qkv_proj_->process_weights_after_loading();
}

void MiniMaxH3Attention::reset_runtime_state() const {
    qkv_proj_->reset_runtime_state();
}

MiniMaxH3MLP::MiniMaxH3MLP(size_t hidden_size, size_t ffn_hidden_size,
                           const infinicore::DataType &dtype,
                           const infinicore::Device &device) {
    const auto &rank_info = infinilm::global_state::get_tensor_model_parallel_rank_info();
    if (ffn_hidden_size % static_cast<size_t>(rank_info.tp_size) != 0) {
        throw std::runtime_error(
            "MiniMaxH3MLP: ffn_hidden_size must be divisible by tp_size");
    }
    auto register_fn = [this](const std::string &name,
                              infinicore::nn::Parameter parameter) {
        this->register_parameter(name, std::move(parameter));
    };
    // Diffusers stores [up, gate] in one projection. The synthetic names are
    // produced by the MiniMax-H3 load-time remapper so corresponding shards
    // from both halves land on every TP rank.
    gate_up_proj_ = std::make_shared<infinilm::layers::linear::GateUpParallelLinear>(
        hidden_size, ffn_hidden_size, "net.0.proj.up_proj",
        "net.0.proj.gate_proj", register_fn, nullptr, false, dtype, device,
        rank_info);
    down_proj_ = this->register_module<infinilm::layers::linear::RowParallelLinear>(
        "net.2", ffn_hidden_size, hidden_size, false, dtype, device,
        rank_info.tp_rank, rank_info.tp_size, rank_info.comm);
}

infinicore::Tensor MiniMaxH3MLP::activate(const infinicore::Tensor &hidden_states) const {
    auto hidden_states_mutable = hidden_states;
    auto [up, gate] = gate_up_proj_->forward_split(hidden_states_mutable);
    auto activated = infinicore::ss5_nt::swiglu(up, gate);
    if (!activated) {
        activated = infinicore::op::swiglu(up, gate);
    }
    return activated;
}

infinicore::Tensor MiniMaxH3MLP::forward(const infinicore::Tensor &hidden_states) const {
    return linear_forward(down_proj_, activate(hidden_states));
}

void MiniMaxH3MLP::enable_projection_pretranspose() {
    gate_up_proj_->enable_transposed_weight_storage();
    down_proj_->enable_transposed_weight_storage();
}

void MiniMaxH3MLP::process_weights_after_loading() {
    gate_up_proj_->process_weights_after_loading();
}

void MiniMaxH3MLP::reset_runtime_state() const {
    gate_up_proj_->reset_runtime_state();
}

MiniMaxH3TokenRefinerBlock::MiniMaxH3TokenRefinerBlock(
    size_t hidden_size, size_t num_heads, size_t head_dim,
    size_t ffn_hidden_size, double norm_eps, double qk_norm_eps,
    const infinicore::DataType &dtype, const infinicore::Device &device) {
    INFINICORE_NN_MODULE_INIT(norm1, hidden_size, norm_eps, dtype, device);
    INFINICORE_NN_MODULE_INIT(attn, hidden_size, num_heads, head_dim, qk_norm_eps,
                              dtype, device);
    INFINICORE_NN_MODULE_INIT(norm2, hidden_size, norm_eps, dtype, device);
    INFINICORE_NN_MODULE_INIT(ff, hidden_size, ffn_hidden_size, dtype, device);
}

infinicore::Tensor MiniMaxH3TokenRefinerBlock::forward(
    const infinicore::Tensor &hidden_states) const {
    auto attention_output = attn_->forward(norm1_->forward(hidden_states));
    auto output = infinicore::op::add(hidden_states, attention_output);
    auto mlp_output = ff_->forward(norm2_->forward(output));
    return infinicore::op::add(output, mlp_output);
}

MiniMaxH3TokenRefiner::MiniMaxH3TokenRefiner(
    size_t hidden_size, size_t num_heads, size_t head_dim,
    size_t ffn_hidden_size, size_t num_layers, double norm_eps,
    double qk_norm_eps, double final_norm_eps,
    const infinicore::DataType &dtype, const infinicore::Device &device) {
    refiner_blocks_.reserve(num_layers);
    for (size_t i = 0; i < num_layers; ++i) {
        refiner_blocks_.push_back(this->register_module<MiniMaxH3TokenRefinerBlock>(
            "refiner_blocks." + std::to_string(i), hidden_size, num_heads, head_dim,
            ffn_hidden_size, norm_eps, qk_norm_eps, dtype, device));
    }
    INFINICORE_NN_MODULE_INIT(final_norm, hidden_size, final_norm_eps, dtype,
                              device);
}

infinicore::Tensor
MiniMaxH3TokenRefiner::forward(const infinicore::Tensor &hidden_states) const {
    auto output = hidden_states;
    for (const auto &block : refiner_blocks_) {
        output = block->forward(output);
    }
    return final_norm_->forward(output);
}

MiniMaxH3AdaLNProjection::MiniMaxH3AdaLNProjection(
    size_t in_features, size_t out_features, const infinicore::DataType &dtype,
    const infinicore::Device &device)
    : dtype_(dtype) {
    const auto &rank_info = infinilm::global_state::get_tensor_model_parallel_rank_info();
    if (out_features % static_cast<size_t>(rank_info.tp_size) != 0) {
        throw std::runtime_error(
            "MiniMaxH3AdaLNProjection: out_features must be divisible by tp_size");
    }
    tp_size_ = static_cast<size_t>(rank_info.tp_size);
    communicator_ = rank_info.comm;
    linear_ = this->register_module<infinilm::layers::linear::ColumnParallelLinear>(
        "linear", in_features, out_features, true, dtype, device,
        rank_info.tp_rank, rank_info.tp_size);
}

infinicore::Tensor
MiniMaxH3AdaLNProjection::forward_local(const infinicore::Tensor &activated_temb) const {
    return linear_forward(linear_, activated_temb);
}

void MiniMaxH3AdaLNProjection::forward_local_into(
    infinicore::Tensor dst, const infinicore::Tensor &activated_temb) const {
    auto w = linear_->weight();
    if (w && w->ndim() == 2 && w->size(1) == activated_temb->size(1)
        && w->size(0) == dst->size(1) && dst->is_contiguous()) {
        std::optional<infinicore::Tensor> bias_opt = std::nullopt;
        if (linear_->has_bias()) {
            bias_opt = linear_->bias();
        }
        auto in_copy = activated_temb;
        infinicore::op::linear_(dst, in_copy, w, bias_opt, linear_->alpha());
        return;
    }
    dst->copy_from(forward_local(activated_temb));
}

infinicore::Tensor
MiniMaxH3AdaLNProjection::forward(const infinicore::Tensor &temb) const {
    auto activated = infinicore::op::silu(temb);
    activated = cast_to(activated, dtype_);
    auto local = forward_local(activated);
    if (tp_size_ == 1) {
        return local;
    }

    // allgather concatenates dim 0. When temb has 1 row, [1, W] -> [W, 1] is
    // already contiguous so avoid two rearrange copies.
    if (local->size(0) == 1) {
        auto local_col = local->view({local->size(1), 1});
        auto gathered = infinicore::op::distributed::allgather(
            local_col, tp_size_, communicator_);
        return gathered->view({1, gathered->size(0)});
    }
    auto local_transposed = local->permute({1, 0})->contiguous();
    auto gathered = infinicore::op::distributed::allgather(
        local_transposed, tp_size_, communicator_);
    return gathered->permute({1, 0})->contiguous();
}

MiniMaxH3TransformerBlock::MiniMaxH3TransformerBlock(
    size_t hidden_size, size_t num_heads, size_t head_dim,
    size_t ffn_hidden_size, size_t time_embed_dim, double norm_eps,
    double qk_norm_eps, const infinicore::DataType &dtype,
    const infinicore::Device &device)
    : hidden_size_(hidden_size) {
    INFINICORE_NN_MODULE_INIT(norm1, hidden_size, norm_eps, dtype, device);
    INFINICORE_NN_MODULE_INIT(attn, hidden_size, num_heads, head_dim, qk_norm_eps,
                              dtype, device);
    INFINICORE_NN_MODULE_INIT(norm2, hidden_size, norm_eps, dtype, device);
    INFINICORE_NN_MODULE_INIT(ff, hidden_size, ffn_hidden_size, dtype, device);
    INFINICORE_NN_MODULE_INIT(adaln_proj, time_embed_dim,
                              H3_MODALITY_COUNT * 6 * hidden_size, dtype, device);
    if (h3_pretranspose_enabled()
        && device.getType() == infinicore::Device::Type::HYGON
        && dtype == infinicore::DataType::BF16) {
        attn_->enable_projection_pretranspose();
        ff_->enable_projection_pretranspose();
    }
}

infinicore::Tensor MiniMaxH3TransformerBlock::forward(
    const infinicore::Tensor &hidden_states, const infinicore::Tensor &temb,
    const infinicore::Tensor &adaln_indices,
    const std::shared_ptr<infinicore::nn::RoPE> &rope,
    const infinicore::Tensor &position_ids,
    const std::optional<infinicore::Tensor> &rotary_cos_sin_cache) const {
    auto modulation = adaln_proj_->forward(temb)->view(
        {temb->size(0) * H3_MODALITY_COUNT, 6 * hidden_size_});
    return forward_with_modulation(
        hidden_states, modulation, adaln_indices, rope, position_ids, rotary_cos_sin_cache);
}

infinicore::Tensor MiniMaxH3TransformerBlock::forward_with_modulation(
    const infinicore::Tensor &hidden_states, const infinicore::Tensor &modulation,
    const infinicore::Tensor &adaln_indices,
    const std::shared_ptr<infinicore::nn::RoPE> &rope,
    const infinicore::Tensor &position_ids,
    const std::optional<infinicore::Tensor> &rotary_cos_sin_cache) const {
    auto shift_msa_t = modulation->narrow({{1, 0, hidden_size_}});
    auto scale_msa_t = modulation->narrow({{1, hidden_size_, hidden_size_}});
    auto gate_msa_t = modulation->narrow({{1, 2 * hidden_size_, hidden_size_}});
    auto shift_mlp_t = modulation->narrow({{1, 3 * hidden_size_, hidden_size_}});
    auto scale_mlp_t = modulation->narrow({{1, 4 * hidden_size_, hidden_size_}});
    auto gate_mlp_t = modulation->narrow({{1, 5 * hidden_size_, hidden_size_}});

    if (auto mod_in = infinicore::ss5_nt::rmsnorm_indexed_adaln(
            hidden_states, norm1_->weight(), adaln_indices,
            scale_msa_t, shift_msa_t, static_cast<float>(norm1_->eps()))) {
        auto attention_output = attn_->forward(mod_in, rope, position_ids, rotary_cos_sin_cache);
        auto [after_attn, mlp_in] = infinicore::ss5_nt::gated_residual_rmsnorm_indexed_adaln(
            hidden_states, attention_output, gate_msa_t, adaln_indices,
            norm2_->weight(), scale_mlp_t, shift_mlp_t, adaln_indices,
            static_cast<float>(norm2_->eps()));
        if (after_attn && mlp_in) {
            auto mlp_output = ff_->forward(mlp_in);
            if (auto out = infinicore::ss5_nt::indexed_gated_residual(
                    after_attn, mlp_output, gate_mlp_t, adaln_indices)) {
                return out;
            }
        }
    }

    auto token_modulation = gather_rows(modulation, adaln_indices)->unsqueeze(0);
    auto shift_msa = token_modulation->narrow({{2, 0, hidden_size_}});
    auto scale_msa = token_modulation->narrow({{2, hidden_size_, hidden_size_}});
    auto gate_msa = token_modulation->narrow({{2, 2 * hidden_size_, hidden_size_}});
    auto shift_mlp = token_modulation->narrow({{2, 3 * hidden_size_, hidden_size_}});
    auto scale_mlp = token_modulation->narrow({{2, 4 * hidden_size_, hidden_size_}});
    auto gate_mlp = token_modulation->narrow({{2, 5 * hidden_size_, hidden_size_}});

    auto normalized = norm1_->forward(hidden_states);
    normalized = apply_adaln(normalized, scale_msa, shift_msa);
    auto attention_output = attn_->forward(normalized, rope, position_ids, rotary_cos_sin_cache);
    auto output = apply_gated_residual(hidden_states, attention_output, gate_msa);

    normalized = norm2_->forward(output);
    normalized = apply_adaln(normalized, scale_mlp, shift_mlp);
    auto mlp_output = ff_->forward(normalized);
    output = apply_gated_residual(output, mlp_output, gate_mlp);
    return output;
}

MiniMaxH3TimeEmbedder::MiniMaxH3TimeEmbedder(size_t input_dim,
                                             size_t hidden_size,
                                             size_t output_dim,
                                             const infinicore::Device &device)
    : input_dim_(input_dim) {
    INFINICORE_NN_MODULE_INIT(linear_1, input_dim, hidden_size, true,
                              infinicore::DataType::F32, device);
    INFINICORE_NN_MODULE_INIT(linear_2, hidden_size, output_dim, true,
                              infinicore::DataType::F32, device);
}

infinicore::Tensor
MiniMaxH3TimeEmbedder::forward(const infinicore::Tensor &timestep) const {
    if (input_dim_ % 2 != 0) {
        throw std::runtime_error("MiniMaxH3TimeEmbedder: input_dim must be even");
    }

    if (timestep->shape().size() == 2) {
        if (timestep->size(1) != input_dim_) {
            throw std::runtime_error(
                "MiniMaxH3TimeEmbedder: precomputed embedding has the wrong width");
        }
        auto embedding = cast_to(timestep, infinicore::DataType::F32);
        auto hidden = linear_forward(linear_1_, embedding);
        hidden = infinicore::op::silu(hidden);
        return linear_forward(linear_2_, hidden);
    }
    if (timestep->shape().size() != 1) {
        throw std::runtime_error("MiniMaxH3TimeEmbedder: timestep must be [N] or a "
                                 "precomputed [N, input_dim] embedding");
    }
    auto embedding = infinicore::op::timestep_embedding(timestep, input_dim_);
    auto hidden = linear_forward(linear_1_, embedding);
    hidden = infinicore::op::silu(hidden);
    return linear_forward(linear_2_, hidden);
}

MiniMaxH3OutputNorm::MiniMaxH3OutputNorm(size_t hidden_size,
                                         size_t time_embed_dim, double norm_eps,
                                         const infinicore::DataType &dtype,
                                         const infinicore::Device &device)
    : hidden_size_(hidden_size), dtype_(dtype) {
    INFINICORE_NN_MODULE_INIT(norm, hidden_size, norm_eps, dtype, device);
    INFINICORE_NN_MODULE_INIT(linear, time_embed_dim, 2 * hidden_size, true,
                              dtype, device);
}

infinicore::Tensor
MiniMaxH3OutputNorm::compute_modulation(const infinicore::Tensor &activated_temb) const {
    return linear_forward(linear_, activated_temb);
}

infinicore::Tensor
MiniMaxH3OutputNorm::forward(const infinicore::Tensor &hidden_states,
                             const infinicore::Tensor &temb,
                             const infinicore::Tensor &timestep_indices) const {
    auto activated = cast_to(infinicore::op::silu(temb), dtype_);
    auto modulation = compute_modulation(activated);
    auto shift_t = modulation->narrow({{1, 0, hidden_size_}});
    auto scale_t = modulation->narrow({{1, hidden_size_, hidden_size_}});
    if (auto fused = infinicore::ss5_nt::rmsnorm_indexed_adaln(
            hidden_states, norm_->weight(), timestep_indices,
            scale_t, shift_t, static_cast<float>(norm_->eps()))) {
        return fused;
    }
    auto token_modulation = gather_rows(modulation, timestep_indices)->unsqueeze(0);
    auto shift = token_modulation->narrow({{2, 0, hidden_size_}});
    auto scale = token_modulation->narrow({{2, hidden_size_, hidden_size_}});
    return apply_adaln(norm_->forward(hidden_states), scale, shift);
}

MiniMaxH3Transformer::MiniMaxH3Transformer(
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const infinicore::Device &device)
    : hidden_size_(config_size(model_config, "hidden_size", nullptr, 5376)),
      dtype_(model_config->get_dtype()) {
    model_config_ = model_config;
    const auto &config = model_config->get_config_json();
    const size_t num_layers = config_size(model_config, "num_layers", nullptr, 50);
    const size_t token_refiner_layers = config_size(
        model_config, "token_refiner_num_layers", "num_refiner_layers", 2);
    const size_t num_heads = config_size(model_config, "num_attention_heads", nullptr, 56);
    const size_t head_dim = config_size(model_config, "attention_head_dim", nullptr, 128);
    const size_t ffn_hidden_size = config_size(model_config, "ffn_hidden_size", "ffn_dim", 14336);
    const size_t video_latents_dim = config_size(model_config, "latents_dim", "in_channels", 24);
    const size_t audio_latents_dim = config_size(model_config, "audio_latents_dim", "audio_in_channels", 32);
    const size_t text_dim = config_size(model_config, "text_dim", nullptr, 5120);
    const size_t timestep_input_dim = config_size(model_config, "timestep_input_dim", "freq_dim", 256);
    const size_t time_embed_hidden_size = config_size(
        model_config, "time_embed_hidden_size", "time_embed_hidden_dim", 5376);
    const size_t time_embed_dim = config_size(model_config, "time_embed_dim", nullptr, 2688);
    const size_t rope_freq_dim = config_size(model_config, "rope_inv_freq_len", "rope_freq_dim", 16);
    const double norm_eps = config.value("norm_eps", 1e-5);
    const double qk_norm_eps = config.value("qk_norm_eps", 1e-5);
    const double final_norm_eps = config.value("final_norm_eps", 1e-5);

    std::vector<size_t> patch_size{1, 2, 2};
    if (config.contains("patch_size")) {
        patch_size = config.at("patch_size").get<std::vector<size_t>>();
    }
    if (patch_size.size() != 3) {
        throw std::runtime_error(
            "MiniMaxH3Transformer: patch_size must contain t, h and w");
    }
    const size_t video_patch_dim = video_latents_dim * patch_size[0] * patch_size[1] * patch_size[2];
    const size_t rotary_dim = 2 * H3_MODALITY_COUNT * rope_freq_dim;
    if (rotary_dim > head_dim) {
        throw std::runtime_error("MiniMaxH3Transformer: rotary dimensions exceed "
                                 "attention head dimension");
    }

    INFINICORE_NN_MODULE_INIT(proj_in, video_patch_dim, hidden_size_, true,
                              infinicore::DataType::F32, device);
    INFINICORE_NN_MODULE_INIT(audio_proj_in, audio_latents_dim, hidden_size_,
                              true, infinicore::DataType::F32, device);
    INFINICORE_NN_MODULE_INIT(context_embedder, text_dim, hidden_size_, true,
                              dtype_, device);
    INFINICORE_NN_MODULE_INIT(time_embedder, timestep_input_dim,
                              time_embed_hidden_size, time_embed_dim, device);
    INFINICORE_NN_MODULE_INIT(
        rope, head_dim, rotary_dim, config.value("max_position_embeddings", 8192),
        config.value("rope_theta", 10000.0), infinicore::nn::RoPE::Algo::GPT_NEOX,
        dtype_, device, nullptr,
        std::vector<int>{static_cast<int>(rope_freq_dim),
                         static_cast<int>(rope_freq_dim),
                         static_cast<int>(rope_freq_dim)},
        false);
    INFINICORE_NN_MODULE_INIT(token_refiner, hidden_size_, num_heads, head_dim,
                              ffn_hidden_size, token_refiner_layers, norm_eps,
                              qk_norm_eps, final_norm_eps, dtype_, device);

    transformer_blocks_.reserve(num_layers);
    for (size_t i = 0; i < num_layers; ++i) {
        transformer_blocks_.push_back(
            this->register_module<MiniMaxH3TransformerBlock>(
                "transformer_blocks." + std::to_string(i), hidden_size_, num_heads,
                head_dim, ffn_hidden_size, time_embed_dim, norm_eps, qk_norm_eps,
                dtype_, device));
    }
    INFINICORE_NN_MODULE_INIT(norm_out, hidden_size_, time_embed_dim,
                              final_norm_eps, dtype_, device);
    INFINICORE_NN_MODULE_INIT(proj_out, hidden_size_, video_patch_dim, true,
                              infinicore::DataType::F32, device);
    INFINICORE_NN_MODULE_INIT(audio_proj_out, hidden_size_, audio_latents_dim,
                              true, infinicore::DataType::F32, device);
}

InfinilmModel::Output MiniMaxH3Transformer::forward(const Input &input) const {
    require_tensor(input.video_hidden_states, "video_hidden_states");
    require_tensor(input.audio_hidden_states, "audio_hidden_states");
    require_tensor(input.encoder_hidden_states, "encoder_hidden_states");
    require_tensor(input.timestep, "timestep");
    require_tensor(input.timestep_indices, "timestep_indices");
    require_tensor(input.token_tags, "token_tags");
    require_tensor(input.position_ids, "position_ids");
    require_tensor(input.video_indices, "video_indices");
    require_tensor(input.audio_indices, "audio_indices");
    require_tensor(input.text_indices, "text_indices");

    const auto &position_ids = input.position_ids.value();
    const bool has_rotary_cache = input.rotary_cos_sin_cache.has_value();
    if (has_rotary_cache) {
        const auto &rotary_cache = input.rotary_cos_sin_cache.value();
        if (position_ids->shape().size() != 1) {
            throw std::runtime_error("MiniMaxH3Transformer: cached RoPE position_ids "
                                     "must be [sequence_length]");
        }
        if (rotary_cache->shape().size() != 2 || rotary_cache->size(0) != position_ids->size(0)) {
            throw std::runtime_error("MiniMaxH3Transformer: rotary cache must be "
                                     "[sequence_length, rotary_dim]");
        }
    } else if (position_ids->shape().size() != 2 || position_ids->size(1) != 3) {
        throw std::runtime_error(
            "MiniMaxH3Transformer: position_ids must be [sequence_length, 3]");
    }
    const size_t sequence_length = position_ids->size(0);
    const auto &video_hidden_states = input.video_hidden_states.value();
    const auto &audio_hidden_states = input.audio_hidden_states.value();
    const auto &encoder_hidden_states = input.encoder_hidden_states.value();
    if (video_hidden_states->size(0) != 1 || audio_hidden_states->size(0) != 1 || encoder_hidden_states->size(0) != 1) {
        throw std::runtime_error("MiniMaxH3Transformer: the packed FL2VA path "
                                 "currently supports batch size 1");
    }

    auto video_input = cast_to(video_hidden_states, infinicore::DataType::F32);
    auto audio_input = cast_to(audio_hidden_states, infinicore::DataType::F32);
    auto text_input = cast_to(encoder_hidden_states, dtype_);
    auto video_embeds = cast_to(linear_forward(proj_in_, video_input), dtype_);
    auto audio_embeds = cast_to(linear_forward(audio_proj_in_, audio_input), dtype_);
    auto context_embeds = linear_forward(context_embedder_, text_input);
    auto text_embeds = token_refiner_->forward(context_embeds);

    auto hidden_states = infinicore::Tensor::zeros(
        {1, sequence_length, hidden_size_}, dtype_, text_embeds->device());
    infinicore::op::index_copy_(
        hidden_states, hidden_states, 1, input.text_indices.value(), text_embeds);
    infinicore::op::index_copy_(
        hidden_states, hidden_states, 1, input.video_indices.value(), video_embeds);
    infinicore::op::index_copy_(
        hidden_states, hidden_states, 1, input.audio_indices.value(), audio_embeds);

    auto temb = time_embedder_->forward(input.timestep.value());
    auto timestep_indices = input.timestep_indices.value();
    auto token_tags = input.token_tags.value();
    auto timestep_indices_x2 = infinicore::op::add(timestep_indices, timestep_indices);
    auto timestep_indices_x3 = infinicore::op::add(timestep_indices_x2, timestep_indices);
    auto adaln_indices = infinicore::op::add(timestep_indices_x3, token_tags);
    auto rope_positions = has_rotary_cache ? position_ids : position_ids->permute({1, 0});

    const size_t num_layers = transformer_blocks_.size();
    const size_t temb_rows = temb->size(0);
    const size_t mod_rows = temb_rows * H3_MODALITY_COUNT;

    // Precompute all 50 layers' AdaLN modulation tables with 1 batched allgather instead of 50!
    std::vector<infinicore::Tensor> layer_modulations;
    infinicore::Tensor temb_act;
    if (num_layers > 0 && h3_batch_adaln_enabled()) {
        temb_act = cast_to(infinicore::op::silu(temb), dtype_);
        const auto &first_proj = transformer_blocks_[0]->adaln_proj();
        const size_t tp_size = first_proj->tp_size();
        const size_t full_width = H3_MODALITY_COUNT * 6 * hidden_size_;
        const size_t local_width = full_width / tp_size;

        auto packed_local = infinicore::Tensor::empty(
            {num_layers * temb_rows, local_width}, dtype_, hidden_states->device());
        for (size_t i = 0; i < num_layers; ++i) {
            transformer_blocks_[i]->adaln_proj()->forward_local_into(
                packed_local->narrow({{0, i * temb_rows, temb_rows}}), temb_act);
        }

        infinicore::Tensor packed_full;
        if (tp_size > 1) {
            auto transposed = packed_local->permute({1, 0})->contiguous();
            auto gathered = infinicore::op::distributed::allgather(
                transposed, tp_size, first_proj->communicator());
            packed_full = gathered->permute({1, 0})->contiguous();
        } else {
            packed_full = packed_local;
        }

        layer_modulations.reserve(num_layers);
        for (size_t i = 0; i < num_layers; ++i) {
            layer_modulations.push_back(
                packed_full->narrow({{0, i * temb_rows, temb_rows}})
                    ->view({mod_rows, 6 * hidden_size_}));
        }
    }

    infinicore::Tensor normalized;
    bool fused_chain_done = false;
    if (num_layers > 0 && infinicore::ss5_nt::fused_norm_enabled()) {
        auto get_layer_mod = [&](size_t layer_idx) -> infinicore::Tensor {
            if (!layer_modulations.empty()) {
                return layer_modulations[layer_idx];
            }
            return transformer_blocks_[layer_idx]->adaln_proj()->forward(temb)
                ->view({mod_rows, 6 * hidden_size_});
        };
        auto fused_or_fallback_transition = [&](
            const infinicore::Tensor &residual,
            const infinicore::Tensor &branch,
            const infinicore::Tensor &gate_t,
            const infinicore::Tensor &gate_idx,
            const std::shared_ptr<infinicore::nn::RMSNorm> &norm,
            const infinicore::Tensor &scale_t,
            const infinicore::Tensor &shift_t,
            const infinicore::Tensor &norm_idx) -> std::pair<infinicore::Tensor, infinicore::Tensor> {
            auto [res_out, mod_out] = infinicore::ss5_nt::gated_residual_rmsnorm_indexed_adaln(
                residual, branch, gate_t, gate_idx,
                norm->weight(), scale_t, shift_t, norm_idx,
                static_cast<float>(norm->eps()));
            if (res_out && mod_out) {
                return {res_out, mod_out};
            }
            auto fallback_res = infinicore::ss5_nt::indexed_gated_residual(
                residual, branch, gate_t, gate_idx);
            if (!fallback_res) {
                fallback_res = apply_gated_residual(
                    residual, branch, gather_rows(gate_t, gate_idx)->unsqueeze(0));
            }
            auto fallback_mod = infinicore::ss5_nt::rmsnorm_indexed_adaln(
                fallback_res, norm->weight(), norm_idx,
                scale_t, shift_t, static_cast<float>(norm->eps()));
            if (!fallback_mod) {
                auto normed = norm->forward(fallback_res);
                fallback_mod = apply_adaln(
                    normed,
                    gather_rows(scale_t, norm_idx)->unsqueeze(0),
                    gather_rows(shift_t, norm_idx)->unsqueeze(0));
            }
            return {fallback_res, fallback_mod};
        };

        auto cur_mod = get_layer_mod(0);
        auto shift_msa0 = cur_mod->narrow({{1, 0, hidden_size_}});
        auto scale_msa0 = cur_mod->narrow({{1, hidden_size_, hidden_size_}});
        auto x_mod = infinicore::ss5_nt::rmsnorm_indexed_adaln(
            hidden_states, transformer_blocks_[0]->norm1()->weight(), adaln_indices,
            scale_msa0, shift_msa0, static_cast<float>(transformer_blocks_[0]->norm1()->eps()));

        if (x_mod) {
            if (!temb_act) {
                temb_act = cast_to(infinicore::op::silu(temb), dtype_);
            }
            auto out_mod_table = norm_out_->compute_modulation(temb_act);
            auto out_shift_t = out_mod_table->narrow({{1, 0, hidden_size_}});
            auto out_scale_t = out_mod_table->narrow({{1, hidden_size_, hidden_size_}});

            const auto &rank = infinilm::global_state::get_tensor_model_parallel_rank_info();
            const auto &first_attention = transformer_blocks_[0]->attn();
            const auto device = hidden_states->device();
            // Other layouts and TP sizes keep the existing whole-sequence path.
            const bool use_overlap = h3_overlap_enabled()
                && device.getType() == infinicore::Device::Type::HYGON
                && dtype_ == infinicore::DataType::BF16 && rank.tp_size == 8 && rank.pp_size == 1
                && rank.comm && sequence_length >= H3_MIN_OVERLAP_TOKENS && hidden_size_ == 5376
                && first_attention->head_dim_ == 128 && !layer_modulations.empty()
                && has_rotary_cache && rope_positions->ndim() == 1
                && !infinicore::context::isGraphRecording();

            if (use_overlap) {
                H3ChunkReduction reduction(rank.comm);
                const auto first_chunk = h3_first_chunk(sequence_length);
                const std::array<size_t, 2> offsets{0, first_chunk};
                const std::array<size_t, 2> lengths{first_chunk, sequence_length - first_chunk};
                auto chunk = [&](const infinicore::Tensor &tensor, size_t axis, size_t part) {
                    return tensor->narrow({{axis, offsets[part], lengths[part]}});
                };
                std::array<infinicore::Tensor, 2> residuals{
                    chunk(hidden_states, 1, 0), chunk(hidden_states, 1, 1)};
                const std::array<infinicore::Tensor, 2> row_indices{
                    chunk(adaln_indices, 0, 0), chunk(adaln_indices, 0, 1)};
                const std::array<infinicore::Tensor, 2> positions{
                    chunk(rope_positions, 0, 0), chunk(rope_positions, 0, 1)};
                auto prepared = first_attention->project_qkv(x_mod, rope_, rope_positions, input.rotary_cos_sin_cache);
                hidden_states.reset();
                x_mod.reset();

                for (size_t i = 0; i < num_layers; ++i) {
                    const auto &block = transformer_blocks_[i];
                    const auto &attention = block->attn();
                    const auto &mlp = block->ff();
                    auto attended = attention->attend(prepared);

                    // Both projections are queued before the first consumer waits.
                    std::array<infinicore::Tensor, 2> attention_parts;
                    for (size_t part = 0; part < attention_parts.size(); ++part) {
                        auto rows = chunk(attended, 1, part);
                        const auto &local = static_cast<const infinilm::nn::BaseLinear &>(*attention->out_proj_);
                        attention_parts[part] = local.forward(rows);
                        reduction.submit(attention_parts[part], part);
                    }

                    auto gate_msa = cur_mod->narrow({{1, 2 * hidden_size_, hidden_size_}});
                    auto shift_mlp = cur_mod->narrow({{1, 3 * hidden_size_, hidden_size_}});
                    auto scale_mlp = cur_mod->narrow({{1, 4 * hidden_size_, hidden_size_}});
                    auto gate_mlp = cur_mod->narrow({{1, 5 * hidden_size_, hidden_size_}});
                    std::array<infinicore::Tensor, 2> mlp_parts;
                    for (size_t part = 0; part < mlp_parts.size(); ++part) {
                        reduction.wait(part);
                        auto [after_attn, mlp_input] = fused_or_fallback_transition(
                            residuals[part], attention_parts[part], gate_msa, row_indices[part],
                            block->norm2(), scale_mlp, shift_mlp, row_indices[part]);
                        residuals[part] = after_attn;
                        auto activated = mlp->activate(mlp_input);
                        const auto &local = static_cast<const infinilm::nn::BaseLinear &>(*mlp->down_proj_);
                        mlp_parts[part] = local.forward(activated);
                        reduction.submit(mlp_parts[part], part + attention_parts.size());
                    }

                    const bool last = i + 1 == num_layers;
                    if (last) {
                        normalized = infinicore::Tensor::empty({1, sequence_length, hidden_size_}, dtype_, device);
                        for (size_t part = 0; part < mlp_parts.size(); ++part) {
                            reduction.wait(part + attention_parts.size());
                            auto [final_residual, norm_part] = fused_or_fallback_transition(
                                residuals[part], mlp_parts[part], gate_mlp, row_indices[part],
                                norm_out_->norm(), out_scale_t, out_shift_t, chunk(timestep_indices, 0, part));
                            chunk(normalized, 1, part)->copy_from(norm_part);
                        }
                        break;
                    }

                    const auto &next = transformer_blocks_[i + 1];
                    const auto &next_attention = next->attn();
                    auto next_mod = get_layer_mod(i + 1);
                    auto next_shift = next_mod->narrow({{1, 0, hidden_size_}});
                    auto next_scale = next_mod->narrow({{1, hidden_size_, hidden_size_}});
                    const auto width = next_attention->inner_dim_;
                    const auto heads = next_attention->num_heads_;
                    const auto head_dim = next_attention->head_dim_;
                    auto combined = infinicore::Tensor::empty({1, sequence_length, 3 * width}, dtype_, device);
                    auto query = infinicore::Tensor::empty({1, sequence_length, heads, head_dim}, dtype_, device);
                    auto key = infinicore::Tensor::empty(query->shape(), dtype_, device);

                    for (size_t part = 0; part < mlp_parts.size(); ++part) {
                        reduction.wait(part + attention_parts.size());
                        auto [next_residual, next_input] = fused_or_fallback_transition(
                            residuals[part], mlp_parts[part], gate_mlp, row_indices[part],
                            next->norm1(), next_scale, next_shift, row_indices[part]);
                        residuals[part] = next_residual;
                        auto [q, k, v] = next_attention->project_qkv(
                            next_input, rope_, positions[part], input.rotary_cos_sin_cache, chunk(combined, 1, part));
                        chunk(query, 1, part)->copy_from(q);
                        chunk(key, 1, part)->copy_from(k);
                    }

                    auto value = combined->narrow({{2, 2 * width, width}})->view({1, sequence_length, heads, head_dim});
                    prepared = {query, key, value};
                    cur_mod = next_mod;
                }
                fused_chain_done = true;
            }

            for (size_t i = 0; !fused_chain_done && i < num_layers; ++i) {
                const auto &blk = transformer_blocks_[i];
                auto gate_msa_t = cur_mod->narrow({{1, 2 * hidden_size_, hidden_size_}});
                auto shift_mlp_t = cur_mod->narrow({{1, 3 * hidden_size_, hidden_size_}});
                auto scale_mlp_t = cur_mod->narrow({{1, 4 * hidden_size_, hidden_size_}});
                auto gate_mlp_t = cur_mod->narrow({{1, 5 * hidden_size_, hidden_size_}});

                auto attn_out = blk->attn()->forward(
                    x_mod, rope_, rope_positions, input.rotary_cos_sin_cache);
                auto [after_attn, mlp_in] = fused_or_fallback_transition(
                    hidden_states, attn_out, gate_msa_t, adaln_indices,
                    blk->norm2(), scale_mlp_t, shift_mlp_t, adaln_indices);
                auto mlp_out = blk->ff()->forward(mlp_in);

                if (i + 1 < num_layers) {
                    const auto &next_blk = transformer_blocks_[i + 1];
                    auto next_mod = get_layer_mod(i + 1);
                    auto next_shift_msa = next_mod->narrow({{1, 0, hidden_size_}});
                    auto next_scale_msa = next_mod->narrow({{1, hidden_size_, hidden_size_}});
                    auto [next_hidden, next_x_mod] = fused_or_fallback_transition(
                        after_attn, mlp_out, gate_mlp_t, adaln_indices,
                        next_blk->norm1(), next_scale_msa, next_shift_msa, adaln_indices);
                    hidden_states = next_hidden;
                    x_mod = next_x_mod;
                    cur_mod = next_mod;
                } else {
                    auto [final_hidden, final_norm] = fused_or_fallback_transition(
                        after_attn, mlp_out, gate_mlp_t, adaln_indices,
                        norm_out_->norm(), out_scale_t, out_shift_t, timestep_indices);
                    hidden_states = final_hidden;
                    normalized = final_norm;
                    fused_chain_done = true;
                }
            }
        }
    }

    if (!fused_chain_done) {
        for (size_t i = 0; i < num_layers; ++i) {
            if (!layer_modulations.empty()) {
                hidden_states = transformer_blocks_[i]->forward_with_modulation(
                    hidden_states, layer_modulations[i], adaln_indices, rope_,
                    rope_positions, input.rotary_cos_sin_cache);
            } else {
                hidden_states = transformer_blocks_[i]->forward(
                    hidden_states, temb, adaln_indices, rope_, rope_positions,
                    input.rotary_cos_sin_cache);
            }
        }
        normalized = norm_out_->forward(hidden_states, temb, timestep_indices);
    }

    infinicore::Tensor video_output;
    infinicore::Tensor audio_output;
    if (h3_gather_before_proj_out_enabled()) {
        auto norm_2d = normalized->squeeze(0);
        auto video_norm_f32 = cast_to(
            gather_rows(norm_2d, input.video_indices.value())->unsqueeze(0),
            infinicore::DataType::F32);
        auto audio_norm_f32 = cast_to(
            gather_rows(norm_2d, input.audio_indices.value())->unsqueeze(0),
            infinicore::DataType::F32);
        video_output = linear_forward(proj_out_, video_norm_f32);
        audio_output = linear_forward(audio_proj_out_, audio_norm_f32);
    } else {
        auto normalized_f32 = cast_to(normalized, infinicore::DataType::F32);
        auto video_all = linear_forward(proj_out_, normalized_f32)->squeeze(0);
        auto audio_all = linear_forward(audio_proj_out_, normalized_f32)->squeeze(0);
        video_output = gather_rows(video_all, input.video_indices.value())->unsqueeze(0);
        audio_output = gather_rows(audio_all, input.audio_indices.value())->unsqueeze(0);
    }
    return {video_output, audio_output};
}

void MiniMaxH3Transformer::reset_cache(const cache::CacheConfig *cache_config) {
    (void)cache_config;
    cache_config_.reset();
    infinilm::global_state::get_forward_context().kv_cache_vec.clear();
}

std::shared_ptr<infinilm::config::ModelConfig> create_minimax_h3_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (model_config->get<std::string>("model_type") != "minimax_h3") {
        throw std::runtime_error(
            "create_minimax_h3_model_config: model_type is not minimax_h3");
    }
    model_config->get_config_json()["skip_sampling"] = true;
    return model_config;
}

} // namespace infinilm::models::minimax_h3

namespace {
INFINILM_REGISTER_CAUSAL_LM_MODEL(
    minimax_h3, infinilm::models::minimax_h3::MiniMaxH3Transformer,
    infinilm::models::minimax_h3::create_minimax_h3_model_config);
} // namespace
