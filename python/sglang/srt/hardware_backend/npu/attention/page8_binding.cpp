#include <torch/extension.h>

#include "aclnn_common.h"

namespace op_api {
using namespace at_npu::native;

at::Tensor PageEightIndex(const at::Tensor& query, const at::Tensor& key,
                          const at::Tensor& weights, const at::Tensor& offsets,
                          const at::Tensor& lengths, const at::Tensor& table,
                          int64_t topk)
{
    TORCH_CHECK(query.dim() == 3 && query.size(2) == 128,
                "page-8 query must have shape [T, H, 128]");
    TORCH_CHECK(key.dim() == 4 && key.size(1) == 8 && key.size(2) == 1 && key.size(3) == 128,
                "page-8 key must have shape [P, 8, 1, 128]");
    auto ids = at::empty({query.size(0), 1, topk}, query.options().dtype(at::kInt));
    auto scores = at::empty({0}, query.options().dtype(at::kFloat));
    const c10::optional<at::Tensor> none;
    char queryLayoutText[] = "TND";
    char keyLayoutText[] = "PA_BBND";
    char* queryLayout = queryLayoutText;
    char* keyLayout = keyLayoutText;
    const int64_t maxSequenceQ = -1;
    const int64_t maskMode = 0;
    const int64_t compression = 1;
    const int64_t returnValue = 0;
    ACLNN_CMD(aclnnLightningIndexerV2Page8, query, key, weights, offsets, none, none,
              lengths, none, table, none, none, topk, maxSequenceQ, queryLayout,
              keyLayout, maskMode, compression, returnValue, ids, scores);
    return ids;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def("page8_index", &PageEightIndex);
}
}  // namespace op_api
