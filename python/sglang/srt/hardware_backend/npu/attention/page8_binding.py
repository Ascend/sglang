"""Use the dedicated A3 page-8 ACLNN entry without replacing the vendor V2/V3."""
from pathlib import Path

try:
    from sgl_kernel_npu._third_party.sgl_ops_transformer.op_builder import OpBuilder
except ImportError:  # The CANN package ships the same builder on some wheel layouts.
    from cann_ops_transformer.op_builder import OpBuilder


class PageEightBuilder(OpBuilder):
    def __init__(self):
        super().__init__("sgl_a3_lightning_indexer_page8")

    def sources(self):
        return [str(Path(__file__).resolve().with_suffix(".cpp"))]

    def schema(self):
        return None

    def register_meta(self):
        pass


_builder = PageEightBuilder()


def page8_index(query, key, weights, offsets, lengths, table, topk):
    return _builder.load().page8_index(query, key, weights, offsets, lengths, table, topk)
