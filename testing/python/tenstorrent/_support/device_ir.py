"""Shared Device IR inspection and mutation helpers for active tests."""

from tilelang.tenstorrent.device_ir import DFBDescriptor


def functions_by_slot(mod):
    """Index the three Device functions by their processor slot."""
    return {str(function.attrs["tt.kernel_slot"]): function for function in mod.functions.values()}


def replace_dfb(dfb, **changes):
    """Rebuild one DFB descriptor with selected fields replaced."""
    fields = {
        "dfb_id": int(dfb.dfb_id),
        "source_buffer_identity": str(dfb.source_buffer_identity),
        "element_dtype": dfb.element_dtype,
        "tile_shape": dfb.tile_shape,
        "block_shape_in_tiles": dfb.block_shape_in_tiles,
        "block_count": dfb.block_count,
        "tensor_backing": dfb.tensor_backing,
        "producer_slot": str(dfb.producer_slot),
        "producer_domain": dfb.producer_domain,
        "consumer_slot": str(dfb.consumer_slot),
        "consumer_domain": dfb.consumer_domain,
        "transaction_count_or_loop_relation": (dfb.transaction_count_or_loop_relation),
        "source_span": dfb.source_span,
    }
    fields.update(changes)
    return DFBDescriptor(**fields)


__all__ = ["functions_by_slot", "replace_dfb"]
