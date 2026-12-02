"""Phase 2 ConvNeXtV2 fine-tuning, ONNX export, 2-branch fusion & SignedBundle packaging."""

from dermatofusion.phase2.convnext_trainer import (
    ConvNeXtTrainConfig,
    FoldConvNeXtResult,
    Phase2ConvNeXtReport,
    index_shard_images,
    train_convnext_folds,
)
from dermatofusion.phase2.fusion_eval import (
    BranchFusionFoldResult,
    Phase2FusionReport,
    evaluate_phase2_fusion,
    save_phase2_fusion_report,
)
from dermatofusion.phase2.onnx_export import (
    OnnxExportReport,
    export_checkpoint_to_onnx,
    export_convnext_to_onnx,
)

__all__ = [
    "BranchFusionFoldResult",
    "ConvNeXtTrainConfig",
    "FoldConvNeXtResult",
    "OnnxExportReport",
    "Phase2ConvNeXtReport",
    "Phase2FusionReport",
    "evaluate_phase2_fusion",
    "export_checkpoint_to_onnx",
    "export_convnext_to_onnx",
    "index_shard_images",
    "save_phase2_fusion_report",
    "train_convnext_folds",
]
