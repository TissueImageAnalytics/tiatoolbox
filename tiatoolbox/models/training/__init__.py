"""Single-device training with annotation-aware datasets and explicit tasks.

Start with ``Trainer``, ``TrainerConfig`` and a classification or segmentation
task. Use ``StructuredDenseTask`` for multiple heads. Standard PyTorch optimizers,
DataLoaders and Subsets remain the data/optimization interface; ``split_indices``
keeps split assignment independent of transforms, and ``ModelExport`` with
``load_trained_model`` hands trained models to inference engines. See the
Training guide for input/loss contracts, extension points and resume.

"""

from .augmentations import (
    TrainingAugmentationPreset,
    get_augmentation,
)
from .config import TrainerConfig
from .datasets import (
    PatchAnnotationDataset,
    PatchFolderClassificationDataset,
    PatchMaskPairDataset,
    SlideAnnotationPatchDataset,
)
from .export import ModelExport, load_trained_model
from .samplers import (
    ClassBalancedIndexSampler,
    GroupedBlockSampler,
    generate_slide_patch_coordinates,
)
from .targets import (
    AnnotationQuery,
    BinaryDiskTargetBuilder,
    BoundaryTargetBuilder,
    CompositeTargetBuilder,
    CoverageClassTargetBuilder,
    GaussianHeatmapTargetBuilder,
    MaskTargetBuilder,
    MultiLabelTargetBuilder,
    PresenceTargetBuilder,
    StackedTargetBuilder,
    TargetBuilderABC,
)
from .tasks import (
    ClassificationTask,
    DenseHeadSpec,
    SegmentationTask,
    StructuredDenseTask,
    TrainingTaskABC,
)
from .trainer import (
    Trainer,
    set_seed,
)
from .utils import split_indices

__all__ = [
    "AnnotationQuery",
    "BinaryDiskTargetBuilder",
    "BoundaryTargetBuilder",
    "ClassBalancedIndexSampler",
    "ClassificationTask",
    "CompositeTargetBuilder",
    "CoverageClassTargetBuilder",
    "DenseHeadSpec",
    "GaussianHeatmapTargetBuilder",
    "GroupedBlockSampler",
    "MaskTargetBuilder",
    "ModelExport",
    "MultiLabelTargetBuilder",
    "PatchAnnotationDataset",
    "PatchFolderClassificationDataset",
    "PatchMaskPairDataset",
    "PresenceTargetBuilder",
    "SegmentationTask",
    "SlideAnnotationPatchDataset",
    "StackedTargetBuilder",
    "StructuredDenseTask",
    "TargetBuilderABC",
    "Trainer",
    "TrainerConfig",
    "TrainingAugmentationPreset",
    "TrainingTaskABC",
    "generate_slide_patch_coordinates",
    "get_augmentation",
    "load_trained_model",
    "set_seed",
    "split_indices",
]
