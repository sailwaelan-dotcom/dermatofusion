"""Phase 1 multi-backbone embedding extraction, caching, and provenance-enforced loading."""

from dermatofusion.embeddings.encoders import (
    ImageEmbeddingEncoder,
    MedSigLIPEncoder,
    OpenClipEncoder,
    PanDermEncoder,
    TimmEncoder,
    TransformersViTEncoder,
    build_encoder,
)
from dermatofusion.embeddings.extractor import (
    ShardCacheMeta,
    extract_embeddings_from_shards,
    iter_webdataset_shard_samples,
)
from dermatofusion.embeddings.registry import (
    BACKBONE_CATALOG,
    BackboneCatalogEntry,
    get_backbone_entry,
    list_backbones_for_track,
)
from dermatofusion.embeddings.store import (
    EmbeddingManifest,
    EmbeddingRecord,
    EmbeddingStoreData,
    FoldEmbeddingSplit,
    load_aligned_embeddings,
    load_embedding_store,
    load_multi_backbone_embeddings,
    read_embedding_index_parquet,
    slice_fold_embeddings,
    verify_embedding_store,
    write_embedding_index_parquet,
)

__all__ = [
    "BACKBONE_CATALOG",
    "BackboneCatalogEntry",
    "EmbeddingManifest",
    "EmbeddingRecord",
    "EmbeddingStoreData",
    "FoldEmbeddingSplit",
    "ImageEmbeddingEncoder",
    "MedSigLIPEncoder",
    "OpenClipEncoder",
    "PanDermEncoder",
    "ShardCacheMeta",
    "TimmEncoder",
    "TransformersViTEncoder",
    "build_encoder",
    "extract_embeddings_from_shards",
    "get_backbone_entry",
    "iter_webdataset_shard_samples",
    "list_backbones_for_track",
    "load_aligned_embeddings",
    "load_embedding_store",
    "load_multi_backbone_embeddings",
    "read_embedding_index_parquet",
    "slice_fold_embeddings",
    "verify_embedding_store",
    "write_embedding_index_parquet",
]
