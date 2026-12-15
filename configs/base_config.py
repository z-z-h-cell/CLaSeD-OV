# Base configuration for CLaSeD-OV (training-free open-vocabulary segmentation).

model = dict(
    type='CLaSeDOVSegmentation',
    model_type='CLaSeD-OV',
    checkpoint_path='weights/sam3/sam3.pt',

    # Cross-layer visual feature fusion (0-based ViT block indices: 23=Layer 24, 31=Layer 32).
    # Set fusion_alpha=1.0 to recover final-layer-only SAM 3 / SegEarth-OV3 visual encoding.
    fusion_layers=(23, 31),
    fusion_alpha=0.8,
    fusion_weights=None,

    # Prompt-conditioned dual-head decoding (SAM 3 / SegEarth-OV3 paradigm).
    use_transformer_decoder=True,
    use_sem_seg=True,
    use_presence_score=True,

    # Multi-exposure view aggregation.
    # Use (1.0,) for the single-view deployment default (CLaSeD-OV-S),
    # or (1.0, 1.2, 0.8) for the full 3-view variant (CLaSeD-OV).
    exposure_factors=(1.0, 1.2, 0.8),
    exposure_agg='max',  # choices: 'max', 'mean', 'lse'

    # Laplacian-guided background threshold modulation.
    # Set laplacian_lambda=0.0 to disable.
    laplacian_lambda=0.5,
)

test_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])

default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='SegLocalVisualizer', vis_backends=vis_backends, alpha=0.7, name='visualizer')
log_processor = dict(by_epoch=False)
log_level = 'INFO'
load_from = None
resume = False

test_cfg = dict(type='TestLoop')

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=2000),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook', interval=1))
