# Training configuration
sequence_length = 60
feature_num = '158+39'

config = {
    # Model shape. Keep the existing checkpoint-compatible architecture.
    'sequence_length': sequence_length,
    'model': 'transformer',
    'd_model': 256,
    'nhead': 4,
    'num_layers': 3,
    'dim_feedforward': 512,
    'dropout': 0.1,
    'feature_num': feature_num,

    # 8 GB RTX 4060 laptop GPU friendly training defaults.
    'batch_size': 16,
    'num_epochs': 50,
    'learning_rate': 3e-5,
    'max_grad_norm': 5.0,
    'use_amp': True,
    'allow_tf32': True,
    'num_workers': 0,
    'allow_windows_dataloader_workers': False,
    'pin_memory': True,
    'use_grad_clip': True,
    # Force NVIDIA CUDA. CUDA does not train on the Intel integrated GPU.
    'device': 'cuda',
    'cuda_device_index': 0,
    'require_cuda': True,

    'pairwise_weight': 1,
    'base_weight': 1.0,
    'top5_weight': 2.0,
    'stock_emb_dim': 16,
    'return_loss_weight': 0.3,
    'top_loss_weight': 0.5,
    'top_label_k': 10,
    'return_clip_lower_q': 0.005,
    'return_clip_upper_q': 0.995,
    'selection_metric': 'submission_score',
    # Transformer inference score blend used by predict.py and stage1 scoring.
    'inference_blend_weights': {
        'rank': 0.6,
        'return': 0.25,
        'top': 0.15,
    },
    'prediction_top_k': 5,
    # Options: custom, softmax, top_n_equal. Unknown/invalid strategies raise.
    'prediction_weight_strategy': 'softmax',
    'prediction_custom_weights': [0.5, 0.3, 0.2, 0.0, 0.0],
    'prediction_active_k': 3,
    'prediction_softmax_temperature': 0.05,
    # The 3x3 Transformer ensemble remains available through train.py
    # --ensemble, but is not the weekly default because it dominates runtime
    # and its in-sample historical replay is unsuitable for model selection.
    'train_ensemble': False,
    'train_seed': 42,
    'ensemble_sequence_lengths': [20, 40, 60],
    'ensemble_seeds': [42, 2024, 3407],
    'ensemble_manifest_path': './model/ensemble_summary.json',
    # Options: mean, weighted_mean, weighted_mean_disagreement_penalty.
    'ensemble_score_method': 'weighted_mean_disagreement_penalty',
    'ensemble_disagreement_penalty': 0.08,
    'ensemble_member_weight_floor': 0.25,
    'ensemble_min_members': 2,
    # Penalize crowded large/liquid momentum names when recent cross-section
    # shows leader reversal. This is a proxy for sector/style shocks such as
    # external tech selloffs when no explicit industry/US-index feed is present.
    'stage1_crowding_penalty_strength': 0.12,
    # Optional nowcast overlay files for intraday external shocks and sector
    # catalysts. These are applied only when the CSVs exist in data/.
    'event_overlay_path': './data/market_event_overlay.csv',
    'sector_map_path': './data/sector_map.csv',
    'stage1_external_risk_penalty_strength': 0.12,
    'stage1_sector_event_boost_strength': 0.10,
    'output_root': './model',
    'output_dir': f'./model/{sequence_length}_{feature_num}',
    'data_path': './data',

    # Improved two-stage pipeline defaults. Edit these instead of passing CLI
    # arguments.
    'improved_pipeline': {
        'data_path': './data',
        'provider': 'baostock',
        'output_path': './output/result.csv',
        'logs_dir': './logs/improved_rank_attention',
        'model_dir': './model/improved_rank_attention',
        'experiments_path': './experiments_rank_attention.md',
        'prediction_report_path': './output/next_week_prediction.csv',
        'backend': 'xgboost',
        'predict_only': False,
        'auto_train_if_missing': False,
        'n_folds': 10,
        'val_window': 5,
        'embargo_days': 5,
        # Spread validation weeks across recent regimes instead of evaluating
        # only eight adjacent, highly-overlapping weeks.
        'fold_step': 15,
        'min_train_days': 180,
        'max_iter': 80,
        'seed': 42,
        # Transformer Stage1 scores serve as the primary candidate filter for
        # Stage2. A non-zero candidate_size keeps only the top-N stocks per date.
        'candidate_size': 200,
        'stage1_source': 'transformer',
        'stage1_score_path': None,
        'stage1_date_scope': 'all',
        'transformer_model_root': './model',
        'transformer_model_dirs': None,
        'transformer_device': 'auto',
        'min_transformer_coverage': 0.80,
        'blacklist_path': './data/blacklist.csv',
        'gate_rank_pct': 0.75,
        'gate_max_drawdown': 0.03,
        'selection_metric': 'portfolio_return',
        'min_validation_win_rate': 0.55,
        'min_validation_worst_window': -0.03,
        'portfolio_methods': ['softmax_top5'],
        #'portfolio_methods': [
        #    'equal_top5',
        #    'rank_decay_top5',
        #    'capped_softmax_top5',
        #    'softmax_top5',
        #    'linear_positive_top5',
        #    'rank_score_weighted_top5',
        #],
        # auto keeps the old behavior: use max(std(score), min_temperature).
        # Set a number such as 0.03/0.05/0.08 to tune pipeline softmax_top5.
        'portfolio_softmax_temperature': 'auto',
        'portfolio_softmax_min_temperature': 0.02,
        'portfolio_max_weight': 0.30,
        # Every downloaded row remains in training; older observations receive
        # a non-zero but smaller weight so the model adapts to the current year.
        'training_recency_half_life': 252,
        'training_recency_min_weight': 0.20,
        'xgboost_n_jobs': 8,
        # Structural Stage2 simplification: a pairwise rank head plus a
        # drawdown-aware precision gate. Disabled heads use constants, cutting
        # fold training work roughly in half without changing artifact format.
        'stage2_model_heads': ['rank', 'gate', 'pos', 'reg'],
        'enabled_bends': ['stage1_rank_gate'],
        #'enabled_blends': ['rank_only', 'rank_gate', 'stage1_rank_gate', 'stage1_stacked_balanced', 'stage2_balanced'],
        # lean_stage1_raw keeps stage1-derived features plus raw price/volume
        # fields, and drops the large engineered feature block in stage2.
        # engineered_plus_stage1 keeps the broader code2-style feature set.
        'second_stage_feature_mode': 'lean_stage1_raw',
        'enable_per_stock_trees': False,
        'per_stock_min_samples': 80,
        'per_stock_max_models': 0,
    },
}
