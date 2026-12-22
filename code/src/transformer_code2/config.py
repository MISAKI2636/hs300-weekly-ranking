# Training configuration
sequence_length = 60
feature_num = '158+39'

config = {
    # Model shape. Keep the existing checkpoint-compatible architecture.
    'sequence_length': sequence_length,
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
    'num_workers': 4,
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
    'inference_blend_weights': {
        'rank': 1.0,
        'return': 0.0,
        'top': 0.0,
    },
    'prediction_top_k': 5,
    # Options: equal, custom, softmax, top_n_equal.
    'prediction_weight_strategy': 'softmax',
    'prediction_custom_weights': [0.5, 0.3, 0.2, 0.0, 0.0],
    'prediction_active_k': 3,
    'prediction_softmax_temperature': 0.05,
    'inference_blend_weights': {
    'rank': 0.6,
    'return': 0.25,
    'top': 0.15,},
    'ensemble_sequence_lengths': [20, 40, 60],
    'ensemble_seeds': [42, 2024, 3407],
    'output_root': './model',
    'output_dir': f'./model/{sequence_length}_{feature_num}',
    'data_path': './data',
}
