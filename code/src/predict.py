import os
import json
import multiprocessing as mp
from decimal import Decimal, ROUND_HALF_UP

import joblib
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from config import config
from device_utils import amp_enabled, autocast_context, get_device
from feature_scaler import DailyCrossSectionalZScoreScaler, transform_with_saved_scaler
from model import StockTransformer
from utils import engineer_features_39, engineer_features_158plus39, add_optional_structured_features


WEIGHT_QUANT = Decimal("0.0000000001")


def format_weights_sum_to_one(weights):
	weights_np = np.asarray(weights, dtype=np.float64)
	weights_np = np.nan_to_num(weights_np, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0)
	total = float(weights_np.sum())
	if total <= 0:
		raise ValueError('prediction weights sum to zero before CSV formatting')
	weights_np = weights_np / total

	formatted = []
	running = Decimal("0")
	for weight in weights_np[:-1]:
		value = Decimal(str(float(weight))).quantize(WEIGHT_QUANT, rounding=ROUND_HALF_UP)
		formatted.append(value)
		running += value
	last = (Decimal("1") - running).quantize(WEIGHT_QUANT, rounding=ROUND_HALF_UP)
	if last < 0:
		raise ValueError(f'rounded prediction weights exceed 1 before the final row: {formatted}')
	formatted.append(last)
	return [format(value, ".10f") for value in formatted]


feature_cloums_map = {
	'39': [
		'instrument', '开盘', '收盘', '最高', '最低', '成交量', '成交额', '振幅', '涨跌额', '换手率', '涨跌幅',
		'sma_5', 'sma_20', 'ema_12', 'ema_26', 'rsi', 'macd', 'macd_signal', 'volume_change', 'obv',
		'volume_ma_5', 'volume_ma_20', 'volume_ratio', 'kdj_k', 'kdj_d', 'kdj_j', 'boll_mid', 'boll_std',
		'atr_14', 'ema_60', 'volatility_10', 'volatility_20', 'return_1', 'return_5', 'return_10',
		'high_low_spread', 'open_close_spread', 'high_close_spread', 'low_close_spread'
	],
	'158+39': [
		'instrument', '开盘', '收盘', '最高', '最低', '成交量', '成交额', '振幅', '涨跌额', '换手率', '涨跌幅',
		'KMID', 'KLEN', 'KMID2', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'KSFT', 'KSFT2', 'OPEN0', 'HIGH0', 'LOW0',
		'VWAP0', 'ROC5', 'ROC10', 'ROC20', 'ROC30', 'ROC60', 'MA5', 'MA10', 'MA20', 'MA30', 'MA60', 'STD5',
		'STD10', 'STD20', 'STD30', 'STD60', 'BETA5', 'BETA10', 'BETA20', 'BETA30', 'BETA60', 'RSQR5', 'RSQR10',
		'RSQR20', 'RSQR30', 'RSQR60', 'RESI5', 'RESI10', 'RESI20', 'RESI30', 'RESI60', 'MAX5', 'MAX10', 'MAX20',
		'MAX30', 'MAX60', 'MIN5', 'MIN10', 'MIN20', 'MIN30', 'MIN60', 'QTLU5', 'QTLU10', 'QTLU20', 'QTLU30',
		'QTLU60', 'QTLD5', 'QTLD10', 'QTLD20', 'QTLD30', 'QTLD60', 'RANK5', 'RANK10', 'RANK20', 'RANK30',
		'RANK60', 'RSV5', 'RSV10', 'RSV20', 'RSV30', 'RSV60', 'IMAX5', 'IMAX10', 'IMAX20', 'IMAX30', 'IMAX60',
		'IMIN5', 'IMIN10', 'IMIN20', 'IMIN30', 'IMIN60', 'IMXD5', 'IMXD10', 'IMXD20', 'IMXD30', 'IMXD60',
		'CORR5', 'CORR10', 'CORR20', 'CORR30', 'CORR60', 'CORD5', 'CORD10', 'CORD20', 'CORD30', 'CORD60',
		'CNTP5', 'CNTP10', 'CNTP20', 'CNTP30', 'CNTP60', 'CNTN5', 'CNTN10', 'CNTN20', 'CNTN30', 'CNTN60',
		'CNTD5', 'CNTD10', 'CNTD20', 'CNTD30', 'CNTD60', 'SUMP5', 'SUMP10', 'SUMP20', 'SUMP30', 'SUMP60',
		'SUMN5', 'SUMN10', 'SUMN20', 'SUMN30', 'SUMN60', 'SUMD5', 'SUMD10', 'SUMD20', 'SUMD30', 'SUMD60',
		'VMA5', 'VMA10', 'VMA20', 'VMA30', 'VMA60', 'VSTD5', 'VSTD10', 'VSTD20', 'VSTD30', 'VSTD60', 'WVMA5',
		'WVMA10', 'WVMA20', 'WVMA30', 'WVMA60', 'VSUMP5', 'VSUMP10', 'VSUMP20', 'VSUMP30', 'VSUMP60', 'VSUMN5',
		'VSUMN10', 'VSUMN20', 'VSUMN30', 'VSUMN60', 'VSUMD5', 'VSUMD10', 'VSUMD20', 'VSUMD30', 'VSUMD60',
		'sma_5', 'sma_20', 'ema_12', 'ema_26', 'rsi', 'macd', 'macd_signal', 'volume_change', 'obv',
		'volume_ma_5', 'volume_ma_20', 'volume_ratio', 'kdj_k', 'kdj_d', 'kdj_j', 'boll_mid', 'boll_std',
		'atr_14', 'ema_60', 'volatility_10', 'volatility_20', 'return_1', 'return_5', 'return_10',
		'high_low_spread', 'open_close_spread', 'high_close_spread', 'low_close_spread'
	]
}

feature_engineer_func_map = {
	'39': engineer_features_39,
	'158+39': engineer_features_158plus39,
}
IDENTIFIER_FEATURES = {'instrument'}


def continuous_feature_columns(feature_columns):
	return [col for col in feature_columns if col not in IDENTIFIER_FEATURES]


def preprocess_predict_data(df, stockid2idx):
	assert config['feature_num'] in feature_engineer_func_map, f"Unsupported feature_num: {config['feature_num']}"
	feature_engineer = feature_engineer_func_map[config['feature_num']]
	feature_columns = continuous_feature_columns(feature_cloums_map[config['feature_num']])

	df = df.copy()
	df = df.sort_values(['股票代码', '日期']).reset_index(drop=True)
	groups = [group for _, group in df.groupby('股票代码', sort=False)]
	if len(groups) == 0:
		raise ValueError('输入数据为空，无法预测')

	num_processes = min(10, mp.cpu_count())
	print('cpus!!!!!!!!!!!!!!!!!!',mp.cpu_count())
	with mp.Pool(processes=num_processes) as pool:
		processed_list = list(tqdm(pool.imap(feature_engineer, groups), total=len(groups), desc='预测集特征工程'))

	processed = pd.concat(processed_list).reset_index(drop=True)
	processed, optional_feature_columns = add_optional_structured_features(processed, config['data_path'])
	feature_columns = feature_columns + optional_feature_columns
	processed['instrument'] = processed['股票代码'].map(stockid2idx)
	processed = processed.dropna(subset=['instrument']).copy()
	processed['instrument'] = processed['instrument'].astype(np.int64)
	processed['日期'] = pd.to_datetime(processed['日期'])

	return processed, feature_columns


def build_inference_sequences(data, features, sequence_length, stock_ids, latest_date, stockid2idx):
	sequences, sequence_stock_ids, stock_indices = [], [], []
	for stock_id in stock_ids:
		stock_history = data[
			(data['股票代码'] == stock_id) &
			(data['日期'] <= latest_date)
		].sort_values('日期').tail(sequence_length)

		if len(stock_history) == sequence_length:
			sequences.append(stock_history[features].values.astype(np.float32))
			sequence_stock_ids.append(stock_id)
			stock_indices.append(stockid2idx[stock_id])

	if len(sequences) == 0:
		raise ValueError('没有可用于预测的股票序列，请检查数据与 sequence_length')

	return np.asarray(sequences, dtype=np.float32), sequence_stock_ids, np.asarray(stock_indices, dtype=np.int64)


def model_artifacts_exist(model_dir):
	return os.path.exists(os.path.join(model_dir, 'best_model.pth'))


def normalize_model_dir(model_dir):
	return os.path.normcase(os.path.abspath(str(model_dir)))


def load_ensemble_manifest():
	manifest_path = config.get(
		'ensemble_manifest_path',
		os.path.join(config.get('output_root', './model'), 'ensemble_summary.json'),
	)
	if not os.path.exists(manifest_path):
		return {}
	with open(manifest_path, 'r', encoding='utf-8') as f:
		return json.load(f)


def _dirs_from_manifest():
	manifest = load_ensemble_manifest()
	members = manifest.get('members', []) if isinstance(manifest, dict) else []
	model_dirs = []
	for member in members:
		model_dir = member.get('model_dir') or member.get('output_dir')
		if model_dir and model_artifacts_exist(model_dir) and model_dir not in model_dirs:
			model_dirs.append(model_dir)
	return model_dirs


def discover_model_dirs():
	configured_dirs = config.get('ensemble_model_dirs')
	if configured_dirs:
		return [model_dir for model_dir in configured_dirs if model_artifacts_exist(model_dir)]

	manifest_dirs = _dirs_from_manifest()
	if manifest_dirs:
		return manifest_dirs

	candidates = []
	for sequence_length in config.get('ensemble_sequence_lengths', []):
		for seed in config.get('ensemble_seeds', []):
			model_dir = os.path.join(
				config.get('output_root', './model'),
				f"{sequence_length}_{config['feature_num']}_seed{seed}",
			)
			if model_artifacts_exist(model_dir):
				candidates.append(model_dir)

	if candidates:
		return candidates
	return [config['output_dir']]


def ensemble_member_weights(model_dirs):
	manifest = load_ensemble_manifest()
	members = manifest.get('members', []) if isinstance(manifest, dict) else []
	score_by_dir = {}
	for member in members:
		model_dir = member.get('model_dir') or member.get('output_dir')
		if not model_dir:
			continue
		score = member.get('best_score')
		try:
			score_by_dir[normalize_model_dir(model_dir)] = float(score)
		except (TypeError, ValueError):
			continue

	known_scores = [score for score in score_by_dir.values() if np.isfinite(score)]
	if not known_scores:
		return {model_dir: 1.0 for model_dir in model_dirs}

	min_score = min(known_scores)
	floor = max(float(config.get('ensemble_member_weight_floor', 0.25)), 0.0)
	weights = {}
	for model_dir in model_dirs:
		score = score_by_dir.get(normalize_model_dir(model_dir))
		if score is None or not np.isfinite(score):
			weights[model_dir] = 1.0
		else:
			weights[model_dir] = floor + max(0.0, score - min_score)
	return weights


def combine_ensemble_member_scores(score_weight_pairs, max_members):
	if not score_weight_pairs:
		return np.nan
	scores = np.asarray([pair[0] for pair in score_weight_pairs], dtype=np.float64)
	weights = np.asarray([pair[1] for pair in score_weight_pairs], dtype=np.float64)
	weights = np.nan_to_num(weights, nan=1.0, posinf=1.0, neginf=1.0).clip(min=0.0)
	if weights.sum() <= 0:
		weights = np.ones_like(scores)
	weights = weights / weights.sum()
	mean_score = float(np.sum(scores * weights))
	method = str(config.get('ensemble_score_method', 'weighted_mean_disagreement_penalty'))
	if method == 'mean':
		return mean_score
	if method in {'weighted_mean', 'weighted_mean_disagreement_penalty'}:
		if method == 'weighted_mean_disagreement_penalty':
			variance = float(np.sum(weights * (scores - mean_score) ** 2))
			std = variance ** 0.5
			penalty = max(float(config.get('ensemble_disagreement_penalty', 0.08)), 0.0)
			mean_score -= penalty * std
			min_members = int(config.get('ensemble_min_members', 1))
			if max_members >= min_members and len(scores) < min_members:
				mean_score -= penalty * (min_members - len(scores)) / max(1, min_members)
		return float(np.clip(mean_score, 0.0, 1.0))
	raise ValueError(f'unsupported ensemble_score_method: {method}')


def load_model_config(model_dir):
	model_config = dict(config)
	config_path = os.path.join(model_dir, 'config.json')
	if os.path.exists(config_path):
		last_error = None
		for encoding in ('utf-8', 'utf-8-sig', 'gbk', 'cp936'):
			try:
				with open(config_path, 'r', encoding=encoding) as f:
					model_config.update(json.load(f))
				break
			except UnicodeDecodeError as exc:
				last_error = exc
		else:
			raise last_error
	if 'inference_blend_weights' in config:
		model_config['inference_blend_weights'] = config['inference_blend_weights']
	model_config['output_dir'] = model_dir
	return model_config


def rank_percentiles(scores):
	return pd.Series(scores).rank(method='average', pct=True).to_numpy(dtype=np.float32)


def blend_model_outputs(outputs, model_config):
	weights = model_config.get('inference_blend_weights', {'rank': 1.0, 'return': 0.3, 'top': 0.5})
	parts = {
		'rank': outputs['rank'],
		'return': outputs['return'],
		'top': outputs['top'],
	}
	blended = None
	total_weight = 0.0
	for name, scores in parts.items():
		weight = float(weights.get(name, 0.0))
		if weight <= 0:
			continue
		score_np = scores.squeeze(0).detach().float().cpu().numpy()
		if name == 'top':
			score_np = 1.0 / (1.0 + np.exp(-np.clip(score_np, -50, 50)))
		ranked = rank_percentiles(score_np)
		blended = ranked * weight if blended is None else blended + ranked * weight
		total_weight += weight
	if blended is None or total_weight <= 0:
		raise ValueError('inference_blend_weights must give positive weight to at least one model output')
	return blended / total_weight


def build_prediction_weights(top_stock_ids, final_scores):
	strategy = config.get('prediction_weight_strategy', 'softmax')
	top_k = len(top_stock_ids)
	if top_k == 0:
		return []

	if strategy == 'custom':
		weights = list(config.get('prediction_custom_weights', []))[:top_k]
		if len(weights) < top_k:
			weights.extend([0.0] * (top_k - len(weights)))
		weights = np.asarray(weights, dtype=np.float64)
	elif strategy == 'softmax':
		scores = np.asarray([final_scores[sid] for sid in top_stock_ids], dtype=np.float64)
		temperature = max(float(config.get('prediction_softmax_temperature', 0.05)), 1e-6)
		logits = (scores - scores.max()) / temperature
		weights = np.exp(np.clip(logits, -50, 50))
	elif strategy == 'top_n_equal':
		active_k = min(int(config.get('prediction_active_k', top_k)), top_k)
		weights = np.zeros(top_k, dtype=np.float64)
		if active_k > 0:
			weights[:active_k] = 1.0 / active_k
	else:
		raise ValueError(f'unsupported prediction_weight_strategy: {strategy}')

	weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0)
	total = weights.sum()
	if total <= 0:
		raise ValueError(f'prediction weights sum to zero for strategy: {strategy}')
	weights = weights / total
	return weights.tolist()


def predict_scores_for_model(model_dir, processed_base, features, stock_ids, stockid2idx, latest_date, device):
	model_config = load_model_config(model_dir)
	print(f"Model dir: {model_dir}")
	print(f"Inference blend weights: {model_config.get('inference_blend_weights')}")
	model_path = os.path.join(model_dir, 'best_model.pth')
	scaler_path = os.path.join(model_dir, 'scaler.pkl')
	if not model_artifacts_exist(model_dir):
		raise FileNotFoundError(f'模型目录缺少 best_model.pth: {model_dir}')

	processed = processed_base.copy()
	if os.path.exists(scaler_path):
		scaler = joblib.load(scaler_path)
		processed = transform_with_saved_scaler(scaler, processed, features)
	else:
		print(f"Scaler not found in {model_dir}; using daily cross-sectional z-score.")
		scaler = DailyCrossSectionalZScoreScaler()
		processed = scaler.fit_transform(processed, features)

	sequences_np, sequence_stock_ids, stock_indices_np = build_inference_sequences(
		processed,
		features,
		model_config['sequence_length'],
		stock_ids,
		latest_date,
		stockid2idx,
	)

	use_amp = amp_enabled(model_config, device)
	model = StockTransformer(input_dim=len(features), config=model_config, num_stocks=len(stock_ids))
	model.load_state_dict(torch.load(model_path, map_location=device))
	model.to(device)
	model.eval()

	with torch.no_grad():
		x = torch.from_numpy(sequences_np).unsqueeze(0).to(device, non_blocking=device.type == 'cuda')
		stock_indices = torch.from_numpy(stock_indices_np).unsqueeze(0).to(device, non_blocking=device.type == 'cuda')
		with autocast_context(device, use_amp):
			outputs = model(x, stock_indices, return_dict=True)
			scores = blend_model_outputs(outputs, model_config)

	return sequence_stock_ids, scores


def main():
	data_file = os.path.join(config['data_path'], 'train.csv')
	output_path = os.path.join('./output/', 'result.csv')
	model_dirs = discover_model_dirs()
	if not model_dirs:
		raise FileNotFoundError('未找到可用模型目录')

	raw_df = pd.read_csv(data_file, dtype={'股票代码': str})
	raw_df['股票代码'] = raw_df['股票代码'].astype(str).str.zfill(6)
	raw_df['日期'] = pd.to_datetime(raw_df['日期'])
	latest_date = raw_df['日期'].max()

	stock_ids = sorted(raw_df['股票代码'].unique())
	stockid2idx = {sid: idx for idx, sid in enumerate(stock_ids)}

	processed, features = preprocess_predict_data(raw_df, stockid2idx)
	processed[features] = processed[features].replace([np.inf, -np.inf], np.nan).fillna(0.0)

	device = get_device(config, context='prediction')
	member_weights = ensemble_member_weights(model_dirs)
	score_accumulator = {}
	model_stock_counts = []
	for model_dir in model_dirs:
		sequence_stock_ids, scores = predict_scores_for_model(
			model_dir,
			processed,
			features,
			stock_ids,
			stockid2idx,
			latest_date,
			device,
		)
		model_stock_counts.append(len(sequence_stock_ids))
		member_weight = member_weights.get(model_dir, 1.0)
		for stock_id, rank_score in zip(sequence_stock_ids, rank_percentiles(scores)):
			score_accumulator.setdefault(stock_id, []).append((float(rank_score), float(member_weight)))

	final_scores = {
		stock_id: combine_ensemble_member_scores(rank_scores, len(model_dirs))
		for stock_id, rank_scores in score_accumulator.items()
	}
	ranked_stock_ids = [
		stock_id for stock_id, _ in sorted(final_scores.items(), key=lambda item: item[1], reverse=True)
	]

	top_k = int(config.get('prediction_top_k', 5))
	if len(ranked_stock_ids) < top_k:
		raise ValueError(f'可预测股票不足{top_k}只，当前仅有 {len(ranked_stock_ids)} 只')
	top5 = ranked_stock_ids[:top_k]
	weights = build_prediction_weights(top5, final_scores)
	output_df = pd.DataFrame({
		'stock_id': top5,
		'weight': weights,
	})
	output_df = output_df[output_df['weight'] > 1e-12].reset_index(drop=True)
	if output_df.empty:
		raise ValueError('输出权重全为0，请检查 prediction_weight_strategy 配置')
	output_df['weight'] = format_weights_sum_to_one(output_df['weight'])
	os.makedirs(os.path.dirname(output_path), exist_ok=True)
	output_df.to_csv(output_path, index=False)

	print(f'预测日期: {latest_date.date()}')
	print(f'参与模型数: {len(model_dirs)}')
	print(f'单模型参与排序股票数: {model_stock_counts}')
	print(f"Stage1 ensemble method: {config.get('ensemble_score_method')}, member_weights={member_weights}")
	print(f'最终参与排序股票数: {len(ranked_stock_ids)}')
	print(f"输出权重策略: {config.get('prediction_weight_strategy', 'softmax')}, weights={output_df['weight'].tolist()}")
	print(f'结果已写入: {output_path}')


if __name__ == '__main__':
	mp.set_start_method('spawn', force=True)
	main()
