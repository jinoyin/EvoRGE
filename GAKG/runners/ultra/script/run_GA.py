"""Evolve ULTRA model weights using validation MRR as fitness."""

import os
from pathlib import Path
import sys
import copy
import math
import time
import random
import logging
import pprint
import argparse

import torch
from torch.utils import data as torch_data
from torch import distributed as dist
from torch_geometric.data import Data
from tqdm import tqdm

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(str(Path(__file__).resolve().parents[4] / "backbones" / "ultra"))
from ultra import tasks, util
from ultra.models import Ultra


separator = ">" * 30
line = "-" * 30


class Individual:
    """个体：封装模型、MRR 适应度和来源数据集名称"""
    def __init__(self, model, mrr=0.0, dataset=""):
        self.model = model
        self.mrr = mrr
        self.dataset = dataset

    def __repr__(self):
        return f"Individual(mrr={self.mrr:.4f}, dataset={self.dataset})"


@torch.no_grad()
def test(
    cfg,
    model,
    test_data,
    device,
    logger,
    filtered_data=None,
    return_metrics=False,
    return_rankings=False,
):
    """评估模型，返回 MRR（适应度）"""
    world_size = util.get_world_size()
    rank = util.get_rank()

    test_triplets = torch.cat([test_data.target_edge_index, test_data.target_edge_type.unsqueeze(0)]).t()
    sampler = torch_data.DistributedSampler(test_triplets, world_size, rank)
    test_loader = torch_data.DataLoader(test_triplets, cfg.train.batch_size, sampler=sampler)

    model.eval()
    rankings = []
    num_negatives = []
    tail_rankings, num_tail_negs = [], []
    test_pbar = tqdm(test_loader, desc="Testing", disable=util.get_rank() != 0)
    for batch in test_pbar:
        t_batch, h_batch = tasks.all_negative(test_data, batch)
        t_pred = model(test_data, t_batch)
        h_pred = model(test_data, h_batch)

        if filtered_data is None:
            t_mask, h_mask = tasks.strict_negative_mask(test_data, batch)
        else:
            t_mask, h_mask = tasks.strict_negative_mask(filtered_data, batch)
        pos_h_index, pos_t_index, pos_r_index = batch.t()
        t_ranking = tasks.compute_ranking(t_pred, pos_t_index, t_mask)
        h_ranking = tasks.compute_ranking(h_pred, pos_h_index, h_mask)
        num_t_negative = t_mask.sum(dim=-1)
        num_h_negative = h_mask.sum(dim=-1)

        rankings += [t_ranking, h_ranking]
        num_negatives += [num_t_negative, num_h_negative]

        tail_rankings += [t_ranking]
        num_tail_negs += [num_t_negative]

    ranking = torch.cat(rankings)
    num_negative = torch.cat(num_negatives)
    all_size = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size[rank] = len(ranking)

    tail_ranking = torch.cat(tail_rankings)
    num_tail_neg = torch.cat(num_tail_negs)
    all_size_t = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size_t[rank] = len(tail_ranking)
    if world_size > 1:
        dist.all_reduce(all_size, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_size_t, op=dist.ReduceOp.SUM)

    cum_size = all_size.cumsum(0)
    all_ranking = torch.zeros(all_size.sum(), dtype=torch.long, device=device)
    all_ranking[cum_size[rank] - all_size[rank]: cum_size[rank]] = ranking
    all_num_negative = torch.zeros(all_size.sum(), dtype=torch.long, device=device)
    all_num_negative[cum_size[rank] - all_size[rank]: cum_size[rank]] = num_negative

    cum_size_t = all_size_t.cumsum(0)
    all_ranking_t = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)
    all_ranking_t[cum_size_t[rank] - all_size_t[rank]: cum_size_t[rank]] = tail_ranking
    all_num_negative_t = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)
    all_num_negative_t[cum_size_t[rank] - all_size_t[rank]: cum_size_t[rank]] = num_tail_neg
    if world_size > 1:
        dist.all_reduce(all_ranking, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_negative, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_ranking_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_negative_t, op=dist.ReduceOp.SUM)

    metrics = {}
    if rank == 0:
        for metric in cfg.task.metric:
            if "-tail" in metric:
                _metric_name, direction = metric.split("-")
                if direction != "tail":
                    raise ValueError("Only tail metric is supported in this mode")
                _ranking = all_ranking_t
                _num_neg = all_num_negative_t
            else:
                _ranking = all_ranking
                _num_neg = all_num_negative
                _metric_name = metric

            if _metric_name == "mr":
                score = _ranking.float().mean()
            elif _metric_name == "mrr":
                score = (1 / _ranking.float()).mean()
            elif _metric_name.startswith("hits@"):
                values = _metric_name[5:].split("_")
                threshold = int(values[0])
                if len(values) > 1:
                    num_sample = int(values[1])
                    fp_rate = (_ranking - 1).float() / _num_neg
                    score = 0
                    for i in range(threshold):
                        num_comb = math.factorial(num_sample - 1) / \
                                   math.factorial(i) / math.factorial(num_sample - i - 1)
                        score += num_comb * (fp_rate ** i) * ((1 - fp_rate) ** (num_sample - i - 1))
                    score = score.mean()
                else:
                    score = (_ranking <= threshold).float().mean()
            logger.warning("%s: %g" % (metric, score))
            metrics[metric] = score
    mrr = (1 / all_ranking.float()).mean()

    if return_metrics:
        return metrics
    if return_rankings:
        # 返回 CPU 副本，避免源模型预筛选长期占用显存。这里的顺序由
        # DistributedSampler 的 rank 分片顺序决定，对所有候选保持一致。
        return mrr, all_ranking.detach().cpu()
    return mrr


def merge_label(best_label, current_label, max_len=64):
    """拼接融合标签；过长时保留首尾，避免名字无限增长"""
    joined = best_label + "_" + current_label
    if len(joined) <= max_len:
        return joined
    head_len = max_len * 2 // 5
    tail_len = max_len - head_len - 3
    return f"{joined[:head_len]}...{joined[-tail_len:]}"


def merge(ga_args, best_individual, current_individual):
    """
    GA 交叉 + 变异：best 与 current 两个个体的模型权重融合

    交叉：对每一层权重做加权平均，权重比例随机采样
    变异：以 individual_mutation_rate 概率对融合后权重加噪声（包含方向性引导）
    """
    best_model_dict = best_individual.model.state_dict()
    current_model_dict = current_individual.model.state_dict()

    # 交叉：随机权重比例
    prob_best = random.uniform(-ga_args.crossover_beta, 1 + ga_args.crossover_beta)
    prob_current = 1 - prob_best

    updata_keys = {}
    for key in current_model_dict:
        updata_keys[key] = prob_best * best_model_dict[key] + prob_current * current_model_dict[key]

    # 变异
    if random.random() < ga_args.individual_mutation_rate:
        mutated_weights = {}
        for key, tensor in updata_keys.items():
            device = tensor.device
            dtype = tensor.dtype
            mutation_mask = torch.rand(tensor.shape, device=device) < ga_args.gene_mutation_rate

            noise = (
                torch.randn(tensor.shape, device=device, dtype=dtype) * ga_args.sigma
                + ga_args.lambda_dir * (best_model_dict[key] - current_model_dict[key])
            )

            tensor_mutated = tensor + noise * mutation_mask.to(dtype)
            mutated_weights[key] = tensor_mutated
    else:
        mutated_weights = updata_keys

    # 创建新个体
    new_model = Ultra(
        rel_model_cfg=copy.deepcopy(ga_args.model_cfg.relation_model),
        entity_model_cfg=copy.deepcopy(ga_args.model_cfg.entity_model),
    )
    new_model.load_state_dict(mutated_weights, strict=False)
    new_model = new_model.to(ga_args.device)

    child = Individual(new_model, dataset=merge_label(best_individual.dataset, current_individual.dataset))
    return child


def evaluate_mrr(individual, cfg, valid_data, val_filtered_data, device, logger):
    """单次评估，返回 MRR"""
    mrr = test(cfg, individual.model, valid_data, device=device, logger=logger, filtered_data=val_filtered_data)
    return mrr.item() if torch.is_tensor(mrr) else mrr


def evaluate_multi(individual, cfg, valid_data, val_filtered_data, device, logger, eva_num=1):
    """按指定次数评估验证集 MRR，并以均值作为适应度。"""
    scores = [
        evaluate_mrr(individual, cfg, valid_data, val_filtered_data, device, logger)
        for _ in range(eva_num)
    ]
    mrr = sum(scores) / eva_num
    individual.mrr = mrr
    return mrr


def load_checkpoint_individual(checkpoint_path, cfg, device, dataset_label=""):
    """从 checkpoint 文件加载一个个体"""
    model = Ultra(
        rel_model_cfg=copy.deepcopy(cfg.model.relation_model),
        entity_model_cfg=copy.deepcopy(cfg.model.entity_model),
    )
    state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state["model"])
    model = model.to(device)

    label = dataset_label or os.path.splitext(os.path.basename(checkpoint_path))[0]
    return Individual(model, dataset=label)


def save_best_model(best_individual, save_path):
    """保存最优模型"""
    if util.get_rank() != 0:
        return
    checkpoint_path = os.path.join(save_path, "model_best.tar")
    temp_path = f"{checkpoint_path}.{os.getpid()}.tmp"
    try:
        torch.save({
            "model": {name: tensor.cpu() for name, tensor in best_individual.model.state_dict().items()},
            "mrr": best_individual.mrr,
            "dataset": best_individual.dataset,
        }, temp_path)
        os.replace(temp_path, checkpoint_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    logging.getLogger().warning("Saved best model (MRR=%.6f) to %s", best_individual.mrr, checkpoint_path)


def discover_checkpoints(checkpoint_base_dir, source_datasets, cfg):
    """
    从多数据集的 checkpoint 目录自动发现 checkpoint 路径。
    
    ULTRA checkpoint 路径模式:
      {checkpoint_base_dir}/{model_class}/{dataset_name}/best_checkpoint.pth
    
    返回: [(checkpoint_path, dataset_name), ...]
    """
    model_class = cfg.model["class"]
    discovered = []
    for ds_name in source_datasets:
        ckpt_path = os.path.join(checkpoint_base_dir, model_class, ds_name, "best_checkpoint.pth")
        if os.path.exists(ckpt_path):
            discovered.append((ckpt_path, ds_name))
        else:
            # 尝试不带 version 的纯数据集名
            # 例如 FB15k237Inductive 可能存为 FB15k237Inductive_v1
            for suffix in ["_v1", "_v2", "_v3", "_v4", ""]:
                alt_name = ds_name + suffix
                alt_path = os.path.join(checkpoint_base_dir, model_class, alt_name, "best_checkpoint.pth")
                if os.path.exists(alt_path):
                    discovered.append((alt_path, alt_name))
                    break
    return discovered


def run_ga_fusion(cfg, ga_args, logger):
    """GA 融合主循环 — genome update 策略"""
    device = ga_args.device
    population_size = ga_args.population_size
    num_turns = ga_args.num_turns
    eva_num = ga_args.eva_num

    # 1. 构建目标数据集
    task_name = cfg.task["name"]
    dataset = util.build_dataset(cfg)
    _, valid_data, test_data = dataset[0], dataset[1], dataset[2]
    test_data = test_data.to(device)

    if task_name == "InductiveInference" and not ("ILPC" in cfg.dataset['class'] or "Ingram" in cfg.dataset['class']):
        # 将 test_data 中的 merged target (valid_ind + test_ind) 拆分为 test 图上的 valid 和 test
        with open(dataset.raw_paths[1], 'r') as f:
            num_valid_ind = sum(1 for _ in f)
        logger.warning(f"Splitting merged test targets: valid_ind={num_valid_ind}, total={test_data.target_edge_index.shape[1]}")

        valid_target_ei = test_data.target_edge_index[:, :num_valid_ind]
        valid_target_et = test_data.target_edge_type[:num_valid_ind]

        # valid_data: test 图 + valid_ind target
        valid_data = copy.copy(test_data)
        valid_data.target_edge_index = valid_target_ei
        valid_data.target_edge_type = valid_target_et

        # test_data: test 图 + test_ind target；valid/test 支撑图均保持 msg，不再并入 valid 边
        test_data.target_edge_index = test_data.target_edge_index[:, num_valid_ind:]
        test_data.target_edge_type = test_data.target_edge_type[num_valid_ind:]
    else:
        # ILPC/Ingram/HM: 优先使用预构造的测试图
        if len(dataset) > 3:
            test_data = dataset[3].to(device)
        # valid/test 支撑图均保持 msg，不再用 valid 边增广
    valid_data = valid_data.to(device)

    # 2. 构建过滤数据
    if task_name == "InductiveInference":
        if "ILPC" in cfg.dataset['class'] or "Ingram" in cfg.dataset['class']:
            full_inference_edges = torch.cat([valid_data.edge_index, valid_data.target_edge_index, test_data.target_edge_index], dim=1)
            full_inference_etypes = torch.cat([valid_data.edge_type, valid_data.target_edge_type, test_data.target_edge_type])
            test_filtered_data = Data(edge_index=full_inference_edges, edge_type=full_inference_etypes, num_nodes=test_data.num_nodes)
            val_filtered_data = test_filtered_data
        else:
            # test filtering graph: msg + valid 边 + test 边（保持完整过滤集）
            full_inference_edges = torch.cat([test_data.edge_index, valid_data.target_edge_index, test_data.target_edge_index], dim=1)
            full_inference_etypes = torch.cat([test_data.edge_type, valid_data.target_edge_type, test_data.target_edge_type])
            test_filtered_data = Data(edge_index=full_inference_edges, edge_type=full_inference_etypes, num_nodes=test_data.num_nodes)
            val_filtered_data = Data(
                edge_index=torch.cat([valid_data.edge_index, valid_data.target_edge_index], dim=1),
                edge_type=torch.cat([valid_data.edge_type, valid_data.target_edge_type]),
                num_nodes=test_data.num_nodes,
            )
    else:
        filtered_data = Data(edge_index=dataset._data.target_edge_index, edge_type=dataset._data.target_edge_type, num_nodes=dataset[0].num_nodes)
        val_filtered_data = test_filtered_data = filtered_data
    val_filtered_data = val_filtered_data.to(device)
    test_filtered_data = test_filtered_data.to(device)

    # 将 model_cfg 挂到 ga_args 上供 merge 使用
    ga_args.model_cfg = cfg.model
    ga_args.device = device

    # 3. 自动发现源数据集的 checkpoint
    ori_dataset = cfg.dataset["class"]
    version = cfg.dataset.get("version")
    if version is not None and version != "":
        ori_dataset += f"_{version}"

    discovered = discover_checkpoints(ga_args.checkpoint_base_dir, ga_args.source_datasets, cfg)
    # 去掉目标数据集自身
    source_ckpts = [(p, d) for p, d in discovered if d != ori_dataset]
    logger.warning(separator)
    logger.warning(f"Target dataset: {ori_dataset}")
    logger.warning(f"Discovered {len(source_ckpts)} source checkpoints")

    source_limit = min(population_size, ga_args.source_count or population_size)
    if len(source_ckpts) > source_limit:
        random.shuffle(source_ckpts)
        source_ckpts = source_ckpts[:source_limit]
    if not source_ckpts:
        raise FileNotFoundError(
            f"No eligible ULTRA checkpoints under {ga_args.checkpoint_base_dir} "
            f"for sources {ga_args.source_datasets!r}"
        )

    # 4. 初始化模型池：加载每个源数据集的 checkpoint 并评估
    start_time = time.time()
    model_pools = []  # list of (individual, mrr, dataset_name)
    best_model = None
    best_mrr = float("-inf")
    best_dataset = ""

    save_path = ga_args.save_path
    os.makedirs(save_path, exist_ok=True)

    for ckpt_path, ds_name in source_ckpts:
        logger.warning(f"Loading checkpoint: {ckpt_path} (dataset={ds_name})")
        individual = load_checkpoint_individual(ckpt_path, cfg, device, dataset_label=ds_name)

        avg_mrr = evaluate_multi(individual, cfg, valid_data, val_filtered_data, device, logger, eva_num=eva_num)
        logger.warning(f"  {ds_name}: avg MRR={avg_mrr:.6f}")

        model_pools.append((individual, avg_mrr, ds_name))

        if avg_mrr > best_mrr:
            best_model = individual
            best_mrr = avg_mrr
            best_dataset = ds_name
            save_best_model(best_model, save_path)

    # 5. 交叉迭代：每轮用最优个体与池中每个个体融合
    for turn_i in range(num_turns):
        logger.warning(separator)
        logger.warning(f"=== Turn {turn_i + 1} / {num_turns} ===")

        merged_model_all = []

        for individual, mrr, ds_name in model_pools:
            merged_ind = merge(ga_args, best_model, Individual(individual.model, mrr, ds_name))

            avg_mrr = evaluate_multi(merged_ind, cfg, valid_data, val_filtered_data, device, logger, eva_num=eva_num)

            merged_dataset = merge_label(best_dataset, ds_name)
            merged_ind.dataset = merged_dataset
            merged_model_all.append((merged_ind, avg_mrr, merged_dataset))
            logger.warning(f"  Merged {merged_dataset}: avg MRR={avg_mrr:.6f}")

            if avg_mrr > best_mrr:
                best_model = merged_ind
                best_mrr = avg_mrr
                best_dataset = merged_dataset
                save_best_model(best_model, save_path)
                logger.warning(f"  *** New best! MRR={best_mrr:.6f} ***")

        # 池扩展：将融合结果加入模型池
        model_pools.extend(merged_model_all)
        random.shuffle(model_pools)

        # 选择：按 MRR 排序，截断到 population_size
        if len(model_pools) > population_size:
            model_pools = sorted(model_pools, key=lambda x: x[1], reverse=True)
            model_pools = model_pools[:population_size]

        avg_pool_mrr = sum(m for _, m, _ in model_pools) / len(model_pools)
        logger.warning(f"  Turn {turn_i + 1} done: pool_size={len(model_pools)}, best_mrr={best_mrr:.6f}, avg_pool_mrr={avg_pool_mrr:.6f}")

    elapsed = time.time() - start_time
    logger.warning(separator)
    logger.warning(f"GA fusion finished in {elapsed:.1f}s")

    logger.warning("Best on VALID: %s (MRR %.6f)", best_dataset, best_mrr)

    # 在测试集上评估最终最优个体
    logger.warning("Final evaluation on test set")
    test_metrics = test(cfg, best_model.model, test_data, filtered_data=test_filtered_data, device=device, logger=logger, return_metrics=True)

    # 8. 写入结果文件
    if util.get_rank() == 0:
        result_file = ga_args.result_path
        os.makedirs(os.path.dirname(result_file), exist_ok=True)
        with open(result_file, 'a', encoding='utf-8') as f:
            metric_vals = [f"{test_metrics.get(m, 0):.4f}" for m in cfg.task.metric]
            f.write(ori_dataset + "\t" + "\t".join(metric_vals) + "\n")

    return best_model, best_mrr, test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GA Model Weight Fusion for ULTRA (Genome Update Strategy)")
    parser.add_argument("-c", "--config", help="yaml configuration file", required=True)
    parser.add_argument("-s", "--seed", help="random seed", type=int, default=1024)

    # 源数据集 checkpoint 目录
    parser.add_argument("--checkpoint_base_dir", type=str,
                        default=os.path.join(PROJECT_DIR, "ckpts", "ga_sources"),
                        help="Base directory for checkpoint discovery")
    parser.add_argument("--source_datasets", type=str, nargs="+", required=True,
                        help="List of source dataset names to load checkpoints from")
    parser.add_argument("--source-count", type=int, help="Maximum number of source checkpoints")
    parser.add_argument("--data-root", help="Override the ULTRA dataset cache directory")
    parser.add_argument("--batch-size", type=int, help="Override the evaluation batch size")

    # GA 超参数
    parser.add_argument("--population_size", type=int, default=50,
                        help="Population pool size (default: 50)")
    parser.add_argument("--num_turns", type=int, default=5,
                        help="Number of GA turns/iterations (default: 5)")
    parser.add_argument("--eva_num", type=int, default=1,
                        help="Number of validation runs averaged per individual (default: 1)")
    parser.add_argument("--crossover_beta", type=float, default=0.1,
                        help="Crossover beta for weight blending range [-beta, 1+beta] (default: 0.1)")
    parser.add_argument("--individual_mutation_rate", type=float, default=0.15,
                        help="Probability of mutating an individual (default: 0.15)")
    parser.add_argument("--gene_mutation_rate", type=float, default=0.01,
                        help="Probability of mutating a single weight (default: 0.01)")
    parser.add_argument("--sigma", type=float, default=0.01,
                        help="Noise std for mutation (default: 0.01)")
    parser.add_argument("--lambda_dir", type=float, default=0.0005,
                        help="Directional mutation strength towards best parent (default: 0.0005)")

    # 保存相关
    parser.add_argument("--save_path", "--save-path",
                        help="Output directory (defaults to the ULTRA working directory)")
    parser.add_argument("--result_path", type=str, default="GA_fusion_result.txt",
                        help="File to append final test results")

    args, unparsed = parser.parse_known_args()
    if args.population_size < 1 or args.eva_num < 1 or args.num_turns < 0:
        parser.error("population_size and eva_num must be positive, and num_turns must be nonnegative")
    if any(value is not None and value < 1 for value in (args.source_count, args.batch_size)):
        parser.error("source-count and batch-size must be positive")
    if not all(0 <= rate <= 1 for rate in (args.individual_mutation_rate, args.gene_mutation_rate)):
        parser.error("Mutation rates must be between 0 and 1")
    if not all(math.isfinite(value) and value >= 0 for value in
               (args.crossover_beta, args.sigma, args.lambda_dir)):
        parser.error("crossover_beta, sigma and lambda_dir must be finite and nonnegative")

    # handle template variables from config (same logic as util.parse_args)
    template_vars = util.detect_variables(args.config)
    var_parser = argparse.ArgumentParser()
    for var in template_vars:
        var_parser.add_argument("--%s" % var, required=True)
    template_vars = vars(var_parser.parse_args(unparsed))
    template_vars = {k: util.literal_eval(v) for k, v in template_vars.items()}

    cfg = util.load_config(args.config, context=template_vars)
    cfg.dataset.root = os.path.abspath(os.path.expanduser(args.data_root or cfg.dataset.root))
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    args.checkpoint_base_dir = os.path.abspath(os.path.expanduser(args.checkpoint_base_dir))
    if args.save_path:
        args.save_path = os.path.abspath(os.path.expanduser(args.save_path))
        cfg.output_dir = args.save_path
        os.makedirs(args.save_path, exist_ok=True)
        os.chdir(args.save_path)
    else:
        cfg.output_dir = os.path.join(PROJECT_DIR, "output", "ga_fusion")
    working_dir = util.create_working_directory(cfg)
    args.save_path = args.save_path or working_dir
    args.result_path = os.path.join(args.save_path, os.path.expanduser(args.result_path))

    # All ranks must breed the same child before aggregating its validation ranks.
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    logger = util.get_root_logger()
    if util.get_rank() == 0:
        logger.warning("Random seed: %d" % args.seed)
        logger.warning("Config file: %s" % args.config)
        logger.warning("Source datasets: %s" % args.source_datasets)
        logger.warning(pprint.pformat(cfg))

    device = util.get_device(cfg)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    # 将 GA 参数组织为命名空间
    class GAArgs:
        pass
    ga_args = GAArgs()
    ga_args.population_size = args.population_size
    ga_args.source_count = args.source_count
    ga_args.num_turns = args.num_turns
    ga_args.eva_num = args.eva_num
    ga_args.crossover_beta = args.crossover_beta
    ga_args.individual_mutation_rate = args.individual_mutation_rate
    ga_args.gene_mutation_rate = args.gene_mutation_rate
    ga_args.sigma = args.sigma
    ga_args.lambda_dir = args.lambda_dir
    ga_args.checkpoint_base_dir = args.checkpoint_base_dir
    ga_args.source_datasets = args.source_datasets
    ga_args.save_path = args.save_path
    ga_args.result_path = args.result_path
    ga_args.device = device

    run_ga_fusion(cfg, ga_args, logger)
