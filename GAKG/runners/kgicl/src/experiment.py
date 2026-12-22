import torch

import time
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from encoder.EntityEncoder import *
from data_loader import *
from utils import cal_ranks, cal_performance
import os, random
import json
from pathlib import Path
from metrics import metric_values
from protocol import PROTOCOL_VERSION, baseline_dataset_id
from tqdm import tqdm
from torch.nn import init
import sys


class Experiment(object):
    def __init__(self, args):
        self.args = args

        # 1. prepare data
        if args.train_dirs is not None:
            self.train_loaders = [DataLoader(args, train_dir, train_dir.split('/')[-2]) for train_dir in
                                  args.train_dirs]
        else:
            self.train_loaders = None
        if args.valid_dirs is not None:
            self.valid_loaders = [DataLoader(args, valid_dir, valid_dir.split('/')[-2]) for valid_dir in
                                  args.valid_dirs]
        else:
            self.valid_loaders = None

        # 2. initialize model
        self.model = EntityEncoder(self.args)
        for name, param in self.model.named_parameters():
            if 'weight' in name:
                try:
                    init.xavier_uniform_(param.data)
                except:
                    pass
            elif 'bias' in name:
                init.constant_(param.data, 0)
            self.args.logger.debug('%s %s %d', name, tuple(param.shape), param.numel())
        self.num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.args.logger.info('Number of parameters: {}'.format(self.num_params))

        self.model.to(self.args.device)

        self.optimizer = Adam(self.model.parameters(), lr=args.lr, weight_decay=args.lamb)
        self.scheduler = ExponentialLR(self.optimizer, args.decay_rate)
        self.t_time = 0
        self.optimizer_steps = 0
        self.checkpoint_metadata = {"pretraining_protocol": "random-initialized"}
        self.last_metrics = {}

    def load_test(self):
        self.test_loaders = [DataLoader(self.args, test_dir, test_dir.split('/')[-2]) for test_dir in
                                 self.args.test_dirs]

    def save_model(self, is_best=False, epoch=0, save_path=''):
        '''
        Save trained model.
        :param is_best: If True, save it as the best model.
        After training on each snapshot, we will use the best model to evaluate.
        '''
        checkpoint_dict = dict()
        checkpoint_dict['state_dict'] = self.model.state_dict()
        checkpoint_dict['optimizer_state_dict'] = self.optimizer.state_dict()
        checkpoint_dict['epoch_id'] = epoch
        checkpoint_dict['metadata'] = {
            'evaluation_protocol': PROTOCOL_VERSION,
            'pretraining_protocol': self.checkpoint_metadata.get('pretraining_protocol', 'legacy/unverified') if self.args.finetune else PROTOCOL_VERSION,
            'base_checkpoint': self.checkpoint_metadata,
            'training_graphs': self.args.train_dataset_list,
            'training_data': [loader.kg.protocol for loader in self.train_loaders],
            'optimizer_steps': self.optimizer_steps,
        }

        if is_best:
            print('Saving Best Model to {}/model_best.tar'.format(save_path))
            out_tar = os.path.join(save_path, 'model_best.tar')
            torch.save(checkpoint_dict, out_tar)

    def load_checkpoint(self, input_file, gpu=None):
        path = Path(input_file)
        if path.is_dir():
            path = path / 'model_best.tar'
        if not path.is_file():
            raise FileNotFoundError(f'Checkpoint does not exist: {path}')
        checkpoint = torch.load(path, map_location=self.args.device)
        metadata = checkpoint.get('metadata', {'pretraining_protocol': 'legacy/unverified'})
        if getattr(self.args, 'require_aligned_checkpoint', False) and metadata.get('pretraining_protocol') != PROTOCOL_VERSION:
            raise ValueError('Checkpoint predates aligned training; retrain with pretrain.py')
        state = checkpoint['state_dict']
        expected = set(self.model.state_dict())
        # Published GPU weights include optional rspmm-only modules. The repo's
        # documented torch-scatter fallback has no such modules. Allow only those
        # known inactive keys; all active parameters and shapes remain strict.
        unused = [key for key in state if key not in expected
                  and key.startswith('gnn_layers.') and '.conv.' in key
                  and not (self.args.use_rspmm and self.args.device.type == 'cuda')]
        if unused:
            self.args.logger.info('Ignoring %d inactive rspmm checkpoint tensors for torch-scatter fallback', len(unused))
        self.model.load_state_dict({key: value for key, value in state.items() if key not in unused}, strict=True)
        self.ignored_checkpoint_tensors = len(unused)
        self.checkpoint_metadata = metadata
        self.args.logger.info('Loaded checkpoint %s; provenance=%s', path, metadata.get('pretraining_protocol'))
        if metadata.get('pretraining_protocol') != PROTOCOL_VERSION:
            self.args.logger.warning('Legacy checkpoint: aligned evaluation cannot undo its original training data exposure.')

    def train_batch(self, finetune=False, step_num_list=None, max_step=1000):
        epoch_loss = 0
        success = False
        now_loader = None
        while not success:
            try:  # if the memory is not enough, reduce the batch size
                for train_loader in self.train_loaders:
                    # shuffle training data
                    train_loader.kg.data = train_loader.kg.data[np.random.permutation(len(train_loader.kg.data))]

                if step_num_list is None:  # you can set the number of steps for each dataset
                    n_batchs = [len(train_loader.kg.data) // train_loader.kg.train_batch_size + (
                        1 if (len(train_loader.kg.data) % train_loader.kg.train_batch_size) > 0 else 0) for train_loader
                                in self.train_loaders]

                    train_batchs = []
                    for loader_id, batches in enumerate(n_batchs):
                        for batch_id in range(batches):
                            train_batchs.append([loader_id, batch_id])
                else:
                    n_batchs = [len(train_loader.kg.data) // train_loader.kg.train_batch_size + (
                        1 if (len(train_loader.kg.data) % train_loader.kg.train_batch_size) > 0 else 0) for train_loader
                                in self.train_loaders]
                    train_batchs = []
                    for loader_id, batches in enumerate(n_batchs):
                        for batch_id in range(batches):
                            train_batchs.append([loader_id, batch_id])

                random.shuffle(train_batchs)

                t_time = time.time()
                self.model.train()
                count_step = 0
                for batch in tqdm(train_batchs, ncols=100, position=0, leave=True):
                    count_step += 1
                    if max_step is not None and count_step > max_step:
                        break
                    self.model.zero_grad()
                    j, i = batch
                    now_loader = self.train_loaders[j]
                    triple = self.train_loaders[j].kg.data[i * now_loader.kg.train_batch_size:min(len(now_loader.kg.data), (i + 1) * now_loader.kg.train_batch_size)]
                    scores, rel_embeddings_full, rel_labels = self.model(triple[:, 0], triple[:, 1], triple[:, 2], loader=self.train_loaders[j], training=True, finetune=finetune)
                    pos_scores = scores[[torch.arange(len(scores)).to(self.args.device), torch.LongTensor(triple[:, 2]).to(self.args.device)]]
                    # delete invalid samples
                    valid_samples = torch.nonzero(pos_scores != 0, as_tuple=True)[0]
                    if valid_samples.numel() == 0:
                        continue
                    scores = scores[valid_samples]
                    pos_scores = pos_scores[valid_samples]
                    if len(scores.shape) == 1:
                        scores = scores.unsqueeze(0)
                    max_n = torch.max(scores, 1, keepdim=True)[0]
                    loss = torch.mean(- pos_scores + max_n + torch.log(torch.sum(torch.exp(scores - max_n), 1)))
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite training loss')
                    loss.backward()
                    self.optimizer.step()
                    self.optimizer_steps += 1

                    epoch_loss += loss.item()
                self.scheduler.step()
                self.t_time += time.time() - t_time
                if finetune:  # if finetune, we do not need to validate the model
                    valid_mrr, out_str = 0, 0
                else:
                    valid_mrr, out_str = self.evaluate(mode='valid')
                success = True
            except:
                if 'CUDA out of memory' in str(sys.exc_info()[1]):
                    print('CUDA out of memory, try to reduce batch size')
                    if now_loader.kg.train_batch_size <= 1:
                        raise
                    now_loader.kg.train_batch_size = now_loader.kg.train_batch_size // 2
                    print('batch size reduced to', now_loader.kg.train_batch_size)
                else:
                    print('Unexpected error:', sys.exc_info()[0])
                    raise
                torch.cuda.empty_cache()
        return valid_mrr, out_str, epoch_loss

    def evaluate(self, mode='test'):
        loaders = {'valid': self.valid_loaders, 'test': getattr(self, 'test_loaders', None),
                   'train': self.train_loaders}.get(mode)
        if not loaders:
            raise ValueError(f'No loaders configured for {mode}')
        mrrs, messages = [], []
        self.model.eval()
        with torch.no_grad():
            for loader in loaders:
                while True:
                    try:
                        ranks, negatives, tail_ranks, tail_negatives = [], [], [], []
                        started = time.time()
                        for start in tqdm(range(0, len(loader.kg.query), loader.kg.test_batch_size), ncols=100):
                            indices = np.arange(start, min(start + loader.kg.test_batch_size, len(loader.kg.query)))
                            subs, rels, labels = loader.get_batch(indices, mode=mode)
                            scores = self.model(subs, rels, loader=loader, training=False)[0].detach().cpu().numpy()
                            filters = np.zeros_like(labels, dtype=bool)
                            for row, (head, relation) in enumerate(zip(subs, rels)):
                                filters[row, loader.kg.filter[(head, relation)]] = True
                            from metrics import cal_ranks
                            batch_ranks, batch_negatives = cal_ranks(scores, labels, filters, True)
                            ranks.extend(batch_ranks)
                            negatives.extend(batch_negatives)
                            tail = rels < loader.kg.relation_num // 2
                            tr, tn = cal_ranks(scores[tail], labels[tail], filters[tail], True)
                            tail_ranks.extend(tr)
                            tail_negatives.extend(tn)
                        metrics = metric_values(ranks, negatives)
                        metrics.update({key + '-tail': value for key, value in metric_values(tail_ranks, tail_negatives).items()})
                        direction = getattr(self.args, 'eval_direction', 'auto')
                        if direction == 'auto':
                            direction = 'tail' if loader.kg.protocol['tail_only'] else 'both'
                        record = {
                            'dataset': loader.name, 'baseline_dataset': baseline_dataset_id(loader.name),
                            'split': mode, 'protocol': PROTOCOL_VERSION,
                            'policy': loader.kg.protocol['policy'], 'direction': direction,
                            'query_sha256': loader.kg.protocol['query_sha256'],
                            'num_rankings': len(ranks), 'metrics': metrics,
                            'checkpoint_provenance': self.checkpoint_metadata.get('pretraining_protocol'),
                            'optimizer_steps': self.optimizer_steps,
                            'seed': getattr(self.args, 'seed', None), 'shot': self.args.shot,
                            'prompt_case_cap': loader.kg.protocol['case_num'],
                            'preprocessing_seed': loader.kg.protocol['seed'],
                            'preprocessing_distance_backend': loader.kg.protocol.get('distance_backend', 'cpu'),
                            'num_entities': loader.kg.entity_num, 'num_relations_with_inverse': loader.kg.relation_num,
                            'background_sha256': loader.kg.protocol['background_sha256'],
                            'prompt_source_sha256': loader.kg.protocol['prompt_source_sha256'],
                            'backend': 'rspmm' if self.args.use_rspmm and self.args.device.type == 'cuda' else 'torch_scatter',
                            'inactive_checkpoint_tensors': getattr(self, 'ignored_checkpoint_tensors', 0),
                        }
                        self.last_metrics[loader.name] = record
                        self.args.logger.info(json.dumps(record, sort_keys=True))
                        result_path = getattr(self.args, 'results_path', None)
                        if result_path and mode == 'test':
                            path = Path(result_path)
                            path.parent.mkdir(parents=True, exist_ok=True)
                            with path.open('a', encoding='utf-8') as stream:
                                stream.write(json.dumps(record, sort_keys=True) + '\n')
                        message = (f'{loader.name} MRR:{metrics["mrr"]:.4f} H@1:{metrics["hits@1"]:.4f} '
                                   f'H@3:{metrics["hits@3"]:.4f} H@10:{metrics["hits@10"]:.4f} '
                                   f'direction:{direction} rankings:{len(ranks)} time:{time.time()-started:.2f}')
                        self.args.logger.info(message)
                        mrrs.append(metrics['mrr'])
                        messages.append(message)
                        break
                    except RuntimeError as error:
                        if 'CUDA out of memory' not in str(error) or loader.kg.test_batch_size <= 1:
                            raise
                        loader.kg.test_batch_size //= 2
                        torch.cuda.empty_cache()
        return float(np.mean(mrrs)), '\n'.join(messages)
