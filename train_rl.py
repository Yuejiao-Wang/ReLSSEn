#!/usr/bin/env python
import os
import sys
import pdb
import time
import random
import json
import logging
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.optim import Adam, Adadelta, Adamax, Adagrad, RMSprop, Rprop, SGD
from torch.cuda.amp import autocast, GradScaler
from pytorch_metric_learning import samplers
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
# import wandb
# wandb.init(project="mirror-bert")

# import from local
from src.mirror_bert import MirrorBERT
from src.data_loader import ContrastiveLearningDataset
from src.contrastive_learning import ContrastiveLearningPairwise
from src.drophead import set_drophead

# import RL
from rl.RLContrastiveTrainer import RLContrastiveTrainer
from rl.StateExtractor import StateExtractor

LOGGER = logging.getLogger()

def parse_args():
    """
    Parse input arguments
    """
    parser = argparse.ArgumentParser(description='train Mirror-BERT')

    # Required   jiuyuan_qa_pairs2.txt  stsbenchmark_train_10k_sents_random_sampled.txt  wiki_1000k.txt
    parser.add_argument('--train_dir', type=str, default="./data/mirror_corpus/arabic_wikimatrix_10k_sents_random_sampled.txt", help='training set directory') # required=True
    parser.add_argument('--output_dir', type=str, default="./tmp/bert-base_sents_rl/xlm/ar", help='Directory for output') # required=True
    parser.add_argument('--model_dir', type=str, \
        help='Directory for pretrained model', \
        default="xlm-roberta-large") # default="xlm-roberta-large","./evaluation/mirror-roberta-base-sentence"
    parser.add_argument('--max_length', default=50, type=int) # default=50  64
    parser.add_argument('--learning_rate', default=2e-5, type=float) # default=2e-5
    parser.add_argument('--weight_decay', default=0.01, type=float) # default=0.01
    parser.add_argument('--train_batch_size', default=128, type=int) # default=200
    parser.add_argument('--epoch', default=5, type=int) # default=3
    parser.add_argument('--infoNCE_tau', default=0.04, type=float) #default=0.04
    parser.add_argument('--agg_mode', default="mean", type=str, help="{cls|mean|mean_std}") #default="cls"
    parser.add_argument('--use_cuda',  action="store_true")
    parser.add_argument('--save_checkpoint_all', action="store_true")
    parser.add_argument('--checkpoint_step', type=int, default=10000000)
    parser.add_argument('--parallel', action="store_true") 
    parser.add_argument('--amp', action="store_true", \
        help="automatic mixed precision training")
    parser.add_argument('--pairwise', action="store_true", \
        help="if loading pairwise formatted datasets") 
    parser.add_argument('--random_seed', default=44, type=int)
    parser.add_argument('--no_rl', action='store_true',
        help='disable RL; use standard InfoNCE only (recommended)')
    parser.add_argument('--rl_affect_loss', action='store_true',
        help='let RL strategy change contrastive loss (experimental, may hurt eval)')
    parser.add_argument('--rl_algorithm', default='bandit', type=str,
        choices=['bandit', 'linucb', 'thresh_bandit', 'thresh_linucb', 'ppo', 'dppo', 'cec', 'dqn', 'double_dqn'],
        help='RL algorithm: bandit / linucb / thresh_bandit / thresh_linucb / ppo / dppo / cec / dqn / double_dqn')
    parser.add_argument('--rl_version', default='v9', type=str,
        choices=['v7', 'v7dw', 'v7dw2', 'v7dw2r', 'v7dw2s', 'v7dw2rs', 'v7dw3', 'v7x', 'v7xl', 'v7e', 'v7p', 'v9'],
        help='RL profile: v7 / v7dw / v7dw2 / v7dw2r / v7dw2s / v7dw2rs (state) / v7dw3 / ...')
    # Strong baseline: Dynamic Threshold / Hardness Scheduler (no RL agent)
    parser.add_argument('--hardness_scheduler', action='store_true',
        help='strong baseline: linear hardness threshold schedule (no RL agent)')
    parser.add_argument('--hardness_start', default=0.5, type=float,
        help='hardness_threshold at training start (default 0.5)')
    parser.add_argument('--hardness_end', default=0.8, type=float,
        help='hardness_threshold at training end (default 0.8)')
    parser.add_argument('--hardness_schedule', default='linear_progress', type=str,
        choices=['linear_progress', 'linear_loss'],
        help='schedule hardness by epoch progress or loss EMA')

    # data augmentation config
    parser.add_argument('--dropout_rate', default=0.1, type=float)
    parser.add_argument('--drophead_rate', default=0.0, type=float)
    parser.add_argument('--random_span_mask', default=0, type=int,
            help="number of chars to be randomly masked on one side of the input") 

    args = parser.parse_args()
    return args

def init_logging():
    LOGGER.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s: [ %(message)s ]',
                            '%m/%d/%Y %I:%M:%S %p')
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    LOGGER.addHandler(console)


def train(args, data_loader, model, trainer, epoch, num_epochs, scaler=None, mirror_bert=None, step_global=0):
    LOGGER.info("train!")

    pairwise = args.pairwise
    
    train_loss = 0
    train_steps = 0
    model.cuda()
    model.train()
    for i, data in tqdm(enumerate(data_loader), total=len(data_loader)):
        model.optimizer.zero_grad()

        batch_x1, batch_x2 = data  # 切分成token的数据
        batch_x_cuda1, batch_x_cuda2 = {},{}
        for k,v in batch_x1.items():
            batch_x_cuda1[k] = v.cuda()
        for k,v in batch_x2.items():
            batch_x_cuda2[k] = v.cuda()

        # RL训练步骤，里面计算出loss后再更新编码器的参数,原代码中先计算loss然后更新梯度
        loss, reward, action_info = trainer.train_step(
            args,
            query_toks1=batch_x_cuda1,
            query_toks2=batch_x_cuda2,
            optimizer=model.optimizer,
            current_epoch=epoch,
            total_epochs=num_epochs,
            step_in_epoch=i,
            steps_per_epoch=len(data_loader),
            scaler=scaler,
        )

        train_loss += loss
        train_steps += 1
        step_global += 1

        # ========== 打印训练进度 ==========
        trainer.print_training_progress(i, print_freq=10) # 100

        # save model every K iterations
        if step_global % args.checkpoint_step == 0:
            checkpoint_dir = os.path.join(args.output_dir, f"checkpoint_iter_{step_global}")
            if not os.path.exists(checkpoint_dir):
                os.makedirs(checkpoint_dir)
            mirror_bert.save_model(checkpoint_dir)
    train_loss /= (train_steps + 1e-9)
    return train_loss, step_global
    
def main(args):
    init_logging()
    print(args)

    torch.manual_seed(args.random_seed) 
    # by default 42 is used, also tried 33, 44, 55
    # results don't seem to change too much
    
    # prepare for output
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # load BERT tokenizer, dense_encoder
    mirror_bert = MirrorBERT()
    encoder, tokenizer = mirror_bert.load_model(
        path=args.model_dir,
        max_length=args.max_length,
        use_cuda=args.use_cuda,
        return_model=True
    )

    # adjust dropout rates
    encoder.embeddings.dropout = torch.nn.Dropout(p=args.dropout_rate)
    for i in range(len(encoder.encoder.layer)):  #xlm-mlm-100-1280没有encoder.encoder
        encoder.encoder.layer[i].attention.self.dropout = torch.nn.Dropout(p=args.dropout_rate)
        encoder.encoder.layer[i].attention.output.dropout = torch.nn.Dropout(p=args.dropout_rate)
        encoder.encoder.layer[i].output.dropout  = torch.nn.Dropout(p=args.dropout_rate)

    # set drophead rate
    if args.drophead_rate != 0:
        set_drophead(encoder, args.drophead_rate)
    
    # load contrastive learning model
    model = ContrastiveLearningPairwise(
        encoder=encoder,
        learning_rate=args.learning_rate, 
        weight_decay=args.weight_decay,
        use_cuda=args.use_cuda,
        infoNCE_tau=args.infoNCE_tau,
        agg_mode=args.agg_mode,
    )

    # wyj
    # RL配置
    if args.rl_version == 'v7':
        rl_config = {
            'version': 'v7',
            'affect_loss': args.rl_affect_loss,
            'aux_weights': {
                'easy': 0.0,
                'medium': 0.08,
                'hard': 0.12,
            },
            'mining': {
                'margin_floor': 0.02,
                'diversity_dedup': False,
                'k_per_strategy': {
                    'easy': 48,
                    'medium': 32,
                    'hard': 16,
                },
            },
            'grad_align': {
                'enabled': False,
            },
            'curriculum': {
                'start': 0.05,
                'span': 0.45,
            },
            'sts_reward': {
                'enabled': False,
            },
            'state_extractor': {
                'version': 'v7',
                'vector_dim': 768,
                'state_mode': 'attention',
                'top_k_pairs': 8,
                'state_dim': None,
            },
            'action_selector': {
                'algorithm': args.rl_algorithm,
                'encoder_lr': 1e-3,
                'v_explore': 0.25,
                'v_explore_early': 0.35,
                'v_explore_late': 0.15,
                'lambda_prior': 1.0,
                'replay_batch': 8,
                'memory_capacity': 5000,
                'hidden_dims': [256, 128],
                'max_grad_norm': 0.5,
                'posterior_link_weight': 0.0,
                'gamma': 0.95,
                'lr': 3e-4,
                'batch_size': max(8, min(16, args.train_batch_size // 8)),
                'ppo_epochs': 4,
                'clip_epsilon': 0.2,
                'value_coef': 0.5,
                'entropy_coef': 0.01,
                'gae_lambda': 0.95,
                'smooth_clip_alpha': 5.0,
                'entropy_lr': 0.02,
                'clip_beta': 0.5,
                'num_critics': 3,
                'beta_0': 0.5,
                'beta_0_early': 0.7,
                'beta_0_late': 0.25,
                'tau': 0.1,
                'q_bonus_coef': 0.3,
                'q_bonus_early': 0.45,
                'q_bonus_late': 0.15,
            }
        }
    elif args.rl_version == 'v7dw':
        rl_config = {
            'version': 'v7dw',
            'loss_mode': 'threshold_weight',
            'affect_loss': args.rl_affect_loss,
            'threshold_action': {
                'thresh_min': 0.6,
                'thresh_max': 0.9,
                'hard_weight': 2.0,
                'easy_weight': 0.2,
            },
            'state_extractor': {
                'version': 'v7',
                'vector_dim': 768,
                'state_mode': 'attention',
                'top_k_pairs': 8,
                'state_dim': None,
            },
            'action_selector': {
                'algorithm': 'thresh_bandit',
                'thresh_min': 0.6,
                'thresh_max': 0.9,
                'explore_noise': 0.015,
                'encoder_lr': 1e-3,
                'v_explore': 0.25,
                'v_explore_early': 0.35,
                'v_explore_late': 0.12,
                'lambda_prior': 1.0,
                'replay_batch': 8,
                'memory_capacity': 5000,
                'hidden_dims': [256, 128],
                'max_grad_norm': 0.5,
            }
        }
    elif args.rl_version == 'v7dw2':
        rl_config = {
            'version': 'v7dw2',
            'loss_mode': 'threshold_weight',
            'affect_loss': args.rl_affect_loss,
            'threshold_action': {
                'thresh_min': 0.6,
                'thresh_max': 0.9,
                'hard_weight': 2.0,
                'easy_weight': 0.5,
                'mirror_blend': True,
                'aux_coef': 0.12,
                'curriculum_start': 0.10,
                'curriculum_span': 0.50,
            },
            'intrinsic_reward': {
                'enabled': False,
            },
            'state_extractor': {
                'version': 'v7',
                'vector_dim': 768,
                'state_mode': 'attention',
                'top_k_pairs': 8,
                'state_dim': None,
            },
            'action_selector': {
                'algorithm': 'thresh_bandit',
                'thresh_min': 0.6,
                'thresh_max': 0.9,
                'warm_start_threshold': 0.75,
                'warm_start_span': 0.35,
                'explore_noise': 0.012,
                'encoder_lr': 1e-3,
                'v_explore': 0.25,
                'v_explore_early': 0.30,
                'v_explore_late': 0.12,
                'lambda_prior': 1.0,
                'replay_batch': 8,
                'memory_capacity': 5000,
                'hidden_dims': [256, 128],
                'max_grad_norm': 0.5,
            }
        }
    elif args.rl_version == 'v7dw2s':
        rl_config = {
            'version': 'v7dw2s',
            'loss_mode': 'threshold_weight',
            'affect_loss': args.rl_affect_loss,
            'threshold_action': {
                'thresh_min': 0.6,
                'thresh_max': 0.9,
                'hard_weight': 2.0,
                'easy_weight': 0.5,
                'smooth_weight': True,
                'smooth_temp': 0.05,
                'weight_normalize': True,
                'mirror_blend': True,
                'aux_coef': 0.12,
                'curriculum_start': 0.10,
                'curriculum_span': 0.50,
            },
            'intrinsic_reward': {
                'enabled': False,
            },
            'state_extractor': {
                'version': 'v7',
                'vector_dim': 768,
                'state_mode': 'attention',
                'top_k_pairs': 8,
                'state_dim': None,
            },
            'action_selector': {
                'algorithm': 'thresh_bandit',
                'thresh_min': 0.6,
                'thresh_max': 0.9,
                'warm_start_threshold': 0.75,
                'warm_start_span': 0.35,
                'explore_noise': 0.012,
                'encoder_lr': 1e-3,
                'v_explore': 0.25,
                'v_explore_early': 0.30,
                'v_explore_late': 0.12,
                'lambda_prior': 1.0,
                'replay_batch': 8,
                'memory_capacity': 5000,
                'hidden_dims': [256, 128],
                'max_grad_norm': 0.5,
            }
        }
    elif args.rl_version == 'v7dw2r':
        rl_config = {
            'version': 'v7dw2r',
            'loss_mode': 'threshold_weight',
            'affect_loss': args.rl_affect_loss,
            'threshold_action': {
                'thresh_min': 0.6,
                'thresh_max': 0.9,
                'hard_weight': 2.0,
                'easy_weight': 0.5,
                'mirror_blend': True,
                'aux_coef': 0.12,
                'curriculum_start': 0.10,
                'curriculum_span': 0.50,
            },
            'intrinsic_reward': {
                'enabled': True,
                'hist_bins': 10,
                'kl_scale': 2.5,
                'sep_bonus': 2.0,
                'delta_bonus': 1.5,
                'sep_weight': 0.55,
                'delta_weight': 0.45,
                'mix_weights': {
                    'r_pos': 0.28,
                    'r_neg': 0.22,
                    'loss': 0.22,
                    'margin': 0.10,
                    'intrinsic': 0.12,
                    'shaping': 0.06,
                },
            },
            'state_extractor': {
                'version': 'v7',
                'vector_dim': 768,
                'state_mode': 'attention',
                'top_k_pairs': 8,
                'state_dim': None,
            },
            'action_selector': {
                'algorithm': 'thresh_bandit',
                'thresh_min': 0.6,
                'thresh_max': 0.9,
                'warm_start_threshold': 0.75,
                'warm_start_span': 0.35,
                'explore_noise': 0.012,
                'encoder_lr': 1e-3,
                'v_explore': 0.25,
                'v_explore_early': 0.30,
                'v_explore_late': 0.12,
                'lambda_prior': 1.0,
                'replay_batch': 8,
                'memory_capacity': 5000,
                'hidden_dims': [256, 128],
                'max_grad_norm': 0.5,
            }
        }
    elif args.rl_version == 'v7dw2rs':
        # step3: v7dw2r + 阈值感知状态空间 (v7t 24维)
        rl_config = {
            'version': 'v7dw2rs',
            'loss_mode': 'threshold_weight',
            'affect_loss': args.rl_affect_loss,
            'threshold_action': {
                'thresh_min': 0.6,
                'thresh_max': 0.9,
                'hard_weight': 2.0,
                'easy_weight': 0.5,
                'mirror_blend': True,
                'aux_coef': 0.12,
                'curriculum_start': 0.10,
                'curriculum_span': 0.50,
            },
            'intrinsic_reward': {
                'enabled': True,
                'hist_bins': 10,
                'kl_scale': 2.5,
                'sep_bonus': 2.0,
                'delta_bonus': 1.5,
                'sep_weight': 0.55,
                'delta_weight': 0.45,
                'mix_weights': {
                    'r_pos': 0.28,
                    'r_neg': 0.22,
                    'loss': 0.22,
                    'margin': 0.10,
                    'intrinsic': 0.12,
                    'shaping': 0.06,
                },
            },
            'state_extractor': {
                'version': 'v7dw2rs',
                'vector_dim': 768,
                'state_mode': 'attention',
                'top_k_pairs': 8,
                'thresh_min': 0.6,
                'thresh_max': 0.9,
                'state_dim': None,
            },
            'action_selector': {
                'algorithm': 'thresh_bandit',
                'thresh_min': 0.6,
                'thresh_max': 0.9,
                'warm_start_threshold': 0.75,
                'warm_start_span': 0.25,
                'explore_noise': 0.012,
                'encoder_lr': 1e-3,
                'v_explore': 0.25,
                'v_explore_early': 0.30,
                'v_explore_late': 0.12,
                'lambda_prior': 1.0,
                'replay_batch': 8,
                'memory_capacity': 5000,
                'hidden_dims': [256, 128],
                'max_grad_norm': 0.5,
            }
        }
    elif args.rl_version == 'v7dw3':
        rl_config = {
            'version': 'v7dw3',
            'loss_mode': 'threshold_weight',
            'affect_loss': args.rl_affect_loss,
            'threshold_action': {
                'thresh_min': 0.6,
                'thresh_max': 0.9,
                'hard_weight': 2.0,
                'easy_weight': 0.5,
                'mirror_blend': True,
                'aux_coef': 0.12,
                'curriculum_start': 0.10,
                'curriculum_span': 0.50,
            },
            'intrinsic_reward': {
                'enabled': False,
            },
            'state_extractor': {
                'version': 'v7',
                'vector_dim': 768,
                'state_mode': 'attention',
                'top_k_pairs': 8,
                'state_dim': None,
            },
            'action_selector': {
                'algorithm': 'thresh_linucb',
                'thresh_min': 0.6,
                'thresh_max': 0.9,
                'num_threshold_arms': 7,
                'warm_start_threshold': 0.75,
                'warm_start_span': 0.35,
                'ucb_alpha': 0.6,
                'ucb_alpha_early': 0.9,
                'ucb_alpha_late': 0.35,
                'encoder_lr': 1e-3,
                'lambda_prior': 1.0,
                'replay_batch': 8,
                'memory_capacity': 5000,
                'hidden_dims': [256, 128],
                'max_grad_norm': 0.5,
            }
        }
    elif args.rl_version == 'v7x':
        rl_config = {
            'version': 'v7x',
            'affect_loss': args.rl_affect_loss,
            'aux_weights': {
                'easy': 0.0,
                'medium': 0.10,
                'hard': 0.15,
            },
            'late_epoch_aux_boost': 1.50,
            'mining': {
                'margin_floor': 0.015,
                'diversity_dedup': False,
                'k_per_strategy': {
                    'easy': 48,
                    'medium': 32,
                    'hard': 20,
                },
            },
            'grad_align': {
                'enabled': False,
            },
            'curriculum': {
                'start': 0.02,
                'span': 0.35,
            },
            'sts_reward': {
                'enabled': True,
                'core_margin_weight': 0.45,
                'sts_proxy_weight': 0.22,
                'strategy_weight': 0.25,
                'loss_weight': 0.05,
                'shaping_weight': 0.03,
            },
            'state_extractor': {
                'version': 'v7',
                'vector_dim': 768,
                'state_mode': 'attention',
                'top_k_pairs': 8,
                'state_dim': None,
            },
            'action_selector': {
                'algorithm': args.rl_algorithm,
                'encoder_lr': 1e-3,
                'v_explore': 0.22,
                'v_explore_early': 0.30,
                'v_explore_late': 0.08,
                'lambda_prior': 1.15,
                'replay_batch': 12,
                'memory_capacity': 7000,
                'hidden_dims': [256, 128],
                'max_grad_norm': 0.5,
                'posterior_link_weight': 0.18,
                'gamma': 0.95,
                'lr': 3e-4,
                'batch_size': max(8, min(16, args.train_batch_size // 8)),
                'ppo_epochs': 4,
                'clip_epsilon': 0.2,
                'value_coef': 0.5,
                'entropy_coef': 0.01,
                'gae_lambda': 0.95,
                'smooth_clip_alpha': 5.0,
                'entropy_lr': 0.02,
                'clip_beta': 0.5,
                'num_critics': 3,
                'beta_0': 0.5,
                'beta_0_early': 0.65,
                'beta_0_late': 0.20,
                'tau': 0.1,
                'q_bonus_coef': 0.3,
                'q_bonus_early': 0.40,
                'q_bonus_late': 0.12,
            }
        }
    elif args.rl_version == 'v7xl':
        rl_config = {
            'version': 'v7xl',
            'affect_loss': args.rl_affect_loss,
            'aux_weights': {
                'easy': 0.0,
                'medium': 0.08,
                'hard': 0.12,
            },
            'late_epoch_aux_boost': 1.30,
            'mining': {
                'margin_floor': 0.02,
                'diversity_dedup': False,
                'k_per_strategy': {
                    'easy': 48,
                    'medium': 32,
                    'hard': 18,
                },
            },
            'grad_align': {
                'enabled': False,
            },
            'curriculum': {
                'start': 0.05,
                'span': 0.45,
            },
            'sts_reward': {
                'enabled': True,
                'core_margin_weight': 0.45,
                'sts_proxy_weight': 0.18,
                'strategy_weight': 0.27,
                'loss_weight': 0.05,
                'shaping_weight': 0.05,
            },
            'state_extractor': {
                'version': 'v7',
                'vector_dim': 768,
                'state_mode': 'attention',
                'top_k_pairs': 8,
                'state_dim': None,
            },
            'action_selector': {
                'algorithm': args.rl_algorithm,
                'encoder_lr': 1e-3,
                'v_explore': 0.25,
                'v_explore_early': 0.35,
                'v_explore_late': 0.12,
                'lambda_prior': 1.0,
                'replay_batch': 8,
                'memory_capacity': 5000,
                'hidden_dims': [256, 128],
                'max_grad_norm': 0.5,
                'posterior_link_weight': 0.12,
                'gamma': 0.95,
                'lr': 3e-4,
                'batch_size': max(8, min(16, args.train_batch_size // 8)),
                'ppo_epochs': 4,
                'clip_epsilon': 0.2,
                'value_coef': 0.5,
                'entropy_coef': 0.01,
                'gae_lambda': 0.95,
                'smooth_clip_alpha': 5.0,
                'entropy_lr': 0.02,
                'clip_beta': 0.5,
                'num_critics': 3,
                'beta_0': 0.5,
                'beta_0_early': 0.7,
                'beta_0_late': 0.25,
                'tau': 0.1,
                'q_bonus_coef': 0.3,
                'q_bonus_early': 0.45,
                'q_bonus_late': 0.15,
            }
        }
    elif args.rl_version == 'v7e':
        rl_config = {
            'version': 'v7e',
            'affect_loss': args.rl_affect_loss,
            'aux_weights': {
                'easy': 0.0,
                'medium': 0.10,
                'hard': 0.16,
            },
            'late_epoch_aux_boost': 1.40,
            'mining': {
                'margin_floor': 0.02,
                'diversity_dedup': False,
                'k_per_strategy': {
                    'easy': 48,
                    'medium': 32,
                    'hard': 16,
                },
            },
            'grad_align': {
                'enabled': False,
            },
            'curriculum': {
                'start': 0.0,
                'span': 0.30,
            },
            'sts_reward': {
                'enabled': True,
                'core_margin_weight': 0.42,
                'sts_proxy_weight': 0.30,
                'strategy_weight': 0.20,
                'loss_weight': 0.05,
                'shaping_weight': 0.03,
            },
            'state_extractor': {
                'version': 'v7',
                'vector_dim': 768,
                'state_mode': 'attention',
                'top_k_pairs': 8,
                'state_dim': None,
            },
            'action_selector': {
                'algorithm': args.rl_algorithm,
                'encoder_lr': 1e-3,
                'v_explore': 0.20,
                'v_explore_early': 0.28,
                'v_explore_late': 0.10,
                'lambda_prior': 1.1,
                'replay_batch': 10,
                'memory_capacity': 6000,
                'hidden_dims': [256, 128],
                'max_grad_norm': 0.5,
                'posterior_link_weight': 0.15,
                'gamma': 0.95,
                'lr': 3e-4,
                'batch_size': max(8, min(16, args.train_batch_size // 8)),
                'ppo_epochs': 4,
                'clip_epsilon': 0.2,
                'value_coef': 0.5,
                'entropy_coef': 0.01,
                'gae_lambda': 0.95,
                'smooth_clip_alpha': 5.0,
                'entropy_lr': 0.02,
                'clip_beta': 0.5,
                'num_critics': 3,
                'beta_0': 0.5,
                'beta_0_early': 0.7,
                'beta_0_late': 0.25,
                'tau': 0.1,
                'q_bonus_coef': 0.3,
                'q_bonus_early': 0.45,
                'q_bonus_late': 0.15,
            }
        }
    elif args.rl_version == 'v7p':
        rl_config = {
            'version': 'v7p',
            'affect_loss': args.rl_affect_loss,
            'aux_weights': {
                'easy': 0.03,
                'medium': 0.14,
                'hard': 0.22,
            },
            'mining': {
                'margin_floor': 0.02,
                'diversity_thresh': 0.95,
                'diversity_dedup': True,
                'k_per_strategy': {
                    'easy': 48,
                    'medium': 32,
                    'hard': 16,
                },
            },
            'grad_align': {
                'enabled': True,
                'target_ratio': 0.45,
                'min_scale': 0.45,
                'ema_beta': 0.85,
            },
            'curriculum': {
                'start': 0.0,
                'span': 0.35,
            },
            'sts_reward': {
                'enabled': True,
                'core_margin_weight': 0.45,
                'sts_proxy_weight': 0.35,
                'strategy_weight': 0.15,
                'loss_weight': 0.03,
                'shaping_weight': 0.02,
            },
            'state_extractor': {
                'version': 'v7',
                'vector_dim': 768,
                'state_mode': 'attention',
                'top_k_pairs': 8,
                'state_dim': None,
            },
            'action_selector': {
                'algorithm': args.rl_algorithm,
                'encoder_lr': 8e-4,
                'v_explore': 0.18,
                'v_explore_early': 0.22,
                'v_explore_late': 0.10,
                'lambda_prior': 1.2,
                'replay_batch': 12,
                'memory_capacity': 8000,
                'hidden_dims': [256, 128],
                'max_grad_norm': 0.5,
                'posterior_link_weight': 0.25,
                'gamma': 0.95,
                'lr': 3e-4,
                'batch_size': max(8, min(16, args.train_batch_size // 8)),
                'ppo_epochs': 4,
                'clip_epsilon': 0.2,
                'value_coef': 0.5,
                'entropy_coef': 0.01,
                'gae_lambda': 0.95,
                'smooth_clip_alpha': 5.0,
                'entropy_lr': 0.02,
                'clip_beta': 0.5,
                'num_critics': 3,
                'beta_0': 0.5,
                'beta_0_early': 0.7,
                'beta_0_late': 0.25,
                'tau': 0.1,
                'q_bonus_coef': 0.3,
                'q_bonus_early': 0.45,
                'q_bonus_late': 0.15,
            }
        }
    else:
        rl_config = {
            'version': 'v9',
            'affect_loss': args.rl_affect_loss,
            'aux_weights': {
                'easy': 0.04,
                'medium': 0.10,
                'hard': 0.18,
            },
            'mining': {
                'margin_floor': 0.02,
                'diversity_thresh': 0.95,
                'diversity_dedup': True,
                'k_per_strategy': {
                    'easy': 48,
                    'medium': 32,
                    'hard': 16,
                },
            },
            'grad_align': {
                'enabled': True,
                'target_ratio': 0.55,
                'min_scale': 0.40,
                'ema_beta': 0.80,
            },
            'state_extractor': {
                'version': 'v9',
                'vector_dim': 768,
                'state_mode': 'attention',
                'top_k_pairs': 8,
                'state_dim': None,
            },
            'action_selector': {
                'algorithm': args.rl_algorithm,
                'encoder_lr': 1e-3,
                'v_explore': 0.25,
                'v_explore_early': 0.35,
                'v_explore_late': 0.15,
                'lambda_prior': 1.0,
                'replay_batch': 8,
                'memory_capacity': 5000,
                'hidden_dims': [256, 128],
                'max_grad_norm': 0.5,
                'posterior_link_weight': 0.30,
                # PPO-like (ppo / dppo / cec)
                'gamma': 0.95,
                'lr': 3e-4,
                'batch_size': max(8, min(16, args.train_batch_size // 8)),
                'ppo_epochs': 4,
                'clip_epsilon': 0.2,
                'value_coef': 0.5,
                'entropy_coef': 0.01,
                'gae_lambda': 0.95,
                # DPPO
                'smooth_clip_alpha': 5.0,
                'entropy_lr': 0.02,
                'clip_beta': 0.5,
                # CEC
                'num_critics': 3,
                'beta_0': 0.5,
                'beta_0_early': 0.7,
                'beta_0_late': 0.25,
                'tau': 0.1,
                'q_bonus_coef': 0.3,
                'q_bonus_early': 0.45,
                'q_bonus_late': 0.15,
            }
        }

    # Adapt RL state dim to encoder hidden size (bert-large=1024, base=768)
    try:
        hidden_size = int(encoder.config.hidden_size)
    except Exception:
        hidden_size = 768
    if 'state_extractor' in rl_config:
        rl_config['state_extractor']['vector_dim'] = hidden_size
        print(f"RL state vector_dim set to {hidden_size}")

    # Strong baseline: Dynamic Threshold / Hardness Scheduler
    # 独立方法：不复用 Bandit/Mirror/SimCSE 的 mask·dropout·loss 配方；仅共享模型与数据
    use_rl = (not args.no_rl) and (not args.hardness_scheduler)
    if args.hardness_scheduler:
        rl_config = {
            'version': 'hardness_scheduler',
            'loss_mode': 'hardness_threshold',
            'affect_loss': True,
            'hardness_scheduler': {
                'start': float(args.hardness_start),
                'end': float(args.hardness_end),
                'schedule': args.hardness_schedule,
            },
        }
        LOGGER.info(
            "Hardness Scheduler (standalone): τ %s→%s (%s); "
            "loss=hard-neg-only InfoNCE; no RL / no Mirror aux; "
            "dropout=%.3f mask=%d tau=%.3f",
            args.hardness_start, args.hardness_end, args.hardness_schedule,
            args.dropout_rate, args.random_span_mask, args.infoNCE_tau,
        )

    # 创建训练器
    trainer = RLContrastiveTrainer(
        encoder=encoder,
        infoNCE_tau=args.infoNCE_tau,
        agg_mode=args.agg_mode,
        batch_size=args.train_batch_size, # 128
        use_rl=use_rl,
        rl_config=rl_config,
    )

    if args.parallel:
        model.encoder = torch.nn.DataParallel(model.encoder)
        trainer.encoder = model.encoder.module
        LOGGER.info("using nn.DataParallel")
    
    def collate_fn_batch_encoding_pairwise(batch):
        sent1, sent2 = zip(*batch)
        sent1_toks = tokenizer.batch_encode_plus(
            list(sent1), 
            max_length=args.max_length, 
            padding="max_length", 
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt")
        sent2_toks = tokenizer.batch_encode_plus(
            list(sent2), 
            max_length=args.max_length, 
            padding="max_length", 
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt")
        return sent1_toks, sent2_toks

    train_set = ContrastiveLearningDataset(
        path=args.train_dir,
        tokenizer=tokenizer,
        random_span_mask=args.random_span_mask,
        pairwise=args.pairwise
    )
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=args.train_batch_size,
        shuffle=True,
        # num_workers=16,
        num_workers=0,  # 禁用多进程
        collate_fn=collate_fn_batch_encoding_pairwise,
        drop_last=True
    )

    # mixed precision training 
    if args.amp:
        scaler = GradScaler()
    else:
        scaler = None

    start = time.time()
    step_global = 0
    for epoch in range(1,args.epoch+1):
        LOGGER.info(f"Epoch {epoch}/{args.epoch}")

        # train
        train_loss, step_global = train(args, data_loader=train_loader, model=model, trainer=trainer,
                epoch=epoch, num_epochs=args.epoch,
                scaler=scaler, mirror_bert=mirror_bert, step_global=step_global)
        LOGGER.info(f'loss/train_per_epoch={train_loss}/{epoch}')

        # # 每个epoch结束后打印统计
        # print(f"\n=== Epoch {epoch} 结束 ===")
        # stats = trainer.get_training_stats()
        # print(f"Epoch平均损失: {train_loss:.6f}")
        # print(f"全局平均损失: {stats['avg_loss']:.6f}")
        # if trainer.use_rl:
        #     print(f"全局平均奖励: {stats['avg_reward']:.6f}")
        
        # save model every epoch
        if args.save_checkpoint_all:
            checkpoint_dir = os.path.join(args.output_dir, f"checkpoint_{epoch}")
            if not os.path.exists(checkpoint_dir):
                os.makedirs(checkpoint_dir)
            mirror_bert.save_model(checkpoint_dir)
        
        # save model last epoch
        if epoch == args.epoch:
            mirror_bert.save_model(args.output_dir)
            
    end = time.time()
    training_time = end-start
    training_hour = int(training_time/60/60)
    training_minute = int(training_time/60 % 60)
    training_second = int(training_time % 60)
    LOGGER.info(f"Training Time!{training_hour} hours {training_minute} minutes {training_second} seconds")
    
if __name__ == '__main__':
    args = parse_args()
    main(args)
