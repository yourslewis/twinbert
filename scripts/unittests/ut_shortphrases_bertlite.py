import argparse
import os
import sys
import random
import numpy as np
import torch
from pprint import pprint
from datasets.shortphrases import shortphrases
from ptmodels.ptmodel_shortphrases_bertlite import ptmodel_shortphrases_bertlite as tmodel

def model_config(parser):
    parser.add_argument('--hidden_size', type=int, default=512)#
    parser.add_argument('--embedding_intermediate_dim', type=int, default=128)
    parser.add_argument('--num_hidden_layers', type=int, default=6)#
    parser.add_argument('--num_attention_heads', type=int, default=8)#
    parser.add_argument('--intermediate_size', type=int, default=512)#
    parser.add_argument('--max_position_embeddings', type=int, default=512)#
    parser.add_argument('--type_vocab_size', type=int, default=2)
    parser.add_argument('--hidden_dropout_prob', type=float, default=0.1)
    parser.add_argument('--attention_probs_dropout_prob', type=float, default=0.1)
    parser.add_argument('--initializer_range', type=float, default=0.02)
    parser.add_argument('--hidden_act', type=str, default='gelu')
    parser.add_argument('--pooler_type', type=str, default='weightpooler')
    parser.add_argument('--sim_type', type=str, default='feedforward')
    parser.add_argument('--use_two_bert', type=bool, default=True)
    parser.add_argument('--vocab_size', type=int, default=49292) # 30522 # 49292
    parser.add_argument('--target_vocab_size', type=int, default=150000) # 500003, always change the setting in model as well
    parser.add_argument('--embedding_type', type=str, default='triletter')
    parser.add_argument('--triletter_max_letters_in_word', type=int, default=20)
    parser.add_argument('--selfattention_sim_num_layers', type=int, default=2)
    parser.add_argument('--quantization_side', type=str, default='right')
    parser.add_argument('--tanh_pooler', type=bool, default=True)
    parser.add_argument('--downscale', type=int, default=256)
    parser.add_argument('--label_calibrated', type=bool, default=True)
    
    return parser

def data_config(parser):
    parser.add_argument('--max_seq_len', type=int, default=12)
    parser.add_argument('--max_seq_len_doc', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--maskid', type=int, default=1)
    parser.add_argument('--num_mlmlabel_versions', type=int, default=4)
    parser.add_argument('--init_checkpoint', default='mt_dnn/bert_model_base.pt', required=False, type=str)
    parser.add_argument('--data_dir', '--inputDirectory', '--datadir', '--dataDir', required=False, type=str)
    parser.add_argument('--output_dir', '--outputDirectory', '--modeldir', '--modelDir', required=False, type=str)
    parser.add_argument('--log_dir', '--logDirectory', '--logdir', '--logDir', required=False, type=str)    
    parser.add_argument('--pre_dir', '--phillyDirectory', required=False, type=str)  
    return parser

def train_config(parser):
    parser.add_argument('--multi_gpu_on', type=bool, default=True)   
    parser.add_argument('--mode', type=str, default='finetune')
    parser.add_argument('--pretrain_target', type=str, default='nsp')
    parser.add_argument('--random_negative', type=int, default=64)
    parser.add_argument('--nsp_gamma', type=float, default=13)
    parser.add_argument('--grad_clipping', type=float, default=0)
    parser.add_argument('--global_grad_clipping', type=float, default=1.0)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--warmup', type=float, default=0.0002)
    parser.add_argument('--optimizer', type=str, default='adam')
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--gpu', type=int, default=0) # to be compatible with philly, no use
    
    return parser
parser = argparse.ArgumentParser()
parser = data_config(parser)
parser = model_config(parser)
parser = train_config(parser)
args = parser.parse_args()

pprint(args)

sys.path.append('/var/storage/shared/ipgadsvc/wenhlu/apex/cuda10_pytorch101/site-packages/') # to import apex from here

if __name__ == '__main__':
    # fix seed for debugging
    #torch.manual_seed(0)
    #random.seed(0)
    opt = vars(args)

    args.data_dir = 'e:/datasets/shortphrases/'
    args.output_dir = 'e:/datasets/shortphrases/models/'
    args.log_dir = 'e:/datasets/shortphrases/log'
    shphdataset = shortphrases(load_via = 'textfilelist', dataset_path = args.data_dir + '/', train_file_name = 'train.geminet.text', validation_file_name = 'train.geminet.text', batch_size = args.batch_size)
    dict_data, validation_indicators = shphdataset.load(customized_preprocessing = False, validation_type = 'no validation set')
    
    model = tmodel(global_config = opt, load_text_file = True)
    model.learn(dict_data['train_data'], dict_data['train_labels'], dict_data['test_data'], dict_data['test_labels'],
                pick_up_from_checkpoint = False,
                drop_last_training = True,
                profiling = False,
                enable_fp16 = False,
                save_path = args.output_dir + '/',
                log_path = args.log_dir + '/',
                anything_timeinterval_min = 1,
                device = 'cpu',
                num_epochs = 10,
                minibatch_size = 1,
                num_cpu_workers = 0,
                logging_sample_rate = [0.01, 1])

