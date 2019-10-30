import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as fun
from torch.utils.data import Dataset, DataLoader
from ptmodels.ptmodel import ptmodel
from utilities.binaryfile import *
from utilities.metricutil import roc
from utilities.featureinstance import *
import math, copy, time
import collections
import torch.optim as optim
# from ptmodels.external.bertutils.data_utils.utils import AverageMeter
from ptmodels.external.bertutils.pytorch_pretrained_bert.optimization import BertAdam as Adam, WarmupLinearSchedule
from ptmodels.external.lamboptimizer.lamb import Lamb
from ptmodels.external.bertutils.pytorch_pretrained_bert.modeling import BertLayerNorm, BertEncoder
from ptmodels.external.bertutils.pytorch_pretrained_bert.tokenization import BertTokenizer
from ptmodels.twinbert_simmodel import twinbert_simmodel

l3ginst = l3g('./utilities/l3g.txt')
berttokenizer = BertTokenizer(vocab_file='./utilities/uncased_eng_vocab.tsv')
onehottokenizer = OneHotTokenizer(vocab_file='./utilities/onehot_qk_500k.tsv', truncate_vocab_size = 150000)


def parse_shortphrases_to_triletterfeatures(filename, fpointer, batch_size, l3ginst, onehottokenizer = None, max_idx = -1, max_n_letter = 20, max_n_seq = 12, max_n_seqdoc = 12): # fpointer == -1, means you can randomize
    ret_label = []
    ret_qseq = []
    ret_qmask = []
    ret_kseq = []
    ret_kmask = []
    if onehottokenizer != None:
        ret_onehot_qseq = []
        ret_onehot_kseq = []
    with open(filename, 'r', encoding = 'utf-8') as fp:
        if fpointer == -1 and max_idx != -1:
            fpointer = random.randint(0, max_idx)
            fp.seek(fpointer)
            fp.readline()
        else:
            fp.seek(fpointer)
        
        while True:
            s = fp.readline().strip('\n\r')
            if s == '':
                break
            tokens = s.split('\t')
            if onehottokenizer != None:
                qseq, qmask, onehot_qseq = triletter.fromstringtoidsequence(tokens[1], l3ginst, onehottokenizer.dict, max_n_letter, max_n_seq) # add word index if needed
                kseq, kmask, onehot_kseq = triletter.fromstringtoidsequence(tokens[2], l3ginst, onehottokenizer.dict, max_n_letter, max_n_seqdoc) # add word index if needed
            else:
                qseq, qmask, onehot_qseq = triletter.fromstringtoidsequence(tokens[1], l3ginst, None, max_n_letter, max_n_seq) # add word index if needed
                kseq, kmask, onehot_kseq = triletter.fromstringtoidsequence(tokens[2], l3ginst, None, max_n_letter, max_n_seqdoc) # add word index if needed
            ret_label.append(float(tokens[0]))
            ret_qseq.append(qseq)
            ret_qmask.append(qmask)
            ret_kseq.append(kseq)
            ret_kmask.append(kmask)
            if onehottokenizer != None:
                ret_onehot_qseq.append(onehot_qseq)
                ret_onehot_kseq.append(onehot_kseq)
            if len(ret_label) == batch_size:
                break
    if onehottokenizer != None:
        return np.asarray(ret_label, dtype=np.float), np.asarray(ret_qseq, dtype=np.int64), np.asarray(ret_qmask, dtype=np.int64), np.asarray(ret_onehot_qseq, dtype = np.int64), np.asarray(ret_kseq, dtype=np.int64), np.asarray(ret_kmask, dtype=np.int64), np.asarray(ret_onehot_kseq, dtype = np.int64)
    else:
        return np.asarray(ret_label, dtype=np.float), np.asarray(ret_qseq, dtype=np.int64), np.asarray(ret_qmask, dtype=np.int64), np.asarray(ret_kseq, dtype=np.int64), np.asarray(ret_kmask, dtype=np.int64)

def extract_triletterfeatures_on_indexmap(indexmap, max_n_letter = 20):
    print('extract_triletterfeatures_on_indexmap...')
    ret = []
    for x in indexmap.view(-1):
        token = onehottokenizer.invdict[x.item()]
        seq, mask, onehot = triletter.fromstringtoidsequence(token, l3ginst.dict, None, max_n_letter, 1)
        ret.append(torch.LongTensor(seq))
    m = torch.cat(ret, 0)
    return m.view(indexmap.shape[0], indexmap.shape[1], -1)

def parse_shortphrases_to_wordpiecefeatures(filename, fpointer, batch_size, l3ginst, max_idx = -1):
    ret_label = []
    ret_qseq = []
    ret_qmask = []
    ret_kseq = []
    ret_kmask = []
    with open(filename, 'r', encoding = 'utf-8') as fp:
        if fpointer == -1 and max_idx != -1:
            fpointer = random.randint(0, max_idx)
            fp.seek(fpointer)
            fp.readline()
        else:
            fp.seek(fpointer)
        while True:
            s = fp.readline().strip('\n\r')
            if s == '':
                break
            tokens = s.split('\t')
            qseq = berttokenizer.convert_tokens_to_ids(berttokenizer.tokenize(tokens[1])[0:12])
            qmask = [1] * len(qseq)
            qseq = qseq + [0]*(12-len(qseq))
            qmask = qmask + [0]*(12-len(qmask))

            kseq = berttokenizer.convert_tokens_to_ids(berttokenizer.tokenize(tokens[2])[0:12])
            kmask = [1] * len(kseq)
            kseq = kseq + [0]*(12-len(kseq))
            kmask = kmask + [0]*(12-len(kmask))

            ret_label.append(float(tokens[0]))
            ret_qseq.append(qseq)
            ret_qmask.append(qmask)
            ret_kseq.append(kseq)
            ret_kmask.append(kmask)
            if len(ret_label) == batch_size:
                break

    return np.asarray(ret_label, dtype=np.float), np.asarray(ret_qseq, dtype=np.int64), np.asarray(ret_qmask, dtype=np.int64), np.asarray(ret_kseq, dtype=np.int64), np.asarray(ret_kmask, dtype=np.int64)

class ptmodel_textfileF66E_datapipe(Dataset): # basic, for inference
    fileinfo = []
    batch_offsets = []
    def __init__(self, fileinfo, batch_offsets):
        self.fileinfo = fileinfo
        self.batch_offsets = batch_offsets
    def __len__(self):
        return len(self.batch_offsets)
    def __getitem__(self, i):
        fid = self.batch_offsets[i][0] # switched to textfile list support
        oid = self.batch_offsets[i][1]
        batch = parse_shortphrases_to_wordpiecefeatures(self.fileinfo[0][fid], oid, self.fileinfo[1], l3ginst.dict)
        return {\
            'label':batch[0], \
            'qseq':batch[1], \
            'qmask':batch[2], \
            'kseq': batch[3], \
            'kmask': batch[4]
            }
    def custom_collate(self, batch):
        return batch[0]

class ptmodel_textfileF66D_datapipe(Dataset): # basic, for inference
    fileinfo = []
    batch_offsets = []
    def __init__(self, fileinfo, batch_offsets):
        self.fileinfo = fileinfo
        self.batch_offsets = batch_offsets
    def __len__(self):
        scalar = float(self.fileinfo[2])
        return int(math.floor(len(self.batch_offsets) * scalar))
    def __getitem__(self, i):
        filename = self.fileinfo[0] # switched to textfile list support
        batchsize = self.fileinfo[1]
        max_idx = self.fileinfo[3]
        batch = parse_shortphrases_to_wordpiecefeatures(filename, -1, batchsize, l3ginst.dict, max_idx = max_idx)
        return {\
            'label':batch[0], \
            'qseq':batch[1], \
            'qmask':batch[2], \
            'kseq': batch[3], \
            'kmask': batch[4]
            }
    def custom_collate(self, batch):
        return batch[0]

class ptmodel_textfileF77F_datapipe(Dataset): # basic, for inference
    max_n_letter = 20
    max_n_seqq = 12
    max_n_seqdoc = 12
    fileinfo = []
    batch_offsets = []
    def __init__(self, fileinfo, batch_offsets):
        self.fileinfo = fileinfo
        self.batch_offsets = batch_offsets
    def __len__(self):
        return len(self.batch_offsets)
    def __getitem__(self, i):
        fid = self.batch_offsets[i][0]
        oid = self.batch_offsets[i][1]
        batch = parse_shortphrases_to_triletterfeatures(self.fileinfo[0][fid], oid, self.fileinfo[1], l3ginst.dict, onehottokenizer, -1, self.max_n_letter, self.max_n_seqq, self.max_n_seqdoc)
        return {\
            'label':batch[0], \
            'qseq':batch[1], \
            'qmask':batch[2], \
            'qonehot':batch[3],\
            'kseq': batch[4], \
            'kmask': batch[5],\
            'konehot':batch[6]
            }
    def custom_collate(self, batch):
        return batch[0]

class ptmodel_textfileF77E_datapipe(Dataset): # basic, for inference
    max_n_letter = 20
    max_n_seqq = 12
    max_n_seqdoc = 12
    fileinfo = []
    batch_offsets = []
    def __init__(self, fileinfo, batch_offsets):
        self.fileinfo = fileinfo
        self.batch_offsets = batch_offsets
    def __len__(self):
        return len(self.batch_offsets)
    def __getitem__(self, i):
        fid = self.batch_offsets[i][0] # switched to textfile list support
        oid = self.batch_offsets[i][1]
        batch = parse_shortphrases_to_triletterfeatures(self.fileinfo[0][fid], oid, self.fileinfo[1], l3ginst.dict, None, -1, self.max_n_letter, self.max_n_seqq, self.max_n_seqdoc)
        return {\
            'label':batch[0], \
            'qseq':batch[1], \
            'qmask':batch[2], \
            'kseq': batch[3], \
            'kmask': batch[4]
            }
    def custom_collate(self, batch):
        return batch[0]

class ptmodel_textfileF77D_datapipe(Dataset): # basic, for inference
    max_n_letter = 20
    max_n_seqq = 12
    max_n_seqdoc = 12
    fileinfo = []
    batch_offsets = []
    def __init__(self, fileinfo, batch_offsets):
        self.fileinfo = fileinfo
        self.batch_offsets = batch_offsets
    def __len__(self):
        scalar = float(self.fileinfo[2])
        return int(math.floor(len(self.batch_offsets) * scalar))
    def __getitem__(self, i):
        filename = self.fileinfo[0] # switched to textfile list support
        batchsize = self.fileinfo[1]
        max_idx = self.fileinfo[3]
        batch = parse_shortphrases_to_triletterfeatures(filename, -1, batchsize, l3ginst.dict, None, max_idx, self.max_n_letter, self.max_n_seqq, self.max_n_seqdoc)
        return {\
            'label':batch[0], \
            'qseq':batch[1], \
            'qmask':batch[2], \
            'kseq': batch[3], \
            'kmask': batch[4]
            }
    def custom_collate(self, batch):
        return batch[0]

class ptmodel_binfileF88E_datapipe(Dataset): # basic, for inference
    fileinfo = []
    batch_offsets = []
    def __init__(self, fileinfo, batch_offsets):
        self.fileinfo = fileinfo
        self.batch_offsets = batch_offsets
    def __len__(self):
        return len(self.batch_offsets)
    def __getitem__(self, i):
        fid = self.batch_offsets[i][0]
        oid = self.batch_offsets[i][1]
        batch = binaryfilev3.readbatchfromfile(self.fileinfo[0][fid], self.fileinfo[1][fid], oid)
        return {\
            'qseq':batch[0], \
            'qmask':batch[1], \
            'kseq': batch[2], \
            'kmask': batch[3]
            }
    def custom_collate(self, batch):
        return batch[0]

class ptmodel_binfileF99E_datapipe(Dataset): # for finetune
    fileinfo = []
    batch_offsets = []
    def __init__(self, fileinfo, batch_offsets):
        self.fileinfo = fileinfo
        self.batch_offsets = batch_offsets
    def __len__(self):
        return len(self.batch_offsets)
    def __getitem__(self, i):
        fid = self.batch_offsets[i][0]
        oid = self.batch_offsets[i][1]
        batch = binaryfilev3.readbatchfromfile(self.fileinfo[0][fid], self.fileinfo[1][fid], oid)
        return {\
            'label': batch[0],\
            'qseq':batch[1], \
            'kseq': batch[2], \
            'qmask':batch[3], \
            'kmask': batch[4]
            }
    def custom_collate(self, batch):
        return batch[0]

class ptmodel_shortphrases_bertlite(ptmodel):
    def __init__(self, global_config, as_predictor = False, predict_embedding = False, init_pred_checkpoint = None, load_text_file = False, large_single_text_file = False):
        super(ptmodel_shortphrases_bertlite, self).__init__()
        if global_config['pooler_type'] == 'clspooler':
            if global_config['embedding_type'] == 'triletter':
                self.temp_cls_feature = torch.LongTensor([[2754]*3 + [0]*17]*global_config['batch_size'])
                self.temp_cls_mask = torch.LongTensor([[1]]*global_config['batch_size'])
                global_config['max_seq_len'] = global_config['max_seq_len'] + 1
                global_config['max_seq_len_doc'] = global_config['max_seq_len_doc'] + 1     
            else: # wordpiece embeddings
                self.temp_cls_feature = torch.LongTensor([[102]]*global_config['batch_size'])
                self.temp_cls_mask = torch.LongTensor([[1]]*global_config['batch_size'])
                global_config['max_seq_len'] = global_config['max_seq_len'] + 1
                global_config['max_seq_len_doc'] = global_config['max_seq_len_doc'] + 1
        
        self.load_text_file = load_text_file
        self.large_single_text_file = large_single_text_file
        # pytorch initialization
        self.config = self.ConfigFromDict(global_config)
        self.as_predictor = as_predictor
        self.predict_embedding = predict_embedding # only useful when as_predictor == True

        self.twinbert_simmodel = twinbert_simmodel(global_config, init_pred_checkpoint)
        self.mnetwork = nn.DataParallel(self.twinbert_simmodel) if self.config['multi_gpu_on'] else self.twinbert_simmodel

        if self.as_predictor == False and self.config['mode'] == 'pretrain' and 'mlm' in self.config['pretrain_target']:
            self.qrand = torch.rand(self.config['batch_size'], self.config['max_seq_len'] - (1 if self.config['pooler_type'] == 'clspooler' else 0))
            self.krand = torch.rand(self.config['batch_size'], self.config['max_seq_len_doc'] - (1 if self.config['pooler_type'] == 'clspooler' else 0))
            
            self.qindexmap = torch.randint(0, self.config['target_vocab_size'], [self.config['batch_size'], self.config['max_seq_len'] - (1 if self.config['pooler_type'] == 'clspooler' else 0)])
            self.kindexmap = torch.randint(0, self.config['target_vocab_size'], [self.config['batch_size'], self.config['max_seq_len_doc'] - (1 if self.config['pooler_type'] == 'clspooler' else 0)])
            self.maskid = self.config['maskid']
            if self.config['embedding_type'] == 'triletter': # expand qindexmap and kindexmap to features
                self.qindexmap = extract_triletterfeatures_on_indexmap(self.qindexmap, self.config['triletter_max_letters_in_word'])
                self.kindexmap = extract_triletterfeatures_on_indexmap(self.kindexmap, self.config['triletter_max_letters_in_word'])
                self.maskid = extract_triletterfeatures_on_indexmap(torch.LongTensor([[self.maskid]]), self.config['triletter_max_letters_in_word'])

    def ConfigFromDict(self, global_config):
        config_names = ['embedding_type', 'optimizer', 'pooler_type', 'vocab_size', 'target_vocab_size', 'triletter_max_letters_in_word', 'multi_gpu_on', 'batch_size', 'max_seq_len', 'max_seq_len_doc', 'maskid', 'mode', 'pretrain_target', 'num_mlmlabel_versions', 'learning_rate', 'momentum', 'grad_clipping', 'global_grad_clipping', 'warmup', 'weight_decay']
        config = {}
        for s in config_names:
            if s in global_config:
                config[s] = global_config[s]

        if 'max_seq_len_doc' not in config: # avoid breaking change
            config['max_seq_len_doc'] = config['max_seq_len']

        return config

    def forward(self, x_batch, is_training = True):
        # read input
        # next version: all seq will need to -1, and all seq/mask don't have the cls/sep special markers.
        if 'sparse' in x_batch['qseq'].type(): 
            x_batch['qseq'] = x_batch['qseq'].to_dense()
        if 'sparse' in x_batch['kseq'].type(): 
            x_batch['kseq'] = x_batch['kseq'].to_dense()
        if 'sparse' in x_batch['qmask'].type(): 
            x_batch['qmask'] = x_batch['qmask'].to_dense()
        if 'sparse' in x_batch['kmask'].type(): 
            x_batch['kmask'] = x_batch['kmask'].to_dense()

        qseq = x_batch['qseq'] - (1 if self.config['embedding_type'] == 'triletter' else 0) # sequence starts with cls and ends with sep
        kseq = x_batch['kseq'] - (1 if self.config['embedding_type'] == 'triletter' else 0)
        
        qmask = x_batch['qmask'] # 0-1 attention mask
        kmask = x_batch['kmask']

        if is_training == True and self.as_predictor == False: # if it is training stage or it is called in dataparallel when predicting (where you cannot call forward directly)
            if self.config['mode'] == 'finetune': # when you do similarity finetuning
                qinf_label = x_batch['label']
                kinf_label = None
            elif self.config['mode'] == 'pretrain': # when you do pre-train
                if 'mlm' in self.config['pretrain_target']:
                    if self.config['embedding_type'] == 'triletter':
                        if 'sparse' in x_batch['qonehot'].type(): 
                            x_batch['qonehot'] = x_batch['qonehot'].to_dense()
                        if 'sparse' in x_batch['konehot'].type(): 
                            x_batch['konehot'] = x_batch['konehot'].to_dense()
                        qonehot = x_batch['qonehot'] # 0 should represents unknown
                        konehot = x_batch['konehot']
                        qseq, qmask, qinf_label, kseq, kmask, kinf_label = self.random_masking_triletter(qseq, qmask, qonehot, kseq, kmask, konehot, self.maskid) # 1
                    else:
                        qseq, qmask, qinf_label, kseq, kmask, kinf_label = self.random_masking(qseq, qmask, qseq, kseq, kmask, kseq, self.maskid) # 103
                else:
                    qinf_label = None
                    kinf_label = None
        else: # when you do simply similarity inference
            qinf_label = None
            kinf_label = None

        if self.config['pooler_type'] == 'clspooler':
            qseq = torch.cat([self.temp_cls_feature.to(qseq.device)[0:qseq.shape[0], :], qseq], dim=1)
            kseq = torch.cat([self.temp_cls_feature.to(kseq.device)[0:kseq.shape[0], :], kseq], dim=1)	
            qmask = torch.cat([self.temp_cls_mask.to(qmask.device)[0:qmask.shape[0], :], qmask], dim=1)
            kmask = torch.cat([self.temp_cls_mask.to(kmask.device)[0:kmask.shape[0], :], kmask], dim=1)
            if is_training == True and self.as_predictor == False and self.config['mode'] == 'pretrain' and 'mlm' in self.config['pretrain_target']:
                qinf_label = torch.cat([-self.temp_cls_mask.to(qinf_label.device)[0:qinf_label.shape[0], :], qinf_label], dim=1)
                kinf_label = torch.cat([-self.temp_cls_mask.to(kinf_label.device)[0:kinf_label.shape[0], :], kinf_label], dim=1)
        # do inference/build random negatives and do inference
        y_batch = self.mnetwork(qseq, qmask, kseq, kmask, qinf_label, kinf_label, is_training and self.as_predictor == False, self.predict_embedding) # this only means that is_training itself is not enough, because when it is called in dataparallel, is_training == True but we don't need it.
        return y_batch

    def random_masking(self, qseq, qmask, qtarget, kseq, kmask, ktarget, maskid):
        # to 3 dimensions first
        true_length_q = self.config['max_seq_len'] - (1 if self.config['pooler_type'] == 'clspooler' else 0)
        true_length_k = self.config['max_seq_len_doc'] - (1 if self.config['pooler_type'] == 'clspooler' else 0)
        qseq = qseq.view(qseq.shape[0], true_length_q, -1)
        kseq = kseq.view(kseq.shape[0], true_length_k, -1)
        qinf_label = qtarget.clone()
        qinf_label[(self.qrand > 0.1)] = -1
        qinf_label[qmask == 0] = -1
        qseq[(self.qrand <= 0.8 * 0.1)*(qmask > 0),:] = maskid # hard coded 103 as the mask index (80%)
        qseq[(self.qrand > 0.8 * 0.1) * (self.qrand <= 0.9 * 0.1)*(qmask > 0),:] = self.qindexmap[(self.qrand > 0.8 * 0.1) * (self.qrand <= 0.9 * 0.1)*(qmask > 0)].unsqueeze(1).type(qseq.dtype) # random index (10%)
        kinf_label = ktarget.clone()
        kinf_label[(self.krand > 0.1)] = -1
        kinf_label[kmask == 0] = -1
        kseq[(self.krand <= 0.8 * 0.1)*(kmask > 0),:] = maskid # hard coded 103 as the mask index (80%)
        kseq[(self.krand > 0.8 * 0.1) * (self.krand <= 0.9 * 0.1)*(kmask > 0),:] = self.kindexmap[(self.krand > 0.8 * 0.1) * (self.krand <= 0.9 * 0.1)*(kmask > 0)].unsqueeze(1).type(kseq.dtype) # random index (10%)
        # the above part is wierd when using triletter, do we need random input?
        qseq = qseq.view(qseq.shape[0], -1)
        kseq = kseq.view(kseq.shape[0], -1)
        return qseq, qmask[:,0:true_length_q], qinf_label[:,0:true_length_q], kseq, kmask[:,0:true_length_k], kinf_label[:,0:true_length_k]

    def random_masking_triletter(self, qseq, qmask, qtarget, kseq, kmask, ktarget, maskid):
        # to 3 dimensions first
        true_length_q = self.config['max_seq_len'] - (1 if self.config['pooler_type'] == 'clspooler' else 0)
        true_length_k = self.config['max_seq_len_doc'] - (1 if self.config['pooler_type'] == 'clspooler' else 0)
        qseq = qseq.view(qseq.shape[0], true_length_q, -1)
        kseq = kseq.view(kseq.shape[0], true_length_k, -1)
        qinf_label = qtarget.clone()
        qinf_label[(self.qrand > 0.1)] = -1
        qinf_label[qmask == 0] = -1
        qseq[(self.qrand <= 0.8 * 0.1)*(qmask > 0),:] = maskid.to(qinf_label.device) # hard coded 103 as the mask index (80%)
        qseq[(self.qrand > 0.8 * 0.1) * (self.qrand <= 0.9 * 0.1)*(qmask > 0),:] = self.qindexmap[(self.qrand > 0.8 * 0.1) * (self.qrand <= 0.9 * 0.1)*(qmask > 0),:].to(qinf_label.device) # random index (10%)
        #qseq[(self.qrand <= 0.9 * 0.1)*(qmask > 0),:] = torch.randint(0, self.config['triletter_max_letters_in_word'], [1, 1, self.config['triletter_max_letters_in_word']]).to(qinf_label.device)
        kinf_label = ktarget.clone()
        kinf_label[(self.krand > 0.1)] = -1
        kinf_label[kmask == 0] = -1
        kseq[(self.krand <= 0.8 * 0.1)*(kmask > 0),:] = maskid.to(kinf_label.device) # hard coded 103 as the mask index (80%)
        kseq[(self.krand > 0.8 * 0.1) * (self.krand <= 0.9 * 0.1)*(kmask > 0),:] = self.kindexmap[(self.krand > 0.8 * 0.1) * (self.krand <= 0.9 * 0.1)*(kmask > 0),:].to(kinf_label.device) # random index (10%)
        #kseq[(self.krand <= 0.9 * 0.1)*(kmask > 0),:] = torch.randint(0, self.config['triletter_max_letters_in_word'], [1, 1, self.config['triletter_max_letters_in_word']]).to(kinf_label.device)
        # the above part is wierd when using triletter, do we need random input?
        qseq = qseq.view(qseq.shape[0], -1)
        kseq = kseq.view(kseq.shape[0], -1)
        return qseq, qmask[:,0:true_length_q], qinf_label[:,0:true_length_q], kseq, kmask[:,0:true_length_k], kinf_label[:,0:true_length_k]

    def gradient_manipulation(self):
         if self.config['global_grad_clipping'] > 0:
             torch.nn.utils.clip_grad_norm_(self.parameters(), self.config['global_grad_clipping'])
         if self.enable_fp16:
            # modify learning rate with special warm up BERT uses
            # if args.fp16 is False, BertAdam is used that handles this automatically
            lr_this_step = self.config['learning_rate'] * self.warmup_linear.get_lr(self.global_step, self.warmup_ratio)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr_this_step
            self.global_step = self.global_step + 1
         return

    def bind_datapipe(self):
        if self.config['mode'] == 'finetune' or self.config['mode'] == 'pretrain':
            if self.load_text_file:
                if self.config['embedding_type'] == 'triletter':
                    if self.config['mode'] == 'pretrain' and 'mlm' in self.config['pretrain_target'] and self.as_predictor == False: 
                        # if it is mlm pretrain and uses triletter as raw feature, we need onehot token as inf_label
                        ptmodel_textfileF77F_datapipe.max_n_letter = self.config['triletter_max_letters_in_word']
                        ptmodel_textfileF77F_datapipe.max_n_seqq = self.config['max_seq_len']
                        ptmodel_textfileF77F_datapipe.max_n_seqdoc = self.config['max_seq_len_doc']
                        return ptmodel_textfileF77F_datapipe
                    else: # finetune and pretrain without mlm
                        if self.large_single_text_file:
                            ptmodel_textfileF77D_datapipe.max_n_letter = self.config['triletter_max_letters_in_word']
                            ptmodel_textfileF77D_datapipe.max_n_seqq = self.config['max_seq_len']
                            ptmodel_textfileF77D_datapipe.max_n_seqdoc = self.config['max_seq_len_doc']
                            return ptmodel_textfileF77D_datapipe
                        else:
                            ptmodel_textfileF77E_datapipe.max_n_letter = self.config['triletter_max_letters_in_word']
                            ptmodel_textfileF77E_datapipe.max_n_seqq = self.config['max_seq_len']
                            ptmodel_textfileF77E_datapipe.max_n_seqdoc = self.config['max_seq_len_doc']
                            return ptmodel_textfileF77E_datapipe
                else:
                    if self.large_single_text_file:
                        return ptmodel_textfileF66D_datapipe
                    else:
                        return ptmodel_textfileF66E_datapipe
            else:
                return ptmodel_binfileF99E_datapipe
        else:
            return ptmodel_binfileF88E_datapipe

    def totorchtensor(self, x_batch, cuda_id, non_blocking = False):
        ret = {}
        if self.load_text_file == False:
            for f in x_batch:
                if f == 'label':
                    ret[f] = densefeature.pretensor2torchtensor(x_batch[f]).type('torch.FloatTensor')
                    ret[f] = ret[f].cuda(cuda_id, non_blocking = non_blocking) if cuda_id >= 0 else ret[f]
                elif 'seq' in f or 'mask' in f or 'mlmlabel' in f or 'onehot' in f:
                    ret[f] = idsequence.pretensor2torchtensor(x_batch[f])
                    ret[f] = ret[f].cuda(cuda_id, non_blocking = non_blocking) if cuda_id >= 0 else ret[f]
                else:
                    print('unrecognized feature name.')
        else:
            for f in x_batch:
                if f == 'label':
                    ret[f] = torch.FloatTensor(x_batch[f])
                    ret[f] = ret[f].cuda(cuda_id, non_blocking = non_blocking) if cuda_id >= 0 else ret[f]
                elif 'seq' in f or 'mask' in f or 'mlmlabel' in f or 'onehot' in f:
                    ret[f] = torch.LongTensor(x_batch[f])
                    ret[f] = ret[f].cuda(cuda_id, non_blocking = non_blocking) if cuda_id >= 0 else ret[f]
                else:
                    print('unrecognized feature name.')
        return ret

    def loss(self, y_batch, x_batch, return_split_loss = False): # please take care of the cuda switch logic
        if self.config['mode'] == 'pretrain':
            if self.config['pretrain_target'] == 'nsp':
                y_batch = y_batch.view(-1, 2).sum(dim=0)
                if return_split_loss:
                    loss = [y_batch[0] / y_batch[1]]
                else:
                    loss = y_batch[0] / y_batch[1]
            elif self.config['pretrain_target'] == 'mlm':
                y_batch = y_batch.view(-1, 4).sum(dim=0)
                if return_split_loss:
                    loss = [(y_batch[0] / y_batch[2] + y_batch[1] / y_batch[3])/2]
                else:
                    loss = (y_batch[0] / y_batch[2] + y_batch[1] / y_batch[3])/2
            elif self.config['pretrain_target'] == 'nsp+mlm' or self.config['pretrain_target'] == 'mlm+nsp':
                y_batch = y_batch.view(-1, 6).sum(dim=0)
                if return_split_loss:
                    loss = y_batch[0] / y_batch[1], (y_batch[2] / y_batch[4] + y_batch[3] / y_batch[5])/2
                else:
                    loss = y_batch[0] / y_batch[1] + (y_batch[2] / y_batch[4] + y_batch[3] / y_batch[5])/2
        elif self.config['mode'] == 'finetune':
            if return_split_loss:
                loss = [y_batch.mean()]
            else:
                loss = y_batch.mean()
        return loss
        
    def metric(self, y_batches, t_batches): # please take care of the cuda switch logic
        ys = torch.cat(y_batches, 0).unsqueeze(1)
        ts = torch.unsqueeze(torch.cat(t_batches, 0), 1).type(ys.dtype)
        yts = torch.cat((ys, ts), 1)
        # ROC, binary
        scoreid = 0
        targetid = 1
        yts_cpu = yts.float().cpu()
        roc_auc = roc(yts_cpu[:, targetid], yts_cpu[:, scoreid])
        return roc_auc

    def customized_init(self, train_data = None, train_labels = None, validation_data = None, validation_labels = None, num_epochs = None, minibatch_size = None):
        # this function is to enable usage of some training parameters in different components, e.g., optimizer can use n_epoches and mini_batch size 
        self.num_train_batches_archive = len(train_labels)
        self.num_epochs_archive = num_epochs
        self.minibatch_size_archive = minibatch_size
        
        if self.as_predictor == False and self.config['mode'] == 'pretrain' and 'mlm' in self.config['pretrain_target']:
            self.qrand = self.qrand.to(self.device)
            self.krand = self.krand.to(self.device)
            self.qindexmap = self.qindexmap.to(self.device)
            self.kindexmap = self.kindexmap.to(self.device)
        return
    def optimizer_fp16(self):
        self.global_step = 1
        return self.optimizer(True)

    def optimizer(self, enable_fp16 = False):
        self.enable_fp16 = enable_fp16
        optimizer_parameters = [
            {'params': [p for n, p in self.named_parameters() if ('LayerNorm.weight' not in n and 'LayerNorm.bias' not in n)], 'weight_decay': 0.01},
            {'params': [p for n, p in self.named_parameters() if ('LayerNorm.weight' in n or 'LayerNorm.bias' in n)], 'weight_decay': 0.0}
            ]
        total_batches = self.num_train_batches_archive * self.num_epochs_archive
        if 'target_warmup_step' in self.config:
            target_warmup_step = self.config['target_warmup_step']
            self.warmup_ratio = target_warmup_step / total_batches
        else:
            self.warmup_ratio = self.config['warmup']
        print('warmup_ratio = {w}'.format(w = self.warmup_ratio))
        # note that adamax are modified based on the BERT code
        # switch all optimizers

        error_when_import_fp16optimizer = False
        if enable_fp16:
            if self.config['optimizer'] == 'lamb':
                from ptmodels.external.lamboptimizer.lamb_fp16 import BertLAMB as Lamb
                optimizer = Lamb(optimizer_parameters, lr=self.config['learning_rate'], warmup = self.warmup_ratio, t_total = total_batches)
            else:
                from apex.optimizers import FP16_Optimizer
                from apex.optimizers import FusedAdam
                optimizer = FusedAdam(optimizer_parameters,
	                                  lr=self.config['learning_rate'],
	                                  bias_correction=False,
	                                  max_grad_norm=self.config['grad_clipping'])
                optimizer = FP16_Optimizer(optimizer, dynamic_loss_scale=True)
                self.warmup_linear = WarmupLinearSchedule(warmup=self.warmup_ratio, t_total=total_batches)
        else:
            if self.config['optimizer'] == 'sgd':
                optimizer = optim.SGD(optimizer_parameters, self.config['learning_rate'], momentum = self.config['momentum'], weight_decay=self.config['weight_decay'])

            elif self.config['optimizer'] == 'adamax':
                optimizer = Adamax(optimizer_parameters, self.config['learning_rate'], warmup=self.warmup_ratio, t_total=total_batches, max_grad_norm=self.config['grad_clipping'])
            elif self.config['optimizer'] == 'adadelta':
                optimizer = optim.Adadelta(optimizer_parameters, self.config['learning_rate'], rho=0.95)
            elif self.config['optimizer'] == 'adam':
                optimizer = Adam(optimizer_parameters, lr=self.config['learning_rate'], warmup=self.warmup_ratio, t_total=total_batches, max_grad_norm=self.config['grad_clipping'])
            elif self.config['optimizer'] == 'lamb':
                optimizer = Lamb(optimizer_parameters, lr=self.config['learning_rate'], weight_decay=self.config['weight_decay'], betas=(.9, .999), warmup = self.warmup_ratio, t_total = total_batches)
            else:
                raise RuntimeError('Unsupported optimizer: %s' % self.config['optimizer'])
        print('optimizer: ' + self.config['optimizer'])
        print('learning rate: ' + str(self.config['learning_rate']))
        print('warmup ratio: ' + str(self.warmup_ratio))
        print('total steps: ' + str(total_batches))
        self.optimizer = optimizer
        return optimizer

    def build_metric_pipes(self, train_data, train_labels, validation_data, validation_labels, logging_sample_rate):
        train_subset_indicator = np.arange(len(train_labels))
        np.random.shuffle(train_subset_indicator)
        train_subset_indicator = train_subset_indicator[0:int(np.floor(len(train_labels)*logging_sample_rate[0]))]
        val_subset_indicator = np.arange(len(validation_labels))
        np.random.shuffle(val_subset_indicator)
        val_subset_indicator = val_subset_indicator[0:int(np.floor(len(validation_labels)*logging_sample_rate[1]))]

        train_data_subset = train_data
        train_labels_subset = [train_labels[i] for i in train_subset_indicator]
        validation_data_subset = validation_data
        validation_labels_subset = [validation_labels[i] for i in val_subset_indicator]

        train_metric_pipe = self.datapipe(train_data_subset, train_labels_subset)
        val_metric_pipe = self.datapipe(validation_data_subset, validation_labels_subset)
        
        return train_metric_pipe, val_metric_pipe

    def dosomething_every_n_mins(self, anything_timeinterval_mins, cuda_id, params = []):
        if self.as_predictor == False and self.config['mode'] == 'pretrain' and 'mlm' in self.config['pretrain_target']:
            print('recreate the random map every {n} mins.'.format(n=anything_timeinterval_mins))
            self.qrand = torch.rand(self.config['batch_size'], self.config['max_seq_len'] - (1 if self.config['pooler_type'] == 'clspooler' else 0)).to(self.qrand.device)
            self.krand = torch.rand(self.config['batch_size'], self.config['max_seq_len'] - (1 if self.config['pooler_type'] == 'clspooler' else 0)).to(self.krand.device)
            self.qindexmap = torch.randint(0, self.config['vocab_size'], [self.config['batch_size'], self.config['max_seq_len'] - (1 if self.config['pooler_type'] == 'clspooler' else 0)]).to(self.qindexmap.device)
            self.kindexmap = torch.randint(0, self.config['vocab_size'], [self.config['batch_size'], self.config['max_seq_len'] - (1 if self.config['pooler_type'] == 'clspooler' else 0)]).to(self.kindexmap.device)
            self.maskid = self.config['maskid']
            if self.config['embedding_type'] == 'triletter': # expand qindexmap and kindexmap to features
                self.qindexmap = extract_triletterfeatures_on_indexmap(self.qindexmap, self.config['triletter_max_letters_in_word']).to(self.qindexmap.device)
                self.kindexmap = extract_triletterfeatures_on_indexmap(self.kindexmap, self.config['triletter_max_letters_in_word']).to(self.kindexmap.device)
                self.maskid = extract_triletterfeatures_on_indexmap(torch.LongTensor([[self.maskid]]), self.config['triletter_max_letters_in_word']).to(self.qindexmap.device)
        # self.dosomething_every_n_mins(anything_timeinterval_min, cuda_id, [val_metric_dataloader])
        torch.save(self.state_dict(), self.create_checkpoint(self.save_path, None))
        # evaluate and print something in every epoch
        with torch.no_grad():
            self.eval()
            val_metric = self.overall_metric(params[0], cuda_id)
            localtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            self.print('checkpoint at {t}: validation metric_total={vl}\n'.format(t = localtime, vl = val_metric))
            self.train()
        return

    def overall_metric(self, dataloader, cuda_id): # need this function to be redefined inside cdssm so that it is using forward with is_training=False
        yts = []
        y_batches = []
        t_batches = []
        pre_x_batch = None
        
        return_loss = False
        if self.config['mode'] == 'pretrain':
            return_loss = True # in future, nsp and mlm will all return loss when doing validation, it's a better and easier way to observe the training process than using the rel data.
        for i_batch, x_batch in enumerate(dataloader):
            x_batch = self.totorchtensor(x_batch, cuda_id, pre_x_batch != None)
            if pre_x_batch != None:
                y_batch = self.forward(pre_x_batch, return_loss)
                y_batches.append(y_batch)
                if return_loss == False:
                    t_batches.append(pre_x_batch['label'])
            pre_x_batch = x_batch
        if pre_x_batch != None:
            y_batch = self.forward(pre_x_batch, return_loss)
            y_batches.append(y_batch)
            if return_loss == False:
                t_batches.append(pre_x_batch['label'])
        if return_loss == False:
            return '%.6f'%(self.metric(y_batches, t_batches)) # total_metric/
        else:
            return ['%.6f'%x.item() for x in (self.loss(torch.stack(y_batches, dim = 0), x_batch, True))]

    def fix_fp16(self):
        def fix_fp16_repeat(module):
            if isinstance(module, (BertLayerNorm)):
                module.float()
        self.apply(fix_fp16_repeat)
        return

    @classmethod
    def init_config_from_file(cls, filename):
        ret = {}
        with open(filename, 'r', encoding='utf-8') as fp:
            while True:
                line = fp.readline().strip('\n\r')
                if line == '':
                    break
                tokens = line.split('\t')
                name = tokens[0].split(':')[0]
                type = tokens[0].split(':')[1]
                val = tokens[1]

                if type == 'str':
                    ret[name] = val
                elif type == 'int':
                    ret[name] = int(val)
                elif type == 'float':
                    ret[name] = float(val)
                elif type == 'bool':
                    ret[name] = (val == 'True')
                else:
                    print('unrecognized config: ' + line)
        return ret