import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as fun
from torch.utils.data import Dataset, DataLoader
from ptmodels.ptmodel import ptmodel
from utilities.binaryfile import *
from utilities.metricutil import roc
from utilities.featureinstance import *
from ptmodels.ptmodel_shortphrases_cdssm import ptmodel_shortphrases_cdssm
from ptmodels.ptmodel_shortphrases_bertpretrain import ptmodel_shortphrases_bertpretrain
from ptmodels.ptmodel_shortphrases_bertlite import ptmodel_shortphrases_bertlite
from ptmodels.external.bertutils.pytorch_pretrained_bert.modeling import BertConfig
from ptmodels.external.bertutils.pytorch_pretrained_bert import BertAdam as Adam
from ptmodels.external.bertutils.pytorch_pretrained_bert.tokenization import BertTokenizer
import pickle

berttokenizer = BertTokenizer(vocab_file='./utilities/uncased_eng_vocab.tsv')
def parse_shortphrases_to_wordpiecefeatures(filename, fpointer, batch_size):
    ret_label = []
    ret_seq = []
    ret_mask = []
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

            kseq = berttokenizer.convert_tokens_to_ids(berttokenizer.tokenize(tokens[2])[0:12])
            kmask = [2] * len(kseq)

            seq = [101] + qseq + [102] + kseq + [102]
            mask = [1] + qmask + [1] + kmask + [2]

            
            seq = seq + [0]*(30-len(seq))
            mask = mask + [0]*(30-len(mask))

            ret_label.append(float(tokens[0]))
            ret_seq.append(seq)
            ret_mask.append(mask)
            if len(ret_label) == batch_size:
                break

    return np.asarray(ret_label, dtype=np.float), np.asarray(ret_seq, dtype=np.int64), np.asarray(ret_mask, dtype=np.int64)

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
        batch = parse_shortphrases_to_wordpiecefeatures(self.fileinfo[0][fid], oid, self.fileinfo[1])
        return {\
            'label':batch[0], \
            'seq':batch[1], \
            'sentmask':batch[2]
            }
    def custom_collate(self, batch):
        return batch[0]

class ptmodel_shortphrases_bertbasedfinetunedsimmodel(ptmodel):
    training_flavor = 'binaryclassification'
    """this model predicts similarity score between a pair of phrases"""
    #device = torch.device("cpu")
    def __init__(self, bert_init = None, bert_config = None, bert_flag = None, bert_predict_two_embeddings = False, \
        optimizer = 'adam', lr = 1e-4, warmup_ratio = 0.00625, batch_size = 1024):
        super(ptmodel_shortphrases_bertbasedfinetunedsimmodel, self).__init__()
        self.optimizertype = optimizer
        self.lr = lr
        self.warmup_ratio = warmup_ratio
        # bert
        self.bert_flag = bert_flag # None means no bert signal, True means heavybert, False means litebert
        self.switch_to_triletter = False
        self.bert_predict_two_embeddings = bert_predict_two_embeddings

        if bert_flag == True:
            opt = ptmodel_shortphrases_bertpretrain.init_config_from_file(bert_config)
            opt['batch_size'] = batch_size
            if opt['embedding_type'] == 'triletter':
                self.switch_to_triletter = True
            if bert_init == True:
                self.bert = ptmodel_shortphrases_bertpretrain(opt, as_predictor = True, init_pred_checkpoint = None) # now default parameters should work for this model
            else:
                self.bert = ptmodel_shortphrases_bertpretrain(opt, as_predictor = True, init_pred_checkpoint = bert_init) # now default parameters should work for this model

            if bert_predict_two_embeddings:
                self.clslist = torch.LongTensor([[101]]*batch_size)
                self.clsmask = torch.LongTensor([[1]]*batch_size)

        # bertlite
        elif bert_flag == False:
            opt = ptmodel_shortphrases_bertlite.init_config_from_file(bert_config)
            opt['batch_size'] = batch_size
            if opt['embedding_type'] == 'triletter':
                self.switch_to_triletter = True
            self.bert = ptmodel_shortphrases_bertlite(global_config = opt, as_predictor = True, predict_embedding = bert_predict_two_embeddings, init_pred_checkpoint = None)
            if bert_init is not True:
                self.print('load bertlite of deepwide model from {loc}'.format(loc = bert_init))
                state_dict = torch.load(bert_init, map_location='cpu')
                self.bert.load_state_dict(state_dict)

        # deep feedforwards
        additional_dim = 0
        if bert_flag == True:
            if bert_predict_two_embeddings:
                additional_dim = opt['hidden_size'] * 2
            else:
                additional_dim = opt['hidden_size']
        elif bert_flag == False:
            if bert_predict_two_embeddings:
                additional_dim = opt['hidden_size'] * 2
            else:
                additional_dim = 1
        self.proj = nn.Linear(additional_dim, 1) 
        return

    def bind_datapipe(self):
        return ptmodel_textfileF66E_datapipe

    def forward(self, x_batch):
        if self.bert_flag == True:
            if self.bert_predict_two_embeddings:
                x_batch['seq'] = torch.cat([self.clslist.to(x_batch['qseq'].device), x_batch['qseq'].to_dense()], dim=1)
                x_batch['sentmask'] = torch.cat([self.clsmask.to(x_batch['qmask'].device), x_batch['qmask'].to_dense()], dim=1)
                (qtermtensors, qclstensor) = self.bert(x_batch)
                x_batch['seq'] = torch.cat([self.clslist.to(x_batch['kseq'].device), x_batch['kseq'].to_dense()], dim=1)
                x_batch['sentmask'] = torch.cat([self.clsmask.to(x_batch['kmask'].device), x_batch['kmask'].to_dense()], dim=1)
                (ktermtensors, kclstensor) = self.bert(x_batch)
                bert_signal = torch.cat([qclstensor, kclstensor], dim = 1)
            else:
                (termtensors, bert_signal, new_mask) = self.bert(x_batch) # requires seq and sentmask

        elif self.bert_flag == False: # override data if needed
            if not self.bert_predict_two_embeddings:
                bert_signal = self.bert(x_batch).view(-1, 1)
            else:
                bert_signal = self.bert(x_batch)
        
        stackedfeatures = bert_signal.view(-1, self.proj.weight.shape[1])
        y_batch = self.proj(stackedfeatures)

        return torch.sigmoid(y_batch.view(-1, 1))

    def cuda_rest(self, cuda_id):
        return

    def totorchtensor(self, x_batch, cuda_id, non_blocking = False):
        #torch.cuda.empty_cache()
        ret = {}
        for f in x_batch:
            if (f == 'label'):
                ret[f] = torch.FloatTensor(x_batch[f])
                ret[f] = ret[f].cuda(cuda_id, non_blocking = non_blocking) if cuda_id >= 0 else ret[f]
            elif f == 'seq' or f == 'sentmask' or f == 'qseq' or f == 'kseq' or f == 'qmask' or f == 'kmask' or f == 'qseqtri' or f == 'kseqtri' or f == 'qmasktri' or f == 'kmasktri': # you should know the max_len of this data.
                ret[f] = torch.LongTensor(x_batch[f])
                ret[f] = ret[f].cuda(cuda_id, non_blocking = non_blocking) if cuda_id >= 0 else ret[f]
            else:
                self.print('unrecognized feature name.')
        if self.switch_to_triletter:
            ret['qseq'] = ret['qseqtri']
            ret['kseq'] = ret['kseqtri']
            ret['qmask'] = ret['qmasktri']
            ret['kmask'] = ret['kmasktri']
        return ret

    def loss(self, y_batch, x_batch): # please take care of the cuda switch logic
        #print(self.fusion.weight)
        target = x_batch['label'].type(torch.float)
        target0 = torch.sign(target)
        return nn.BCELoss()(y_batch[:,0].squeeze(), target0)

    def metric(self, y_batches, t_batches): # please take care of the cuda switch logic
        ys = torch.cat(y_batches, 0)
        ts = torch.unsqueeze(torch.cat(t_batches, 0), 1)
        yts = torch.cat((ys, ts), 1)
        # ROC, binary
        scoreid = 0
        targetid = -1
        yts_cpu = yts.cpu()
        roc_auc = roc(yts_cpu[:, targetid], yts_cpu[:, scoreid])
        return roc_auc

    def customized_init(self, train_data = None, train_labels = None, validation_data = None, validation_labels = None, 
                        num_epochs = None, minibatch_size = None):
        # this function is to enable usage of some training parameters in different components, e.g., optimizer can use n_epoches and mini_batch size 
        self.num_train_batches_archive = len(train_labels)
        self.num_epochs_archive = num_epochs
        self.minibatch_size_archive = minibatch_size
        return

    def optimizer(self):
        if self.optimizertype == 'adam':
            optimizer_parameters = [
                {'params': [p for n, p in self.named_parameters() if ('LayerNorm.weight' not in n and 'LayerNorm.bias' not in n)], 'weight_decay': 0.01},
                {'params': [p for n, p in self.named_parameters() if ('LayerNorm.weight' in n or 'LayerNorm.bias' in n)], 'weight_decay': 0.0}
                ]
            total_batches = self.num_train_batches_archive * self.num_epochs_archive
            return Adam(optimizer_parameters, lr=self.lr, warmup=self.warmup_ratio, t_total=total_batches, max_grad_norm=1)
        else:# self.optimizer == 'sgd':
            opt_params = self.parameters()
            momentum = 0.9
            return torch.optim.SGD(opt_params, lr=self.lr, momentum = momentum)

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



