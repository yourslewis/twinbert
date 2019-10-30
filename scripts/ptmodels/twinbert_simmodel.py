import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as fun
from ptmodels.ptmodel import ptmodel
import math, copy, time
import collections
from ptmodels.external.bertutils.pytorch_pretrained_bert.modeling import BertConfig, BertModel, BertLMPredictionHead, BertLayerNorm, BertEncoder, BertLMPredictionHeadIndependent

class clspooler(ptmodel):
    def __init__(self, global_config):
        super(clspooler, self).__init__()
        self.config = self.ConfigFromDict(global_config)
    def forward(self, cls_tensor, term_tensor, mask):
        return cls_tensor
    def ConfigFromDict(self, global_config):
        config_names = []
        config = {}
        for s in config_names:
            if s in global_config:
                config[s] = global_config[s]
        return config

class weightpooler(ptmodel):
    def __init__(self, global_config):
        super(weightpooler, self).__init__()
        self.config = self.ConfigFromDict(global_config)
        self.weighting = nn.Linear(self.config['hidden_size'], 1)
    def forward(self, cls_tensor, term_tensor, mask):
        weights = self.weighting(term_tensor)
        weights = weights + (mask-1).type(weights.dtype).unsqueeze(2)/1e-8
        weights = fun.softmax(weights, dim = 1)
        return (term_tensor * weights).sum(dim=1)
    def ConfigFromDict(self, global_config):
        config_names = ['hidden_size']
        config = {}
        for s in config_names:
            if s in global_config:
                config[s] = global_config[s]
        return config

class twinbert_simmodel(ptmodel):
    def __init__(self, global_config, init_pred_checkpoint = None):
        super(twinbert_simmodel, self).__init__()
        self.config = self.ConfigFromDict(global_config)
        
        """
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=512,
        type_vocab_size=2,
        initializer_range=0.02
        embedding_type = triletter/wordpiece/bertembedding
        trilette_max_letters_in_word = 20
        """

        bert_config = BertConfig.from_dict(global_config)
        self.qbert_sentencoder = BertModel(bert_config)
        
        if self.config['pooler_type'] == 'clspooler':
            self.qpooler = clspooler(global_config)
        elif self.config['pooler_type'] == 'weightpooler':
            self.qpooler = weightpooler(global_config)
        
        if self.config['sim_type'] == 'cosine':
            self.transform = nn.Linear(1, 1)

        if self.config['sim_type'] == 'feedforward':
            if self.config['downscale'] > 0:
                self.ff_dense0 = nn.Linear(self.config['downscale']*2, self.config['downscale']*2)
                self.ff_dense1 = nn.Linear(self.config['downscale']*2, 1)
            else:
                self.ff_dense0 = nn.Linear(self.config['hidden_size']*2, self.config['hidden_size']*2)
                self.ff_dense1 = nn.Linear(self.config['hidden_size']*2, 1)

        if self.config['sim_type'] == 'selfattention':
            self_bert_config = BertConfig.from_dict(global_config)
            self_bert_config.num_hidden_layers = self.config['selfattention_sim_num_layers']
            self.self_encoder = BertEncoder(self_bert_config)
            self.self_weight = weightpooler(global_config)
            self.self_dense = nn.Linear(self.config['hidden_size'], 1)
        
        if self.config['downscale'] > 0:
            self.qdownscale = nn.Linear(self.config['hidden_size'], self.config['downscale'])
        if self.config['use_two_bert']:
            self.kbert_sentencoder = BertModel(bert_config)
            if self.config['pooler_type'] == 'clspooler':
                self.kpooler = clspooler(global_config)
            elif self.config['pooler_type'] == 'weightpooler':
                self.kpooler = weightpooler(global_config) # 2, pending
            if self.config['downscale'] > 0:
                self.kdownscale = nn.Linear(self.config['hidden_size'], self.config['downscale'])
        else:
            self.kbert_sentencoder = self.qbert_sentencoder
            self.kpooler = self.qpooler
            if self.config['downscale'] > 0:
                self.kdownscale = self.qdownscale
        
        if init_pred_checkpoint is not None: # init_pred_checkpoint is only for initialization of predictor/finetune, not for pretrain
            self.load_predictor_from_checkpoint(init_pred_checkpoint)

        if self.config['pretrain_target'] == 'mlm' or self.config['pretrain_target'] == 'mlm+nsp' or self.config['pretrain_target'] == 'nsp+mlm':
            if self.config['embedding_type'] == 'triletter':
                mlm_bert_config = BertConfig.from_dict(global_config)
                mlm_bert_config.vocab_size = self.config['target_vocab_size']
                self.qbertmlmhead = BertLMPredictionHeadIndependent(mlm_bert_config)
            else:
                self.qbertmlmhead = BertLMPredictionHead(bert_config, self.qbert_sentencoder.embeddings.word_embeddings.weight)
            if self.config['use_two_bert']:
                if self.config['embedding_type'] == 'triletter':
                    mlm_bert_config = BertConfig.from_dict(global_config)
                    mlm_bert_config.vocab_size = self.config['target_vocab_size']
                    self.kbertmlmhead = BertLMPredictionHeadIndependent(mlm_bert_config)
                else:
                    self.kbertmlmhead = BertLMPredictionHead(bert_config, self.kbert_sentencoder.embeddings.word_embeddings.weight)
            else:
                self.kbertmlmhead = self.qbertmlmhead

    def load_predictor_from_checkpoint(self, init_pred_checkpoint):
        print('load bert model from {loc}'.format(loc = init_pred_checkpoint))
        state_dict = torch.load(init_pred_checkpoint, map_location='cpu')
        # if this is the pretrain model
        if 'bert.cls.seq_relationship.bias' in state_dict.keys(): # this is the initial model from bertpretrain-pytorch
            bert_config = self.extract_bert_by_prefix(state_dict, 'bert.bert')
        elif 'state' in state_dict.keys(): # this is the initial model from bert-tf2pytorch
            bert_config = self.extract_bert_by_prefix(state_dict['state'], 'bert')
        else: # bert.embeddings.word_embeddings.weight
            bert_config = self.extract_bert_by_prefix(state_dict, 'bert')
        self.load_state_dict(bert_config) # bert is the only module
        return

    def extract_bert_by_prefix(self, state_dict, prefix = 'bert'):
        res = {}
        encoder_layer_prefix = 'encoder.layer.'
        target_prefix = 'qbert_sentencoder'
        for key in state_dict:
            if key.startswith(prefix):
                name = key[len(prefix):]
                if encoder_layer_prefix in name:
                    starting_point = name.index(encoder_layer_prefix) + len(encoder_layer_prefix)
                    encoderlayer = name[starting_point:name.index('.', starting_point)]
                    if int(encoderlayer) >= self.config['num_hidden_layers']:
                        continue
                res[target_prefix + name] = state_dict[key]

        target_prefix = 'kbert_sentencoder'
        for key in state_dict:
            if key.startswith(prefix):
                name = key[len(prefix):]
                if encoder_layer_prefix in name:
                    starting_point = name.index(encoder_layer_prefix) + len(encoder_layer_prefix)
                    encoderlayer = name[starting_point:name.index('.', starting_point)]
                    if int(encoderlayer) >= self.config['num_hidden_layers']:
                        continue
                if not self.config['use_two_bert']:
                    res[target_prefix + name] = state_dict[key]
                else:
                    res[target_prefix + name] = state_dict[key].clone()
        return collections.OrderedDict(res) 

    def ConfigFromDict(self, global_config):
        config_names = ['triletter_max_letters_in_word', 'label_calibrated', 'downscale', 'quantization_side', 'tanh_pooler', 'selfattention_sim_num_layers', 'embedding_type', 'pooler_type', 'sim_type', 'use_two_bert', 'pretrain_target', 'vocab_size', 'target_vocab_size', 'random_negative', 'nsp_gamma', 'hidden_size', 'num_hidden_layers']
        config = {}
        for s in config_names:
            if s in global_config:
                config[s] = global_config[s]
        return config

    def truncate_input(self, seq, mask, inf_label = None):
        batch_max_len = mask.sum(0).sign().sum().item()
        mask = mask[:,0:batch_max_len].contiguous()
        if self.config['embedding_type'] == 'triletter':
            seq = seq[:,0:int(self.config['triletter_max_letters_in_word']*batch_max_len)].contiguous()
        else:
            seq = seq[:,0:batch_max_len].contiguous()
        if inf_label is not None:
            if len(inf_label.shape) != 1:
                ml = min(batch_max_len, inf_label.shape[1])
                inf_label = inf_label[:,0:ml].contiguous()
            return seq, mask, inf_label
        else:
            return seq, mask, inf_label

    def forward(self, qseq, qmask, kseq, kmask, qinf_label, kinf_label, is_training = True, predict_embedding = False):
        qseq, qmask, qinf_label = self.truncate_input(qseq, qmask, qinf_label)
        kseq, kmask, kinf_label = self.truncate_input(kseq, kmask, kinf_label)
        if not is_training: # when you do simply inference
            qterm_tensor, qcls_tensor = self.qbert_sentencoder(qseq, attention_mask = qmask, output_all_encoded_layers=False)
            kterm_tensor, kcls_tensor = self.kbert_sentencoder(kseq, attention_mask = kmask, output_all_encoded_layers=False)
            qvec = self.postprocessing(qcls_tensor, qterm_tensor, qmask, True)
            kvec = self.postprocessing(kcls_tensor, kterm_tensor, kmask, False)
            if predict_embedding == True:
                return torch.cat([qvec, kvec], dim=1)
            else:
                return self.simpooler(qvec, qterm_tensor, qmask, kvec, kterm_tensor, kmask)
        else:
            if kinf_label is None and qinf_label is not None: # when you do finetuning
                qterm_tensor, qcls_tensor = self.qbert_sentencoder(qseq, attention_mask = qmask, output_all_encoded_layers=False)
                kterm_tensor, kcls_tensor = self.kbert_sentencoder(kseq, attention_mask = kmask, output_all_encoded_layers=False)
                qvec = self.postprocessing(qcls_tensor, qterm_tensor, qmask, True)
                kvec = self.postprocessing(kcls_tensor, kterm_tensor, kmask, False)
                loss = self.inf_loss(qvec, qterm_tensor, qmask, kvec, kterm_tensor, kmask, qinf_label)
            else: # when you do pre-train
                loss = self.semisupervised_learning(qseq, qmask, kseq, kmask, qinf_label, kinf_label)
            return loss

    def inf_loss(self, qvec, qterms, qmask, kvec, kterms, kmask, inf_label): # loss for target domain, here it is binary classification
        simscore = self.simpooler(qvec, qterms, qmask, kvec, kterms, kmask)
        if 'label_calibrated' in self.config and self.config['label_calibrated'] == False:
            return nn.BCEWithLogitsLoss()(simscore.view(-1,1), torch.sigmoid(inf_label.view(-1,1)))
        else:
            return nn.BCEWithLogitsLoss()(simscore.view(-1,1), inf_label.view(-1,1))

        # mask % percent of terms, not including the special terms, for each phrase, mask at most n terms
    def semisupervised_learning(self, qseq, qmask, kseq, kmask, qinf_label, kinf_label): # this is like a pretrain targeted learning
        pretrain_target = self.config['pretrain_target']

        if pretrain_target == 'mlm':
            # apply loss to cls and term tensors
            qterm_tensor, qcls_tensor = self.qbert_sentencoder(qseq, attention_mask = qmask, output_all_encoded_layers=False)
            kterm_tensor, kcls_tensor = self.kbert_sentencoder(kseq, attention_mask = kmask, output_all_encoded_layers=False)
            qvec = self.postprocessing(qcls_tensor, qterm_tensor, qmask, True)
            kvec = self.postprocessing(kcls_tensor, kterm_tensor, kmask, False)
            simscore, sim_qterm_tensor, sim_qmask, sim_kterm_tensor, sim_kmask = self.simpooler(qvec, qterm_tensor, qmask, kvec, kterm_tensor, kmask, False, True)
            qpredictions = self.qbertmlmhead(sim_qterm_tensor)
            kpredictions = self.kbertmlmhead(sim_kterm_tensor)

            # fp16 precision
            qpredictions = qpredictions.float()
            kpredictions = kpredictions.float()

            return self.mlmloss(qpredictions, kpredictions, qinf_label, kinf_label)

        elif pretrain_target == 'nsp':
            # prepare random negative data
            # apply loss to cls and term tensors
            qterm_tensor, qcls_tensor = self.qbert_sentencoder(qseq, attention_mask = qmask, output_all_encoded_layers=False)
            kterm_tensor, kcls_tensor = self.kbert_sentencoder(kseq, attention_mask = kmask, output_all_encoded_layers=False)
            qvec = self.postprocessing(qcls_tensor, qterm_tensor, qmask, True)
            kvec = self.postprocessing(kcls_tensor, kterm_tensor, kmask, False)
            y_batch = self.simpooler(qvec, qterm_tensor, qmask, kvec, kterm_tensor, kmask, True)
            # fp16 precision
            y_batch = y_batch.float()
            return self.nsploss(y_batch)

        elif pretrain_target == 'mlm+nsp' or pretrain_target == 'nsp+mlm':
            # apply loss to cls and term tensors
            qterm_tensor, qcls_tensor = self.qbert_sentencoder(qseq, attention_mask = qmask, output_all_encoded_layers=False)
            kterm_tensor, kcls_tensor = self.kbert_sentencoder(kseq, attention_mask = kmask, output_all_encoded_layers=False)
            qvec = self.postprocessing(qcls_tensor, qterm_tensor, qmask, True)
            kvec = self.postprocessing(kcls_tensor, kterm_tensor, kmask, False)
            simscore, sim_qterm_tensor, sim_qmask, sim_kterm_tensor, sim_kmask = self.simpooler(qvec, qterm_tensor, qmask, kvec, kterm_tensor, kmask, False, True)
            qpredictions = self.qbertmlmhead(sim_qterm_tensor)
            kpredictions = self.kbertmlmhead(sim_kterm_tensor)

            # fp16 precision
            qpredictions = qpredictions.float()
            kpredictions = kpredictions.float()
            mlm_loss = self.mlmloss(qpredictions, kpredictions, qinf_label, kinf_label)

            y_batch = self.simpooler(qvec, qterm_tensor, qmask, kvec, kterm_tensor, kmask, True)
            # fp16 precision
            y_batch = y_batch.float()
            nsp_loss = self.nsploss(y_batch)
            return torch.cat([nsp_loss, mlm_loss], dim=0)
            
        else:
            print('unrecognized pretrain_target')
            return 0

    def mlmloss(self, qpredictions, kpredictions, qinf_label, kinf_label):
        loss_fct = nn.CrossEntropyLoss(ignore_index=-1)
        if self.config['embedding_type'] == 'triletter':
            vocab_size = self.config['target_vocab_size']
        else:
            vocab_size = self.config['vocab_size'] # for others, for backward compatibility, use vocab_size. So that scripts won't need to add target_vocab_size into arguments.
        mlm_qloss = loss_fct(qpredictions.view(-1, vocab_size), qinf_label.view(-1))
        mlm_kloss = loss_fct(kpredictions.view(-1, vocab_size), kinf_label.view(-1))
        mlm_qcount = (qinf_label.view(-1)>=0).sum().type(mlm_qloss.dtype)
        mlm_kcount = (kinf_label.view(-1)>=0).sum().type(mlm_kloss.dtype)
        return torch.stack([mlm_qloss*mlm_qcount, mlm_kloss*mlm_kcount, mlm_qcount, mlm_kcount], dim=0)

    def nsploss(self, y_batch):
        if self.config['sim_type'] == 'cosine':
            for i in range(len(y_batch)):
                if i == 0:
                    l = -torch.sum(torch.log(fun.softmax(self.config['nsp_gamma'] * y_batch[i], dim = 1).diagonal()))
                else:
                    l += -torch.sum(torch.log(fun.softmax(self.config['nsp_gamma'] * y_batch[i], dim = 1).diagonal()))
            return torch.cat([l.view(-1), ((y_batch==y_batch).sum()/self.config['random_negative']).type(l.dtype).view(-1)], dim=0)
        elif self.config['sim_type'] == 'feedforward':
            l = -torch.sum(torch.log(fun.softmax(self.config['nsp_gamma'] * y_batch, dim = 1)[:, 0]))
            return torch.cat([l.view(-1), (y_batch[:,0]==y_batch[:,0]).sum().type(l.dtype).view(-1)], dim=0)
        elif self.config['sim_type'] == 'selfattention':
            l = -torch.sum(torch.log(fun.softmax(self.config['nsp_gamma'] * y_batch, dim = 1)[:, 0]))
            return torch.cat([l.view(-1), (y_batch[:,0]==y_batch[:,0]).sum().type(l.dtype).view(-1)], dim=0)
    def quantization(self, vec):
        vec = torch.round((vec + 1) / (2/255)) # 2/256, it is 2/255 in production
        vec = vec * (2/255) - 1
        return vec

    def cosinepooler(self, qvec, kvec, with_rng):
        if with_rng == False:
            simscore = self.transform(nn.CosineSimilarity(dim=1, eps=1e-6)(qvec, kvec).view(-1, 1))
            return simscore
        else:
            qvec = qvec.view(-1, self.config['random_negative'], qvec.shape[1])
            kvec = kvec.view(-1, self.config['random_negative'], kvec.shape[1])
            y_nominator = torch.bmm(qvec, kvec.transpose(1, 2)) # 4 * 128 * 128
            y_denominator = torch.bmm(torch.sum(qvec * qvec, 2).view(-1, self.config['random_negative'], 1), torch.sum(kvec * kvec, 2).view(-1, 1, self.config['random_negative']))
            y_batch = y_nominator / torch.sqrt(y_denominator)
            y_batch = y_batch * self.transform.weight + self.transform.bias
            return y_batch

    def feedforwardpooler(self, qvec, kvec, with_rng):
        if with_rng == False:
            x = torch.cat([qvec, kvec], dim=1)
            simscore = self.ff_dense1(torch.relu(self.ff_dense0(x)) + x).squeeze()
            return simscore
        else:
            # 4 random negatives at most
            x = torch.cat([qvec, kvec], dim=1)
            y_batch = [self.ff_dense1(torch.relu(self.ff_dense0(x)) + x)]
            for i in range(4):
                batch_idx = torch.randperm(y_batch[0].shape[0]).to(y_batch[0].device)
                x = torch.cat([qvec, kvec[batch_idx]], dim=1)
                y_batch.append(self.ff_dense1(torch.relu(self.ff_dense0(x)) + x))
            y_batch = torch.cat(y_batch, dim=1)
            return y_batch

    def postprocessing(self, cls_tensor, term_tensor, mask, is_query = True):
        if is_query:
            vec = self.qpooler(cls_tensor, term_tensor, mask)
            vec = vec.float()
            if self.config['downscale'] > 0:
                vec = self.qdownscale(vec)    
        else:
            vec = self.kpooler(cls_tensor, term_tensor, mask)
            vec = vec.float()
            if self.config['downscale'] > 0:
                vec = self.kdownscale(vec)
        if self.config['tanh_pooler']:
            vec = torch.tanh(vec)
        if self.config['quantization_side'] == 'both' or (is_query == False and self.config['quantization_side'] == 'right') or (is_query == True and self.config['quantization_side'] == 'left'):
            vec = self.quantization(vec)
        return vec

    def simpooler(self, qvec, qterm_tensor, qmask, kvec, kterm_tensor, kmask, with_rng = False, return_term_tensors = False):      
        if self.config['sim_type'] == 'cosine':
            if return_term_tensors == False:
                return self.cosinepooler(qvec, kvec, with_rng)
            else:
                return self.cosinepooler(qvec, kvec, with_rng), qterm_tensor, qmask, kterm_tensor, kmask
        elif self.config['sim_type'] == 'feedforward':
            if return_term_tensors == False:
                return self.feedforwardpooler(qvec, kvec, with_rng)
            else:
                return self.feedforwardpooler(qvec, kvec, with_rng), qterm_tensor, qmask, kterm_tensor, kmask

        elif self.config['sim_type'] == 'selfattention':
            return self.selfattentionpooler(qvec, qterm_tensor, qmask, kvec, kterm_tensor, kmask, with_rng, return_term_tensors)

    def selfattentionpooler(self, qvec, qterm_tensor, qmask, kvec, kterm_tensor, kmask, with_rng = False, return_term_tensors = False):
        if with_rng == False:
            hidden_states = torch.cat([qterm_tensor, kterm_tensor], dim = 1)
            attention_mask = torch.cat([qmask, kmask], dim = 1)
            tensors = self.self_encoder(hidden_states, attention_mask.unsqueeze(1).unsqueeze(1).type(hidden_states.dtype), output_all_encoded_layers = False)
            cls_tensor = self.self_weight(None, tensors[-1], attention_mask)
            simscore = self.self_dense(cls_tensor).squeeze()
            if return_term_tensors == False:
                return simscore
            else:
                return simscore, tensors[-1][:,:int(tensors[-1].shape[1]/2),:], qmask, tensors[-1][:,int(tensors[-1].shape[1]/2):,:], kmask
        else:
            # 4 random negatives at most
            hidden_states = torch.cat([qterm_tensor, kterm_tensor], dim = 1)
            attention_mask = torch.cat([qmask, kmask], dim = 1)
            tensors = self.self_encoder(hidden_states, attention_mask.unsqueeze(1).unsqueeze(1).type(hidden_states.dtype), output_all_encoded_layers = False)
            cls_tensor = self.self_weight(None, tensors[-1], attention_mask)
            y_batch = [self.self_dense(cls_tensor)]
            for i in range(4):
                batch_idx = torch.randperm(y_batch[0].shape[0]).to(y_batch[0].device)
                hidden_states = torch.cat([qterm_tensor, kterm_tensor[batch_idx,:,:]], dim = 1)
                attention_mask = torch.cat([qmask, kmask[batch_idx, :]], dim = 1)
                tensors = self.self_encoder(hidden_states, attention_mask.unsqueeze(1).unsqueeze(1).type(hidden_states.dtype), output_all_encoded_layers = False)
                cls_tensor = self.self_weight(None, tensors[-1], attention_mask)
                y_batch.append(self.self_dense(cls_tensor))
            y_batch = torch.cat(y_batch, dim=1)
            return y_batch
