"""Compatibility shims for the installed Hugging Face transformers package."""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import BertConfig, BertModel as _TransformersBertModel, BertTokenizer
from transformers.models.bert.modeling_bert import BertEncoder as _TransformersBertEncoder, BertLMPredictionHead as _TransformersBertLMPredictionHead

try:
    from transformers.models.bert.modeling_bert import BertLayerNorm
except ImportError:
    BertLayerNorm = nn.LayerNorm


class BertModel(_TransformersBertModel):
    def forward(self, *args, output_all_encoded_layers=True, **kwargs):
        outputs = super().forward(
            *args,
            output_hidden_states=output_all_encoded_layers,
            return_dict=False,
            **kwargs,
        )
        sequence_output = outputs[0]
        pooled_output = outputs[1]
        if output_all_encoded_layers:
            return list(outputs[2][1:]), pooled_output
        return sequence_output, pooled_output


class BertEncoder(_TransformersBertEncoder):
    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True, **kwargs):
        outputs = super().forward(
            hidden_states,
            attention_mask,
            output_hidden_states=output_all_encoded_layers,
            return_dict=False,
            **kwargs,
        )
        if output_all_encoded_layers:
            return list(outputs[1][1:])
        return [outputs[0]]


class BertLMPredictionHead(_TransformersBertLMPredictionHead):
    def __init__(self, config, bert_model_embedding_weights=None):
        super(BertLMPredictionHead, self).__init__(config)
        if bert_model_embedding_weights is not None:
            self.decoder.weight = bert_model_embedding_weights


class BertLMPredictionHeadIndependent(nn.Module):
    def __init__(self, config):
        super(BertLMPredictionHeadIndependent, self).__init__()
        self.transform = _TransformersBertLMPredictionHead(config).transform
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size)

    def forward(self, hidden_states):
        hidden_states = self.transform(hidden_states)
        return self.decoder(hidden_states)


class WarmupLinearSchedule(LambdaLR):
    def __init__(self, optimizer=None, warmup=0.0, t_total=-1, last_epoch=-1):
        if optimizer is None:
            self.warmup = warmup
            self.t_total = t_total
            return
        self.warmup = warmup
        self.t_total = t_total
        super(WarmupLinearSchedule, self).__init__(optimizer, self.lr_lambda, last_epoch=last_epoch)

    def lr_lambda(self, step):
        return self.get_lr_(step / self.t_total if self.t_total > 0 else 0.0)

    def get_lr_(self, progress):
        if progress < self.warmup:
            return progress / self.warmup if self.warmup > 0 else 1.0
        return max((progress - 1.0) / (self.warmup - 1.0), 0.0)


class BertAdam(AdamW):
    def __init__(self, params, lr=1e-3, warmup=-1, t_total=-1, max_grad_norm=1.0, **kwargs):
        kwargs.pop("schedule", None)
        b1 = kwargs.pop("b1", None)
        b2 = kwargs.pop("b2", None)
        if b1 is not None or b2 is not None:
            kwargs["betas"] = (0.9 if b1 is None else b1, 0.999 if b2 is None else b2)
        e = kwargs.pop("e", None)
        if e is not None:
            kwargs["eps"] = e
        self.warmup = warmup
        self.t_total = t_total
        self.max_grad_norm = max_grad_norm
        super(BertAdam, self).__init__(params, lr=lr, **kwargs)

    def step(self, closure=None):
        if self.max_grad_norm and self.max_grad_norm > 0:
            for group in self.param_groups:
                torch.nn.utils.clip_grad_norm_(group["params"], self.max_grad_norm)
        return super(BertAdam, self).step(closure)


Adam = BertAdam
