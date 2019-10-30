import torch
import torch.nn as nn
import torch.nn.functional as fun
import numpy as np
import time
from torch.utils.data import Dataset, DataLoader
import time
import datetime as dt
import os

class ptmodel_datapipe(Dataset):
    data_np = []
    label_np = []
    def __len__(self):
        return len(self.data_np)
    def __getitem__(self, i):
        return {'feature':torch.tensor(self.data_np[i], dtype = torch.float), 'label':torch.tensor(self.label_np[i], dtype = torch.long)}
    def __init__(self, features = [], labels = []):
        self.data_np = np.moveaxis(features, 3, 1)
        self.label_np = np.argmax(labels, axis = 1)
        return

class ptmodel(nn.Module):
    device = torch.device("cpu")
    log_fp = None
    """this class defines the typical interface and steps of a ptmodel"""
    def __init__(self):
        super(ptmodel, self).__init__()
        return
    def bind_datapipe(self):
        return ptmodel_datapipe
    def forward(self, x_batch): # please take care of the cuda switch logic
        return y_batch
    def loss(self, y_batch, x_batch): # please take care of the cuda switch logic
        return nn.CrossEntropyLoss()(y_batch, target)
    def metric(self, y_batches, t_batches):
        ys = torch.cat(y_batches, 0)
        ts = torch.cat(t_batches, 0)
        yts = torch.cat((ys, ts), 1)
        return (yts[:,0:2].argmax(dim=1).eq(yts[:,2])).float().mean()

    def optimizer(self, opt_params):
        return torch.optim.RMSprop(opt_params, lr=1e-3, alpha = 0.9, eps = 1e-10, momentum = 0.5)

    def build_metric_pipes(self, train_data, train_labels, validation_data, validation_labels, logging_sample_rate):
        train_subset_indicator = np.arange(train_data.shape[0])
        np.random.shuffle(train_subset_indicator)
        train_subset_indicator = train_subset_indicator[0:int(np.floor(train_data.shape[0]*logging_sample_rate[0]))]
        val_subset_indicator = np.arange(validation_data.shape[0])
        np.random.shuffle(val_subset_indicator)
        val_subset_indicator = val_subset_indicator[0:int(np.floor(validation_data.shape[0]*logging_sample_rate[1]))]

        train_data_subset = train_data[train_subset_indicator]
        train_labels_subset = train_labels[train_subset_indicator]
        validation_data_subset = validation_data[val_subset_indicator]
        validation_labels_subset = validation_labels[val_subset_indicator]

        train_metric_pipe = self.datapipe(train_data_subset, train_labels_subset)
        val_metric_pipe = self.datapipe(validation_data_subset, validation_labels_subset)
        
        return train_metric_pipe, val_metric_pipe
    def cuda_rest(self, cuda_id):
        return
    def totorchtensor(self, x_batch, cuda_id, non_blocking = False):
        ret = {}
        for f in x_batch:
            if f == 'label' or f == 'feature':
                ret[f] = x_batch[f].contiguous()
            else:
                print('unrecognized feature name.')
            ret[f] = ret[f].cuda(cuda_id, non_blocking = non_blocking) if cuda_id >= 0 else ret[f]
        return ret
    def predict(self, test_data, test_labels, device = 'cpu', num_cpu_workers = 0, minibatch_size = 128):
        print(device)
        cuda_id = -1
        use_pin_memory = False
        if device is not 'cpu':
            cuda_id = int(device[5:])
            self = self.cuda(cuda_id)
            self.cuda_rest(cuda_id)
            use_pin_memory = True
            print(torch.cuda.get_device_name(cuda_id))

        self.datapipe = self.bind_datapipe()
        test_pipe = self.datapipe(test_data, test_labels)
        test_dataloader = DataLoader(test_pipe, batch_size = minibatch_size, shuffle = False, num_workers = num_cpu_workers, collate_fn=test_pipe.custom_collate, pin_memory=use_pin_memory)
        
        ys = []
        y_batches = []
        pre_x_batch = None
        
        with torch.no_grad():
            self.eval()
            for i_batch, x_batch in enumerate(test_dataloader):
                x_batch = self.totorchtensor(x_batch, cuda_id, pre_x_batch != None)
                if pre_x_batch != None:
                    y_batch = self.forward(pre_x_batch)
                    y_batches.append(y_batch)
                pre_x_batch = x_batch
            if pre_x_batch != None:
                y_batch = self.forward(pre_x_batch)
                y_batches.append(y_batch)

            ys = torch.cat(y_batches, 0)
            ys_cpu = ys.cpu()
            self.train()
            return ys
    def print(self, str):
        print(str)
        if self.log_fp != None:
            self.log_fp.write(str + '\n')
            self.log_fp.flush()
    def customized_init(self, train_data = None, train_labels = None, validation_data = None, validation_labels = None, 
                        num_epochs = None, minibatch_size = None):
        # this function is to enable usage of some training parameters in different components, e.g., optimizer can use n_epoches and mini_batch size 
        return
    def optimizer_fp16(self):
        # you only need to override this when fp16 is enabled
        return self.optimizer()
    # data feeds
    def learn(self, train_data, train_labels, validation_data = [], validation_labels = [], profiling = False, enable_fp16 = False, fp16_opt_level = 'O2', gradient_accumulation_steps = 512, pick_up_from_checkpoint = False, drop_last_training = False, save_path = 'G:/models/tmp/', anything_timeinterval_min = 0, log_path = 'G:/models/tmp/', device = 'cpu', num_cpu_workers = 0, num_epochs = 10, minibatch_size = 128, logging_sample_rate = (1, 1)):
        
        self.device = device
        self.save_path = save_path
        self.log_path = log_path
        self.last_record_time = None
        self.customized_init(train_data = train_data, train_labels = train_labels, validation_data = validation_data, validation_labels = validation_labels, 
                             num_epochs = num_epochs, minibatch_size = minibatch_size)
        # 1. train_data, train_labels can be anything, we just prefer numpy data since its a in-memory function
        # other data types are also okay, just do some change to self.customize_datapipeline()
        # 2. datapipeline uses torch.utils.data.Dataset to do all shuffling, batching, augmentation and transformation, and of course multithread processing.
        # 3. create iterator using torch.utils.data.DataLoader and iterate on batches
        # 4. create model, which is a process of creating layers (parameters)
        # 5. create forward function, which is a process of using these layers
        # 6. create loss function, which is a process of calculating loss
        # 7. for iter in range(n_batches):
        #       y_pred = forward(batch)
        #       loss = loss(y_pred, y)
        #       optimizer.zero_grad()
        #       loss.backward()
        #       optimizer.step()
        
        # create new datapipe and refer in a derived ptmodel
        # override forward() function in the derived ptmodel
        # override loss() function in the derived ptmodel
        # override optimizer() in the derived ptmodel
        # override parameters() in the derived ptmodel
        print(device)
        cuda_id = -1
        use_pin_memory = False
        if device is not 'cpu':
            cuda_id = int(device[5:])
            self = self.cuda(cuda_id)
            self.cuda_rest(cuda_id)
            use_pin_memory = True
            self.print(torch.cuda.get_device_name(cuda_id))

        self.datapipe = self.bind_datapipe()
        train_pipe = self.datapipe(train_data, train_labels)

        train_metric_pipe, val_metric_pipe = self.build_metric_pipes(train_data, train_labels, validation_data, validation_labels, logging_sample_rate)

        train_dataloader = DataLoader(train_pipe, batch_size = minibatch_size, shuffle = True, num_workers = num_cpu_workers, drop_last=drop_last_training, collate_fn=train_pipe.custom_collate, pin_memory=use_pin_memory)
        train_metric_dataloader = DataLoader(train_metric_pipe, batch_size = minibatch_size, num_workers = num_cpu_workers, collate_fn=train_metric_pipe.custom_collate, pin_memory=use_pin_memory)
        val_metric_dataloader = DataLoader(val_metric_pipe, batch_size = minibatch_size, num_workers = num_cpu_workers, collate_fn=val_metric_pipe.custom_collate, pin_memory=use_pin_memory)
        # create log_fp if needed
        if log_path != None:
            if not os.path.exists(log_path):
                os.makedirs(log_path)
                self.print('create log_path at {p}log.txt'.format(p = log_path))
            self.log_fp = open(log_path + 'log.txt', 'w', encoding = 'utf-8')
        else:
            self.log_fp = None
        # create dir if needed
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)
            self.print('create save_path at {p}'.format(p = self.save_path))
        # load checkpoint if needed
        checkpointid = -1
        if pick_up_from_checkpoint == True:
            (state_dict, checkpointid, is_current) = self.get_latest_checkpoint(self.save_path, num_epochs)
            if checkpointid >= 0: # there exist at least one checkpoint model file
                self.load_state_dict(state_dict)
                self.print('load checkpoint {id}. start from {n} if needed.'.format(id = 'current' if is_current else str(checkpointid), n = checkpointid + 1))
        elif pick_up_from_checkpoint != False: # it is a path
            (state_dict, checkpointid, is_current) = self.get_latest_checkpoint(pick_up_from_checkpoint, num_epochs)
            if checkpointid >= 0: # there exist at least one checkpoint model file
                self.load_state_dict(state_dict)
                self.print('load checkpoint {id}. start from {n} if needed.'.format(id = 'current' if is_current else str(checkpointid), n = checkpointid + 1))
        opt = self.optimizer()

        if enable_fp16:
            from apex import amp
            from apex.amp import _amp_state
            import amp_C
            import apex_C
            self, opt = amp.initialize(self, opt, enabled = enable_fp16, opt_level = fp16_opt_level, keep_batchnorm_fp32=None, loss_scale = 'dynamic')  
            #self = self.half() # these two lines should be in front of self.optimizer()
            #self.fix_fp16() # fp16+fp32

        # define optimizer for this training
        #if enable_fp16:
        #    opt = self.optimizer_fp16()
        #else:
        #    opt = self.optimizer()   

        # define history
        history = {'val_metric':[], 'train_metric':[]}
        pre_x_batch = None
        if profiling: t_delta = np.asarray([0.0]*4)
        t_abs = np.asarray([0.0]*5)
        global_training_steps = 0
        virtual_global_step = 0
        for epoch in range(checkpointid + 1, num_epochs):
            if enable_fp16:
                overflow_buf = None
            for i_batch, x_batch in enumerate(train_dataloader):
                if profiling: t_abs[0] = time.clock()
                x_batch = self.totorchtensor(x_batch, cuda_id, pre_x_batch != None)
                if pre_x_batch != None:

                    if profiling: t_abs[1] = time.clock()
                    y_batch = self.forward(pre_x_batch)

                    if profiling: t_abs[2] = time.clock()
                    loss_batch = self.loss(y_batch, pre_x_batch)
                    if enable_fp16:
                        with amp.scale_loss(loss_batch, opt, delay_overflow_check=False) as scaled_loss:
                            scaled_loss.backward()
                    else:
                        self.zero_grad()
                        loss_batch.backward()

                    if profiling: t_abs[3] = time.clock()
                    if enable_fp16:
                        if global_training_steps % gradient_accumulation_steps == 0:
                            opt.step()
                            for param in self.parameters():
                                param.grad = None
                    else:    
                        self.gradient_manipulation()
                        opt.step()
                    global_training_steps += 1

                    if profiling: t_abs[4] = time.clock()
                    if profiling: t_delta = t_delta + t_abs[1:] - t_abs[:4]
                    if i_batch % 500 == 1:
                        localtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                        self.print('{t}, epoch {e}, batch {b}, samples [{s0}-{s1}): train loss_batch={l}'.format(t = localtime, l = '%.6f'%loss_batch.item(), e = epoch, b = i_batch - 1, s0 = minibatch_size * (i_batch - 1), s1 = minibatch_size * i_batch))
                        if profiling: self.print('totorchtensor:{t12}\nforward:{t23}\nbackward:{t34}\noptimizer:{t45}\n'.format(t12 = t_delta[0] / i_batch, t23 = t_delta[1] / i_batch, t34 = t_delta[2] / i_batch, t45 = t_delta[3] / i_batch))
                        if anything_timeinterval_min != None:
                            if self.last_record_time == None:
                                self.last_record_time = localtime
                            time_diff = dt.datetime.strptime(localtime, "%Y-%m-%d %H:%M:%S") - dt.datetime.strptime(self.last_record_time, "%Y-%m-%d %H:%M:%S")
                            if time_diff.total_seconds() / 60 >= anything_timeinterval_min:
                                self.dosomething_every_n_mins(anything_timeinterval_min, cuda_id, [val_metric_dataloader])
                                self.last_record_time = localtime
                pre_x_batch = x_batch
            # save epoch i
            torch.save(self.state_dict(), self.create_checkpoint(save_path, epoch))
            # evaluate and print something in every epoch
            with torch.no_grad():
                self.eval()
                val_metric = self.overall_metric(val_metric_dataloader, cuda_id)
                train_metric = self.overall_metric(train_metric_dataloader, cuda_id)
                localtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                self.print('{t}, epoch {e}: train metric_total={tl}, validation metric_total={vl}\n'.format(t = localtime, tl = train_metric, vl = val_metric, e = epoch))
                history['val_metric'].append(val_metric)
                history['train_metric'].append(train_metric)
                self.train()
        # finish the last pre_x_batch
        if pre_x_batch != None:
            replay_batch = True
            while replay_batch:
                y_batch = self.forward(pre_x_batch)
                loss_batch = self.loss(y_batch, pre_x_batch)
                default_optimizer_step = opt.step # for reply
                self.zero_grad()
                if enable_fp16:
                    #loss_batch.backward(loss_batch)
                    with amp.scale_loss(loss_batch, opt) as scaled_loss:
                        scaled_loss.backward()
                else:
                    loss_batch.backward()

                if (enable_fp16 == False) or (opt.step is default_optimizer_step):
                    replay_batch = False
                else:
                    #replay_batch = False 
                    print("Overflowed, reducing loss scale and replaying batch.")

                self.gradient_manipulation()
                opt.step()

        # reset log_fp
        if self.log_fp != None:
            self.log_fp.close()
            self.log_fp = None

        return history

    def fix_fp16(self):
        return

    def gradient_manipulation(self):
        return

    def dosomething_every_n_mins(self, anything_timeinterval_mins, cuda_id, params = []):
        return

    def create_checkpoint(self, save_path, epoch):
        if epoch != None:
            self.print('save model to {s}'.format(s = save_path + 'model.checkpoint_' + str(epoch)))
            return save_path + 'model.checkpoint_' + str(epoch)
        else:
            self.print('save model to {s}'.format(s = save_path + 'model.checkpoint_current'))
            return save_path + 'model.checkpoint_current'

    def get_latest_checkpoint(self, save_path, max_num_epochs):
        for i in range(max_num_epochs - 1, -1, -1):
            load_path = self.create_checkpoint(save_path, i)
            if os.path.isfile(load_path):
                return (torch.load(load_path, map_location=self.device), i, False)
        
        # load from current first
        load_path = self.create_checkpoint(save_path, None) 
        if os.path.isfile(load_path):
            return (torch.load(load_path, map_location=self.device), 0, True)

        return (None, -1, False)

    def overall_metric(self, dataloader, cuda_id):
        yts = []
        y_batches = []
        t_batches = []
        pre_x_batch = None
        for i_batch, x_batch in enumerate(dataloader):
            x_batch = self.totorchtensor(x_batch, cuda_id, pre_x_batch != None)
            if pre_x_batch != None:
                y_batch = self.forward(pre_x_batch)
                y_batches.append(y_batch)
                t_batches.append(pre_x_batch['label'])
            pre_x_batch = x_batch
        if pre_x_batch != None:
            y_batch = self.forward(pre_x_batch)
            y_batches.append(y_batch)
            t_batches.append(pre_x_batch['label'])
        return self.metric(y_batches, t_batches) # total_metric/total_inst