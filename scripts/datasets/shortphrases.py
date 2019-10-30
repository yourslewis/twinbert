from datasets.dataset import dataset
import collections
import numpy as np
import os
from utilities.featureinstance import *
from utilities.binaryfile import *
import math

class shortphrases(dataset):
    """load shortphrases dataset from binfile"""

    load_via = 'binfile' # website/keras/others

    train_file_name = 'bin.training.7.bin'
    validation_file_name = 'bin.validation.7.bin'

    dict = {}
    n_target = 2
    additional_info = None

    def __init__(self, load_via = 'binfile', 
        dataset_path = 'D:/datasets/shortphrases/', 
        train_file_name = 'bin.training.7.bin',
        validation_file_name = 'bin.validation.7.bin',
        batch_size = 1024, # use this when you read with text
        drop_last = True # use this when you read with text
        ):
        self.n_target = 2
        self.load_via = load_via
        self.set_dataset_path(dataset_path)
        self.train_file_name = train_file_name
        self.validation_file_name = validation_file_name
        self.batch_size = batch_size
        self.drop_last = drop_last
        return
    def set_load_via(self, load_via):
        self.load_via = load_via
        return
    def get_load_via(self):
        return self.load_via

    def customized_load(self):
        if self.load_via == 'binfile':
            bin_trainfile = binaryfilev3(self.dataset_path + self.train_file_name)
            train_data = [self.dataset_path + self.train_file_name, bin_trainfile.metainfo]
            train_labels = bin_trainfile.parse_batch_offsets() #parse_instance_offsets_from_file_multithreading(self.dataset_local_path + train_filename, 1) #

            bin_testfile = binaryfilev3(self.dataset_path + self.validation_file_name)
            test_data = [self.dataset_path + self.validation_file_name, bin_testfile.metainfo]
            test_labels = bin_testfile.parse_batch_offsets() #parse_instance_offsets_from_file_multithreading(self.dataset_local_path + val_filename, 4)  # bin_testfile.parse_instance_offsets()

            self.dict['train_data'] = train_data
            self.dict['train_labels'] = train_labels
            self.dict['test_data'] = test_data
            self.dict['test_labels'] = test_labels
        elif self.load_via == 'textfile':
            train_data = self.dataset_path + self.train_file_name
            train_labels = self.parse_textfile(self.dataset_path + self.train_file_name)
            test_data = self.dataset_path + self.validation_file_name
            test_labels = self.parse_textfile(self.dataset_path + self.validation_file_name)

            self.dict['train_data'] = [train_data, self.batch_size]
            self.dict['train_labels'] = train_labels
            self.dict['test_data'] = [test_data, self.batch_size]
            self.dict['test_labels'] = test_labels
        elif self.load_via == 'textfilelist':
            filelist = self.train_file_name.split(';')
            train_data = []
            train_labels = []
            for i in range(len(filelist)):
                f = filelist[i]
                train_data.append(self.dataset_path + f)
                offsets = self.parse_textfile(self.dataset_path + f)
                index = [[i, offset] for offset in offsets]
                train_labels = train_labels + index

            filelist = self.validation_file_name.split(';')
            test_data = []
            test_labels = []
            for i in range(len(filelist)):
                f = filelist[i]
                test_data.append(self.dataset_path + f)
                offsets = self.parse_textfile(self.dataset_path + f)
                index = [[i, offset] for offset in offsets]
                test_labels = test_labels + index

            self.dict['train_data'] = [train_data, self.batch_size]
            self.dict['train_labels'] = train_labels
            self.dict['test_data'] = [test_data, self.batch_size]
            self.dict['test_labels'] = test_labels
        elif self.load_via == 'largetextfile':
            train_data = self.dataset_path + self.train_file_name
            train_max_idx, max_rows = self.parse_textfile_end(train_data)
            n_batches = math.floor(max_rows / self.batch_size)
            train_scalar = n_batches / 1000
            train_labels = [0] * 1000

            test_data = self.dataset_path + self.validation_file_name
            test_max_idx, max_rows = self.parse_textfile_end(test_data)
            n_batches = math.floor(max_rows / self.batch_size)
            test_scalar = n_batches / 100
            test_labels = [0] * 100

            self.dict['train_data'] = [train_data, self.batch_size, str(train_scalar), train_max_idx]
            self.dict['train_labels'] = train_labels
            self.dict['test_data'] = [test_data, self.batch_size, str(test_scalar), test_max_idx]
            self.dict['test_labels'] = test_labels
            
        elif self.load_via == 'binfilelist':
            filelist = self.train_file_name.split(';')
            train_data = [[],[]]
            train_labels = []
            for i in range(len(filelist)):
                f = filelist[i]
                bin_trainfile = binaryfilev3(self.dataset_path + f)
                train_data[0].append(self.dataset_path + f)
                train_data[1].append(bin_trainfile.metainfo)
                offsets = bin_trainfile.parse_batch_offsets()
                index = [[i, offset] for offset in offsets]
                train_labels = train_labels + index

            filelist = self.validation_file_name.split(';')
            test_data = [[],[]]
            test_labels = []
            for i in range(len(filelist)):
                f = filelist[i]
                bin_testfile = binaryfilev3(self.dataset_path + f)
                test_data[0].append(self.dataset_path + f)
                test_data[1].append(bin_testfile.metainfo)
                offsets = bin_testfile.parse_batch_offsets()
                index = [[i, offset] for offset in offsets]
                test_labels = test_labels + index

            self.dict['train_data'] = train_data
            self.dict['train_labels'] = train_labels
            self.dict['test_data'] = test_data
            self.dict['test_labels'] = test_labels
        else:
            pass
        return self.dict

    def customized_preprocessing(self, dict):
        return
    def parse_textfile_end(self, file_path): # max_idx and max_rows
        # n instances
        # n features
        n = self.batch_size 
        ret = []
        cnt = 0

        get_position = True
        with open(file_path, 'r', encoding = 'utf-8', errors='ignore') as fp:
            print('parsing file {f}'.format(f = file_path))
            while True:
                if get_position:
                    ret.append(fp.tell())
                    get_position = False
                line = fp.readline().strip('\n\r')
                if line == '':
                    break
                if cnt % n == (n-1): # 1023
                    get_position = True
                cnt += 1
                if cnt % 10000 == 0:
                    print('line: {l}'.format(l = cnt), end = '\r')
            print('')
            if self.drop_last: # simply drop the last one since you don't know how many rows are in that line, note, only use this in training
                ret = ret[0:-1]
        return ret[-1], cnt

    def parse_textfile(self, file_path):
        # n instances
        # n features
        n = self.batch_size 
        ret = []
        cnt = 0

        get_position = True
        with open(file_path, 'r', encoding = 'utf-8', errors='ignore') as fp:
            print('parsing file {f}'.format(f = file_path))
            while True:
                if get_position:
                    ret.append(fp.tell())
                    get_position = False
                line = fp.readline().strip('\n\r')
                if line == '':
                    break
                if cnt % n == (n-1): # 1023
                    get_position = True
                cnt += 1
                if cnt % 10000 == 0:
                    print('line: {l}'.format(l = cnt), end = '\r')
            print('')
            if self.drop_last: # simply drop the last one since you don't know how many rows are in that line, note, only use this in training
                return ret[0:-1]
        return ret # this is not backward compatible, since the old textfile dataloader is not used anywhere, we allow this incompatibility.

