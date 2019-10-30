import numpy as np
import math
import pickle
#from matplotlib import pyplot as plt

class dataset(object):
    """this class defines general api for all datasets used"""
    dict = {} # train and test only
    validation_indicators = [] # array of indicators
    dataset_path = None

    means = []
    stds = []
    maxs = []
    mins = []

    validation_type = 'holdout_default' 
    # holdout_holdoutratio/kfold_k/randomkfold_k_n
    # holdout_default will determine validation indicator when there's pre-set validation set in the original data. Otherwise, it won't create any validation set
    def get_dict(self):
        return self.dict
    """{'train_data':np.array, 'train_label':np.array, \
                'test_data':np.array,'test_label':np.array} """    
    def set_dataset_path(self, dataset_path):
        self.dataset_path = dataset_path
    def get_dataset_path(self, dataset_path):
        return self.get_dataset_path

    def load(self, dataset_path = None, customized_preprocessing = False, validation_type = 'holdout_default', split_ratio = [0.7, 0.2, 0.1]): # procedure parameters
        if dataset_path != None:
            self.set_dataset_path(dataset_path)
        self.dict = self.customized_load()

        if customized_preprocessing:
            self.dict = self.customized_preprocessing(self.dict)
        if validation_type != 'holdout_default':
            self.validation_indicators = self.hold_validationset_out(self.dict, validation_type)
        return self.dict, self.validation_indicators

    def save_dataset_to_pickle(self, dataset_path, specific_setting = ''):
        with open(dataset_path + ('.' if specific_setting is not '' else '') + specific_setting) as handle:
            pickle.dump(self.dict, handle, protocol = pickle.HIGHEST_PROTOCOL)
        return

    def load_from_pickle(self, dataset_path):
        with open(dataset_path, 'rb') as handle:
            self.dict = pickle.load(handle)
            print('load dataset from pickle file. parameter values are not included.')
        return self.dict

    def customized_preprocessing(self, dict):
        print('customized preprocessing from dataset class')
        return self.dict

    def customized_load(self):
        print('customized load from dataset class. please finish it in customized class and don\' forget to add a default validation vector at first')
        self.initial_validation_indicator()
        return

    def initial_validation_indicator(self, indicator = []):
        if len(self.validation_indicators) != 0:
            self.validation_indicators = []
        self.validation_indicators.append(indicator)
        return

    def to_floatonehotvector(self, dataset, max_dim):
        return np.array([np.bincount([x], minlength = max_dim) for x in dataset], dtype = float)

    def mean_std_normalize(self, dataset):
        if self.means == []:
            self.means = self.dict['train_data'].mean(axis = 0)
        if self.stds == []:
            self.stds = self.dict['train_data'].std(axis = 0)

        return (dataset - self.means) / (self.stds + 1e-20)

    def min_max_normalize(self, dataset, min_max = []):
        if min_max == []:
            if self.max == []:
                self.maxs = self.dict['train_data'].max(axis = 0)
                self.mins = self.dict['train_data'].min(axis = 0)
        else:
            self.mins = min_max[0]
            self.maxs = min_max[1]
        dataset =  (dataset - self.mins) / (self.maxs - self.mins + 1e-20)
        return dataset

    def get_trainvalset_size(self):
        return self.dict['train_data'].shape[0]
    def get_testset_size(self):
        return self.dict['test_data'].shape[0]
    def get_validationset_size(self):
        return [len(x) for x in self.validation_indicators]

    @classmethod
    def split_train_validation(cls, val_indicator, trainval_data, trainval_labels):
        train_indicator = [t for t in range(len(trainval_data)) if t not in val_indicator]
        train_data = trainval_data[train_indicator,:]
        train_labels = trainval_labels[train_indicator,:]
        validation_data = trainval_data[val_indicator,:]
        validation_labels = trainval_labels[val_indicator,:]
        return train_data, train_labels, validation_data, validation_labels
    
    #@classmethod
    #def visualize_instance(cls, feature, mapto2d_func = None): # assume -1 and 1 are the fixed scale
    #    if mapto2d_func != None:
    #        feat = mapto2d_func(feature)
    #    else:
    #        feat = feature
    #    plt.imshow(feat, vmin = -1, vmax = 1)
    #    plt.show()

    def hold_validationset_out(self, dict, validation_type):
        # if you already have a super large dataset, just split data into training and validation outside this script, and put validation as test data.
        # this is because you will create a pipeline read data from files.
        self.validation_indicators = [] 
        # if it's holdout_default, it won't go into this function
        # else if it's other holdout settings, we don't need holdout_default at the begining of this array, so we remove it
        if validation_type.startswith('holdout_'): # holdout with a specific ratio
            trainvalset_size = self.get_trainvalset_size()
            validationset_size = math.floor(float(validation_type.split('_')[1]) * trainvalset_size)
            indicator = np.arange(0, trainvalset_size)
            np.random.shuffle(indicator)
            indicator = indicator[0:validationset_size]
            self.validation_indicators.append(indicator)
        elif validation_type.startswith('kfold_'):
            trainvalset_size = self.get_trainvalset_size()
            k = int(validation_type.split('_')[1])
            validationset_size = math.floor(trainvalset_size / k)
            for v in range(k):
                indicator = np.arange(v * validationset_size, (v + 1) * validationset_size)
                self.validation_indicators.append(indicator)
        elif validation_type.startswith('randomkfold_'):
            trainvalset_size = self.get_trainvalset_size()
            k = int(validation_type.split('_')[1])
            n = int(validation_type.split('_')[2])
            validationset_size = math.floor(trainvalset_size / k)
            for r in range(n):
                rand_indicators = np.arange(0, trainvalset_size)
                np.random.shuffle(rand_indicators)
                for v in range(k):
                    indicator = rand_indicators[(v * validationset_size) : ((v + 1) * validationset_size)]
                    self.validation_indicators.append(indicator)
        else:
            print('cannot recognize validation_type: {p}'.format(p = validation_type))
        return self.validation_indicators



