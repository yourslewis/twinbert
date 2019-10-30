from datasets.shortphrases import shortphrases
from ptmodels.ptmodel_shortphrases_deepwide import ptmodel_shortphrases_deepwide as tmodel
import argparse

if __name__ == '__main__':
 parser = argparse.ArgumentParser(description='parse arguments for bash job on philly')
 #parser.add_argument('--inputDirectory', '--datadir', '--dataDir', required=True, type=str)
 #parser.add_argument('--outputDirectory', '--modeldir', '--modelDir', required=True, type=str)
 #parser.add_argument('--logDirectory', '--logdir', '--logDir', required=True, type=str)
 #parser.add_argument('--phillyDirectory', '--predir', '--preDir', required=True, type=str)

 args, unknown = parser.parse_known_args()
 input_dir = 'g:/'
 output_dir = 'g:/'
 log_dir = 'g:/'
 pre_dir = 'g:/'

 shphdataset = shortphrases(train_file_name='dev.bin', validation_file_name='dev.bin')
 dict_data, validation_indicators = shphdataset.load(dataset_path = input_dir, customized_preprocessing = False, validation_type = 'no validation set')

 device = 'cpu' # 'cuda:0'
 torchmodel = tmodel(optimizer = 'sgd', lr = 1e-2, bert_flag = False, bert_init = pre_dir + 'model_512_512_6_weightpooler_feedforward_true.checkpoint_0_4.6b_tanh512float', bert_config = pre_dir + 'bert.config', bert_predict_two_embeddings = False,
                     cdssm_init = None, wb_init = None, training_flavor='binaryclassification', freeze_cdssm = True, freeze_wb = True, batch_size = 1024)
 history = torchmodel.learn(dict_data['train_data'], dict_data['train_labels'], dict_data['test_data'], dict_data['test_labels'],\
  save_path = output_dir, log_path = log_dir, pick_up_from_checkpoint = True, device = device, num_epochs = 10, minibatch_size = 1, num_cpu_workers = 0, logging_sample_rate = [0.01, 1])
