import struct
import array
import torch
import numpy as np
import re
featuretype2name = {0:"densefeature",1:"sparsefeature",2:"triletter",3:"idsequence"}

class OneHotTokenizer(object):
    def __init__(self, vocab_file = None, truncate_vocab_size = -1):
        self.dict = {}
        self.invdict = {}
        self.dict['[UKN]'] = 0
        self.invdict[0] = '[UKN]'
        self.dict['[MASK]'] = 1
        self.invdict[1] = '[MASK]'
        self.dict['[DUMMY2]'] = 2
        self.invdict[2] = '[DUMMY2]'
        self.dict['[DUMMY3]'] = 3
        self.invdict[3] = '[DUMMY3]'
        
        c = 4
        if vocab_file != None:
            with open(vocab_file, 'r', encoding = 'utf-8') as fp:
                while True:
                    line = fp.readline().strip('\n\r')
                    if line == '':
                        break
                    self.dict[line] = c
                    self.invdict[c] = line
                    c = c + 1
                    if truncate_vocab_size > 0 and c == truncate_vocab_size:
                        print('truncate onehot vocabulary to {v}'.format(v = truncate_vocab_size))
                        break
        print('load onehot vocabulary from {f}, truncate_vocab_size={v}'.format(f = vocab_file, v = truncate_vocab_size))
        return


class feature(object):
    dimension = 0
class densefeature(feature):
    content = []
    def __init__(self, dim, bfp = None, length = None, content = None):
        if bfp != None:
            self.dimension = dim
            self.content = array.array('f')
            self.content.fromfile(bfp, int(length / 4))
            self.content =list(self.content)
            #errorfp.write('{f}'.format(f = self.content))
        elif content != None:
            self.dimension = dim
            self.content = content
        else:
            print('please set at least one of bfp and content to be non-None')
        return
    @classmethod
    def feature2pretensor(cls, batch): # guarantee len(batch) > 0, pretorchtensor includes the parameters needed for creating a tensor
        mat = np.array([x.content for x in batch])
        mat = mat.squeeze()
        return mat
    @classmethod
    def pretensor2torchtensor(cls, mat):
        return torch.FloatTensor(mat.astype('float')).contiguous()
    @classmethod
    def loadbatch(cls, dim, batchsize, bfp, length, param = {}):
        content = np.fromfile(bfp, np.float32, dim * batchsize)
        mat = content.reshape([batchsize, -1])
        return mat.squeeze()

def splitsparsefeature(pair, d, m):
    inc = pair[1] // d
    md = pair[1] % d
    pair[0] = pair[0] * m + inc
    pair[1] = md
    return pair
class sparsefeature(feature):
    content = []
    def __init__(self, dim, bfp, length):
        self.dimension = dim
        n_pairs = int(length / (4 + 4))
        ids = array.array('i')
        values = array.array('f')
        ids.fromfile(bfp, n_pairs)
        values.fromfile(bfp, n_pairs)
        self.content = [list(ids), list(values)]
        #errorfp.write('{f}'.format(f = self.content))
        return
    @classmethod
    def feature2pretensor(cls, batch): # guarantee len(batch) > 0
        i1 = np.concatenate([batch[i].content[0] for i in range(len(batch))])
        i2 = np.concatenate([[i]*len(batch[i].content[0]) for i in range(len(batch))])
        i = np.stack([i2,i1],1)

        v = np.concatenate([b.content[1] for b in batch])
        return [i, v, torch.Size([len(batch), batch[0].dimension])]
    @classmethod
    def pretensor2torchtensor(cls, mat):
        i = torch.LongTensor(mat[0].astype('int32')).t().contiguous()
        v = torch.FloatTensor(mat[1].astype('float')).contiguous()
        return torch.sparse.FloatTensor(i, v, mat[2])
    @classmethod
    def loadbatch(cls, dim, batchsize, bfp, length, param = {}):
        if 'splitterm' in param:
            term_d = param['splitterm']
            maxtermnum = int(dim / term_d)
            
            i12 = np.fromfile(bfp, np.int32, int(length / (4*2+4)) * 2).reshape([2,-1]).transpose()
            i12 = np.asarray([splitsparsefeature(p, term_d, maxtermnum) for p in i12])
            batchsize = batchsize * maxtermnum
            dim = term_d
        else:
            i12 = np.fromfile(bfp, np.int32, int(length / (4*2+4)) * 2).reshape([2,-1]).transpose()
        v = np.fromfile(bfp, np.float32, int(length / (4*2+4)))
        return[i12, v, torch.Size([batchsize, dim])]

class idsequence(feature):
    content = []
    def __init__(self, dim, bfp, length):
        self.dimension = dim
        n_pairs = int(length / (4 + 4))
        ids = array.array('i')
        values = array.array('f')
        ids.fromfile(bfp, n_pairs)
        values.fromfile(bfp, n_pairs)
        self.content = [list(ids), list(values)]
        #errorfp.write('{f}'.format(f = self.content))
        return
    @classmethod
    def feature2pretensor(cls, batch): # guarantee len(batch) > 0
        i1 = np.concatenate([batch[i].content[0] for i in range(len(batch))])
        i2 = np.concatenate([[i]*len(batch[i].content[0]) for i in range(len(batch))])
        i = np.stack([i2,i1],1)

        v = np.concatenate([b.content[1] for b in batch])
        return [i, v, torch.Size([len(batch), batch[0].dimension])]
    @classmethod
    def pretensor2torchtensor(cls, mat):
        i = torch.LongTensor(mat[0].astype('int32')).t().contiguous()
        v = torch.LongTensor(mat[1].astype('int32')).contiguous()
        return torch.sparse.LongTensor(i, v, mat[2]) # only the nonzero ones are useful
    @classmethod
    def loadbatch(cls, dim, batchsize, bfp, length, param = {}):
        if 'splitterm' in param:
            term_d = param['splitterm']
            maxtermnum = int(dim / term_d)
            
            i12 = np.fromfile(bfp, np.int32, int(length / (4*2+4)) * 2).reshape([2,-1]).transpose()
            i12 = np.asarray([splitsparsefeature(p, term_d, maxtermnum) for p in i12])
            batchsize = batchsize * maxtermnum
            dim = term_d
        else:
            i12 = np.fromfile(bfp, np.int32, int(length / (4*2+4)) * 2).reshape([2,-1]).transpose()
        v = np.fromfile(bfp, np.float32, int(length / (4*2+4)))
        return[i12, v, torch.Size([batchsize, dim])]    

class l3g:
    dict = {}
    invdict = {}
    def __init__(self, l3g_path):
        with open(l3g_path, 'r', encoding = 'utf-8') as fp:
            i = 0
            while True:
                s = fp.readline().strip('\n\r')
                if s == '':
                    break
                self.dict[s] = i
                self.invdict[i] = s
                i += 1
        return

class triletter(feature):
    content = []
    n_seq = 0
    
    invalid = re.compile('[^a-zA-Z0-9 ]')
    multispace = re.compile('  +')
    max_token_num = 10
    def __init__(self, dim, bfp = None, length = None, content = None):
        if bfp != None:
            self.dimension = dim
            self.n_seq = struct.unpack('i', bfp.read(4))[0]
            seq_lens = array.array('i')
            seq_lens.fromfile(bfp, self.n_seq)
            self.content = []

            for s in range(self.n_seq):
                content_s = {}
                n_pairs = int(seq_lens[s] / (4 + 4))
                ids = array.array('i')
                values = array.array('f')
                ids.fromfile(bfp, n_pairs)
                values.fromfile(bfp, n_pairs)
                content_s = [list(ids), list(values)]
                self.content.append(content_s)
            if len(self.content) == 0:
                self.content.append([[],[]])
            #errorfp.write('{f}'.format(f = self.content))
            return
        elif content != None:
            self.dimension = dim
            self.n_seq = len(content)
            self.content = content
            return
        else:
            print('please set bfp or content as not None at least.')
            return

    @classmethod 
    def readinstancefromfile(cls, file_path, instpos, instlen, l3g_dict):
        ret = []
        with open(file_path, 'r', encoding = 'utf-8', errors='ignore') as fp:
            for i in range(len(instpos)):
                fp.seek(instpos[i])
                s = fp.readline(instlen[i])
                content = cls.fromstring(s, l3g_dict)
                ret.append(triletter(dim = len(l3g_dict), content = content))
        return ret

    @classmethod
    def fromstring(cls, text, l3g_dict):
        step1 = text.lower()
        step2 = cls.invalid.sub('', step1)
        step3 = cls.multispace.sub(' ', step2)
        step4 = step3.strip()
        words = step4.split(' ')
        n_seq = min(len(words), cls.max_token_num)
        content = []
        for i in range(n_seq):
            content.append(cls.triletterofword(words[i], l3g_dict))
        return content
    @classmethod
    def fromstringtoidsequence(cls, text, l3g_dict, onehot_dict = None, max_n_letter = 20, max_n_seq = 12):
        step1 = text.lower()
        step2 = cls.invalid.sub('', step1)
        step3 = cls.multispace.sub(' ', step2)
        step4 = step3.strip()
        words = step4.split(' ')
        n_seq = min(len(words), max_n_seq)
        n_letter = max_n_letter
        feature_seq = [0] * (max_n_seq * max_n_letter)
        seq_mask = [0] * max_n_seq
        if onehot_dict != None:
            onehot_seq = [0] * max_n_seq
        for i in range(n_seq):
            if words[i] == '':
                words[i] = '#'
            word = '#' + words[i] + '#'
            n_letter = min(len(word)-2, max_n_letter)
            for j in range(n_letter):
                s = word[j:(j+3)]
                if s in l3g_dict:
                    feature_seq[i*max_n_letter + j] = l3g_dict[s] + 1
            seq_mask[i] = 1
            if onehot_dict != None:
                if words[i] in onehot_dict:
                    onehot_seq[i] = onehot_dict[words[i]] + 1
                else:
                    onehot_seq[i] = 1
        if onehot_dict == None:
            return feature_seq, seq_mask, None
        else:
            return feature_seq, seq_mask, onehot_seq
    @classmethod
    def triletterofword(cls, word, l3g_dict):
        ret = [[],[]]
        if word == '':
            word = '#'
        word = '#' + word + '#'
        for i in range(len(word) - 2):
            s = word[i:(i+3)]
            if s in l3g_dict:
                id = l3g_dict[s]
                if id not in ret[0]:
                    ret[0].append(id)
                    ret[1].append(1)
        return ret
    @classmethod
    def feature2pretensor(cls, batch):
        # 1 instance, n words, sparse feature
        sorted_batch = sorted(batch, key=lambda k:len(k.content))
        tmp_index = sorted(range(len(sorted_batch)), key=lambda k:len(batch[k].content))
        sorted_index = [0]*len(sorted_batch)
        for i in range(len(tmp_index)):
            new_idx = i
            old_idx = tmp_index[i]
            sorted_index[old_idx] = new_idx
        
        current_len = len(sorted_batch[0].content)
        sorted_dict = {current_len:[0, len(sorted_batch)]}
        
        for i in range(len(sorted_batch)):
            l = len(sorted_batch[i].content)
            if l == 0:
                print('error length of an instance in the batch.')
            if l > current_len:
                sorted_dict[current_len][1] = i
                sorted_dict[l] = [i, len(sorted_batch)]
                current_len = l

        i1 = np.concatenate([np.concatenate([seq[0] for seq in sorted_batch[inst].content]) for inst in range(len(sorted_batch))]) # -> [[1,2,3],[4,5],[6]], [[1,2,3],[4,5],[6]], [[1,2,3],[4,5],[6]]
        offset_dict = {}
        glb_id = 0
        offset_dict_leftshift = {}
        offset_dict_rightshift = {}
        for bi in range(len(sorted_batch)):
            for si in range(len(sorted_batch[bi].content)):
                offset_dict[(bi, si)] = glb_id
                if si != 0:
                    offset_dict_leftshift[(bi, si)] = glb_id - 1
                else:
                    offset_dict_leftshift[(bi, si)] = -1

                if si != len(sorted_batch[bi].content) - 1:
                    offset_dict_rightshift[(bi, si)] = glb_id + 1
                else:
                    offset_dict_rightshift[(bi, si)] = -1

                glb_id += 1
        i2 = np.concatenate([np.concatenate([[offset_dict[(inst, s)]]*len(sorted_batch[inst].content[s][0]) for s in range(len(sorted_batch[inst].content))]) for inst in range(len(sorted_batch))])
        i2_leftshift = np.concatenate([np.concatenate([[offset_dict_leftshift[(inst, s)]]*len(sorted_batch[inst].content[s][0]) for s in range(len(sorted_batch[inst].content))]) for inst in range(len(sorted_batch))])
        i2_rightshift = np.concatenate([np.concatenate([[offset_dict_rightshift[(inst, s)]]*len(sorted_batch[inst].content[s][0]) for s in range(len(sorted_batch[inst].content))]) for inst in range(len(sorted_batch))])

        i = np.stack([i2,i1 + sorted_batch[0].dimension],1)
        i_leftshift = np.stack([i2_leftshift, i1 + sorted_batch[0].dimension * 2], 1)
        i_leftshift = i_leftshift[np.where(i2_leftshift>=0)]
        i_rightshift = np.stack([i2_rightshift, i1], 1)
        i_rightshift = i_rightshift[np.where(i2_rightshift>=0)]

        # final structure: a 2D sparse tensor (sum_i(n_seq_i)) * 49292 
        # i0, s0, f0
        # i0, s0, f1
        # i0, s0, f2
        # i0, s1, f0
        # ...
        batch_nseqs = np.stack([len(k.content) for k in sorted_batch], 0)
        seq_id = np.concatenate([np.concatenate([[s]*len(sorted_batch[inst].content[s][0]) for s in range(len(sorted_batch[inst].content))]) for inst in range(len(sorted_batch))])

        v = np.concatenate([np.concatenate([seq[1] for seq in sorted_batch[inst].content]) for inst in range(len(sorted_batch))])
        v_leftshift = v[np.where(i2_leftshift>=0)]
        v_rightshift = v[np.where(i2_rightshift>=0)]
        return [np.concatenate([i_rightshift, i, i_leftshift], 0), np.concatenate([v_rightshift, v, v_leftshift], 0), torch.Size([glb_id, sorted_batch[0].dimension * 3]), np.array(batch_nseqs), np.array([sorted_dict[x] for x in sorted_dict]), np.array(sorted_index)]
    
    def feature2pretensor_dssm(cls, batch):
        # 1 instance, n words, sparse feature
        sorted_batch = sorted(batch, key=lambda k:len(k.content))
        tmp_index = sorted(range(len(sorted_batch)), key=lambda k:len(batch[k].content))
        sorted_index = [0]*len(sorted_batch)
        for i in range(len(tmp_index)):
            new_idx = i
            old_idx = tmp_index[i]
            sorted_index[old_idx] = new_idx
        
        current_len = len(sorted_batch[0].content)
        sorted_dict = {current_len:[0, len(sorted_batch)]}
        
        for i in range(len(sorted_batch)):
            l = len(sorted_batch[i].content)
            if l == 0:
                print('error length of an instance in the batch.')
            if l > current_len:
                sorted_dict[current_len][1] = i
                sorted_dict[l] = [i, len(sorted_batch)]
                current_len = l

        i1 = np.concatenate([np.concatenate([seq[0] for seq in sorted_batch[inst].content]) for inst in range(len(sorted_batch))]) # -> [[1,2,3],[4,5],[6]], [[1,2,3],[4,5],[6]], [[1,2,3],[4,5],[6]]
        offset_dict = {}
        glb_id = 0
        for bi in range(len(sorted_batch)):
            for si in range(len(sorted_batch[bi].content)):
                offset_dict[(bi, si)] = glb_id
                glb_id += 1
        i2 = np.concatenate([np.concatenate([[offset_dict[(inst, s)]]*len(sorted_batch[inst].content[s][0]) for s in range(len(sorted_batch[inst].content))]) for inst in range(len(sorted_batch))])
        i = np.stack([i2, i1],1)

        batch_nseqs = np.stack([len(k.content) for k in sorted_batch], 0)
        seq_id = np.concatenate([np.concatenate([[s]*len(sorted_batch[inst].content[s][0]) for s in range(len(sorted_batch[inst].content))]) for inst in range(len(sorted_batch))])

        v = np.concatenate([np.concatenate([seq[1] for seq in sorted_batch[inst].content]) for inst in range(len(sorted_batch))])
        return [i, v, torch.Size([glb_id, sorted_batch[0].dimension]), np.array(batch_nseqs), np.array([sorted_dict[x] for x in sorted_dict]), np.array(sorted_index)]
    def feature2pretensor_dssmv2(cls, batch):
        # provide a sparse tensor in which each sample has maximum number of terms
        # 1 instance, n words, sparse feature
        maxtermnum = 10
        i1 = np.concatenate([np.concatenate([seq[0] for seq in batch[inst].content]) for inst in range(len(batch))]) # -> [[1,2,3],[4,5],[6]], [[1,2,3],[4,5],[6]], [[1,2,3],[4,5],[6]]
        i2 = np.concatenate([np.concatenate([[inst*maxtermnum + s]*len(batch[inst].content[s][0]) for s in range(len(batch[inst].content))]) for inst in range(len(batch))])
        i = np.stack([i2, i1],1)

        batch_nseqs = np.stack([[0 if i < len(k.content) else -float('inf') for i in range(maxtermnum)] for k in batch], 0)
        v = np.concatenate([np.concatenate([seq[1] for seq in batch[inst].content]) for inst in range(len(batch))])
        return [i, v, torch.Size([len(batch)*maxtermnum, batch[0].dimension]), batch_nseqs, maxtermnum]
    @classmethod
    def pretensor2torchtensor_dssmv2(cls, mat):
        i = torch.LongTensor(mat[0].astype('int32')).t().contiguous()
        v = torch.FloatTensor(mat[1].astype('float')).contiguous()
        ret = torch.sparse.FloatTensor(i, v, mat[2])
        masks = torch.FloatTensor(mat[3].astype('float'))
        return (ret, masks, mat[4])

    @classmethod
    def pretensor2torchtensor(cls, mat): # 1024 * 49292 *
        i = torch.LongTensor(mat[0].astype('int32')).t().contiguous()
        v = torch.FloatTensor(mat[1].astype('float')).contiguous()
        ret = torch.sparse.FloatTensor(i, v, mat[2])
        return (ret, mat[3], torch.FloatTensor(mat[4]), torch.LongTensor(mat[5].astype('int32')))
    @classmethod
    def loadbatch(cls, dim, batchsize, bfp, length, param = {}):
        maxtokennum=12 # for testing 'fast' cdssm
        if 'triletter_batchaligned' in param and param['triletter_batchaligned'] == True:
            n_seqs = np.fromfile(bfp, np.int32, batchsize)
            masks= np.asarray([[0 if i<n_seqs[l] else -float('inf') for i in range(maxtokennum)] for l in range(len(n_seqs))])
            n = int((length - batchsize * 4) / (4*2+4))
            i12 = np.fromfile(bfp, np.int32, n * 2)
            v = np.fromfile(bfp, np.float32, n)
            return [np.array(i12).reshape([2,-1]).transpose(), np.array(v), torch.Size([len(n_seqs)*maxtokennum, dim*3]), n_seqs, masks, np.asarray([maxtokennum])]
        else:
            n_seqs = np.fromfile(bfp, np.int32, batchsize)
            n_sorted_dict = np.fromfile(bfp, np.int32, 1)
            sorted_dict = np.fromfile(bfp, np.int32, 2*(maxtokennum+1))
            sorted_dict = sorted_dict[0:(n_sorted_dict[0]*2)]
            sorted_index = np.fromfile(bfp, np.int32, batchsize)
            n = int((length - (batchsize + 1 + 2*(maxtokennum+1) + batchsize) * 4) / (4*2+4))
            i12 = np.fromfile(bfp, np.int32, n * 2)
            v = np.fromfile(bfp, np.float32, n)
            return [i12.reshape([2,-1]).transpose(), v, torch.Size([n_seqs.sum(), dim*3]), n_seqs, sorted_dict.reshape([-1,2]), sorted_index]
class featureinstance(object):
    features = []
    def addfeature(self, feat):
        self.features.append(feat)
        #errorfp.write('\n')
        return
    def __init__(self):
        self.features = []

