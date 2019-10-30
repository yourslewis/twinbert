import array
from utilities.featureinstance import *
import time
import multiprocessing

def parse_instance_offsets_from_file(filename, block_ids, return_dict):
    binfile = binaryfile(filename)
    for i in block_ids:
        return_dict[i] = binfile.parse_instance_offsets_block_i(i)

def parse_instance_offsets_from_file_multithreading(filename, n_workers):
    binfiles = []
    blocks = []
    for i in range(n_workers):
        binfiles.append(binaryfile(filename))
        blocks.append([])
    n_blocks = binfiles[0].metainfo.n_blocks

    manager = multiprocessing.Manager()
    return_dict = manager.dict()
    for i in range(n_blocks):
        blocks[i%n_workers].append(i)
    threads = []
    for i in range(n_workers):
        threads.append(multiprocessing.Process(target=parse_instance_offsets_from_file, args=(filename, blocks[i], return_dict)))
        threads[i].start()
    for t in threads:
        t.join()

    ret = []
    for i in return_dict:
        ret += return_dict[i]
    return ret

class binarymetadata(object):
    memblock_size = 0
    n_blocks = 0
    n_instance = []
    n_features = 0
    feature_types = []
    feature_dims = []
    def __init__(self):
        return
    def read_binfile(self, fp):
        self.memblock_size = struct.unpack('i', fp.read(4))[0]
        self.n_blocks = struct.unpack('i', fp.read(4))[0]
        self.n_instance = array.array('i')
        self.n_instance.fromfile(fp, self.n_blocks)
        self.n_features = struct.unpack('i', fp.read(4))[0]
        tmp = array.array('i')
        tmp.fromfile(fp, self.n_features * 2)
        self.feature_types = [tmp[i] for i in range(len(tmp)) if i%2 == 0]
        self.feature_dims = [tmp[i] for i in range(len(tmp)) if i%2 == 1]
        return
class binarymetadatav2(object):
    batchsize = 0
    n_blocks = 0
    blocksizes = []
    blockoffsets = []
    n_features = 0
    feature_types = []
    feature_dims = []
    def __init__(self):
        return
    def read_binfile(self, fp):
        self.batchsize = struct.unpack('i', fp.read(4))[0]
        self.n_blocks = struct.unpack('i', fp.read(4))[0]
        self.blocksizes = array.array('i')
        self.blocksizes.fromfile(fp, self.n_blocks)
        self.n_features = struct.unpack('i', fp.read(4))[0]
        tmp = array.array('i')
        tmp.fromfile(fp, self.n_features * 2)
        self.feature_types = [tmp[i] for i in range(len(tmp)) if i%2 == 0]
        self.feature_dims = [tmp[i] for i in range(len(tmp)) if i%2 == 1]
        self.blockoffsets = [0]
        for bs in self.blocksizes:
            self.blockoffsets.append(self.blockoffsets[-1] + bs)
        return
      
class binaryfile(object):
    metainfo = []
    fp = []
    block_offset = 0
    def __init__(self, filename = ""):
        if filename is not "":
            self.load_binfile(filename)
        return
    def load_binfile(self, filename):
        self.fp = open(filename, 'rb')
        self.metainfo = binarymetadata()
        self.metainfo.read_binfile(self.fp)
        self.block_offset = self.fp.tell()
        return self.fp
    
    def parse_instance_offsets(self):
        ret = []
        for block_id in range(self.metainfo.n_blocks):
            self.fp.seek(self.block_offset + self.metainfo.memblock_size * block_id)
            for i in range(self.metainfo.n_instance[block_id]):
                ret.append(self.fp.tell())
                inst = self.nextinstance(self.fp)
                if i % 100000 == 0:
                    localtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                    print('{t}: {i} instances parsed from block {b}. global id: {gi}'.format(t = localtime, i = i, b = block_id, gi = len(ret)))
                #errorfp.write('\n')
        return ret
    def parse_instance_offsets_block_i(self, block_id):
        ret = []
        self.fp.seek(self.block_offset + self.metainfo.memblock_size * block_id)
        for i in range(self.metainfo.n_instance[block_id]):
            ret.append(self.fp.tell())
            inst = self.nextinstance(self.fp)
        
        localtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        print('{t}: parsed {i} instances from block {b}.'.format(t = localtime, b = block_id, i = len(ret)))
        return ret   

    def readallinstances(self):
        ret = []
        for block_id in range(self.metainfo.n_blocks):
            self.fp.seek(self.block_offset + self.metainfo.memblock_size * block_id)
            for i in range(self.metainfo.n_instance[block_id]):
                inst = self.nextinstance(self.fp)
                ret.append(inst)
                if i % 100000 == 0:
                    localtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                    print('{t}: {i} instances parsed from block {b}. global id: {gi}'.format(t = localtime, i = i, b = block_id, gi = len(ret)))
                #errorfp.write('\n')
        return ret

    def readinstance(self, fp_loc):
        self.fp.seek(fp_loc)
        return self.nextinstance(self.fp)
    @classmethod
    def readinstancefromfile(cls, filename, metainfo, fp_loc):
        fp = open(filename, 'rb')
        fp.seek(fp_loc)
        ret = cls.nextinstancefromfile(fp, metainfo)
        fp.close()
        return ret

    def read_block_i(self, block_id):
        ret = []
        self.fp.seek(self.block_offset + self.metainfo.memblock_size * block_id)
        for i in range(self.metainfo.n_instance[block_id]):
            inst = self.nextinstance(self.fp)
            ret.append(inst)
            if i % 100000 == 0:
                localtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                print('{t}: {i} instances loaded.'.format(t = localtime, i = i))
            #errorfp.write('\n')
        return ret
    def nextinstance(self, fp):
        inst = featureinstance()
        feat_lens = array.array('i')
        feat_lens.fromfile(fp, self.metainfo.n_features)
        for f in range(len(self.metainfo.feature_types)):
            ftname = featuretype2name[self.metainfo.feature_types[f]]
            dim = self.metainfo.feature_dims[f]
            module = __import__("utilities.featureinstance", fromlist=('utilities.featureinstance'))
            featurecls = getattr(module, ftname)
            inst.addfeature(featurecls(dim, fp, feat_lens[f]))
        return inst
    @classmethod
    def nextinstancefromfile(cls, fp, metainfo):
        inst = featureinstance()
        feat_lens = array.array('i')
        feat_lens.fromfile(fp, metainfo.n_features)
        for f in range(len(metainfo.feature_types)):
            ftname = featuretype2name[metainfo.feature_types[f]]
            dim = metainfo.feature_dims[f]
            module = __import__("utilities.featureinstance", fromlist=('utilities.featureinstance'))
            featurecls = getattr(module, ftname)
            inst.addfeature(featurecls(dim, fp, feat_lens[f]))
        return inst

    def close(self):
        self.fp.close()

   
class binaryfilev2(object):
    metainfo = []
    fp = []
    block_offset = 0
    def __init__(self, filename = ""):
        if filename is not "":
            self.load_binfile(filename)
        return
    def load_binfile(self, filename):
        self.fp = open(filename, 'rb')
        self.metainfo = binarymetadata()
        self.metainfo.read_binfile(self.fp)
        self.block_offset = self.fp.tell()
        return self.fp
    
    def parse_batch_offsets(self):
        ret = []
        for block_id in range(self.metainfo.n_blocks):
            ret.append(self.block_offset + self.metainfo.memblock_size * block_id)
        localtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        print('{t}: {i} batches parsed from file'.format(t = localtime, i = self.metainfo.n_blocks))
        return ret

    def readallbatches(self):
        ret = []
        for block_id in range(self.metainfo.n_blocks):
            self.fp.seek(self.block_offset + self.metainfo.memblock_size * block_id)
            batch = self.nextbatch(self.fp)
            ret.append(inst)
        localtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        print('{t}: {i} batches parsed from file'.format(t = localtime, i = self.metainfo.n_blocks))
        return ret

    def readbatch(self, fp_loc):
        self.fp.seek(fp_loc)
        return self.nextbatch(self.fp)
    @classmethod
    def readbatchfromfile(cls, filename, metainfo, fp_loc):
        fp = open(filename, 'rb')
        fp.seek(fp_loc)
        ret = cls.nextbatchfromfile(fp, metainfo)
        fp.close()
        return ret

    def nextbatch(self, fp):
        batch = []
        batchsize = self.metainfo.n_instance[0]
        feat_lens = array.array('i')
        feat_lens.fromfile(fp, self.metainfo.n_features)
        for f in range(len(self.metainfo.feature_types)):
            ftname = featuretype2name[self.metainfo.feature_types[f]]
            dim = self.metainfo.feature_dims[f]
            module = __import__("utilities.featureinstance", fromlist=('utilities.featureinstance'))
            featurecls = getattr(module, ftname)
            batch.append(featurecls.loadbatch(dim, batchsize, fp, feat_lens[f]))
        return batch
    @classmethod
    def nextbatchfromfile(cls, fp, metainfo):
        batch = []
        batchsize = metainfo.n_instance[0]
        feat_lens = array.array('i')
        feat_lens.fromfile(fp, metainfo.n_features)
        for f in range(len(metainfo.feature_types)):
            ftname = featuretype2name[metainfo.feature_types[f]]
            dim = metainfo.feature_dims[f]
            module = __import__("utilities.featureinstance", fromlist=('utilities.featureinstance'))
            featurecls = getattr(module, ftname)
            batch.append(featurecls.loadbatch(dim, batchsize, fp, feat_lens[f]))
        return batch

    def close(self):
        self.fp.close()

class binaryfilev3(object):
    metainfo = []
    fp = []
    block_offset = 0
    param = {}
    def __init__(self, filename = ""):
        if filename is not "":
            self.load_binfile(filename)
        return
    def load_binfile(self, filename):
        self.fp = open(filename, 'rb')
        self.metainfo = binarymetadatav2()
        self.metainfo.read_binfile(self.fp)
        self.block_offset = self.fp.tell()
        return self.fp
    
    def parse_batch_offsets(self):
        ret = []
        for block_id in range(self.metainfo.n_blocks):
            ret.append(self.block_offset + self.metainfo.blockoffsets[block_id])
        localtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        print('{t}: {i} batches parsed from file'.format(t = localtime, i = self.metainfo.n_blocks))
        return ret

    def readallbatches(self):
        ret = []
        for block_id in range(self.metainfo.n_blocks):
            self.fp.seek(self.block_offset + self.metainfo.blockoffsets[block_id])
            batch = self.nextbatch(self.fp)
            ret.append(inst)
        localtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        print('{t}: {i} batches parsed from file'.format(t = localtime, i = self.metainfo.n_blocks))
        return ret

    def readbatch(self, fp_loc):
        self.fp.seek(fp_loc)
        return self.nextbatch(self.fp)
    @classmethod
    def readbatchfromfile(cls, filename, metainfo, fp_loc):
        fp = open(filename, 'rb')
        fp.seek(fp_loc)
        ret = cls.nextbatchfromfile(fp, metainfo)
        fp.close()
        return ret

    def nextbatch(self, fp):
        batch = []
        batchsize = self.metainfo.batchsize
        feat_lens = array.array('i')
        feat_lens.fromfile(fp, self.metainfo.n_features)
        for f in range(len(self.metainfo.feature_types)):
            ftname = featuretype2name[self.metainfo.feature_types[f]]
            dim = self.metainfo.feature_dims[f]
            module = __import__("utilities.featureinstance", fromlist=('utilities.featureinstance'))
            featurecls = getattr(module, ftname)
            batch.append(featurecls.loadbatch(dim, batchsize, fp, feat_lens[f], binaryfilev3.param))
        return batch
    @classmethod
    def nextbatchfromfile(cls, fp, metainfo):
        batch = []
        batchsize = metainfo.batchsize
        feat_lens = array.array('i')
        feat_lens.fromfile(fp, metainfo.n_features)
        for f in range(len(metainfo.feature_types)):
            ftname = featuretype2name[metainfo.feature_types[f]]
            dim = metainfo.feature_dims[f]
            module = __import__("utilities.featureinstance", fromlist=('utilities.featureinstance'))
            featurecls = getattr(module, ftname)
            batch.append(featurecls.loadbatch(dim, batchsize, fp, feat_lens[f], binaryfilev3.param))
        return batch

    def close(self):
        self.fp.close()
