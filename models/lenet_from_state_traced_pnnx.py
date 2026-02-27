import os
import numpy as np
import tempfile, zipfile
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    import torchvision
    import torchaudio
except:
    pass

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.conv1 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=1, kernel_size=(5,5), out_channels=6, padding=(0,0), padding_mode='zeros', stride=(1,1))
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(ceil_mode=False, dilation=(1,1), kernel_size=(2,2), padding=(0,0), return_indices=False, stride=(2,2))
        self.conv2 = nn.Conv2d(bias=True, dilation=(1,1), groups=1, in_channels=6, kernel_size=(5,5), out_channels=16, padding=(0,0), padding_mode='zeros', stride=(1,1))
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(ceil_mode=False, dilation=(1,1), kernel_size=(2,2), padding=(0,0), return_indices=False, stride=(2,2))
        self.fc1 = nn.Linear(bias=True, in_features=256, out_features=120)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(bias=True, in_features=120, out_features=84)
        self.relu4 = nn.ReLU()
        self.fc3 = nn.Linear(bias=True, in_features=84, out_features=10)

        archive = zipfile.ZipFile('lenet_from_state_traced.pnnx.bin', 'r')
        self.conv1.bias = self.load_pnnx_bin_as_parameter(archive, 'conv1.bias', (6), 'float32')
        self.conv1.weight = self.load_pnnx_bin_as_parameter(archive, 'conv1.weight', (6,1,5,5), 'float32')
        self.conv2.bias = self.load_pnnx_bin_as_parameter(archive, 'conv2.bias', (16), 'float32')
        self.conv2.weight = self.load_pnnx_bin_as_parameter(archive, 'conv2.weight', (16,6,5,5), 'float32')
        self.fc1.bias = self.load_pnnx_bin_as_parameter(archive, 'fc1.bias', (120), 'float32')
        self.fc1.weight = self.load_pnnx_bin_as_parameter(archive, 'fc1.weight', (120,256), 'float32')
        self.fc2.bias = self.load_pnnx_bin_as_parameter(archive, 'fc2.bias', (84), 'float32')
        self.fc2.weight = self.load_pnnx_bin_as_parameter(archive, 'fc2.weight', (84,120), 'float32')
        self.fc3.bias = self.load_pnnx_bin_as_parameter(archive, 'fc3.bias', (10), 'float32')
        self.fc3.weight = self.load_pnnx_bin_as_parameter(archive, 'fc3.weight', (10,84), 'float32')
        archive.close()

    def load_pnnx_bin_as_parameter(self, archive, key, shape, dtype, requires_grad=True):
        return nn.Parameter(self.load_pnnx_bin_as_tensor(archive, key, shape, dtype), requires_grad)

    def load_pnnx_bin_as_tensor(self, archive, key, shape, dtype):
        fd, tmppath = tempfile.mkstemp()
        with os.fdopen(fd, 'wb') as tmpf, archive.open(key) as keyfile:
            tmpf.write(keyfile.read())
        m = np.memmap(tmppath, dtype=dtype, mode='r', shape=shape).copy()
        os.remove(tmppath)
        return torch.from_numpy(m)

    def forward(self, v_x_1):
        v_47 = prim::Constant(value=-1)
        v_27 = self.conv1(v_x_1)
        v_28 = self.relu1(v_27)
        v_32 = self.pool1(v_28)
        v_33 = self.conv2(v_32)
        v_37 = self.relu2(v_33)
        v_38 = self.pool2(v_37)
        v_41 = v_38.size(dim=0)
        v_48 = [v_41, v_47]
        v_input_1 = v_38.reshape(*v_48)
        v_53 = self.fc1(v_input_1)
        v_54 = self.relu3(v_53)
        v_58 = self.fc2(v_54)
        v_59 = self.relu4(v_58)
        v_62 = self.fc3(v_59)
        return v_62

def export_torchscript():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_x_1 = torch.rand(1, 1, 28, 28, dtype=torch.float)

    mod = torch.jit.trace(net, v_x_1)
    mod.save("lenet_from_state_traced_pnnx.py.pt")

def export_onnx():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_x_1 = torch.rand(1, 1, 28, 28, dtype=torch.float)

    torch.onnx.export(net, v_x_1, "lenet_from_state_traced_pnnx.py.onnx", export_params=True, operator_export_type=torch.onnx.OperatorExportTypes.ONNX_ATEN_FALLBACK, opset_version=13, input_names=['in0'], output_names=['out0'])

def export_pnnx():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_x_1 = torch.rand(1, 1, 28, 28, dtype=torch.float)

    import pnnx
    pnnx.export(net, "lenet_from_state_traced_pnnx.py.pt", v_x_1)

def export_ncnn():
    export_pnnx()

@torch.no_grad()
def test_inference():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_x_1 = torch.rand(1, 1, 28, 28, dtype=torch.float)

    return net(v_x_1)

if __name__ == "__main__":
    print(test_inference())
