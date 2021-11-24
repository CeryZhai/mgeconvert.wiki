# How To系列:How To Use Mgeconvert Python Api:memo: 
***
## TraceModule 系列(ONNX,CAFFE,TFLTIE)
tracemodule 系列转换主要负责处理ONNX，CAFFE和TFLITE等后端框架
### ONNX:zap:
``` python
from mgeconvert.converters.tm_to_onnx import tracedmodule_to_onnx 
onnx = tracedmodule_to_onnx(
    traced_module, # tracemodule 文件
    output="out.onnx", # 输出文件路径
    graph_name="graph", # graph的名称
    opset=8, # 支持的opset 8 -12 
    outspec=None, # 指定的后端 
    input_data_type: str = None, # 输入的dtype
    input_scales: Union[float, List[float]] = None, # 输入的 scale
    input_zero_points: Union[int, List[int]] = None, # 输入的 zero_points
    require_quantize=False, # 是否需要量化
    param_fake_quant=False, # 是否需要对weight等常量进行先量化，后保存参数
    quantize_file_path="quant_params.json", # 量化文件输出位置
)
```
执行该段代码后，会在输出out.onnx的onnx文件，转换结束
### CAFFE:fire:
``` python
from mgeconvert.converters.tm_to_caffe import tracedmodule_to_caffe  
caffe = tracedmodule_to_caffe(
    traced_module, # tracemodule 文件
    prototxt="out.prototxt", # 输出的caffe proto的文件名
    caffemodel="out.caffemodel", # 输出caffemodel 的文件名
    outspec=None, # 指定的tracemodule后端
    use_empty_blobs=False, # 是否需要blob
    input_data_type: str = None, # 输入的类型 
    input_scales: Union[float, List[float]] = None, # 输入的scales
    input_zero_points: Union[int, List[int]] = None, # 输入的zero_points
    require_quantize=False, # 是否需要量化
    param_fake_quant=False, # 是否需要对weight等常量进行先量化，后保存参数
    split_conv_relu=False, # 是否需要分离 conv 和relu ，将relu去掉
    quantize_file_path="quant_params.json", # 输出的量化文件地址
    convert_backend: BackEnd = BackEnd.CAFFE, # 使用caffe 格式转换的后端  1 = caffe，2 = snpe，3 = trt
)
```

### TFLITE:wrench:
``` python
from mgeconvert.converters.tm_to_tflite import tracedmodule_to_tflite 
tflite = tracedmodule_to_tflite(
    traced_module, # tracemodule 文件
    output="out.tflite", # 输出的名称
    input_data_type: str = None, # 输入的dtype
    input_scales: Union[float, List[float]] = None, # 输入的scale
    input_zero_points: Union[int, List[int]] = None, # 输入的 zero_points
    require_quantize=False, # 是否需要量化信息
    param_fake_quant=False, # 是否对weight 等做预量化，后保存
    quantize_file_path="quant_params.json", # 导出的json 文件名称
    graph_name="graph", # 图名称
    mtk=False, # 是否是mtk 平台
    outspec=None, # 指定tracemodule的后端
):
```

## Mge 系列(ONNX,CAFFE,TFLTIE)
### ONNX:zap:
### CAFFE:fire:
### TFLITE:wrench: