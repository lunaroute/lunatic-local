import numpy as np, time, threading, openvino as ov
core = ov.Core()
K=M=8192
W=(np.random.randn(K,M)*0.1).astype(np.float16)
p=ov.opset13.parameter(ov.PartialShape([1,K]),ov.Type.f32)
mm=ov.opset13.matmul(ov.opset13.convert(p,ov.Type.f16),ov.opset13.constant(W),transpose_a=False,transpose_b=True)
c=core.compile_model(ov.Model([mm],[p]),"NPU")
inp=(np.random.randn(1,K)*0.1).astype(np.float32)
r=c.create_infer_request()
stop=False
def load():
    while not stop: r.infer({0:inp})
t=threading.Thread(target=load); t.start()
time.sleep(2)
print(open("/sys/class/accel/accel0/device/npu_current_frequency_mhz").read().strip(), "MHz current")
print(open("/sys/class/accel/accel0/device/npu_max_frequency_mhz").read().strip(), "MHz max")
stop=True; t.join()
