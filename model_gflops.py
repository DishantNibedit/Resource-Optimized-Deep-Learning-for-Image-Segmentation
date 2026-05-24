import warnings
from tqdm import tqdm
import pandas as pd

from models import (
    AsymmetricSqueezeModel,
    AsymmetricSqueezeModelV2,
    BiSeNetModel,
    CGNetModel,
    DeepLabTeacher,
    FastSCNNModel,
    FastSCNNModelV2,
    GhostRepModel,
    HybridMicroSeg,
    UNetModel,
    MicroUNetModel,
    UNetModelV2,
    MicroUNetModelV2,
    NanoSegModel,
    MobileNetV3LRASPPModel,
    MobileOneSeg,
    MobileOneSegV2,
    UltraMicroSeg,
    NanoSeg,
    MicroSeg,
    ExtremeNanoSeg,
    NanoSegV2,
    MicroSegV2,
    ExtremeNanoSegV2,
    AtomicSeg,
    ShuffleNetV2Seg,
    ESPNetv2,
    LightweightUNet,
    TinySegNet,
    ZeroFLOPNanoSegTiny,
    ZeroFLOPNanoSegSmall,
    ZeroFLOPNanoSegMedium,
)
from data_utils import (
    calculate_model_flops_thop,
    calculate_model_flops_ptflops,
    calculate_model_flops_calflops,
    calculate_model_flops_torchprofile,
)

# Suppress warnings from FLOPs calculation libraries
warnings.filterwarnings(
    "ignore", category=UserWarning, message="This API is being deprecated"
)
warnings.filterwarnings("ignore", category=UserWarning, message="No handlers found:*")

models = [
    DeepLabTeacher,
    BiSeNetModel,
    CGNetModel,
    FastSCNNModel,
    FastSCNNModelV2,
    GhostRepModel,
    AsymmetricSqueezeModel,
    AsymmetricSqueezeModelV2,
    HybridMicroSeg,
    UNetModel,
    MicroUNetModel,
    UNetModelV2,
    MicroUNetModelV2,
    NanoSegModel,
    MobileNetV3LRASPPModel,
    MobileOneSeg,
    MobileOneSegV2,
    UltraMicroSeg,
    NanoSeg,
    MicroSeg,
    ExtremeNanoSeg,
    NanoSegV2,
    MicroSegV2,
    ExtremeNanoSegV2,
    AtomicSeg,
    ShuffleNetV2Seg,
    ESPNetv2,
    LightweightUNet,
    TinySegNet,
    ZeroFLOPNanoSegTiny,
    ZeroFLOPNanoSegSmall,
    ZeroFLOPNanoSegMedium,
]

params = []
gflops_ptflops = []
gflops_torchprofile = []
gflops_thop = []
gflops_calflops = []
for model in tqdm(models):
    model = model(num_classes=21)
    model.switch_to_deploy()
    model.eval()

    try:
        (_, _, g) = calculate_model_flops_ptflops(model, p=False)
        gflops_ptflops.append(g)
    except Exception as e:
        print(f"Error calculating GFLOPs for {model}: {e}")
        gflops_ptflops.append(None)

    try:
        (_, p, g) = calculate_model_flops_thop(model, p=False)
        params.append(f"{int(p):,}")
        gflops_thop.append(g)
    except Exception as e:
        print(f"Error calculating GFLOPs for {model}: {e}")
        gflops_thop.append(None)

    try:
        (_, _, g) = calculate_model_flops_torchprofile(model, p=False)
        gflops_torchprofile.append(g)
    except Exception as e:
        print(f"Error calculating GFLOPs for {model}: {e}")
        gflops_torchprofile.append(None)

    try:
        (_, _, g) = calculate_model_flops_calflops(model, p=False)
        gflops_calflops.append(g)
    except Exception as e:
        print(f"Error calculating GFLOPs for {model}: {e}")
        gflops_calflops.append(None)

df = pd.DataFrame(
    {
        "Model": [model.__name__ for model in models],
        "Params": params,
        "GFLOPs (thop)": gflops_thop,
        "GFLOPs (ptflops)": gflops_ptflops,
        "GFLOPs (torchprofile)": gflops_torchprofile,
        "GFLOPs (calflops)": gflops_calflops,
    }
)
# df.to_csv("model_gflops.csv", index=False)
print(df.sort_values("GFLOPs (thop)", ascending=False))
