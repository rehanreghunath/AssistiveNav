import qai_hub_models.models.depth_anything_v2.export as export_depth
import os
import shutil

print("Exporting DepthAnythingV2-Small to ONNX...")
export_depth.export_model(
    device="snapdragon-8-elite",
    components=["DepthAnythingV2"],
    skip_profiling=True,
    skip_inferencing=True,
    skip_downloading=True
)
print("Done!")

