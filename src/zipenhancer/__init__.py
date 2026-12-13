"""ZipEnhancer (Wang et al., ICASSP 2025) vendored from ModelScope (Apache-2.0, licenses/ZipEnhancer-LICENSE-Apache-2.0).

Source: https://github.com/modelscope/modelscope, commit d5e038e15ac9166ba23091c07265b165b8b5543e,
modelscope/models/audio/ans/zipenhancer_layers/ (copied into layers/) and zipenhancer.py
(only the ZipEnhancer nn.Module and its config were kept, in model.py, without the modelscope runtime).
Pretrained weights: ModelScope model iic/speech_zipenhancer_ans_multiloss_16k_base (pytorch_model.bin),
converted with tools/import_zipenhancer.py.

Only change to layers/: the upstream code is inference-only. ActivationDropoutAndLinear.forward in
layers/scaling.py returned None in training mode; it now applies the activation, dropout and linear layer
(the same ops as the inference path, plus dropout) so the model can be fine-tuned.
"""
