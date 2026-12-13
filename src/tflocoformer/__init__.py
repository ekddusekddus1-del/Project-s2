"""TF-Locoformer (Saijo et al., IWAENC 2024) vendored from MERL (Apache-2.0, licenses/TF-Locoformer-LICENSE-Apache-2.0).

Source: https://github.com/merlresearch/tf-locoformer, commit 7a615460d347ff7334a13dbb831d16280da72cdc,
standalone/tflocoformer_separator.py, copied unchanged into separator.py.
Pretrained weights: egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth
(DNS Interspeech 2020, 16 kHz), converted with tools/import_tflocoformer.py.
model.py wraps the separator in the generator interface used by train.py and src/enhance.py.
"""
