# Third-party code and weights

`scripts/setup_third_party.sh` checks out the code below at the commits we used. The weights are not
redistributed, download each file from the source given here and put it in `weights/third_party/<tool>/`,
where `<tool>` is the tool's folder in `tools/`. Then run `scripts/download_weights.py check` to confirm
that every file is in place and identical to the one we used.

| Tool (paper name, code name) | Code | Weights |
|---|---|---|
| SpA-GAN (`spagan`) | [Penn000/SpA-GAN_for_cloud_removal](https://github.com/Penn000/SpA-GAN_for_cloud_removal) `63f9866` | in the repository: `pretrained_models/RICE2/gen_model_epoch_200.pth` |
| ACA-CRNet (`acacrnet`) | [huangwenwenlili/ACA-CRNet](https://github.com/huangwenwenlili/ACA-CRNet) `1f5860e` | [Baidu Netdisk](https://pan.baidu.com/s/1__eaIT3MTz9k4qJRaXm_yw?pwd=bund), RICE2 model: `rice2.pth` |
| MSDA-CR (`ddpmenhance`), Yu et al., GRSL 2022, Sui et al., TGRS 2024 | [littlebeen/DDPM-Enhancement-for-Cloud-Removal](https://github.com/littlebeen/DDPM-Enhancement-for-Cloud-Removal) `3253b68` | [Baidu Netdisk](https://pan.baidu.com/s/1lyKRG67AxM5SZEj3mhTKWA), code `bean`: `mdsa2.pth` (RICE2) |
| TGPNet (`tgpnet`) | [huangwenwenlili/TGPNet](https://github.com/huangwenwenlili/TGPNet) `d319cc2` | [Baidu Netdisk](https://pan.baidu.com/s/1kOaOteBnxZ0UAk_yCheqrQ?pwd=kupw): `TGPNet.pth` |
| DehazeFormer (`dehazeformer`) | [IDKiro/DehazeFormer](https://github.com/IDKiro/DehazeFormer) `5af7c34` | [Google Drive](https://drive.google.com/drive/folders/1dy-0WLeEyc6cdaJILkvCP6MBm5dxb5VC), `saved_models/rshaze`: `dehazeformer-m.pth` |
| PSMB-Net (`psmbnet`) | [thislzm/PSMB-Net](https://github.com/thislzm/PSMB-Net) `bbc0c76` | [Baidu Netdisk](https://pan.baidu.com/s/10DkhgxYrU0aem6f_ALYHZQ?pwd=lzms): `epoch_1542_27.47_0.946_moderate.pkl` |
| RSDformer (`rsdformer`) | [MingTian99/RSDformer-GRSL2024](https://github.com/MingTian99/RSDformer-GRSL2024) `8182558`, with `tools/rsdformer/upstream.patch` | [Google Drive](https://drive.google.com/drive/folders/1Dbja877w0TWXDqw9WYVwnRQMl6V9DkaT), `Sate_1K_Weights`: `thick_haze.pth` |
| AU-Net (`aunet`) | [Dudujia160918/Dehazing_Network_AU-Net](https://github.com/Dudujia160918/Dehazing_Network_AU-Net) `7c2bb9c` | in the repository: `thin_model_350.pth` in the 7-Zip archive `saved_models/thin_model/thin_model_350.7z.001` |
| Ada4DIR<sub>h,n,b,l</sub> (`ada4dir_*`) | [colacomo/Ada4DIR](https://github.com/colacomo/Ada4DIR) `da43991` | ours, `download_weights.py fetch` |
| Restormer<sub>h,n,b,l</sub> (`restormer_*`) | this repository | ours, `download_weights.py fetch` |
| FunSR (`funsr`) | [KyanChen/FunSR](https://github.com/KyanChen/FunSR) `58d3c98`, with `tools/funsr/upstream.patch` | [Hugging Face](https://huggingface.co/spaces/KyanChen/FunSR/blob/main/pretrain/AID_FunSR_RDN.pth): `AID_FunSR_RDN.pth` |

The relative quality scorer uses [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)
at `6876159`. Request it from Meta and put `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` in
`weights/dinov3/`.

The patches in `tools/rsdformer/upstream.patch` and `tools/funsr/upstream.patch` change one or two
lines each. `scripts/setup_third_party.sh` applies them after the checkout.

None of this code or these weights is part of this repository, and each keeps the license of its
authors. The licenses of the weights that we release on Hugging Face are listed in the dataset card.
