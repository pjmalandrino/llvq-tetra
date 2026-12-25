# Tetra under 1 bit a weight: journal of 2026-12-24 and 2026-12-25

This is an exploratory study on Qwen3-0.6B-Base, on one Mac. It is not preregistered.
No figure here may be cited elsewhere before a preregistered rerun.
`FINDINGS.md` is the source of truth, 106 numbered points as they stood on 2026-12-25 at 16:00; later points correct earlier ones.
The prediction files were frozen before the results they bear on. No third party timestamped them; `FINDINGS.md` quotes the sha256 of all but the Llama one.
The raw runs are outside the repository, in `~/llvq-sub1bit-runs` (134 GB, not kept in git). Paths in these files are relative to it, and the files here keep its layout.

The figures are in French. `figures/make_figs.py` draws them from the raw runs, so it needs that directory.

sha256 of each copy, equal to the original's:

```
0e807cce8dd36366eea50cf7e1b1ac3b8da9677636ea64af08a2c6174ce85edd  FINDINGS.md
0cd96754c3666d0b9eb424a74540de87c9245c588c25767b4d969432a951644d  STACK.md
434fed9ffa73da3a5b49cb4e2ef1134b56f853d524c7f086e55a2811580a80f3  carto/PREDICTIONS-Llama-3.2-1B.md
a935fed9700fd1c94cc7dcc0c30fc1b44b61a0b82fa74ae39934583a30404cf5  carto/PREDICTIONS-SmolLM2-360M.md
f37c634e3cc64e83eb23a72b2315a4f8cdfb65bff348ba68383f5bb0facac887  carto/Qwen3-0.6B-Base@da87bfb6/map.csv
50be4d3c69b7c85df131b7b741a256349e4c4d5d77668718148b8bb9f0791dac  carto/Qwen3-0.6B-Base@da87bfb6/map.md
9039ba40a0af1c4bf339d49295f1f82ab63b606bc9e95b016b642fd571169fee  carto/Qwen3-1.7B-Base@ea980cb0/map.csv
2c601f3bc5972cade6ff8c7ea1a3e63f9b3503cd0df6ff1b9edba4df29c0bb65  carto/Qwen3-1.7B-Base@ea980cb0/map.md
8eb3660b795b4e8f9e9293a125865208f2d9ca407c9d347e1da79c7645e75f8f  crible/PREDICTION-q06-v2.md
86f5f8e3fe35d98c03dbef7a945c95f437bd4e9abb239fbe73da5dab6f42a6f0  crible/PREDICTION-q06.md
71793d72dc94ba04f32e544d49771defc068d56a5f221c7795b28a6a326a0e8c  figures/1-creux.png
bbdfec2bc36c5ad6c006a62e6e4b2c78ba2686cb44b99306c8a0e4190683997f  figures/2-courbe.png
efd3ef779787362ae7638a7ea7d2d58ccf3a88a43462b875871080916fce767d  figures/3-courbe-universelle.png
17c22c6918b5c6534760677f10fcfb24933f664737cb44b9cd0e72c8cba0a858  figures/4-canaux.png
c6821a143f79f649270f035f0a2f97ae7619b7f8e1bf820494826c7bd94e1b53  figures/5-hors-domaine.png
5e73cdf1fbabd0e527f21c916623256269af84d0e70b1446dec0fb5377ec7609  figures/make_figs.py
203dd02e0a1ad9237b745d97fd4558e8ddafbf246d9dc4a7d830934b156701ef  floor_trained/LINES.md
ab676f6ec422fe431cdc37f3a1bf00828d7459ffb3a8d3d1e778562cd4e04286  ideas2/floor/PREDICT.md
5ef2a9965e91fd8d94a3d8fd0cc608db1c63d1c54dc502c6041ee31731042d4f  plan/METHOD-PLAN.md
```
