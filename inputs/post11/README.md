# Post 11's main-run inputs

`seedN/sftrl-sft-adapter.safetensors` is SFT->RL's SFT phase for seed N: SFT-success at E/2,
trained by the `post11-seedN-sft` experiment (`ep-sft --arm success --seed N --budget E/2`).
`seedN/sftrl-sft-adapter.sha256` holds its sha256 (`shasum -a 256` output).

All three seeds' adapters (in Git LFS) and `.sha256` files are committed, as the runs used
them. `seed2/sft-rescore/` holds seed 2's five SFT models (`<label>/adapter.safetensors`, its
`adapter.sha256`, `train.json` and `losses.jsonl`), copied from `post11-seed2-sft`'s fetch for
`experiments/post11-seed2-sft-rescore.toml`, which rescored them after that run's scores were
lost; `.gitattributes` keeps that folder out of later Lambda archives (`export-ignore`; remove
that line to relaunch the rescore).

To rerun: between the `sft` launch and the `sftrl` launch of each seed (D9: one at a time,
`sft` before `sftrl`), after the `sft` experiment's fetch, copy the fetched adapter in and
commit both files:

```sh
mkdir -p inputs/post11/seedN
cp runs/<the sft run>/outputs/epsft/success-seedN-E2/adapter.safetensors \
   inputs/post11/seedN/sftrl-sft-adapter.safetensors
(cd inputs/post11/seedN && shasum -a 256 sftrl-sft-adapter.safetensors > sftrl-sft-adapter.sha256)
git lfs track inputs/post11/seedN/sftrl-sft-adapter.safetensors   # like the start adapter
git add .gitattributes inputs/post11/seedN && git commit
```

`experiments/post11-seedN-sftrl.toml` checks the file's bytes against the `.sha256`
(`epprereg.check_sha_file`; a missing file or an LFS pointer fails) before `ep-grpo --arm sftrl`
runs, and `ep-grpo` itself refuses an adapter that is not SFT-success seed N at E/2 (its
metadata, `epgrpo.sft_adapter_problems`).
