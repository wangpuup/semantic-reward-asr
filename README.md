# Semantic rewards for LLM-based ASR — reference pipeline

A small, self-contained pipeline for the thesis *"Underrepresented Speech Recognition with LLMs Using
Reinforcement Learning: Semantic Correctness as a Reward"*:

frozen speech encoder → trained linear projector → LLM with LoRA → **supervised fine-tuning** →
**GRPO** with pluggable (semantic) rewards → per-group evaluation.

## Layout
```
src/data/       manifest builder, shared text normalizer, audio reader
src/data/corpora/  one loader per raw corpus: myst, cmu_kids, jasmin, uaspeech, torgo
src/features/   frozen Whisper encoder -> stacked fp16 features cached as .npy
src/model/      projector + LoRA-LLM: prompt building, SFT loss, decoding (greedy / sampling), vocab pruning
src/rewards/    reward registry: wer, keyword, sbert, bertscore, llm_judge, hallucination, weighted mixtures
src/train/      sft.py (supervised fine-tuning) and grpo.py (GRPO loop)
src/eval/       greedy decoding, WER/CER/semantic metrics, per-speaker/per-group breakdown
configs/        one experiment = one YAML; configs/example.yaml is the documented template
condor/         HTCondor submit files (prep.job writes the feature cache once; train.job transfers it to scratch)
run_demo.sh     stage runner: manifest | features | sft | grpo | eval  (or prep / train / rl / all)
```

## Setup
```bash
bash setup_env.sh                          # conda env `rlasr` (torch 2.5.1 + cu121, transformers 4.51.3, peft 0.15.2)
# edit configs/example.yaml: the data block (required, see Datasets); optionally model.llm, grpo.rewards, out_dirs
mkdir -p logs
```

## Stages
`run_demo.sh <what> <config>` runs one or more of five stages, always in this order:

| stage | what it does | writes |
|---|---|---|
| `manifest` | list utterances of the dataset named in the `data` block (see Datasets) | `data/manifests/{train,dev,test}.jsonl` |
| `features` | run the frozen encoder once, cache features | `data/features/<split>/<utt>.npy` |
| `sft` | supervised fine-tuning of projector + LoRA | `<sft.out_dir>/{best,last}/` |
| `grpo` | RL from the SFT checkpoint with the reward mixture | `<grpo.out_dir>/{best,last}/` |
| `eval` | greedy-decode the test set with both checkpoints | `metrics_test_*.json`, `hyps_test_*.jsonl` |

Bundles: `prep` = manifest + features · `train` = sft + grpo + eval · `rl` = grpo + eval · `all` = everything.

## Datasets
The `manifest` stage turns a dataset into `data/manifests/{train,dev,test}.jsonl`, one utterance per line:

```json
{"utt_id": "...", "wav": "/abs/path.wav", "start": 29.3, "end": 30.9, "n_samples": 26123,
 "text": "normalized reference", "speaker": "...", "group": "child_7-11", "corpus": "jasmin", "split": "test"}
```
Every later stage reads only these files, so all datasets share the same training, reward and evaluation code.
`start`/`end` appear only when an utterance is a part of a longer recording. `group` drives the per-group
breakdown in `metrics_test_*.json` (`by_group`, next to `by_speaker`). Audio stays where it is; nothing is copied.

Only the `data` block of the config differs between datasets:

```yaml
data:
  corpus: jasmin                  # kaldi | myst | cmu_kids | jasmin | uaspeech | torgo
  root: /path/to/corpus           # see the table
  options: {lang: [vl], groups: [1, 2]}     # corpus-specific, optional
  split: {by: speaker, dev: 0.1, test: 0.1, seed: 0}   # only used where the corpus has no official split
  splits: {train: {max_utts: 20000}, dev: {max_utts: 500}, test: {}}   # max_utts optional
  subset_seed: 0                  # max_utts takes a random subset (omit: the first N utterances)
  max_seconds: 20.0
  feature_dir: data/features
  manifest_dir: data/manifests
```

| corpus | speech | `root` is the folder that contains | split | `group` | options (default) |
|---|---|---|---|---|---|
| `myst` | English children, conversational | `data/{train,development,test}` | official | `child_grade3-5` | – |
| `cmu_kids` | English children, read sentences | `data/{train,dev,test}/{wav.scp,text,utt2spk}` | from the folders | `child_6-11` | – |
| `jasmin` | Dutch/Flemish children, non-natives, elderly | `audio/`, `annot/`, `meta/` | made by `split` | `child_7-11`, `child_12-16`, `nonnative_child`, `nonnative_adult`, `elderly` | `lang` ([nl, vl]), `components` ([comp-q, comp-p] = read, dialogue), `groups` ([1..5]), `drop_unintelligible` (true) |
| `uaspeech` | English dysarthric, single words | `audio/`, `mlf/` | blocks B1+B3 train, B2 test; dev taken from train | `very_low`, `low`, `mid`, `high` intelligibility, `control` | `mics` ([M5]), `include_control` (true) |
| `torgo` | English dysarthric, words and sentences | the LDC discs (searched for `data/<spk>/Session*`) | made by `split` | `dysarthric`, `control` | `mics` ([headMic, arrayMic], first available), `min_words` (1; 2 = sentences only) |
| `kaldi` | any ESPnet/Kaldi recipe | `kaldi_root` + `splits.<split>.kaldi_dir` instead of `root` | from the folders | – | see `configs/example.yaml` |

Notes
- `split.by: speaker` keeps dev/test speakers out of train and picks them per group; `by: utterance` splits
  utterances at random (use it for `uaspeech`, where train and test share speakers by design);
  `dev_speakers` / `test_speakers` fix the choice by hand.
- Several corpora can be mixed: replace `corpus`/`root`/`options` by
  `sources: [{corpus: myst, root: ...}, {corpus: cmu_kids, root: ...}]`.
- Use one `feature_dir`/`manifest_dir` per dataset (e.g. `data/jasmin/features`), and set the same paths in
  `TransferInputFiles` of `condor/train.job`.
- Dutch data: set a multilingual model for the `sbert` reward and for `eval.sbert_model`
  (e.g. `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`); the `keyword` stop-word list and
  `bertscore` are English.
- A new corpus = one file in `src/data/corpora/` with a `load(root, **options)` function returning the rows
  above (without `n_samples`), registered in `src/data/corpora/__init__.py`.

## Running on HTCondor (recommended)
Always submit from the repository root. Two job files are provided:

```bash
# 1. once per dataset: manifests + feature cache (written to the shared filesystem)
condor_submit condor/prep.job                       # = run_demo.sh prep configs/example.yaml

# 2. per experiment: SFT -> GRPO -> eval
condor_submit condor/train.job                      # = run_demo.sh train configs/example.yaml

# another config (e.g. a copy of example.yaml with a different reward list) and only GRPO + eval,
# reusing the SFT checkpoint named in its grpo.init_from:
condor_submit -a 'Arguments = rl configs/other.yaml' condor/train.job
```
`train.job` uses `ShouldTransferFiles = yes` and copies `data/features` + `data/manifests` into the node's
local scratch directory before training, so the training loop never reads the shared filesystem; `run_demo.sh`
detects the copy automatically. Logs stream to `logs/train_<cluster>.{out,err,log}` while the job runs
(`stream_output = true`). Edit `Requirements` in the job files for your cluster's GPU names / memory.

## Running locally, stage by stage
On any machine with a GPU and the `rlasr` env (e.g. an interactive GPU node):

```bash
./run_demo.sh manifest configs/example.yaml
./run_demo.sh features configs/example.yaml
./run_demo.sh sft      configs/example.yaml
./run_demo.sh grpo     configs/example.yaml
./run_demo.sh eval     configs/example.yaml
```
or any bundle, e.g. `./run_demo.sh all configs/example.yaml`. The script `cd`s to its own directory, so relative
paths in the config resolve against the repository root wherever you call it from. Each stage only needs the
outputs of the previous ones, so re-running a later stage (new reward, new learning rate) never repeats the
earlier work.

## Rewards
`grpo.rewards` is a weighted list; each entry names a class in `src/rewards/registry.py`:

| name | definition | note |
|---|---|---|
| `wer` | 1 − WER | orthographic baseline |
| `keyword` | content-word F1 (stop-words removed) | between spelling and meaning |
| `sbert` | cosine similarity of sentence embeddings | primary semantic reward |
| `bertscore` | BERTScore F1 | token-level semantic alternative |
| `llm_judge` | P(yes) of a frozen instruct LLM asked "same meaning?" (one forward pass) | +~3.5 GB, ~30 % wall time |
| `hallucination` | −1 on length blow-up or repeated n-grams | guard for the semantic rewards |

Adding a reward = one class with `__call__(hyps, refs) -> list[float]` registered in the same file.

## Memory settings
Two config flags make the whole 0.5B–7B range fit a 24 GB GPU (measured on 0.5B/1.7B/3B/7B):
`model.grad_checkpoint: true` and `model.prune_vocab: grpo` (LM head restricted to the tokens that occur
in the corpus, applied at the RL stage only).
