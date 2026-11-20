# Lessons and limits

## Lessons

1. **Read the model card's metric.** CDLI's "38%" is per-utterance WER with an apostrophe step in the normaliser; our early 61% was pooled
   with a plainer normaliser. Both were right; they measured different things.
2. **Loops dominate pooled WER for Whisper.** 1.5% of clips produced 15% of the words. Report loop counts and loop-fixed numbers, and keep
   the token limit at 444 so the cost of loops stays visible.
3. **CTC models suit stuttered speech.** They cannot loop and they are fast; RNN-T deleted words through pauses and blocks.
4. **Fine-tuning data beats model size.** Every model from 120M to 1.55B ends at 37 to 43; 500 hours of typical Kinyarwanda did not
   replace 60 hours of stuttered speech.
5. **9 test speakers set the limit of what can be claimed.** Plan for effects above 3 points, or add the dev speakers.
6. **Choose checkpoints by dev WER, not dev loss** (Whisper's dev loss rises while WER falls), and do not stop Whisper runs early on a bad
   first evaluation (its dev WER starts above 100% because of loops).
7. **Noise training is cheap and pays off;** more language model text did not.
8. **Do not clean the audio first.** Both denoisers tried (noisereduce, DeepFilterNet3) made WER worse, also on clean speech; training
   with noise is the better fix ([Noise](Noise.md)).
9. **More stuttered speech is the clearest lever.** The learning curve gains about 3 WER points per doubling of training speakers and has
   not flattened ([Kinyarwanda results](Kinyarwanda-Results.md)).

## Gotchas

- NeMo fine-tuning with small batches overwrites batch-norm statistics: freeze them.
- fp16 gave nan loss for Parakeet within 5 steps: use bf16.
- With 2 GPUs (DDP), `--val_check_steps` counts batches per process.
- The RNN-T loss on molab needs `numba-cuda[cu13]` (`src/check_rnnt_loss.py`).
- Keep the Hugging Face cache on local disk, not Google Drive (a model on Drive came out corrupted).
- onnx refuses an external weights file that is a symbolic link (the Hugging Face cache uses links): download into a real folder.
- A Hugging Face download once hung on the Xet transfer: `HF_HUB_DISABLE_XET=1`.
- Zenodo (DEMAND noise) serves about 50 KB/s: copy the recordings instead of downloading on each machine.
- `pkill -f <script>` also matches a parent job whose command line contains the script name.
- The Hugging Face account has a private storage limit; Whisper resume checkpoints with optimizer state take about 3 GB per run. The
  runner drops them and squashes history when a private run is done.

## Limits of every claim

**Data**
- 61 Kinyarwanda speakers, mostly young adult men (44 of 61), no children; quiet indoor tablet recordings; read and described speech, not
  conversation.
- Other speech conditions are barely present (3 dysarthria, 2 phonological, 1 dysphonia): no claims beyond stuttering.
- 24% of clips are cut at 25 s. Transcripts are verbatim and show repetitions but not blocks or prolongations.

**Not covered**
- Code-switching. Mixed Kinyarwanda, English and French speech was not studied. It is rare in this data (about 0.35% of test words, in about 4% of clips), so the data cannot tell us how the models handle it.
- Speech recorded in noisy places. All recordings were made indoors in quiet rooms. Our noise results come from noise mixed into clean recordings after the fact. How the models perform on speech recorded in a real noisy place (a market, a bus, a busy home) is not known. See [Noise](Noise.md).

**Evaluation**
- About ±6 points on any absolute WER; differences under about 3 points are ties; severity groups have 3 speakers each.
- CPU times come from one Apple M1 Pro run for all models: optimistic for budget devices. The phone figure (real-time factor 0.13) comes
  from one Android phone in the browser and a few recordings, not the full benchmark clip set.

**Models**
- Free Kinyarwanda speech is still about one word in three wrong for the best system.
- Rare words are wrong about half the time; general text did not fix that.
- Babble noise still hurts after noise training.
- Phrase-mode accuracy is measured on CDLI read sentences only, not on everyday phrases.
- Personalisation did not help on the two speakers tried.

**Prototype and licences** (checked 12 November 2026)
- Everyday phrases are unchecked volunteer translations. Interface labels are English only.
- **CDLI data terms** ([terms and conditions](https://huggingface.co/datasets/cdli/terms_and_conditions/blob/main/terms_and_conditions_cdli.md)):
  the data may be used for non-commercial and commercial research, and trained models, analyses and papers may be published, with the
  CDLI attribution sentence and a link to the dataset in any publication or product. The terms claim no ownership of derived work; the
  team owns its outputs. Not allowed: speaker profiling, cloning a dataset speaker's voice, and legal or clinical decisions without
  further ethical review. The models and the app are released free. The web app is hosted on Vercel's non-commercial (Hobby) plan.
- **None of the CDLI v1.0 models carries a licence tag** on Hugging Face (Rwandan Kinyarwanda and English large and small, Ugandan and
  Kenyan English small); only older v0.9 models (Apache-2.0) and the Luganda v2.0 models (CC-BY-4.0) state one. We treat the v1.0
  models as CC-BY-4.0, like the Luganda v2.0 models (not confirmed in writing by CDLI). Fine-tunes from the Ugandan English model are
  public; their cards still say `license: other` with a note. Kenyan-start fine-tunes stay private.
- Our own base models: NeMo Conformer and FastConformer CC-BY-4.0, w2v-BERT 2.0 Kinyarwanda CC-BY-4.0, Whisper Apache-2.0.
- The Kinyarwanda voice of the laptop app (MMS) is non-commercial (CC BY-NC).

**Not a diagnostic tool.** The models and the app transcribe speech. They do not assess, measure or diagnose any speech condition.
