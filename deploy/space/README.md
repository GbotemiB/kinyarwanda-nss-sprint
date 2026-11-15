---
title: Speak Easy (Kinyarwanda and English speech prototype)
emoji: 🗣️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: cc-by-nc-4.0
---

# Speak Easy (research prototype)

A speech recognition prototype for Kinyarwanda and Rwandan English, built to work with stuttered speech. Made during the
Rwanda Innovation Sprint (Centre for Digital Language Inclusion, CDLI).

- **Research prototype.** It is not a medical tool and does not diagnose anything.
- **No audio is stored.** Each recording is sent to this server, recognised, and discarded.
- **Models:** fine-tuned NeMo Conformer-CTC (Kinyarwanda) and FastConformer-CTC (English), 8-bit ONNX. They were trained on the
  CDLI Rwandan non-standard speech datasets
  ([Kinyarwanda](https://huggingface.co/datasets/cdli/rwandan_kinyarwanda_nonstandard_speech_v1.0),
  [English](https://huggingface.co/datasets/cdli/rwandan_english_nonstandard_speech_v1.0)).
- **Kinyarwanda voice:** Meta MMS (`facebook/mms-tts-kin`), CC BY-NC 4.0, non-commercial use only. English uses the browser's voice.
- **Everyday phrases:** adapted from the Wikivoyage phrasebook (CC BY-SA), not yet checked by a Kinyarwanda speaker.
