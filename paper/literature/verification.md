# Verification of selected papers and refs.bib CHECK entries (9 Nov 2026)

Records: Crossref = `https://api.crossref.org/works/<DOI>`; ISCA = isca-archive.org landing page reached through doi.org; ACL = aclanthology.org page or BibTeX; arXiv = export.arxiv.org API; OpenAlex = abstract only (used when Crossref had no abstract and the publisher page, ACM or IEEE, was not opened). Raw records: `lit/raw/crossref.json`, `lit/raw/abstracts.json`, `lit/raw/arxiv.xml`. Abstract summaries are based only on the abstract.

## Selected papers (cited in related_work.tex)

| Key | Verified | Record used | Corrections made | One-sentence abstract summary |
|---|---|---|---|---|
| **(1) Stuttering and speech recognition** |||||
| mitra2021dysfluent (CHECK) | yes | Crossref + ISCA | added pages 4848-4852, DOI | A consumer voice assistant had intended-speech WER 13.64 points worse for people who stutter; tuning decoding parameters improved it by 24% relative (18 participants). |
| lea2023stutter | yes | Crossref + OpenAlex | pages "Article 361" not in record, replaced by 1-16; added DOI | Survey of 61 people who stutter (cut off, misunderstood) and recordings of 91; technical changes cut truncations by 79.1% and WER from 25.4% to 9.9%. |
| mujtaba2024lost (new) | yes | Crossref + ACL | none | Six leading ASR systems show a consistent, significant accuracy bias against disfluent speech on real and synthetic stuttered data. |
| sridhar2025stutter (new) | yes | Crossref + ISCA | none | Whisper does worse on stuttered than fluent podcast speech, worst on sound repetitions, which trigger hallucinations over 20% of the time. |
| koenecke2024careless | yes | Crossref + OpenAlex | added pages 1672-1681, DOI | About 1% of Whisper transcriptions held hallucinated phrases, more often for speakers (aphasia) with longer non-vocal durations. |
| mujtaba2024inclusive (new) | yes | Crossref + ISCA | none | Fine-tuning wav2vec 2.0 on a small labelled disfluent set with disfluency augmentation significantly reduces WER. |
| mujtaba2025finetuning (new) | yes | Crossref + ISCA | none | Personalised ASR models reduce WER for stuttered speech more than generalised ones, especially for spontaneous speech. |
| lea2021sep28k (CHECK) | yes | Crossref + OpenAlex | added pages 6798-6802, DOI | SEP-28k: 28k podcast clips labelled with five stuttering event types; more training data improved detection F1 by 28% and 24% relative. |
| ratner2018fluencybank (CHECK) | yes (metadata) | Crossref | added DOI | Abstract not available in Crossref or OpenAlex; summary not written. Paper title calls it a resource for fluency research and practice. |
| gong2024as70 (new) | yes | Crossref + ISCA | none | AS-70, described as the first public Mandarin stuttered-speech dataset (conversation and read commands, verbatim transcripts); fine-tuning Whisper and HuBERT on it improved ASR. |
| xue2024challenge (new) | yes | Crossref + OpenAlex | none | Overview of the 2024 Mandarin stuttering event detection and ASR challenge on AS-70; top systems improved detection and lowered recognition errors. |
| **(2) Non-standard speech and assistive use** |||||
| shor2019personalizing (CHECK) | yes | Crossref + ISCA | added pages 784-788, DOI | Personalised fine-tuning gave 62% (ALS) and 35% (accented) relative WER gains; 71% of the gain came from 5 minutes of data; fine-tuning a subset of layers often beat full fine-tuning. |
| green2021euphonia | yes | Crossref + ISCA | added DOI | Personalised models for 432 speakers with disordered speech beat human transcribers and speaker-independent models (median WER 4.6% against 31%). |
| tomanek2021adapters | yes | Crossref + ACL | added DOI | Residual adapters match fine-tuning gains for atypical and accented speech while updating under 0.5% of parameters. |
| zheng2025sap (new) | yes | Crossref + ISCA | use Interspeech version, not arXiv:2507.22047 | The SAP Challenge (over 400 h, 500+ speakers with speech disabilities): 12 of 22 teams beat the Whisper large-v2 baseline on WER, best 8.11%. |
| tobin2024conversational (new) | yes | Crossref + OpenAlex | none | For 27 speakers with speech disorders, ASR is significantly worse on conversational than read speech; training on conversational speech helps. |
| yee2023phrase | yes | Crossref + ISCA | added DOI | A query-by-example personalised phrase recogniser for dysarthric speech gave 60% better recall than a commercial ASR system; accuracy falls as the phrase set grows. |
| ayoka2024ghana (new) | yes | Crossref + OpenAlex | none | User study of Google Project Relate (English-only, personalised) in Ghana with local speech and language therapists and 20 people with communication difficulties; adaptation and support are needed. |
| **(3) Kinyarwanda and African-language ASR** |||||
| pratap2024mms | yes | JMLR BibTeX | none | (not CHECK; metadata matches) |
| omnilingual2025 | yes | arXiv API (2511.09690, 12 Nov 2025) | none needed; preprint | Omnilingual ASR covers over 1,600 languages, with models from 300M to 7B parameters. |
| nzeyimana2024kinyarwanda (new) | yes | Crossref + OpenAlex | none | Self-supervised pretraining, curriculum fine-tuning and semi-supervised learning give 3.2% WER on a new studio dataset and 15.9% on Common Voice Kinyarwanda. |
| akera2025data (new, preprint) | yes | arXiv API | second author is Evelyn Nafula (candidate list said "Ouma") | Whisper on Kinyarwanda reaches WER under 13% with 50 h and under 10% with 200 h; noisy reference transcripts cause 38.6% of high-error cases (Kikuyu). |
| ardila2020commonvoice (CHECK) | yes | ACL BibTeX | added address, publisher, URL | (dataset reference, no summary needed) |
| elmadany2025voice (new) | yes | Crossref + ACL | none | Maps African speech datasets, introduces the SimbaBench benchmark and the Simba models, state of the art on several African languages. |
| olatunji2023afrispeech (CHECK) | yes | Crossref + OpenAlex | added DOI | AfriSpeech-200: 200 h of African-accented English from 2,463 speakers, 120 accents, 13 countries, for clinical and general ASR. |
| **(4) Efficient models, language models, noise and evaluation** |||||
| gulati2020conformer | yes | Crossref + ISCA | added DOI | Conformer combines convolution and self-attention; 2.1/4.3% WER on LibriSpeech without a language model. |
| rekesh2023fastconformer (CHECK) | yes | Crossref + arXiv | added pages 1-8, DOI | Fast Conformer is 2.8 times faster than Conformer with state-of-the-art accuracy. |
| georgescu2021hardware (new) | yes | Crossref + OpenAlex | none | Review comparing popular ASR implementations on the trade-off between accuracy and hardware (compute and memory) needs. |
| liu2024lm (new) | yes | Crossref + ACL | none | On 9 very small corpora, n-gram LM decoding always lowered WER; a larger LM helped only when the audio corpus was relatively large. |
| heafield2011kenlm (CHECK) | yes | ACL BibTeX | added address, publisher, URL | (toolkit reference) |
| ko2017augmentation (new) | yes | Crossref + OpenAlex | none | Simulated room impulse responses plus added point-source noise make multi-condition training as good as real RIRs for far-field ASR. |
| bisani2004bootstrap (CHECK) | yes | Crossref + OpenAlex | added volume 1, pages I-409-I-412, DOI | A bootstrap method for significance and confidence intervals of WER differences. |
| liu2020blockwise (new) | yes | Crossref + ISCA | none | Blockwise bootstrap (resampling blocks of correlated utterances, for example by speaker) gives a consistent variance estimate of WER differences. |

## Other CHECK entries in refs.bib (cited elsewhere in the paper)

| Key | Verified | Record used | Corrections made | Note |
|---|---|---|---|---|
| seamless2023 | yes | arXiv API | added more authors (68 in total) | Abstract confirms w2v-BERT 2.0 is introduced there; preprint. |
| chung2021w2vbert | yes | Crossref | added pages 244-250, DOI | |
| thiemann2013demand | partly | Crossref | added pages 035081, DOI | Volume 19 is not in the Crossref record; not verified. |
| fiscus1997rover | yes | Crossref | added pages 347-354, DOI | Crossref gives "J.G."; first name not verified. |
| graves2012transducer | yes | arXiv API | none | preprint |
| kuchaiev2019nemo | yes | arXiv API | none | preprint; authors match |
| pyctcdecode | yes | GitHub API | title changed to the repo's own description | created June 2021, Apache-2.0 |
| cdli_en_data | partly | Hugging Face API | none | Repo, year and content confirmed; exact title not public (gated). |

Non-CHECK entries also corrected (Part C of new_refs.bib): kumurenzi2022rehab (fifth author is **Ines** Musabyemariya, not "Ignée"), lea2023stutter (pages), koenecke2024careless (pages), and DOIs added to green, tomanek, yee, gulati, graves2006. `cdli_whisper_large`: the Hugging Face repo was renamed to `cdli/whisper-large-v3_finetuned_rwandan_kinyarwanda_nonstandard_speech_v1.0` (the old URL redirects); update the URL. `nvidia_rw_conformer`: the Hugging Face card says trained on Common Voice 9.0, repo created 2022; the bib entry says NGC version 1.11.0, 2023 (not checked on NGC).

## CHECK entries to remove or replace

- None needs removal: all CHECK entries match a real record. Replace each with its Part B version in new_refs.bib.
- `ratner2018fluencybank`: keep, but the current sentence says it "targets stuttering-event detection"; its title describes a resource for fluency research and practice (no abstract found). The new draft cites it without that claim.
- `thiemann2013demand` volume 19 and `cdli_en_data` title stay unverified.

## Claims in the paper that need softening

1. **Abstract: "no published system covers stuttered Kinyarwanda."** Contradicted by the paper itself: CDLI published fine-tuned Whisper large and small models for stuttered Kinyarwanda, which the paper reproduces. Suggested: "no peer-reviewed study has evaluated speech recognition on stuttered Kinyarwanda" or "beyond CDLI's released baselines, ...".
2. **Introduction: "we know of no tool that recognises non-standard Kinyarwanda speech."** Same problem (the CDLI models are such tools). Suggested: "apart from the CDLI baseline models released with the data, we know of no ...".
3. **Introduction: "speech and language therapists are almost absent [kumurenzi2022rehab]".** The abstract of this paper is about *physical* rehabilitation services (213 adults, nine facilities) and concludes that rehabilitation availability is limited; it does not mention speech therapists. Check the full text, or cite the 2021 Ministry of Health Situation Assessment of Rehabilitation directly, or soften to "rehabilitation services are limited".
4. **Related work: "Datasets such as SEP-28k and FluencyBank target stuttering-event detection in English."** True for SEP-28k; FluencyBank is a general fluency research resource. Fixed in the draft.
5. **Data/phrase section: "matched to the closest sentence ... by normalised edit distance [yee2023phrase]".** Yee et al. do acoustic query-by-example phrase recognition, not text edit-distance matching. Cite it as related work ("unlike ..."), not as the source of the method.
6. **Uncertainty section: speaker-then-clip resampling cited only to bisani2004bootstrap.** Bisani and Ney resample utterances; resampling blocks of correlated utterances (speakers) is the blockwise bootstrap of Liu and Peng (2020). Add `liu2020blockwise` there.
7. **Introduction: Whisper "can loop or invent text during long pauses [koenecke2024careless]".** The abstract supports invented text for speakers with long non-vocal durations, not loops. Add `sridhar2025stutter` (hallucinations triggered by sound repetitions in stuttered speech) and keep "loop" as the paper's own observation.
8. **"To our knowledge no prior work evaluates ASR on stuttered Kinyarwanda."** Supported by the search (five agents, no such paper found), but add "apart from the CDLI model cards". Two other gaps were also not found by any agent: no study of babble noise on stuttered speech, and no comparison of CTC and transducer deletions on stuttered speech. The draft says only "we found no study of babble noise on stuttered speech".
9. **"Work on non-standard speech has focused on English and other high-resource languages."** Consistent with the search (English, Mandarin AS-70, Japanese); the Ghana study also used English. Can now cite gong2024as70 for Mandarin.

## Not verified / not selected

- Publisher pages of ACM and IEEE were not opened; their abstracts came from OpenAlex. No ACM article numbers were confirmed.
- Not selected from the candidates (still verified on Crossref, usable if space allows): macdonald2021 Euphonia (10.21437/Interspeech.2021-697), romana2024 FluencyBank Timestamped (JSLHR 67(11):4203-4215), li2024 StammerTalk (PACM HCI 8 CSCW2), takahashi2025 Parakeet-TDT SAP (Interspeech 2025, 3304-3308), xu2024 edge Conformer (NAACL Industry, 131-139), liu2023 dependent structure (Interspeech 2023, 3237-3241), reitmaier2022 CHI, alabi2025 AfriHuBERT, SpecAugment, mbonimpa2025 edge Kinyarwanda (arXiv preprint).
