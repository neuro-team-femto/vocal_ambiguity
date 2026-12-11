[[Paper 2024]](https://arxiv.org/pdf/2406.05515)
[[Website 2024]](https://rosielab.github.io/vocal_ambiguity/)
[[Paper 2025]](https://www.isca-archive.org/ssw_2025/tuttosi25_ssw.html)
[[Website 2025]](https://rosielab.github.io/clear_speech/)
[[Preprint]](https://arxiv.org/pdf/2603.30032)

Here lies the code for the Interpeech 2024 publication: **Mmm whatcha say? Uncovering distal and proximal context effects in first and
second-language word perception using psychophysical reverse correlation**

The 2025 Interspeech Speech Synthesis workshop paper: **You Sound a Little Tense: L2 Tailored Clear TTS Using Durational Vowel Properties**

And the preprint: **Covertly improving intelligibility with data-driven adaptations to speech timing**

Here we used psychophysical reverse correlation to determine what changes in duration and pitch control the perception of difficult vowels for English and French speakers in English and French. The work is currently being expanded to include Mandarin and Japanese first language speakers in English.

In this repo you will find: *Pilot* containing the code for the initial pilot study and *Interspeech* containing the code for the above paper. This work is still in progress and as the project continues the repository will grow.

## Interspeech

* Experiment folders - code for GUI to run the experiment and the audio files used
* Revcor avc - this contains the results and the code to calculate and plot the resulting kernels
* Stimulus generation - this contains *CLEESE* and a modified whisper *Whisper*
    * CLEESE makes random transformations on the audio filed to generate our stimuli. The full repo is [here](https://github.com/neuro-team-femto/cleese)
    * [Whisper](https://github.com/openai/whisper) was modified to provide log probabilities of specific words in order to generate mixed vowels for the stimuli


## SSW

* main folder is tts_validation
* Experiment folders - code and data for TTS listening experiments
* Whisper folder - data for whisper tests
* Analysis and whisper test jupyter files contain the code for running the analyses 
* csvs contain results from human experiments and whisper experiments

## Preprint

Preprint uses all previous code as well as code in the validation folder, this includes stimuli and experiment code as well as the analysis jupyter notebook
